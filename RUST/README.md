<p align="center">
  <img src="../docs/images/logo-rust.webp" alt="fastgguf Rust logo" width="400">
</p>

# fastgguf — Rust version

A Rust port of [`fastgguf.c`](../fastgguf.c): runs GGUF language models on your own computer, on
the CPU and on NVIDIA, AMD or Intel GPUs through OpenCL. Ported from the C version:
the engine, terminal chat, the server (web UI + OpenAI-compatible API), the GPU, and the
AVX2 / AVX-VNNI / AVX-512 VNNI kernels. Newer parts of the C version are not here yet: Qwen 4,
Phi-3 / Phi-4, `--device` and `--think`, the faster GPU kernels, and SentencePiece scores / Gemma 4
merges in the tokenizer.

```
fastgguf chat     model.gguf [ctx] [--temp 1.0] [--top-k 64] [--top-p 0.95]
                  [--repeat-penalty 1.0] [--repeat-last-n 64] [--max-tokens 512] [--seed N]
                  [--spec 7]
fastgguf serve    model.gguf [model2.gguf ... up to 4] [port 8080] [ctx 4096]
fastgguf inspect  model.gguf
fastgguf dump     model.gguf
fastgguf gpu      list GPUs / check OpenCL support
fastgguf tokenize model.gguf [text]        token ids of the text (without text: stdin)
fastgguf selftest [model.gguf ...]
```

- [What is ported](#what-is-ported)
- [Benchmark](#benchmark)
- [Supported models](#supported-models) · [Tokenizer](#tokenizer)
- [Supported CPUs](#supported-cpus)
- [Supported GPUs](#supported-gpus)
- [Build](#build) · [Settings](#settings) · [Layout](#layout)

## What is ported

| Part | Status |
|---|---|
| GGUF reader (mmap), `inspect`, `dump` | done — output identical to the C version |
| All quant types: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_NL IQ4_XS | done |
| I2_S — BitNet b1.58 ternary weights (bitnet.cpp's format): 8 rows per kernel call, 4 rows × 4 tokens for prompts and guesses | Rust only |
| CPU kernels: AVX2, AVX-VNNI, AVX-512 VNNI — all in one binary, the best one picked at start-up | done |
| Q4_K / Q6_K / Q4_0 8-row repacked kernels | done (Q6_K: Rust only) |
| Gemma 3/4, Qwen2/3, Qwen3 MoE, Llama/Mistral forward pass (see [Supported models](#supported-models)) | done |
| BitNet b1.58 2B-4T forward pass (`bitnet-b1.58`) | Rust only |
| Tokenizer: SPM, and BPE with the merge list and llama.cpp's pre-tokenizer split — the same ids as llama.cpp ([details](#tokenizer)); chat templates, sampler, terminal chat | done |
| TurboQuant KV cache (`FASTGGUF_KV=turbo…`) | done |
| Batched prompt reading: int8 GEMM for Q4_K/Q6_K/Q4_0/Q4_1/Q5_0/Q5_1 (+ Q8_0 with VNNI), tiles for the rest | done |
| `serve`: web UI, `/v1/chat/completions` (stream + non-stream), `/v1/models`, up to 4 models, parallel / chain / loop modes, prompt-cache reuse, `FASTGGUF_API_KEY` | done |
| GPU (OpenCL, loaded at run time): F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q4_K Q5_K Q6_K IQ4_NL, self-check before use, models larger than VRAM split between GPU and CPU, `gpu` command | done |
| `selftest`: every kernel on every kernel set the CPU has; given model files, also the tokenizer against llama.cpp's ids | done |
| Several tokens per step: speculative decoding from the conversation (prompt lookup), in chat and the server ([details](../README.md#several-tokens-per-step-speculative-decoding)) | done — same replies as token by token |

### How it was checked

On `gemma-3-1b-it.Q2_K.gguf`, against the C release, on an Intel i5-1135G7 with an NVIDIA MX450:

- with the portable kernels (`FASTGGUF_CPU=sse2` for C, `generic` for Rust) both print the same
  greedy reply token for token — token by token, batched, and with the GPU on;
- `inspect` / `dump` print exactly the same text, and the GPU offload report is the same
  (131 tensors, 554 MB);
- with AVX the results differ only in float rounding.

Speed is in [Benchmark](#benchmark).

What made the kernels fast (worth knowing before changing `simd.rs`):

- **fp16 scales are loaded with `vmovd` through inline asm** (`h2fp`). Written with intrinsics,
  LLVM folds the 16-bit load into a `vpinsrw` that merges into a register it picks, often an
  accumulator; every block then waits for the previous one. This alone halved the speed of the
  32-value kernels.
- **Two accumulators** in the 32-value kernels (Q4_0, Q8_0, Q5_0, IQ4_NL) and in Q2_K/Q3_K, so
  consecutive blocks do not wait for each other's FMA.
- **No serial float sums**: Rust keeps float order strict, so a scalar `sum +=` per sub-block
  becomes a chain of dependent additions. Q2_K/Q3_K collect them per block and add them as one vector.
- **`cvtss2si` for rounding** in the activation quantizer (`quant::rnd`): `round_ties_even()`
  is a library call per value on the baseline x86-64 target.
- **No `f32::exp` / `tanh` in loops.** With the GNU toolchain each call goes to MinGW's libm and
  costs about 40 ns. SiLU over Llama 3.2 1B's 8192 FFN values took 0.4–0.6 ms per layer, about a
  fifth of each token. `ops::exp` / `ops::tanh` use only float and integer operations (Cephes
  polynomial, relative error ~1e-7). Loops of them vectorize, and `simd.rs` builds them once
  per kernel set (`silu_mul`, `gelu_mul`, `exp_sum`, `softcap`). Every kernel set gives the same
  bits, because Rust never fuses a·b+c.
- **Prefetch the KV cache in attention** (`attn_scores` / `attn_values`). One head's rows are
  `kv_dim` floats apart, too far apart for the hardware prefetcher, so each 64-value row waited
  on memory (~22 ns). The kernels ask for the row 16 positions ahead and keep the output
  values in registers. Same FMA order as before, so the results are the same bits.
- **Q6_K in the 8-row layout too** (`repack::Q6Kx8`). This is the "several weight rows per kernel
  call" tiling from bitnet.cpp. The -32 offset of Q6_K is folded into the integer sums by
  starting each sub-block at -32·Σy (the activation's block sums). Llama's Q6_K `ffn_down` went
  from ~31 to ~39 GB/s.
- **I2_S: 8 rows per call** (`dot_i2s_codes_x8`). At 2 bits per weight there is about twice as
  much dot work per byte as in Q4_K, and the one-row kernel managed only ~35–43 GB/s even with the
  rows in cache (Q4_K's 8-row kernel: ~95), as slow as memory itself. Sharing each
  activation load between 8 rows and making one call per 8 rows took the 30 BitNet layers from
  ~20 to ~17 ms per token.
- **I2_S: 4 rows × 4 tokens per call for prompts and guesses** (`dot_i2s_codes_x4_many`). Several
  tokens on the 8-row kernel unpacked every weight block (3 shifts, 4 masks) again for each
  token. Now each block is unpacked once for up to 4 tokens, and the 16 sums stay in registers
  (AVX-512 has 32). 64 tokens through one matrix went from ~310 to 455–637 billion
  multiply-adds per second, and prompts got 39 % faster. The sums are integers, so the results are the same bits as
  token by token.

Differences from the C server: requests are parsed with a real JSON parser (`content` may also be
a list of text parts), and a streamed reply never splits a UTF-8 character across two chunks.

## Benchmark

C and Rust on the same laptop and the same GGUF files:

- **CPU:** Intel Core i5-1135G7 — 4 cores / 8 threads, AVX-512 VNNI kernels
- **RAM:** 16 GB DDR4-3200
- **GPU:** NVIDIA GeForce MX450, 2 GB
- **OS:** Windows 11

`fastgguf chat model.gguf 2048 --temp 0 --max-tokens 64` with a ~270–305-token prompt, 8 threads.
C and Rust took turns, 3 runs each, best run kept. Tokens per second, faster one in bold.
Raw data, every run: [`docs/benchmark-rust.json`](../docs/benchmark-rust.json).

**CPU, measured 2026-11-30** (`FASTGGUF_GPU=off`). C is `fastgguf.c` from this branch at
`793f904`, gcc 16.2 (w64devkit) `-O3 -march=native -fopenmp`. Rust includes the fast exp, the
prefetching attention and the Q6_K 8-row layout (see the list above). The last column is Rust
just before those changes, measured in a second round that alternated old and new builds.

| Model | Weights | File | Guessing | Prompt C / Rust | Generation C / Rust | Rust generation before → after |
|---|---|---|---|---|---|---|
| Llama 3.2 1B Instruct | Q4_K_M | 0.81 GB | on (default) | **206** / 171 | 31.3 / **45.5** | 31.9 → 48.7 |
| Llama 3.2 1B Instruct | Q4_K_M | 0.81 GB | off | **213** / 182 | 30.6 / **46.5** | 31.1 → 46.8 |
| Qwen2.5 0.5B Instruct | Q4_K_M\*\* | 0.49 GB | on (default) | **318** / 270 | 36.7 / **73.9** | 45.7 → 67.1 |
| Qwen2.5 0.5B Instruct | Q4_K_M\*\* | 0.49 GB | off | **299** / 259 | 34.9 / **62.5** | 43.1 → 67.6 |
| Qwen2.5 0.5B Instruct | Q6_K\* | 0.65 GB | on (default) | 323 / **346** | 35.0 / **73.9** | 45.8 → 74.3 |
| Qwen2.5 0.5B Instruct | Q6_K\* | 0.65 GB | off | 318 / **342** | 34.8 / **69.7** | 44.6 → 71.8 |

At `--temp 0` the replies of Rust before and after are the same word for word for Qwen Q4_K_M; for
Llama and Qwen Q6_K they part after about 46–51 words (float rounding: `ops::exp` differs from
libm by ~1e-7, which tips a near-tie between two tokens).

**BitNet b1.58 2B-4T, measured 2026-11-30** (Rust only; `FASTGGUF_GPU=off`, the same command,
298-token prompt, guessing on and off alternated, 3 runs each, best kept). In the same session
Llama 3.2 1B Q4_K_M ran at 197 / 44.5 tok/s with guessing off, close to the table above.

| Model | Weights | File | Guessing | Prompt | Generation |
|---|---|---|---|---|---|
| BitNet b1.58 2B-4T | I2_S (+ F16 output head) | 1.19 GB | on (default) | 124.5 | 28.4 |
| BitNet b1.58 2B-4T | I2_S (+ F16 output head) | 1.19 GB | off | 125.1 | 27.0 |

Runs: guessing on 27.1–28.4, off 24.7–27.0 tok/s. A token of this 2.4B-parameter model costs
~38 ms. The 30 ternary layers are ~17 ms: 521 MB at ~30 GB/s, close to what this laptop streams
(~35 GB/s). The F16 output head (the tied token embedding, 128256 × 2560) is ~19 ms, because
it is 657 MB, more than all the ternary layers together. Everything else is ~2 ms. bitnet.cpp
also keeps this head in F16. Storing it in 8 bits at load time would save about 9 ms per token,
but the logits would no longer be those of the file (not done). The 298 prompt tokens include
one extra token at the front: a UTF-8 BOM that PowerShell puts in front of piped text, which
`chat` ignores since 2026-12-10. Without the BOM the old greedy tokenizer made it 297 tokens;
with the merge list (see [Tokenizer](#tokenizer)) it is 298, the same as llama.cpp.

**Against bitnet.cpp, measured 2026-12-10.** bitnet.cpp is stock main `0b341e5` (see
[BitNet b1.58](#bitnet-b158-i2_s)), run as `llama-completion -n 64 --temp 0 -c 2048 -no-cnv`.
Both engines got the same text in the BitNet template (297 prompt tokens for fastgguf, 298 for
bitnet.cpp) and generated 64 tokens. They alternated run by run, 3 rounds, best kept. Windows
reported battery power in every run, with processor performance between 53 and 87 %, so all
numbers are below the ones above.

| Engine | Setting | Prompt tok/s | Generation tok/s |
|---|---|---|---|
| fastgguf | guessing off | 110.9 | **24.2** |
| fastgguf | guessing on (default) | 125.7 | 22.7 |
| bitnet.cpp | 8 threads | **176.5** | 21.7 |
| bitnet.cpp | 4 threads | 130.7 | 19.7 |

- **Generation: fastgguf is about 10 % faster** (24.2 vs 21.7 tok/s; per round, guessing off
  against bitnet.cpp's 8 threads: 23.3 vs 21.2, 21.9 vs 21.7, 24.2 vs 19.2). Both read the same
  657 MB F16 output head per token. bitnet.cpp keeps the KV cache in F16, fastgguf in f32.
- **Prompt: bitnet.cpp was about 40 % faster** (176.5 vs 125.7 tok/s). It multiplies I2_S
  prompts as a GEMM. fastgguf then ran the 8-row kernel once per token in a prompt batch, so
  each group of weights was unpacked again for every token (changed the next day, see below).
- **Guessing did not help BitNet** (22.7 on vs 24.2 off here, 28.4 vs 27.0 on 2026-11-30):
  without a several-inputs I2_S kernel, checking guesses cost about as much as generating the
  tokens one at a time.
- Stock bitnet.cpp's text was a loop (SiLU, see below). That does not change its speed per
  token.

**Update 2026-12-11: the several-tokens I2_S kernel.** This was the same comparison, with fastgguf
before this kernel (`1016629`) added to the rotation (new, old, bitnet.cpp 8 threads, new and old
with guessing, 3 rounds). Windows again reported battery power, but processor performance held
steady at 50–55 % this time.

| Engine | Prompt tok/s | Generation, guessing off / on |
|---|---|---|
| fastgguf with the new kernel | 176.6 | **24.2** / **25.4** |
| fastgguf before (`1016629`) | 127.2 | 24.3 / 25.2 |
| bitnet.cpp, 8 threads | **212.8** | 23.5 |

- **Prompts: +39 %** (176.6 vs 127.2 tok/s), and bitnet.cpp's lead is down from ~40 % to ~20 %.
  Within a 64-token chunk the matrix multiplies are now ~75 % of the time; attention, norms
  and activation quantization are most of the rest. fastgguf's prompt time also includes the
  first read of the memory-mapped I2_S weights (5–10 % on the first prompt). llama.cpp reads
  them in a warm-up pass at load.
- **Generation is unchanged** (one token still uses the 8-row kernel) and about even with
  bitnet.cpp in this session (24.2 vs 23.5; the 10 % lead of 2026-12-10 was measured while the
  clock swung between 53 and 87 %).
- **Guessing** now checks guesses with the new kernel: 25.4 on vs 24.2 off, a small gain on
  this prompt.

Raw runs: [`docs/benchmark-rust.json`](../docs/benchmark-rust.json).

**Earlier measurements** (GPU and Gemma; the CPU rows are before the changes above):

| Model | Weights | File | Device | Prompt C / Rust | Generation C / Rust |
|---|---|---|---|---|---|
| Llama 3.2 1B Instruct | Q4_K_M | 0.81 GB | CPU | **283** / 147 | **35.5** / 26.1 |
| Llama 3.2 1B Instruct | Q4_K_M | 0.81 GB | GPU (MX450) | 6.5 / **6.9** | **5.4** / 5.3 |
| Gemma 3 1B it | Q2_K | 0.69 GB | CPU | **57.7** / 55.0 | **22.0** / 21.3 |
| Gemma 3 1B it | Q2_K | 0.69 GB | GPU (MX450) | 12.8 / **13.7** | 7.6 / **7.7** |
| Qwen2.5 0.5B Instruct | Q6_K\* | 0.65 GB | CPU | **352** / 246 | 39.8 / **57.5** |
| Qwen2.5 0.5B Instruct | Q6_K\* | 0.65 GB | CPU, `FASTGGUF_SPEC=0` | **373** / 258 | 38.4 / **47.3** |
| Qwen2.5 0.5B Instruct | Q6_K\* | 0.65 GB | GPU (MX450) | **19.4** / 19.0 | 13.7 / **14.6** |

Llama and Gemma: measured 2026-10-30, C v0.10.0 release. Qwen: measured 2026-11-29, C and Rust
both built from this branch at `d703a7f`.

\* `qwen2.5-0.5b-instruct-q6_k.gguf` from Qwen's own repo: only the 24 `ffn_down` tensors are
Q6_K. The other 146 weight tensors are Q8_0, because Qwen's width of 896 is not a multiple of
the 256-value Q6_K block. This row mostly measures Q8_0.
\*\* `qwen2.5-0.5b-instruct-q4_k_m.gguf`, also from Qwen: for the same reason most of its
weights are Q5_0 (some `attn_v` and the output head are Q8_0). Only `ffn_down` is Q4_K or Q6_K.

What the numbers say:

- **Since 2026-11-30, Rust generates 1.5× (Llama Q4_K_M) to 2× (Qwen 0.5B) as fast as C.** The
  speed-up over the previous Rust build is 47–62 %. It comes from three places, found by
  timing each step of a token. SiLU spent ~40 ns per value in libm's `expf`, a fifth of
  every Llama token. Attention waited on memory for every cache row. Q6_K used the one-row
  kernel. The C version computes SiLU the same way (one thread, `expf` per value in
  `forward`), so the fast exp should help it as well. Its attention was already vectorized
  (`softmax_vec`, `attn_rows`), and Q6_K is one-row there too. C still reads Q4_K_M prompts
  15–20 % faster.
- **Q2_K / Q3_K (Gemma 3 1B):** Rust and C are even; the gaps are smaller than the run-to-run noise
  (prompt varied 40–58 tok/s between runs).
- **Q8_0 / Q6_K (Qwen2.5 0.5B): Rust generates faster, C reads the prompt faster.** In generation
  Rust is about 23 % faster with token guessing off (44–47 vs 37.5–38.4 tok/s in every run), and about
  44 % faster with it on: its guesses were kept more often (1.31–1.33 vs 1.16–1.19 tokens per
  step). At `--temp 0` the two engines did not write exactly the same reply (they part after
  about 13 tokens), so the guessing numbers compare slightly different texts. Prompt reading is
  about 30 % slower in Rust (233–258 vs 346–373 tok/s with guessing off).
- **Q4_K_M (Llama 3.2 1B), before 2026-11-30: Rust was slower**, about 27 % in generation (C
  35–36 vs Rust 24–26 tok/s in every run). The timing above showed the cause: SiLU and attention,
  not the Q4_K kernels.
- **The MX450 is slower than the CPU** for both engines and every model (5–15 vs 21–58 tok/s): it is a
  small GPU on a narrow memory bus. For Gemma it is worse still: its Q2_K / Q3_K weights stay on
  the CPU, so data goes back and forth for every layer. On a laptop like this, use `FASTGGUF_GPU=off`. A desktop GPU with fast
  VRAM is a different story (not measured here).

For many models on a cloud CPU against llama.cpp, see the C version's
[Speed section](../README.md#speed). To measure your own machine:

```sh
python tools/bench.py --bin RUST/target/release/fastgguf --gguf path/to/model.gguf
```

## Supported models

The same models as the C version. The architecture name inside the GGUF file decides the code
path (`fastgguf inspect model.gguf` shows it).

| Architecture in file | Model families | Notes |
|---|---|---|
| `llama` | Llama 2, Llama 3 / 3.1 / 3.2 / 3.3, Mistral 7B, TinyLlama, SmolLM2 and other Llama-architecture fine-tunes | Llama 3 or Mistral `[INST]` chat template, picked automatically |
| `mistral` | Mistral models exported with this name | same path as `llama` |
| `qwen2` | Qwen2, Qwen2.5 (incl. Coder / Math) | ChatML template |
| `qwen3` | Qwen3 dense (0.6B – 32B) | q/k norm |
| `qwen3moe` | Qwen3 MoE (30B-A3B, 235B-A22B) | experts read from disk only when the router picks them |
| `gemma3` | Gemma 3 (1B – 27B), text only | sliding-window attention, RoPE scaling |
| `gemma4` | Gemma 4 | per-layer embeddings, shared KV layers |
| `bitnet-b1.58` (also `bitnet-25`) | Microsoft BitNet b1.58 2B-4T: [`microsoft/bitnet-b1.58-2B-4T-gguf`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf), `ggml-model-i2_s.gguf` | Rust only. Ternary I2_S weights; extra RMSNorms before `attn_output` and `ffn_down`, relu² FFN, `User: …<\|eot_id\|>Assistant: ` template |

Any other architecture prints a warning and is tried with the Llama path; that usually does not
work. **Not supported:** Gemma 1/2/3n, Phi, DeepSeek V2/V3, Qwen2 MoE (shared experts), GPT-OSS,
vision projectors, embedding models, the older `bitnet` architecture (1bitLLM 0.7B/3B), and
bitnet.cpp's TL1/TL2 files (only I2_S).

Weight types: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_NL IQ4_XS, and
I2_S (Rust only) on the CPU. On the GPU everything except Q2_K, Q3_K, IQ4_XS and I2_S; layers
with those types stay on the CPU. **Q4_K_M** files are the best size/quality balance.

### BitNet b1.58 (I2_S)

BitNet models are trained with weights of −1, 0 or +1 (1.58 bits of information each) and 8-bit
activations, so the weights take very little memory and little memory traffic per token. The
format and the math follow bitnet.cpp (`src/ggml-bitnet-mad.cpp`) and its llama.cpp fork
(`build_bitnet_158`):

- **I2_S** (GGML type 36): 2 bits per weight, codes 0/1/2 = −1/0/+1. 128 weights in 32 bytes;
  byte j holds weights j, j+32, j+64, j+96 in bits 7-6, 5-4, 3-2, 1-0. One float scale for the
  whole tensor is stored after the packed rows.
- **Activations**: one int8 scale for the whole vector, `s = 127 / max|x|` (`quantize_i8s`, the
  same float steps as bitnet.cpp). A row is `(Σ code·q − Σq) / s · scale`: the codes are
  unsigned, so they go straight into `dpbusd` / `maddubs`, and `−Σq` takes off their +1.
- **Kernel** (`simd::dot_i2s_codes_x8`): 8 rows per call on the file's own layout (no copy),
  each activation load shared by 8 rows, prefetching a group ahead. Prompt batches and the
  checking of guesses use `dot_i2s_codes_x4_many` instead: 4 rows × up to 4 tokens, each weight
  block unpacked once for all of them. All integer, so both give the same sums as the one-row
  kernel and the portable code (`selftest` checks this exactly).
- **Model**: Llama-like with an RMSNorm on the attention output before `attn_output`
  (`attn_sub_norm`) and one on relu²(gate)·up before `ffn_down` (`ffn_sub_norm`), NEOX RoPE, and
  the F16 token embedding as the output head. bitnet.cpp's current submodule fork builds this
  architecture with SiLU; the fork the GGUF was made with uses relu², which matches the model's
  own `config.json` (`hidden_act: relu2`).

How it was checked: an independent NumPy forward pass written from bitnet.cpp's code (int8
activations, exact integer sums, float64 elsewhere) gives the same greedy reply to "What is the
capital of France? Answer in one sentence." (`The capital of France is Paris.`, 8 tokens), with
the same two best tokens at each of the first three steps (logits within 1.5 %). The hidden
states after each of the 30 layers match to about 7
digits at the third token. Further in, the two differ by int8 rounding flips: one activation
that lands on the other side of .5 shifts a whole output column. Perturbing the reference's own
input by 1e-6 moves it just as much, so that is noise and not a bug. Speed:
[Benchmark](#benchmark).

**Against bitnet.cpp itself** (main `0b341e5`, its llama.cpp fork at `390c307`, built with clang
23.1.6 from llvm-mingw, `-march=native`, I2_S, greedy, prompts written in the template above):

- **Stock bitnet.cpp gives broken output for this model.** Its current fork builds the
  `bitnet-b1.58` FFN with SiLU (`src/models/bitnet.cpp`, `LLM_FFN_SILU`). Replies loop ("The sky is
  blue because it is a color that is a color that is …") and never end the turn.
- **With that one line changed to `LLM_FFN_RELU_SQR`**, bitnet.cpp and fastgguf give the same
  greedy tokens when they start from the same token ids. That holds for "What is the capital of
  France?" (`The capital of France is Paris.<|eot_id|>`) and for all 64 tokens of the 298-token
  text about the history of computing. For "Explain in a short paragraph why the sky is blue."
  the replies match for 24 tokens, then part at a near-tie: fastgguf's best two tokens there, " the"
  and " molecules", are 0.054 apart. At two earlier near-ties (fastgguf's best two 0.21 and
  0.03 apart), fastgguf, bitnet.cpp and the NumPy reference picked the same token.
- **Tokenizer**: at the time of this check fastgguf matched BPE tokens greedily (longest first),
  so "transistors" became ` transistor` + `s` instead of ` trans` + `ist` + `ors` and that
  prompt was 297 tokens instead of 298. The tokenizer now applies the merge list and gives
  llama.cpp's ids ([Tokenizer](#tokenizer)). The file has no pre-tokenizer type: bitnet.cpp warns
  and uses llama.cpp's default split, and fastgguf uses the same split.

## Tokenizer

For BPE models (Llama 3, Qwen2, BitNet) the tokenizer gives the same token ids as llama.cpp:

- **Split into words** by the rule llama.cpp uses for the file's `tokenizer.ggml.pre`:
  `llama-bpe` (Llama 3: numbers in groups of up to 3 digits), `qwen2` (one digit at a time),
  `gpt-2`, and llama.cpp's default split when the key is missing (BitNet). Other names print a
  warning and use the default split. Letters, numbers, punctuation and spaces are told apart with
  llama.cpp's own Unicode table (`src/ucd.rs`, made by `tools/gen_unicode_table.py`).
- **Merges**: each word starts as single bytes, and the pair with the lowest rank in
  `tokenizer.ggml.merges` is joined first (the leftmost one on a tie) until no pair is left. For
  Llama 3, a word that is a token as a whole is taken as it is, as llama.cpp does.
- **Special tokens**: user-defined tokens (Qwen's `<tool_call>`) are found in the text first.
  Control tokens (`<|eot_id|>`, `<|im_end|>`) never come from the text: the chat template adds
  them by id, so typing them cannot break the template. llama.cpp's tools read them from the
  prompt, so on text that contains them the ids differ on purpose.
- SentencePiece files (Gemma) still use greedy longest match.

`fastgguf tokenize model.gguf "some text"` prints the ids (without BOS or template); without
text it reads stdin. Tokenizing takes about 1 ms for 3,000 tokens; the whole command takes about
0.2 s on Llama 3, most of it reading the file's 128k tokens and 280k merges.

**How it was checked**: against `llama-completion --verbose-prompt` (the llama.cpp in
bitnet.cpp) on 9 texts per model: English prose, Rust and C source, the main README, numbers,
non-ASCII text (accents, Cyrillic, Arabic, CJK, emoji) and runs of spaces, tabs and CR LF. On
Llama-3.2-1B, Qwen2.5-0.5B and BitNet b1.58 2B-4T all 27 give the same ids (up to 4,000 tokens
each), in this version and in the C version. `fastgguf selftest model.gguf ...` repeats 5 of
these texts for each Llama 3, Qwen2 or BitNet file it is given (the C version has its own tokenizer
code now and repeats them for Llama 3 and Qwen2). Without model files it still
checks the split and the merge order on small cases.

## Supported CPUs

One binary carries four kernel sets and picks the best one at start-up; the first line of
`chat` / `serve` shows which (`CPU kernels: AVX-512 VNNI (runtime detected)`).

| CPU | Kernel set | Speed |
|---|---|---|
| Intel Ice Lake / Tiger Lake (11th gen mobile) / Sapphire Rapids and newer Xeons, AMD Zen 4 / Zen 5 | AVX-512 VNNI | ★★★+ |
| Intel 12th gen and newer (Alder Lake, Raptor Lake, Meteor Lake, Arrow Lake) | AVX-VNNI | ★★★+ |
| Intel Haswell (4th gen, 2013) and newer, AMD Zen 1–3 (Ryzen 1000–5000, EPYC) — any x86-64 with AVX2 + FMA + F16C | AVX2 | ★★★ |
| Older x86-64 (Sandy / Ivy Bridge, AMD FX, Atom, Celeron) | generic (portable Rust) | ★ |
| ARM: Apple Silicon (M1–M4), Snapdragon X, Raspberry Pi 4/5 | generic — no NEON kernels yet (not tested) | ★ |

`FASTGGUF_CPU=generic|avx2|avxvnni|avx512` forces a set; asking for one the CPU lacks falls back
to the best it has. All cores are used (`RAYON_NUM_THREADS` changes that). Generation speed is
limited mostly by memory bandwidth, so faster RAM helps as much as a faster CPU.

## Supported GPUs

The GPU is used through **OpenCL**, which comes with normal graphics drivers — no CUDA toolkit or
ROCm SDK. `OpenCL.dll` / `libOpenCL.so` is loaded at run time; without it the program runs on the
CPU. `fastgguf gpu` lists what it finds.

| GPU | Status |
|---|---|
| **NVIDIA** GeForce / RTX / Quadro / MX with a current driver | used automatically (checked: GeForce MX450) |
| **AMD** Radeon RX (Adrenalin on Windows, ROCm or Mesa rusticl on Linux) | used automatically |
| **Intel** Arc (discrete) | used automatically |
| Intel / AMD **integrated** (Iris Xe, UHD, Radeon 680M / 780M) | only with `FASTGGUF_GPU=on` — skipped by default because it shares RAM with the CPU |
| Apple GPUs (Metal) | not supported — runs on the CPU |

The discrete GPU with the most memory is chosen (`FASTGGUF_GPU_DEVICE=<n>` picks another). Before
use it runs a self-check against the CPU; if that fails, fastgguf stays on the CPU. A model larger
than VRAM is split: the first layers on the GPU, the rest on the CPU.

A small GPU is not always faster than the CPU — see [Benchmark](#benchmark).

## Build

```sh
cargo build --release          # → target/release/fastgguf(.exe)
./target/release/fastgguf selftest
./target/release/fastgguf selftest Llama-3.2-1B-Instruct-Q4_K_M.gguf   # + the tokenizer against llama.cpp
```

Two crates: `rayon` (thread pool) and `memmap2` (memory-mapped file). The binary itself has no
runtime dependencies; the GPU driver's OpenCL library is loaded only if it is there.

For the fastest build on one machine (not portable to older CPUs):

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**Windows without Visual Studio C++ tools:** use the GNU toolchain, which brings its own linker:

```sh
rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
rustup override set stable-x86_64-pc-windows-gnu   # run inside this folder
```

Build from PowerShell or cmd, not Git Bash: Git Bash's `link` command hides the MSVC linker.

## Settings

| Variable | Effect |
|---|---|
| `FASTGGUF_GPU=auto` / `on` / `off` | GPU: discrete only (default) / integrated too / never |
| `FASTGGUF_GPU_DEVICE=<n>` | use device n from the `gpu` list |
| `FASTGGUF_GPU_MEM=<GB>` | cap the GPU weight memory (default ~87% of VRAM) |
| `FASTGGUF_GPU_LAYERS=<n>` | offload exactly n layers (n > layer count: the output head too) |
| `FASTGGUF_KV=turbo` / `turbo8` / `turbo4` / `turbo2` | TurboQuant compressed KV cache |
| `FASTGGUF_CPU=generic` / `avx2` / `avxvnni` / `avx512` | force a CPU kernel set |
| `FASTGGUF_REPACK=0` | do not re-arrange Q4_K / Q6_K / Q4_0 weights (the re-arranged copy takes about as much RAM as those weights in the file) |
| `FASTGGUF_BATCH=0` | read prompts token by token (same results, slower) |
| `FASTGGUF_HEAD=q8` | copy an F16 / BF16 / F32 output head (often the tied token embedding) as Q8_0 at load, so every generated token reads about half the bytes for it (BitNet 2B-4T: 626 → 333 MB, ~20 % faster generation, see [Benchmark](#benchmark)). Takes that much extra RAM and ~1 s at load. The logits move slightly (selftest: ~1 % relative), so it is off by default and the head is used as the file stores it. Heads that are already quantized (Q6_K, Q8_0, …) are kept as they are |
| `FASTGGUF_SPEC=<n>` / `0` | most tokens guessed per step (default 7 on the CPU, off on the GPU) / token by token |
| `FASTGGUF_SPEC_DEBUG=1` | print step times and how often guesses were right |
| `FASTGGUF_HOST=<IPv4 address>` | address the server listens on (default `127.0.0.1`, this computer only); `0.0.0.0` opens it to the whole network |
| `FASTGGUF_API_KEY=<key>` | the API (chat and model list) requires `Authorization: Bearer <key>`. The built-in web page does not send a key, so with a key set only API clients work |
| `FASTGGUF_CORS=<origin>` / `*` | let web pages from that site call the API (default: off) |
| `RAYON_NUM_THREADS=<n>` | number of threads |
| `FASTGGUF_THREADS=<n>` | threads for generating tokens and checking guesses (default: the same as `RAYON_NUM_THREADS`) |

## Layout

```
src/main.rs       command line
src/cli.rs        chat / inspect / dump
src/gguf.rs       GGUF reader
src/quant.rs      types, fp16, dequantization, portable dot kernels
src/simd.rs       AVX2 / AVX-VNNI / AVX-512 kernels (one template, built 3 times) + CPU detection
src/repack.rs     Q4_K / Q6_K / Q4_0 8-row layout
src/matvec.rs     multi-threaded matrix × vector (several matrices with the same input in one loop, 1–8 inputs;
                  for several inputs each weight block is unpacked once for up to 4 of them)
src/pool.rs       threads for token generation and checking guesses: wait without sleeping between matrices
src/batch.rs      prompt batches: matrix × matrix (GEMM); up to 8 tokens go to matvec.rs
src/spec.rs       several tokens per step: guesses from the conversation, checked in one batch
src/gpu.rs        OpenCL: runtime loading, kernels, upload, self-check
src/server.rs     HTTP server, OpenAI API, web UI
src/json.rs       JSON reader / string escaping
src/model.rs      model loading and forward pass (incl. MoE)
src/ops.rs        RMSNorm, RoPE, softmax, TurboQuant
src/tokenizer.rs  tokenizer (pre-tokenizer split, BPE merges, SPM) + chat templates
src/ucd.rs        Unicode classes from llama.cpp (made by tools/gen_unicode_table.py)
src/sampler.rs    temperature / top-k / top-p / repeat penalty
src/selftest.rs   kernel and sampler tests
src/toktest.rs    tokenizer tests and llama.cpp's ids for the test texts
```
