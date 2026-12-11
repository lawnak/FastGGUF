#!/usr/bin/env python3
"""Write a tiny Qwen 4 (GGUF architecture "qwen4exp") model with random weights.

It has every part of the architecture at toy size: hyper-connections, Gated DeltaNet layers,
full attention with the QSA indexer (small enough that the sparse selection kicks in after a
dozen tokens), the PLE n-gram embedding, and MoE with a shared expert. Use it to check that
fastgguf computes the same logits as llama.cpp; the text it generates is gibberish.

    pip install gguf numpy
    python tools/synth_qwen4.py out.gguf                 # F32 weights, merged tensors
    python tools/synth_qwen4.py out.gguf --quant q8_0    # Q8_0 matrices
    python tools/synth_qwen4.py out.gguf --split         # separate tensors instead of the merged ones
"""
import argparse
import sys

import numpy as np
from gguf import GGMLQuantizationType as Q, GGUFValueType, GGUFWriter, TokenType
from gguf.quants import quantize

ARCH = "qwen4exp"
E, NL, VOCAB = 64, 8, 512
HC, LR = 4, 32
S, NKH, NVH, DCONV = 16, 2, 4, 4                       # DeltaNet head size, key heads, value heads, conv
HD, NH, NKV, NROT, SECT = 32, 4, 2, 16, [3, 3, 2, 0]   # attention
IDX_NH, IDX_DIM, TOP_K, RATIO = 4, 32, 8, 4            # QSA indexer
NEXP, NUSED, FFE, FFS = 8, 2, 32, 64                   # MoE
PLE_LAYER, NGRAM, PER, PLE_HD, PLE_KERN = 1, 3, 2, 16, 3
EOS = 2

rng = np.random.default_rng(4)


def mat(rows, cols, *lead):
    return (rng.standard_normal((*lead, rows, cols)) / np.sqrt(cols)).astype(np.float32)


def gamma(n):
    return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--quant", choices=["f32", "f16", "q8_0", "q4_0"], default="f32")
    ap.add_argument("--split", action="store_true", help="separate tensors instead of the merged ones")
    a = ap.parse_args()
    qt = {"f32": Q.F32, "f16": Q.F16, "q8_0": Q.Q8_0, "q4_0": Q.Q4_0}[a.quant]

    w = GGUFWriter(a.out, ARCH)

    def add_mat(name, x):
        if qt == Q.F32:
            w.add_tensor(name, x)
        elif qt == Q.F16:
            w.add_tensor(name, x.astype(np.float16))
        else:
            w.add_tensor(name, quantize(x, qt), raw_dtype=qt)

    w.add_name(f"synthetic-qwen4-tiny-{a.quant}")
    w.add_block_count(NL)
    w.add_context_length(4096)
    w.add_embedding_length(E)
    w.add_feed_forward_length(FFS)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(NROT)
    w.add_array(f"{ARCH}.rope.dimension_sections", SECT)
    w.add_expert_count(NEXP)
    w.add_expert_used_count(NUSED)
    w.add_expert_feed_forward_length(FFE)
    w.add_uint32(f"{ARCH}.expert_shared_feed_forward_length", FFS)
    w.add_uint32(f"{ARCH}.ssm.conv_kernel", DCONV)
    w.add_uint32(f"{ARCH}.ssm.inner_size", S * NVH)
    w.add_uint32(f"{ARCH}.ssm.state_size", S)
    w.add_uint32(f"{ARCH}.ssm.time_step_rank", NVH)
    w.add_uint32(f"{ARCH}.ssm.group_count", NKH)
    w.add_uint32(f"{ARCH}.full_attention_interval", 4)
    w.add_uint32(f"{ARCH}.hyper_connection.count", HC)
    w.add_uint32(f"{ARCH}.hyper_connection.low_rank", LR)
    w.add_uint32(f"{ARCH}.attention.indexer.head_count", IDX_NH)
    w.add_uint32(f"{ARCH}.attention.indexer.key_length", IDX_DIM)
    w.add_uint32(f"{ARCH}.attention.indexer.top_k", TOP_K)
    recr = [(i + 1) % 4 != 0 for i in range(NL)]
    w.add_array(f"{ARCH}.attention.compress_ratios", [0 if r else RATIO for r in recr])
    # PLE: one table shared by (NGRAM-1)*PER hash heads, each with its own row range
    n_heads = (NGRAM - 1) * PER
    voc = [97, 89, 83, 79][:n_heads]
    off = list(np.cumsum([0] + voc[:-1]))
    mult = [int(x) | 1 for x in rng.integers(1 << 40, 1 << 45, size=NGRAM)]
    w.add_array(f"{ARCH}.ple.layers", [PLE_LAYER])
    w.add_uint32(f"{ARCH}.ple.ngram_size", NGRAM)
    w.add_uint32(f"{ARCH}.ple.heads_per_ngram", PER)
    w.add_uint32(f"{ARCH}.ple.conv_kernel", PLE_KERN)
    w.add_uint32(f"{ARCH}.ple.eos_token_id", EOS)
    w.add_uint32(f"{ARCH}.embedding_length_per_layer_input", PLE_HD)
    for k, v in (("layer_multipliers", mult), ("head_offsets", off), ("head_vocab_sizes", voc)):
        w.add_key_value(f"{ARCH}.ple.{k}", [int(x) for x in v], GGUFValueType.ARRAY, GGUFValueType.UINT64)

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    toks = specials + [chr(c) for c in cs]
    toks += [f"tok{i:06d}" for i in range(VOCAB - len(toks))]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(toks)
    w.add_token_types([TokenType.CONTROL if t in specials else TokenType.NORMAL for t in toks])
    w.add_token_merges(["Ġ t"])
    w.add_eos_token_id(EOS)

    hcd = HC * E
    add_mat("token_embd.weight", mat(VOCAB, E) * 4.0)
    add_mat("output.weight", mat(VOCAB, E))
    w.add_tensor("output_hc_norm.weight", gamma(hcd).reshape(HC, E))
    add_mat("output_hc_down.weight", mat(LR, hcd))
    add_mat("output_hc_up.weight", mat(hcd, LR))
    w.add_tensor("per_layer_token_embd.weight", rng.standard_normal((sum(voc) + 3, PLE_HD)).astype(np.float32))

    kd, vd = S * NKH, S * NVH
    cd = 2 * kd + vd
    for i in range(NL):
        p = f"blk.{i}."
        for blk in ("attn", "ffn"):
            w.add_tensor(p + f"hc_{blk}_norm.weight", gamma(hcd).reshape(HC, E))
            add_mat(p + f"hc_{blk}_up.weight", mat(hcd, LR))
            down, inj = mat(LR, hcd), mat(HC, hcd)
            if a.split:
                add_mat(p + f"hc_{blk}_down.weight", down)
                add_mat(p + f"hc_{blk}_inject.weight", inj)
            else:
                add_mat(p + f"hc_{blk}_down_inject.weight", np.concatenate([down, inj]))
        if recr[i]:
            qkv, z = mat(cd, E), mat(vd, E)
            if a.split:
                add_mat(p + "attn_qkv.weight", qkv)
                add_mat(p + "attn_gate.weight", z)
            else:
                add_mat(p + "attn_qkv_gate.weight", np.concatenate([qkv, z]))
            beta, alpha = mat(NVH, E), mat(NVH, E)
            if a.split:
                w.add_tensor(p + "ssm_beta.weight", beta)
                w.add_tensor(p + "ssm_alpha.weight", alpha)
            else:
                w.add_tensor(p + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]))
            w.add_tensor(p + "ssm_conv1d.weight", (rng.standard_normal((cd, DCONV)) * 0.5).astype(np.float32))
            w.add_tensor(p + "ssm_dt.bias", (rng.standard_normal(NVH) * 0.5).astype(np.float32))
            w.add_tensor(p + "ssm_a", (-np.exp(rng.standard_normal(NVH) * 0.5)).astype(np.float32))
            w.add_tensor(p + "ssm_norm.weight", gamma(S))
            add_mat(p + "ssm_out.weight", mat(E, vd))
        else:
            add_mat(p + "attn_q.weight", mat(2 * NH * HD, E))
            add_mat(p + "attn_k.weight", mat(NKV * HD, E))
            add_mat(p + "attn_v.weight", mat(NKV * HD, E))
            add_mat(p + "attn_output.weight", mat(E, NH * HD))
            w.add_tensor(p + "attn_q_norm.weight", gamma(HD))
            w.add_tensor(p + "attn_k_norm.weight", gamma(HD))
            add_mat(p + "indexer.q_proj.weight", mat(IDX_NH * IDX_DIM, E))
            add_mat(p + "indexer.k_proj.weight", mat(IDX_DIM, E))
            w.add_tensor(p + "indexer.q_norm.weight", gamma(IDX_DIM))
            w.add_tensor(p + "indexer.k_norm.weight", gamma(IDX_DIM))
        if i == PLE_LAYER:
            add_mat(p + "ple_key.weight", mat(hcd, E))
            add_mat(p + "ple_value.weight", mat(E, E))
            for nmn in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                w.add_tensor(p + nmn + ".weight", gamma(hcd).reshape(HC, E))
            w.add_tensor(p + "ple_conv1d.weight", (rng.standard_normal((hcd, PLE_KERN)) * 0.5).astype(np.float32))
        add_mat(p + "ffn_gate_inp.weight", mat(NEXP, E))
        gate, up = mat(FFE, E, NEXP), mat(FFE, E, NEXP)
        if a.split:
            add_mat(p + "ffn_gate_exps.weight", gate)
            add_mat(p + "ffn_up_exps.weight", up)
        else:
            add_mat(p + "ffn_gate_up_exps.weight", np.concatenate([gate, up], axis=1))
        add_mat(p + "ffn_down_exps.weight", mat(E, FFE, NEXP))
        w.add_tensor(p + "ffn_gate_inp_shexp.weight", mat(1, E).reshape(E))
        add_mat(p + "ffn_gate_shexp.weight", mat(FFS, E))
        add_mat(p + "ffn_up_shexp.weight", mat(FFS, E))
        add_mat(p + "ffn_down_shexp.weight", mat(E, FFS))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
