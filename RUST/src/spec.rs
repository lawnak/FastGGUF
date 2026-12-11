// Speculative decoding with prompt lookup: several tokens per step, no second model.
//
// The next tokens are guessed by finding the last few tokens earlier in the conversation and
// copying what followed them there (code, quotes, lists and edits repeat a lot). The guesses go
// through the model in one batch with forward_verify, so the weights are read once for all of
// them, and the sampler then walks the rows: each guess is kept while the token it draws matches,
// and the first token that does not match is the step's last one. Every token is still drawn by
// the sampler from the model's own logits, so the reply is the same as token by token (up to the
// float rounding of the batch kernels, and with the same random draws for the same seed).
//
// How many tokens to guess is decided at every step from what was measured so far in the reply:
// the time of a step with k guesses and how often a guess from an n-token match was right. It
// takes the k with the most tokens per second — 0 (token by token) when guessing does not pay.

use crate::model::Model;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use std::time::Instant;

/// longest and shortest n-gram looked up
const NGRAM_MAX: usize = 4;
const NGRAM_MIN: usize = 2;
/// most guesses per step: the batch stays within batch::FEW tokens, where it uses the
/// single-token math (matvec_many; the int8 GEMM above that is slower for so few tokens)
pub const MAX_DRAFT: usize = crate::batch::FEW - 1;

/// most tokens guessed per step: FASTGGUF_SPEC=N (0 / off = token by token); `flag` (chat --spec N)
/// wins over the variable. Off by default where a batch is not faster (GPU, MoE, Gemma 3n/4).
pub fn draft_len(m: &Model, flag: Option<usize>) -> usize {
    let env = std::env::var("FASTGGUF_SPEC").ok().map(|v| v.parse().unwrap_or(0));
    match flag.or(env) {
        Some(n) => n.min(MAX_DRAFT), // forced: also where a batch is not faster (for testing)
        None if m.batch_verify_fast() => MAX_DRAFT,
        None => 0,
    }
}

/// up to k tokens that followed the most recent earlier occurrence of the last n tokens of seq
/// (longest n first); a short continuation is extended by looking up again from its end.
/// Returns the n of the first match (0: nothing found).
pub fn find_draft(seq: &[i32], k: usize, out: &mut Vec<i32>) -> usize {
    out.clear();
    let mut first_n = 0;
    let mut tmp: Vec<i32> = Vec::new();
    while out.len() < k {
        let s: &[i32] = if out.is_empty() {
            seq
        } else {
            tmp.clear();
            tmp.extend_from_slice(seq);
            tmp.extend_from_slice(out);
            &tmp
        };
        let len = s.len();
        let mut found = None;
        for n in (NGRAM_MIN..=NGRAM_MAX).rev() {
            if len < n + 1 {
                continue;
            }
            // the most recent earlier occurrence (not the pattern itself at the end)
            let pat = &s[len - n..];
            if let Some(i) = (0..len - n).rev().find(|&i| s[i..i + n] == *pat) {
                found = Some((i + n, n));
                break;
            }
        }
        let Some((from, n)) = found else { break };
        if first_n == 0 {
            first_n = n;
        }
        let take = (k - out.len()).min(len - from);
        let cont: Vec<i32> = s[from..from + take].to_vec();
        out.extend_from_slice(&cont);
    }
    first_n
}

/// what guessing costs and gains, measured during the reply
struct Tuner {
    t_one: Option<f64>,                 // seconds per token-by-token step
    t_ver: [Option<f64>; MAX_DRAFT + 1], // seconds per step with k guesses
    acc: [f64; NGRAM_MAX + 1],          // chance that a guess after an n-token match is right
}

const PRIOR: f64 = 0.7; // until measured: guesses are right this often
const EMA: f64 = 0.15;

impl Tuner {
    fn new() -> Tuner {
        Tuner { t_one: None, t_ver: [None; MAX_DRAFT + 1], acc: [PRIOR; NGRAM_MAX + 1] }
    }

    /// estimated time of a step with k guesses: measured, or from the measured cost per guess
    fn cost(&self, k: usize) -> f64 {
        let t1 = self.t_one.unwrap_or(1.0);
        if k == 0 {
            return t1;
        }
        if let Some(t) = self.t_ver[k] {
            return t;
        }
        let (mut sum, mut cnt) = (0.0, 0);
        for (j, t) in self.t_ver.iter().enumerate().skip(1) {
            if let Some(t) = t {
                sum += ((t - t1) / j as f64).max(0.0);
                cnt += 1;
            }
        }
        // nothing measured yet: assume a guess costs half a step
        t1 + k as f64 * if cnt > 0 { sum / cnt as f64 } else { 0.5 * t1 }
    }

    /// the number of guesses (≤ kmax) with the most expected tokens per second
    fn best_k(&mut self, n: usize, kmax: usize) -> usize {
        let a = self.acc[n];
        let (mut best, mut best_k) = (1.0 / self.cost(0), 0);
        let (mut e, mut p) = (1.0, 1.0);
        for k in 1..=kmax {
            p *= a;
            e += p; // tokens per step: the guessed run that is right + the model's own next token
            let r = e / self.cost(k);
            if r > best {
                best = r;
                best_k = k;
            }
        }
        if best_k == 0 {
            // drift back towards the prior so that guessing is tried again later
            self.acc[n] += 0.02 * (PRIOR - self.acc[n]);
        }
        best_k
    }

    fn time(slot: &mut Option<f64>, t: f64) {
        *slot = Some(match *slot {
            Some(v) => v + EMA * (t - v),
            None => t,
        });
    }

    /// right: guesses kept, then one wrong guess unless all were kept
    fn result(&mut self, n: usize, right: usize, wrong: bool) {
        let a = &mut self.acc[n];
        for _ in 0..right {
            *a += EMA * (1.0 - *a);
        }
        if wrong {
            *a -= EMA * *a;
        }
    }
}

pub enum End {
    Stop,    // the model ended its reply
    Max,     // max_tokens reached
    CtxFull, // no room left in the context
    Abort,   // on_tok asked to stop (client gone)
    Error(String),
}

#[derive(Default)]
pub struct Stats {
    pub n_gen: usize,
    pub steps: usize,    // batched verify steps
    pub drafted: usize,  // tokens guessed in them
    pub accepted: usize, // guesses that were kept
}

impl Stats {
    /// " | spec: 113/269 guesses kept, 1.6 tok/step" — empty when nothing was guessed
    pub fn summary(&self) -> String {
        if self.steps == 0 {
            return String::new();
        }
        let steps = self.n_gen - self.accepted; // every step ends with one token of the model's own
        format!(
            " | spec: {}/{} guesses kept, {:.2} tok/step",
            self.accepted,
            self.drafted,
            self.n_gen as f64 / steps.max(1) as f64
        )
    }
}

/// generates the reply. Before: m.logits = the logits after hist, hist = every token in the cache
/// (hist[p] at position p). on_tok gets each reply token (not the stop token) and returns false
/// to stop. max = 0: no limit. n_draft = most guesses per step (0: token by token). After: hist =
/// the cache contents (the reply except possibly its last token, which was never fed back).
pub fn generate(
    m: &mut Model,
    tk: &Tokenizer,
    sp: &mut Sampler,
    hist: &mut Vec<i32>,
    max: usize,
    n_draft: usize,
    mut on_tok: impl FnMut(i32) -> bool,
) -> (End, Stats) {
    let (n_ctx, nv) = (m.n_ctx, m.n_vocab);
    let n_draft = n_draft.min(MAX_DRAFT);
    let mut st = Stats::default();
    let mut tu = Tuner::new();
    let mut draft: Vec<i32> = Vec::with_capacity(n_draft);
    let mut batch: Vec<i32> = Vec::with_capacity(n_draft + 1);
    // FASTGGUF_SPEC_FIXED=1: always the full draft length (to measure the cost of each length)
    let fixed = std::env::var("FASTGGUF_SPEC_FIXED").is_ok();

    let mut cur = sp.sample(tk, &mut m.logits, hist);
    let end = 'gen: loop {
        if tk.is_stop(cur) {
            break End::Stop;
        }
        if !on_tok(cur) {
            break End::Abort;
        }
        st.n_gen += 1;
        if max > 0 && st.n_gen >= max {
            break End::Max;
        }
        let pos = hist.len();
        if pos >= n_ctx {
            break End::CtxFull;
        }
        hist.push(cur);
        // guesses must fit in the context, and there is no point guessing past max_tokens
        let left = if max > 0 { max - st.n_gen } else { usize::MAX };
        let kmax = n_draft.min(n_ctx - pos - 1).min(left - 1);
        let mut n = 0;
        draft.clear();
        if kmax > 0 {
            n = find_draft(hist, kmax, &mut draft);
            if n > 0 && !fixed {
                let k = tu.best_k(n, draft.len());
                draft.truncate(k);
            }
        }

        let t0 = Instant::now();
        if draft.is_empty() {
            if let Err(e) = m.forward(cur, pos) {
                hist.pop();
                break End::Error(e);
            }
            Tuner::time(&mut tu.t_one, t0.elapsed().as_secs_f64());
            cur = sp.sample(tk, &mut m.logits, hist);
            continue;
        }

        batch.clear();
        batch.push(cur);
        batch.extend_from_slice(&draft);
        if let Err(e) = m.forward_verify(&batch, pos) {
            hist.pop();
            break End::Error(e);
        }
        Tuner::time(&mut tu.t_ver[draft.len()], t0.elapsed().as_secs_f64());
        st.steps += 1;
        st.drafted += draft.len();
        // row j predicts the token after batch[j]: keep guesses while they match
        for j in 0..=draft.len() {
            let t = sp.sample(tk, &mut m.vlogits[j * nv..(j + 1) * nv], hist);
            if j == draft.len() || t != draft[j] {
                tu.result(n, j, j < draft.len());
                cur = t; // not in the cache yet: fed back by the next step
                continue 'gen;
            }
            // the guess was right: it is already in the cache at position pos + 1 + j
            if tk.is_stop(t) {
                break 'gen End::Stop;
            }
            if !on_tok(t) {
                break 'gen End::Abort;
            }
            st.n_gen += 1;
            st.accepted += 1;
            hist.push(t);
            if max > 0 && st.n_gen >= max {
                break 'gen End::Max;
            }
        }
    };
    if std::env::var("FASTGGUF_SPEC_DEBUG").is_ok() {
        let ms = |t: Option<f64>| t.map(|v| format!("{:.1}", v * 1e3)).unwrap_or("-".into());
        let ver: Vec<String> = (1..=MAX_DRAFT).map(|k| ms(tu.t_ver[k])).collect();
        let acc: Vec<String> = (NGRAM_MIN..=NGRAM_MAX).map(|n| format!("{:.2}", tu.acc[n])).collect();
        println!(
            "\n[spec-debug] ms/step: 1 token {} | +k guesses {} | right after an n={NGRAM_MIN}..{NGRAM_MAX} match: {}",
            ms(tu.t_one),
            ver.join(" "),
            acc.join(" ")
        );
    }
    (end, st)
}
