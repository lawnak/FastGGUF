// `fastgguf selftest`: every kernel against an independent float reference, the AVX2
// kernels against the portable ones, the repacked layout, the few-token kernels (bit for bit),
// the Q8_0 copy of a float head (FASTGGUF_HEAD=q8), the sampler, RoPE and TurboQuant.

use crate::gguf::Tensor;
use crate::matvec::{act_kind, dot_row, matvec, Act, QAct};
use crate::ops::{self, kvq};
use crate::quant::*;
use crate::repack;
use crate::sampler::{top_k_select, Sampler};
use crate::simd::{self, Level};
use crate::tokenizer::Tokenizer;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        (ops::rng_next(&mut self.0) >> 33) as u32
    }
    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
    /// like the C test: (rand() % 2000 - 1000) / 500
    fn x(&mut self) -> f32 {
        (self.next() % 2000) as f32 / 500.0 - 2.0
    }
}

/// a random row of n values with sensible fp16 scales (no NaN/Inf)
fn random_row(rng: &mut Rng, typ: u32, n: usize) -> Vec<u8> {
    let (be, bb) = block_size(typ).unwrap();
    let (be, bb) = (be as usize, bb as usize);
    let mut row: Vec<u8> = (0..n / be * bb).map(|_| rng.byte()).collect();
    let put = |row: &mut Vec<u8>, at: usize, h: u16| row[at..at + 2].copy_from_slice(&h.to_le_bytes());
    for b in 0..n / be {
        let p = b * bb;
        let d = 0x2C00 + (rng.next() & 0x3FF) as u16; // ~0.06..0.12
        let m = 0x2400 + (rng.next() & 0x3FF) as u16; // ~0.016..0.03
        match typ {
            T_Q4_0 | T_Q5_0 | T_Q8_0 | T_IQ4_NL | T_IQ4_XS => put(&mut row, p, d),
            T_Q4_1 | T_Q5_1 | T_Q4_K | T_Q5_K => {
                put(&mut row, p, d);
                put(&mut row, p + 2, m)
            }
            T_Q2_K => {
                put(&mut row, p + 80, d);
                put(&mut row, p + 82, m)
            }
            T_Q3_K => put(&mut row, p + 108, d),
            T_Q6_K => put(&mut row, p + 208, d),
            _ => {}
        }
    }
    row
}

pub(crate) fn report(name: &str, ok: bool, detail: String, fails: &mut i32) {
    println!("{name:<28} {detail} {}", if ok { "OK" } else { "FAIL" });
    if !ok {
        *fails += 1;
    }
}

fn leak(v: Vec<u8>) -> &'static [u8] {
    Box::leak(v.into_boxed_slice())
}

/// every kernel set this CPU can run
fn levels() -> Vec<Level> {
    [Level::Generic, Level::Avx2, Level::AvxVnni, Level::Avx512].into_iter().filter(|l| simd::supported(*l)).collect()
}

fn short(l: Level) -> &'static str {
    match l {
        Level::Generic => "generic",
        Level::Avx2 => "avx2",
        Level::AvxVnni => "avxvnni",
        Level::Avx512 => "avx512",
    }
}

fn test_kernels(rng: &mut Rng, fails: &mut i32) {
    let n = 1024;
    let types = [
        T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_NL, T_IQ4_XS,
    ];
    for typ in types {
        let row = random_row(rng, typ, n);
        let x: Vec<f32> = (0..n).map(|_| rng.x()).collect();
        let kind = act_kind(typ, n);
        let a = QAct::new(kind, &x);
        // the activation as the kernel sees it
        let xq: Vec<f32> = match kind {
            Act::Q8 => (0..n).map(|i| a.q8[i / 32].d * a.q8[i / 32].qs[i % 32] as f32).collect(),
            Act::Q8K => (0..n).map(|i| a.q8k[i / 256].d * a.q8k[i / 256].qs[i % 256] as f32).collect(),
            Act::I8 => (0..n).map(|i| a.i8[i] as f32 / a.i8s).collect(),
            Act::F32 => x.clone(),
        };
        let mut w = vec![0.0f32; n];
        dequantize_row(typ, &row, &mut w);
        let (mut r, mut mag) = (0.0f64, 0.0f64);
        for i in 0..n {
            let t = w[i] as f64 * xq[i] as f64;
            r += t;
            mag += t.abs();
        }
        let (mut worst, mut detail) = (0.0f64, String::new());
        for l in levels() {
            simd::set_level(l);
            let v = dot_row(typ, kind, &row, &a, &x).unwrap();
            worst = worst.max((v as f64 - r).abs() / (mag + 1e-9));
            detail += &format!("{}={v:.4} ", short(l));
        }
        report(&format!("{} {:?}", type_name(typ), kind), worst < 1e-4, format!("{detail}ref={r:.4} err={worst:.1e}"), fails);
    }

    // float rows
    for typ in [T_F32, T_F16, T_BF16] {
        let x: Vec<f32> = (0..n).map(|_| rng.x()).collect();
        let vals: Vec<f32> = (0..n).map(|_| rng.x()).collect();
        let row: Vec<u8> = match typ {
            T_F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            T_F16 => vals.iter().flat_map(|v| f32_to_fp16(*v).to_le_bytes()).collect(),
            _ => vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        };
        let mut w = vec![0.0f32; n];
        dequantize_row(typ, &row, &mut w);
        let r: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let mag: f64 = w.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
        let a = QAct::default();
        let mut e = 0.0f64;
        for l in levels() {
            simd::set_level(l);
            let v = dot_row(typ, Act::F32, &row, &a, &x).unwrap();
            e = e.max((v as f64 - r).abs() / (mag + 1e-9));
        }
        report(&type_name(typ), e < 1e-5, format!("all kernel sets vs ref={r:.4} err={e:.1e}"), fails);
    }
}

fn test_repack(rng: &mut Rng, fails: &mut i32) {
    for typ in [T_Q4_K, T_Q6_K, T_Q4_0] {
        let (cols, rows) = (512, 24);
        let mut data = Vec::new();
        for _ in 0..rows {
            data.extend(random_row(rng, typ, cols));
        }
        let data = leak(data);
        let mut t = Tensor {
            name: "selftest".into(),
            typ,
            n_dims: 2,
            ne: [cols as u64, rows as u64, 1, 1],
            data,
            nbytes: data.len() as u64,
            rp: None,
            gpu: None,
        };
        let x: Vec<f32> = (0..cols).map(|_| rng.x()).collect();
        let mut plain = vec![0.0f32; rows];
        matvec(&t, &x, &mut plain).unwrap();
        t.rp = repack::repack(typ, data, cols, rows);
        let mut worst = 0.0f32;
        for l in levels() {
            simd::set_level(l);
            let mut rp = vec![0.0f32; rows];
            matvec(&t, &x, &mut rp).unwrap();
            for (a, b) in plain.iter().zip(&rp) {
                worst = worst.max((a - b).abs() / (a.abs() + 1.0));
            }
        }
        report(
            &format!("{} repacked 8-row", type_name(typ)),
            t.rp.is_some() && worst < 1e-4,
            format!("vs single-row kernel err={worst:.1e}"),
            fails,
        );
    }
}

/// a few tokens at once (speculative decoding: 2..8 inputs, the kernels that unpack each weight
/// block once for several inputs) must give exactly the results of one matvec per token
fn test_few(rng: &mut Rng, fails: &mut i32) {
    let types = [
        (T_Q8_0, false),
        (T_Q5_0, false),
        (T_Q4_0, false),
        (T_IQ4_NL, false),
        (T_Q6_K, false),
        (T_Q4_1, false), // no few-input kernel: input by input
        (T_Q4_K, true),
        (T_Q6_K, true),
        (T_Q4_0, true),
    ];
    for (typ, rp) in types {
        // an odd block count for the 32-value types (the kernels pair blocks up)
        let (cols, rows) = (if matches!(typ, T_Q6_K | T_Q4_K) { 512 } else { 544 }, 24);
        let mut data = Vec::new();
        for _ in 0..rows {
            data.extend(random_row(rng, typ, cols));
        }
        let data = leak(data);
        let mut t = Tensor {
            name: "selftest".into(),
            typ,
            n_dims: 2,
            ne: [cols as u64, rows as u64, 1, 1],
            data,
            nbytes: data.len() as u64,
            rp: None,
            gpu: None,
        };
        if rp {
            t.rp = repack::repack(typ, data, cols, rows);
        }
        let (mut diff, mut total) = (0, 0);
        for l in levels() {
            simd::set_level(l);
            for nb in 2..=crate::batch::FEW {
                let (ldx, ldy) = (cols + 5, rows + 3);
                let xs: Vec<f32> = (0..nb * ldx).map(|_| rng.x()).collect();
                let mut y = vec![0.0f32; nb * ldy];
                crate::batch::matmul(&t, &xs, ldx, &mut y, ldy, nb).unwrap();
                for b in 0..nb {
                    let mut r1 = vec![0.0f32; rows];
                    matvec(&t, &xs[b * ldx..b * ldx + cols], &mut r1).unwrap();
                    diff += (0..rows).filter(|&r| y[b * ldy + r].to_bits() != r1[r].to_bits()).count();
                    total += rows;
                }
            }
        }
        report(
            &format!("{} {}few-token", type_name(typ), if rp { "repacked " } else { "" }),
            diff == 0 && (!rp || t.rp.is_some()),
            format!("{diff} of {total} differ from matvec"),
            fails,
        );
    }
}

/// an I2_S row of n weights: codes 0..2 only (3 never occurs in a real file)
fn ternary_row(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n / 4).map(|_| (0..4).fold(0u8, |b, _| (b << 2) | (rng.next() % 3) as u8)).collect()
}

/// BitNet I2_S: the kernel on every kernel set against dequantize + float dot with the same int8
/// activation; then a whole tensor (rows + its scale) through matvec and the batch paths
fn test_i2s(rng: &mut Rng, fails: &mut i32) {
    // an odd block count (the AVX2 kernel takes blocks in pairs) and the 2B-4T row lengths
    for n in [1152usize, 2560, 6912] {
        let row = ternary_row(rng, n);
        let x: Vec<f32> = (0..n).map(|_| rng.x()).collect();
        let a = QAct::new(act_kind(T_I2_S, n), &x);
        let mut w = vec![0.0f32; n];
        let deq = dequantize_row(T_I2_S, &row, &mut w);
        // the reference: the ternary weights times the activation as the kernel sees it (q / s)
        let (mut r, mut mag, mut rf) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let t = w[i] as f64 * a.i8[i] as f64 / a.i8s as f64;
            r += t;
            mag += t.abs();
            rf += w[i] as f64 * x[i] as f64;
        }
        let (mut worst, mut detail) = (0.0f64, String::new());
        for l in levels() {
            simd::set_level(l);
            let v = dot_row(T_I2_S, Act::I8, &row, &a, &x).unwrap();
            worst = worst.max((v as f64 - r).abs() / (mag + 1e-9));
            detail += &format!("{}={v:.4} ", short(l));
        }
        // and the int8 activation stays close to the float dot (absmax over the whole vector)
        let qerr = (r - rf).abs() / (mag + 1e-9);
        report(
            &format!("I2_S I8 n={n}"),
            deq && worst < 1e-6 && qerr < 1e-2,
            format!("{detail}ref={r:.4} err={worst:.1e} float={rf:.4}"),
            fails,
        );
    }

    // the 8-row kernel: the integer sums of the portable kernel, row by row
    #[cfg(target_arch = "x86_64")]
    for n in [1152usize, 6912] {
        let rows: Vec<u8> = (0..8).flat_map(|_| ternary_row(rng, n)).collect();
        let x: Vec<f32> = (0..n).map(|_| rng.x()).collect();
        let a = QAct::new(Act::I8, &x);
        let want: Vec<i32> = (0..8).map(|r| dot_i2s_codes(&rows[r * n / 4..(r + 1) * n / 4], &a.i8, n / 128)).collect();
        let mut bad = 0;
        for l in levels().into_iter().filter(|&l| l >= Level::Avx2) {
            simd::set_level(l);
            // SAFETY: the CPU supports this kernel set; 8 whole rows and one whole input
            let got = unsafe { simd::simd_call!(dot_i2s_codes_x8(&rows, n / 4, &a.i8, n / 128, 4096)) };
            bad += (0..8).filter(|&r| got[r] != want[r]).count();
        }
        report(&format!("I2_S 8-row kernel n={n}"), bad == 0, format!("{bad} row sums differ from the portable kernel"), fails);
    }

    // the 4-row kernel for several inputs (1..=8: chunks of 4, 3, 2 and 1)
    #[cfg(target_arch = "x86_64")]
    for n in [1152usize, 6912] {
        let rows: Vec<u8> = (0..4).flat_map(|_| ternary_row(rng, n)).collect();
        let acts: Vec<QAct> = (0..8).map(|_| QAct::new(Act::I8, &(0..n).map(|_| rng.x()).collect::<Vec<f32>>())).collect();
        let (mut bad, mut total) = (0, 0);
        for l in levels().into_iter().filter(|&l| l >= Level::Avx2) {
            simd::set_level(l);
            for ni in 1..=8 {
                let ys: Vec<&[i8]> = acts[..ni].iter().map(|a| &a.i8[..]).collect();
                let mut out = vec![[0i32; 4]; ni];
                // SAFETY: the CPU supports this kernel set; 4 whole rows and whole inputs
                unsafe { simd::simd_call!(dot_i2s_codes_x4_many(&rows, n / 4, &ys, n / 128, 4096, &mut out)) };
                for (i, o) in out.iter().enumerate() {
                    for r in 0..4 {
                        bad += (o[r] != dot_i2s_codes(&rows[r * n / 4..(r + 1) * n / 4], ys[i], n / 128)) as usize;
                        total += 1;
                    }
                }
            }
        }
        report(&format!("I2_S 4-row × inputs n={n}"), bad == 0, format!("{bad} of {total} sums differ from the portable kernel"), fails);
    }

    // a tensor: packed rows, then the scale and 28 bytes of padding, as in the file
    let (cols, rows, scale) = (640, 21, 0.4375f32);
    let mut data = Vec::new();
    for _ in 0..rows {
        data.extend(ternary_row(rng, cols));
    }
    data.extend(scale.to_le_bytes());
    data.resize(data.len() + 28, 0);
    let data = leak(data);
    let t = Tensor {
        name: "selftest".into(),
        typ: T_I2_S,
        n_dims: 2,
        ne: [cols as u64, rows as u64, 1, 1],
        data,
        nbytes: data.len() as u64,
        rp: None,
        gpu: None,
    };
    let ok_size = tensor_nbytes(T_I2_S, (cols * rows) as u64) == data.len() as u64 && t.scale() == scale;
    let (mut worst, mut diff, mut total) = (0.0f64, 0, 0);
    for l in levels() {
        simd::set_level(l);
        for nb in [1usize, 5, 13] {
            // nb = 5: the few-token path (generation threads), 13: the prompt tiles
            let (ldx, ldy) = (cols + 3, rows + 2);
            let x: Vec<f32> = (0..nb * ldx).map(|_| rng.x()).collect();
            let mut y = vec![0.0f32; nb * ldy];
            crate::batch::matmul(&t, &x, ldx, &mut y, ldy, nb).unwrap();
            for b in 0..nb {
                let xb = &x[b * ldx..b * ldx + cols];
                let mut r1 = vec![0.0f32; rows];
                matvec(&t, xb, &mut r1).unwrap();
                let a = QAct::new(Act::I8, xb);
                let mut w = vec![0.0f32; cols];
                for r in 0..rows {
                    dequantize_row(T_I2_S, &data[r * cols / 4..(r + 1) * cols / 4], &mut w);
                    let (mut s, mut mag) = (0.0f64, 0.0f64);
                    for i in 0..cols {
                        let v = scale as f64 * w[i] as f64 * a.i8[i] as f64 / a.i8s as f64;
                        s += v;
                        mag += v.abs();
                    }
                    worst = worst.max((r1[r] as f64 - s).abs() / (mag + 1e-9));
                    diff += (y[b * ldy + r].to_bits() != r1[r].to_bits()) as usize;
                    total += 1;
                }
            }
        }
    }
    report(
        "I2_S tensor matvec/matmul",
        ok_size && worst < 1e-6 && diff == 0,
        format!("scale ok={ok_size} matvec err={worst:.1e}, batch {diff} of {total} differ"),
        fails,
    );
}

/// FASTGGUF_HEAD=q8: a float output head copied as Q8_0 (repack::q8_0_copy, as Model::load does)
/// against the file's F16 / BF16 / F32 matvec. Each weight is within ~d/2 of the float one
/// (d = block amax / 127), the logits within a small relative error, and the few-token / prompt
/// paths read the copy like matvec does
fn test_head_q8(rng: &mut Rng, fails: &mut i32) {
    let (cols, rows) = (640, 37);
    for typ in [T_F16, T_BF16, T_F32] {
        // like an embedding table: small values, now and then a larger one that sets a block's scale
        let vals: Vec<f32> = (0..cols * rows).map(|i| rng.x() * if i % 97 == 0 { 0.2 } else { 0.05 }).collect();
        let data = leak(match typ {
            T_F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            T_F16 => vals.iter().flat_map(|v| f32_to_fp16(*v).to_le_bytes()).collect(),
            _ => vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        });
        let t = Tensor {
            name: "selftest".into(),
            typ,
            n_dims: 2,
            ne: [cols as u64, rows as u64, 1, 1],
            data,
            nbytes: data.len() as u64,
            rp: None,
            gpu: None,
        };
        let Some(q) = repack::q8_0_copy(&t) else {
            report(&format!("{} head as Q8_0", type_name(typ)), false, "no copy made".into(), fails);
            continue;
        };
        let ok_shape = q.typ == T_Q8_0 && q.cols() == cols && q.rows() == rows && q.nbytes == tensor_nbytes(T_Q8_0, (cols * rows) as u64);
        // every weight: |float − Q8_0| ≤ 0.6·d (rounding to the step, plus the fp16 scale)
        let (mut wf, mut wq) = (vec![0.0f32; cols * rows], vec![0.0f32; cols * rows]);
        let deq = dequantize_row(typ, t.data, &mut wf) && dequantize_row(T_Q8_0, q.data, &mut wq);
        let mut wworst = 0.0f32;
        for (bf, bq) in wf.chunks(32).zip(wq.chunks(32)) {
            let d = bf.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            for (a, b) in bf.iter().zip(bq) {
                wworst = wworst.max((a - b).abs() / (d + 1e-12));
            }
        }
        let (mut worst, mut diff, mut bworst) = (0.0f64, 0, 0.0f32);
        for l in levels() {
            simd::set_level(l);
            let x: Vec<f32> = (0..cols).map(|_| rng.x()).collect();
            let (mut yf, mut yq) = (vec![0.0f32; rows], vec![0.0f32; rows]);
            matvec(&t, &x, &mut yf).unwrap();
            matvec(&q, &x, &mut yq).unwrap();
            let e: f64 = yf.iter().zip(&yq).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let n: f64 = yf.iter().map(|a| (*a as f64).powi(2)).sum();
            worst = worst.max((e / (n + 1e-12)).sqrt());
            // nb = 5: speculative decoding (same bits as matvec), 13: the prompt tiles / GEMM
            for nb in [5usize, 13] {
                let (ldx, ldy) = (cols + 3, rows + 2);
                let xs: Vec<f32> = (0..nb * ldx).map(|_| rng.x()).collect();
                let mut y = vec![0.0f32; nb * ldy];
                crate::batch::matmul(&q, &xs, ldx, &mut y, ldy, nb).unwrap();
                for b in 0..nb {
                    let mut r1 = vec![0.0f32; rows];
                    matvec(&q, &xs[b * ldx..b * ldx + cols], &mut r1).unwrap();
                    let scale = r1.iter().fold(0.0f32, |m, v| m.max(v.abs())) + 1e-6;
                    for r in 0..rows {
                        if nb <= crate::batch::FEW {
                            diff += (y[b * ldy + r].to_bits() != r1[r].to_bits()) as usize;
                        } else {
                            bworst = bworst.max((y[b * ldy + r] - r1[r]).abs() / scale);
                        }
                    }
                }
            }
        }
        report(
            &format!("{} head as Q8_0", type_name(typ)),
            ok_shape && deq && wworst <= 0.6 && worst < 2e-2 && diff == 0 && bworst < 1e-4,
            format!("weights {wworst:.2}·d, logits rel err={worst:.1e} vs {}, batch {diff} / {bworst:.0e}", type_name(typ)),
            fails,
        );
    }
}

/// speculative decoding: the guesses copied from the conversation
fn test_draft(fails: &mut i32) {
    use crate::spec::find_draft;
    let mut d = Vec::new();
    // "1 2 3 4 5 ... 1 2" → the 2-token match continues with 3 4 5
    let n = find_draft(&[1, 2, 3, 4, 5, 9, 1, 2], 3, &mut d);
    let ok1 = n == 2 && d == [3, 4, 5];
    // the longest match wins: "7 1 2" occurred once, followed by 8
    let n = find_draft(&[1, 2, 6, 7, 1, 2, 8, 0, 7, 1, 2], 1, &mut d);
    let ok2 = n == 3 && d == [8];
    // a continuation that reaches the end is extended by a new lookup: 5 6 | 5 6 → 5 6 5 6 ...
    let n = find_draft(&[5, 6, 5, 6], 4, &mut d);
    let ok3 = n > 0 && d.len() == 4 && d.iter().all(|&t| t == 5 || t == 6);
    // nothing repeated → no guess
    let n = find_draft(&[1, 2, 3, 4], 4, &mut d);
    let ok4 = n == 0 && d.is_empty();
    report("speculative draft lookup", ok1 && ok2 && ok3 && ok4, format!("{ok1} {ok2} {ok3} {ok4}"), fails);
}

/// prompt-batch matmul (GEMM / tiles) against one matvec per token
fn test_matmul(rng: &mut Rng, fails: &mut i32) {
    let (cols, rows) = (512, 11); // odd row count: the 1-row tiles run too
    for typ in [T_Q4_K, T_Q6_K, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0, T_Q2_K] {
        let mut data = Vec::new();
        for _ in 0..rows {
            data.extend(random_row(rng, typ, cols));
        }
        let data = leak(data);
        let t = Tensor {
            name: "selftest".into(),
            typ,
            n_dims: 2,
            ne: [cols as u64, rows as u64, 1, 1],
            data,
            nbytes: data.len() as u64,
            rp: None,
            gpu: None,
        };
        let mut worst = 0.0f32;
        for (l, nb) in levels().into_iter().flat_map(|l| [13usize, 5, 24].map(|nb| (l, nb))) {
            simd::set_level(l);
            let (ldx, ldy) = (cols + 3, rows + 2);
            let x: Vec<f32> = (0..nb * ldx).map(|_| rng.x()).collect();
            let mut y = vec![0.0f32; nb * ldy];
            crate::batch::matmul(&t, &x, ldx, &mut y, ldy, nb).unwrap();
            for b in 0..nb {
                let mut r1 = vec![0.0f32; rows];
                matvec(&t, &x[b * ldx..b * ldx + cols], &mut r1).unwrap();
                let scale = r1.iter().fold(0.0f32, |m, v| m.max(v.abs())) + 1e-6;
                for r in 0..rows {
                    worst = worst.max((y[b * ldy + r] - r1[r]).abs() / scale);
                }
            }
        }
        report(&format!("{} batch matmul", type_name(typ)), worst < 1e-4, format!("vs single kernel err={worst:.1e}"), fails);
    }
}

fn test_sampler(fails: &mut i32) {
    let n = 200_000;
    let tk = Tokenizer::empty();
    let mut s = Sampler::default();
    (s.temp, s.top_p, s.repeat_penalty, s.top_k, s.repeat_last_n, s.rng) = (1.0, 1.0, 1.0, 0, 64, 12345);
    let ninf = f32::NEG_INFINITY;
    let base = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln(), ninf, ninf, ninf, ninf, ninf];
    let mut cnt = [0usize; 8];
    for _ in 0..n {
        let mut lg = base;
        cnt[s.sample(&tk, &mut lg, &[]) as usize] += 1;
    }
    let f: Vec<f32> = cnt.iter().map(|&c| c as f32 / n as f32).collect();
    let ok = (f[0] - 0.5).abs() < 0.01 && (f[1] - 0.3).abs() < 0.01 && (f[2] - 0.2).abs() < 0.01 && cnt[0] + cnt[1] + cnt[2] == n;
    report("sampler dist", ok, format!("{:.3} {:.3} {:.3} (want .5 .3 .2)", f[0], f[1], f[2]), fails);

    // top_p 0.6: 0.5 < 0.6 so the second is added (0.8) and it stops — the third never appears
    s.top_p = 0.6;
    cnt = [0; 8];
    for _ in 0..n {
        let mut lg = base;
        cnt[s.sample(&tk, &mut lg, &[]) as usize] += 1;
    }
    let f0 = cnt[0] as f32 / n as f32;
    let ok = cnt[2] == 0 && (f0 - 0.625).abs() < 0.01;
    report("sampler top-p", ok, format!("{:.3} {:.3} {:.3} (want .625 .375 0)", f0, cnt[1] as f32 / n as f32, cnt[2] as f32 / n as f32), fails);

    // temp 0 and top_k 1 are both argmax
    let tie = [0.1f32, 2.0, 1.9, 0.0, 0.0, 0.0, 0.0, 0.0];
    s.top_p = 1.0;
    s.temp = 0.0;
    let mut lg = tie;
    let g0 = s.sample(&tk, &mut lg, &[]);
    s.temp = 1.0;
    s.top_k = 1;
    let g1 = (0..1000).all(|_| {
        let mut lg = tie;
        s.sample(&tk, &mut lg, &[]) == 1
    });
    report("sampler greedy", g0 == 1 && g1, format!("temp0={g0} top_k1={}", if g1 { "always 1" } else { "varies" }), fails);

    // penalty 1.5 on token 1 (twice in the history, applied once): 2.0/1.5 < 1.9 → token 2 wins
    s.temp = 0.0;
    s.repeat_penalty = 1.5;
    let mut lg = tie;
    let pw = s.sample(&tk, &mut lg, &[1, 5, 1]);
    let ok = pw == 2 && (lg[1] - 2.0 / 1.5).abs() < 1e-6;
    report("sampler penalty", ok, format!("winner={pw} logit={:.4}", lg[1]), fails);

    // insertion top-k = the top 10 of a full sort
    let mut r = Rng(99);
    let big: Vec<f32> = (0..1000).map(|_| (r.next() % 100_000) as f32 / 7.0).collect();
    let (mut ten, mut all) = (Vec::new(), Vec::new());
    top_k_select(&big, 10, &mut ten);
    top_k_select(&big, 0, &mut all);
    let ok = (0..10).all(|i| ten[i].v == all[i].v);
    report("top-k select", ok, "10 of 1000".into(), fails);
}

fn test_rope(rng: &mut Rng, fails: &mut i32) {
    // linear scale 0.5 at position 2p equals no scaling at p, and really differs from no scaling
    let x: Vec<f32> = (0..128).map(|_| rng.x()).collect();
    let (mut a, mut b, mut c) = (x.clone(), x.clone(), x.clone());
    ops::apply_rope(&mut a, 14, 64, 64, 10000.0, 0.5, None, true);
    ops::apply_rope(&mut b, 7, 64, 64, 10000.0, 1.0, None, true);
    ops::apply_rope(&mut c, 14, 64, 64, 10000.0, 1.0, None, true);
    let same = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    let diff = a.iter().zip(&c).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    report("rope linear scale", same < 1e-5 && diff > 0.1, format!("same={same:.1e} changed={diff:.2}"), fails);
}

fn test_ops(rng: &mut Rng, fails: &mut i32) {
    // exp / tanh against f64 over the whole useful range, plus the edges
    let mut xs: Vec<f32> = (-8700..=8800).map(|i| i as f32 * 0.01).collect();
    xs.extend((0..4000).map(|_| rng.x() * 4.0));
    xs.extend([0.0, -0.0, 1e-8, -1e-8, 0.0625, -0.0625, 0.06249, 86.0, -86.0, 88.0]);
    let (mut e_exp, mut e_tanh) = (0.0f64, 0.0f64);
    for &x in &xs {
        if x >= -86.0 {
            let r = (x as f64).exp();
            e_exp = e_exp.max(((ops::exp(x) as f64 - r) / r).abs());
        }
        e_tanh = e_tanh.max((ops::tanh(x) as f64 - (x as f64).tanh()).abs());
    }
    let edges = ops::exp(-100.0) == 0.0
        && ops::exp(f32::NEG_INFINITY) == 0.0
        && ops::exp(200.0).is_finite()
        && ops::tanh(50.0) == 1.0
        && ops::tanh(-50.0) == -1.0
        && ops::tanh(0.0) == 0.0;
    report("exp / tanh", e_exp < 3e-7 && e_tanh < 3e-7 && edges, format!("max rel={e_exp:.1e} abs={e_tanh:.1e}"), fails);

    // SiLU / GELU / softmax / softcap: close to the f64 formulas, and the same bits on every kernel set
    let n = 8192 + 5;
    let g: Vec<f32> = (0..n).map(|_| rng.x() * 12.0).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.x()).collect();
    let run = || {
        let (mut s, mut ge, mut sm, mut sc) = (g.clone(), g.clone(), g.clone(), g.clone());
        ops::silu_mul(&mut s, &u);
        ops::gelu_mul(&mut ge, &u);
        ops::softmax(&mut sm[..1000]);
        ops::softcap(&mut sc, 30.0);
        [s, ge, sm, sc]
    };
    let mut first: Option<[Vec<f32>; 4]> = None;
    for l in levels() {
        simd::set_level(l);
        let r = run();
        let mut err = [0.0f64; 4];
        let smx = g[..1000].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
        let ssum: f64 = g[..1000].iter().map(|&v| (v as f64 - smx).exp()).sum();
        for i in 0..n {
            let (x, uu) = (g[i] as f64, u[i] as f64);
            let silu = x / (1.0 + (-x).exp()) * uu;
            let gelu = 0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh()) * uu;
            // error relative to the value, or absolute below 1
            let e = |a: f32, b: f64| (a as f64 - b).abs() / b.abs().max(1.0);
            err[0] = err[0].max(e(r[0][i], silu));
            err[1] = err[1].max(e(r[1][i], gelu));
            if i < 1000 {
                err[2] = err[2].max(e(r[2][i], (x - smx).exp() / ssum));
            }
            err[3] = err[3].max(e(r[3][i], 30.0 * (x / 30.0).tanh()));
        }
        let same = match &first {
            None => true,
            Some(f) => (0..4).all(|k| f[k].iter().zip(&r[k]).all(|(a, b)| a.to_bits() == b.to_bits())),
        };
        let ok = err[0] < 1e-6 && err[1] < 1e-6 && err[2] < 1e-7 && err[3] < 1e-6 && same;
        report(
            &format!("silu/gelu/softmax [{}]", short(l)),
            ok,
            format!("err {:.0e} {:.0e} {:.0e} {:.0e}{}", err[0], err[1], err[2], err[3], if same { "" } else { " differs from generic" }),
            fails,
        );
        if first.is_none() {
            first = Some(r);
        }
    }
}

/// the attention kernels that prefetch the cache: the same bits as dot_f32 / axpy row by row
#[cfg(target_arch = "x86_64")]
fn test_attn(rng: &mut Rng, fails: &mut i32) {
    use crate::simd::simd_call;
    for l in levels().into_iter().filter(|&l| l >= Level::Avx2) {
        simd::set_level(l);
        let mut diff = 0;
        for hd in [64usize, 80, 128, 256] {
            let (stride, n) = (hd * 3 + 8, 37);
            let q: Vec<f32> = (0..hd).map(|_| rng.x()).collect();
            let k: Vec<f32> = (0..n * stride).map(|_| rng.x()).collect();
            let w: Vec<f32> = (0..n).map(|i| if i % 7 == 3 { 0.0 } else { rng.x() }).collect();
            let mut s = vec![0.0f32; n];
            // SAFETY: AVX level checked above; k holds n rows
            unsafe { simd_call!(attn_scores(&q, &k, stride, 0.125, &mut s)) };
            let mut o = vec![0.0f32; hd];
            unsafe { simd_call!(attn_values(&w, &k, stride, &mut o)) };
            let mut o_ref = vec![0.0f32; hd];
            for i in 0..n {
                let row = &k[i * stride..i * stride + hd];
                diff += (s[i].to_bits() != (crate::matvec::dot_f32(&q, row) * 0.125).to_bits()) as usize;
                if w[i] != 0.0 {
                    crate::matvec::axpy(&mut o_ref, w[i], row);
                }
            }
            diff += o.iter().zip(&o_ref).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        report(&format!("attention kernels [{}]", short(l)), diff == 0, format!("{diff} values differ from dot/axpy"), fails);
    }
}

fn test_kvq(rng: &mut Rng, fails: &mut i32) {
    let hd = 128;
    let x: Vec<f32> = (0..hd).map(|_| rng.x()).collect();
    let mut y = x.clone();
    kvq::rotate(&mut y);
    kvq::unrotate(&mut y);
    let rel = |a: &[f32], b: &[f32]| {
        let e: f32 = a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum();
        let n: f32 = b.iter().map(|q| q * q).sum();
        (e / (n + 1e-9)).sqrt()
    };
    let r = rel(&y, &x);
    report("kvq rotate roundtrip", r < 1e-5, format!("rel_err={r:.1e}"), fails);

    // rotated slice → quantized → decoded
    let mut xr = x.clone();
    kvq::rotate(&mut xr);
    let q: Vec<f32> = (0..hd).map(|_| rng.x()).collect();
    let mut qr = q.clone();
    kvq::rotate(&mut qr);
    let reference: f32 = q.iter().zip(&x).map(|(a, b)| a * b).sum();
    for (bits, lim) in [(4usize, 0.15f32), (2, 0.45), (8, 0.01)] {
        let mut rec = vec![0u8; kvq::rec(hd, bits)];
        kvq::quant_slice(&xr, &mut rec, bits);
        let mut back = vec![0.0f32; hd];
        kvq::dequant_slice(&rec, &mut back, bits);
        let e = rel(&back, &xr);
        let mut detail = format!("quant rel_err={e:.3}");
        let mut ok = e < lim;
        if bits != 2 {
            let d = kvq::dot_k(&qr, &rec, bits);
            let de = (d - reference).abs() / (q.iter().map(|v| v * v).sum::<f32>().sqrt() * x.iter().map(|v| v * v).sum::<f32>().sqrt());
            detail += &format!(" dot ref={reference:.3} quant={d:.3} err={de:.3}");
            ok &= de < lim;
        }
        report(&format!("kvq {}{bits}", if bits == 2 { "V" } else { "K" }), ok, detail, fails);
    }
}

pub fn cmd_selftest(models: &[std::ffi::OsString]) -> i32 {
    let start = simd::level();
    println!("kernels: {} | testing: {}", simd::cpu_name(), levels().iter().map(|l| short(*l)).collect::<Vec<_>>().join(", "));
    let mut rng = Rng(42);
    let mut fails = 0;

    // fp16: the fast path against the full conversion for all 65536 values
    let bad = (0..=u16::MAX)
        .filter(|&h| {
            let (a, b) = (fp16(h), fp16_slow(h));
            !(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        })
        .count();
    let rt = (0..=u16::MAX).filter(|&h| fp16(h).is_finite() && f32_to_fp16(fp16(h)) != h).count();
    report("fp16 table", bad == 0 && rt == 0, format!("{bad} mismatches, {rt} round-trip errors"), &mut fails);

    test_kernels(&mut rng, &mut fails);
    test_repack(&mut rng, &mut fails);
    test_few(&mut rng, &mut fails);
    test_matmul(&mut rng, &mut fails);
    test_i2s(&mut rng, &mut fails);
    test_head_q8(&mut rng, &mut fails);
    test_draft(&mut fails);
    test_sampler(&mut fails);
    test_rope(&mut rng, &mut fails);
    test_ops(&mut rng, &mut fails);
    #[cfg(target_arch = "x86_64")]
    test_attn(&mut rng, &mut fails);
    test_kvq(&mut rng, &mut fails);
    crate::toktest::test_pretok(&mut fails);
    crate::toktest::test_bpe_merges(&mut fails);
    simd::set_level(start);
    for m in models {
        crate::toktest::test_model(std::path::Path::new(m), &mut fails);
    }

    if fails == 0 {
        println!("\nALL TESTS PASSED");
    } else {
        println!("\n{fails} TESTS FAILED");
    }
    (fails != 0) as i32
}
