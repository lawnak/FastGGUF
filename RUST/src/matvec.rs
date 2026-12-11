// Multi-threaded MatVec: out[r] = dot(W[r], x). x is quantized once (Q8 or Q8_K, matching
// the weight type) and every row is a call to one of the integer kernels.

use crate::gguf::Tensor;
use crate::quant::*;
use crate::repack::{self, Repacked};
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// how x must be prepared for a weight type
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    F32, // no integer kernel: float path
    Q8,  // 32-value blocks
    Q8K, // 256-value blocks (K-quants)
    I8,  // one scale for the whole vector (BitNet I2_S, as bitnet.cpp)
}

pub fn act_kind(typ: u32, cols: usize) -> Act {
    match typ {
        T_I2_S if cols % 128 == 0 => Act::I8,
        T_Q4_K | T_Q5_K | T_Q6_K if cols % 256 == 0 => Act::Q8K,
        T_Q4_0 | T_Q8_0 | T_IQ4_NL | T_Q4_1 | T_Q5_0 | T_Q5_1 if cols % 32 == 0 => Act::Q8,
        T_Q2_K | T_Q3_K | T_IQ4_XS if cols % 256 == 0 => Act::Q8,
        _ => Act::F32,
    }
}

/// x quantized for one kind (the other buffer stays empty)
#[derive(Default)]
pub struct QAct {
    pub q8: Vec<Q8Blk>,
    pub q8k: Vec<Q8KBlk>,
    pub i8: Vec<i8>,
    pub i8s: f32,   // I8: x ≈ q / i8s
    pub i8sum: i32, // I8: Σq
}

impl QAct {
    pub fn new(kind: Act, x: &[f32]) -> QAct {
        let mut a = QAct::default();
        a.add(kind, x);
        a
    }
    /// also quantize for another kind (no-op when it is already there)
    pub fn add(&mut self, kind: Act, x: &[f32]) {
        match kind {
            Act::Q8 if self.q8.is_empty() => {
                self.q8 = vec![Q8Blk::default(); x.len() / 32];
                quantize_q8(x, &mut self.q8);
            }
            Act::Q8K if self.q8k.is_empty() => {
                self.q8k = vec![Q8KBlk::default(); x.len() / 256];
                quantize_q8k(x, &mut self.q8k);
            }
            Act::I8 if self.i8.is_empty() => {
                self.i8 = vec![0; x.len()];
                (self.i8s, self.i8sum) = quantize_i8s(x, &mut self.i8);
            }
            _ => {}
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// dot(W row, x) — None for a type without a kernel or dequantizer. I2_S rows are taken as
/// −1/0/+1: the caller multiplies by the tensor's scale (Tensor::scale)
#[inline]
pub fn dot_row(typ: u32, kind: Act, rb: &[u8], a: &QAct, x: &[f32]) -> Option<f32> {
    let cols = x.len();
    let (nb32, nb256) = (cols / 32, cols / 256);
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        use crate::simd::simd_call;
        // SAFETY: the CPU has AVX2/FMA/F16C, and rb holds a whole row of this type
        unsafe {
            match (kind, typ) {
                (Act::I8, T_I2_S) => {
                    let c = simd_call!(dot_i2s_codes(rb, &a.i8, cols / 128));
                    return Some(i2s_finish(c, a.i8s, a.i8sum));
                }
                (Act::Q8K, T_Q4_K) => return Some(simd_call!(dot_q4_k(rb, &a.q8k, nb256))),
                (Act::Q8K, T_Q5_K) => return Some(simd_call!(dot_q5_k(rb, &a.q8k, nb256))),
                (Act::Q8K, T_Q6_K) => return Some(simd_call!(dot_q6_k(rb, &a.q8k, nb256))),
                (Act::Q8, T_Q4_0) => return Some(simd_call!(dot_q4_0(rb, &a.q8, nb32))),
                (Act::Q8, T_Q8_0) => return Some(simd_call!(dot_q8_0(rb, &a.q8, nb32))),
                (Act::Q8, T_Q4_1) => return Some(simd_call!(dot_q4_1(rb, &a.q8, nb32))),
                (Act::Q8, T_Q5_0) => return Some(simd_call!(dot_q5_0(rb, &a.q8, nb32))),
                (Act::Q8, T_Q5_1) => return Some(simd_call!(dot_q5_1(rb, &a.q8, nb32))),
                (Act::Q8, T_Q2_K) => return Some(simd_call!(dot_q2_k(rb, &a.q8, nb256))),
                (Act::Q8, T_Q3_K) => return Some(simd_call!(dot_q3_k(rb, &a.q8, nb256))),
                (Act::Q8, T_IQ4_NL) => return Some(simd_call!(dot_iq4_nl(rb, &a.q8, nb32))),
                (Act::Q8, T_IQ4_XS) => return Some(simd_call!(dot_iq4_xs(rb, &a.q8, nb256))),
                (_, T_F32) => return Some(simd_call!(dot_f32_row(rb, x))),
                (_, T_F16) => return Some(simd_call!(dot_f16(rb, x))),
                _ => {}
            }
        }
    }
    Some(match (kind, typ) {
        (Act::I8, T_I2_S) => i2s_finish(dot_i2s_codes(rb, &a.i8, cols / 128), a.i8s, a.i8sum),
        (Act::Q8K, T_Q4_K) => dot_q4_k(rb, &a.q8k, nb256),
        (Act::Q8K, T_Q5_K) => dot_q5_k(rb, &a.q8k, nb256),
        (Act::Q8K, T_Q6_K) => dot_q6_k(rb, &a.q8k, nb256),
        (Act::Q8, T_Q4_0) => dot_q4_0(rb, &a.q8, nb32),
        (Act::Q8, T_Q8_0) => dot_q8_0(rb, &a.q8, nb32),
        (Act::Q8, T_Q4_1) => dot_q4_1(rb, &a.q8, nb32),
        (Act::Q8, T_Q5_0) => dot_q5_0(rb, &a.q8, nb32),
        (Act::Q8, T_Q5_1) => dot_q5_1(rb, &a.q8, nb32),
        (Act::Q8, T_Q2_K) => dot_q2_k(rb, &a.q8, nb256),
        (Act::Q8, T_Q3_K) => dot_q3_k(rb, &a.q8, nb256),
        (Act::Q8, T_IQ4_NL) => dot_iq4_nl(rb, &a.q8, nb32),
        (Act::Q8, T_IQ4_XS) => dot_iq4_xs(rb, &a.q8, nb256),
        (_, T_F32) => quant::dot_f32_row(rb, x),
        (_, T_F16) => quant::dot_f16(rb, x),
        (_, T_BF16) => quant::dot_bf16(rb, x),
        _ => {
            // no integer kernel (e.g. a row length that is not a block multiple): dequantize
            return SCRATCH.with(|s| {
                let mut s = s.borrow_mut();
                s.resize(cols, 0.0);
                dequantize_row(typ, rb, &mut s).then(|| dot_f32(&s, x))
            });
        }
    })
}

use crate::quant;

/// out[i] = dot(W row, input i) for 2 or more inputs at once, each weight block unpacked once for
/// several inputs (the same results as dot_row input by input). false: no such kernel for this
/// type or CPU — the caller goes input by input
#[inline]
fn dot_row_many(typ: u32, kind: Act, rb: &[u8], y8: &[&[Q8Blk]], y8k: &[&[Q8KBlk]], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        use crate::simd::simd_call;
        let cols = match kind {
            Act::Q8 => y8[0].len() * 32,
            Act::Q8K => y8k[0].len() * 256,
            Act::F32 | Act::I8 => return false,
        };
        let (nb32, nb256) = (cols / 32, cols / 256);
        // SAFETY: the CPU has AVX2/FMA/F16C, rb holds a whole row of this type, and every input
        // has the blocks of a whole row
        unsafe {
            match (kind, typ) {
                (Act::Q8, T_Q8_0) => simd_call!(dot_q8_0_many(rb, y8, nb32, out)),
                (Act::Q8, T_Q5_0) => simd_call!(dot_q5_0_many(rb, y8, nb32, out)),
                (Act::Q8, T_Q4_0) => simd_call!(dot_q4_0_many(rb, y8, nb32, out)),
                (Act::Q8, T_IQ4_NL) => simd_call!(dot_iq4_nl_many(rb, y8, nb32, out)),
                (Act::Q8K, T_Q6_K) => simd_call!(dot_q6_k_many(rb, y8k, nb256, out)),
                _ => return false,
            }
        }
        return true;
    }
    false
}

/// float dot product (attention, float weights)
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        return unsafe { crate::simd::simd_call!(dot_f32(a, b)) };
    }
    quant::dot_f32(a, b)
}

/// y += w · x
#[inline]
pub fn axpy(y: &mut [f32], w: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        return unsafe { crate::simd::simd_call!(axpy(y, w, x)) };
    }
    for (o, v) in y.iter_mut().zip(x) {
        *o += w * v;
    }
}

#[inline(always)]
fn prefetch_row(p: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // ask for the bytes 2 KB ahead: with compute between the loads the hardware
        // prefetcher alone leaves one core well below the memory bandwidth
        let base = p.as_ptr().wrapping_add(2048);
        let mut c = 0;
        while c < p.len() {
            // SAFETY: prefetch never faults, even past the end of the mapping
            unsafe { crate::simd::avx2::prefetch(base.wrapping_add(c)) };
            c += 64;
        }
    }
}

/// I2_S with AVX2: rows r0..r0+nr in groups of 8, one kernel call per group
/// (simd::dot_i2s_codes_x8); put(i, v) gets row r0+i's value without the tensor's scale, as
/// dot_row gives it. Returns how many rows were done (a multiple of 8; 0 for other types or CPUs)
#[inline]
pub fn i2s_groups(t: &Tensor, kind: Act, a: &QAct, r0: usize, nr: usize, mut put: impl FnMut(usize, f32)) -> usize {
    #[cfg(target_arch = "x86_64")]
    if kind == Act::I8 && crate::simd::avx2() {
        let cols = t.cols();
        let stride = cols / 4;
        // prefetch the same rows at least 8 KB (one or more groups) ahead
        let pf = 8 * stride * 8192usize.div_ceil(8 * stride);
        let mut i = 0;
        while i + 8 <= nr {
            let w = &t.data[(r0 + i) * stride..(r0 + i + 8) * stride];
            // SAFETY: AVX2 checked above; w holds 8 whole rows and a.i8 one whole input
            let c = unsafe { crate::simd::simd_call!(dot_i2s_codes_x8(w, stride, &a.i8, cols / 128, pf)) };
            for (k, v) in c.into_iter().enumerate() {
                put(i + k, i2s_finish(v, a.i8s, a.i8sum));
            }
            i += 8;
        }
        return i;
    }
    0
}

/// i2s_groups for several inputs (prompt batches, checking guesses): rows r0..r0+nr in groups of
/// 4, each weight block unpacked once for up to 4 inputs (simd::dot_i2s_codes_x4_many);
/// put(input, i, v) as in i2s_groups. The same values as dot_row input by input. Returns how many
/// rows were done (a multiple of 4; 0 for other types or CPUs)
pub fn i2s_groups_many(t: &Tensor, kind: Act, acts: &[QAct], r0: usize, nr: usize, mut put: impl FnMut(usize, usize, f32)) -> usize {
    #[cfg(target_arch = "x86_64")]
    if kind == Act::I8 && crate::simd::avx2() {
        let cols = t.cols();
        let stride = cols / 4;
        let pf = 4 * stride * 8192usize.div_ceil(4 * stride);
        let n4 = nr / 4 * 4;
        let mut o = [[0i32; 4]; 4];
        for g in (0..n4).step_by(4) {
            // the 4 rows come from memory once and stay in L1 for every chunk of inputs
            let w = &t.data[(r0 + g) * stride..(r0 + g + 4) * stride];
            for (c, ch) in acts.chunks(4).enumerate() {
                let ys: [&[i8]; 4] = std::array::from_fn(|i| ch.get(i).map_or(&[][..], |a| &a.i8[..]));
                // SAFETY: AVX2 checked above; w holds 4 whole rows and every input a whole row
                unsafe { crate::simd::simd_call!(dot_i2s_codes_x4_many(w, stride, &ys[..ch.len()], cols / 128, pf, &mut o[..ch.len()])) };
                for (i, a) in ch.iter().enumerate() {
                    for (k, &v) in o[i].iter().enumerate() {
                        put(4 * c + i, g + k, i2s_finish(v, a.i8s, a.i8sum));
                    }
                }
            }
        }
        return n4;
    }
    0
}

/// rows per unit of work: about 8 units per thread, a multiple of 8 (the repacked row groups)
fn unit_rows(rows: usize) -> usize {
    let nt = crate::pool::threads().max(rayon::current_num_threads()).max(1);
    (rows / (nt * 8)).clamp(16, 256).next_multiple_of(8)
}

/// out = W · x  (rows of W in parallel)
pub fn matvec(t: &Tensor, x: &[f32], out: &mut [f32]) -> Result<(), String> {
    matvec_many(x, 0, 1, &mut [(t, out, 0)])
}

/// out_i = W_i · x for matrices that read the same x (Q/K/V, FFN gate/up), in one parallel loop:
/// x is quantized once, the threads start once instead of once per matrix, and the small
/// matrices (K/V) share the threads with the big one. Every row goes through the same kernel
/// as on its own, so the results are the same.
pub fn matvec_multi(x: &[f32], mats: &mut [(&Tensor, &mut [f32])]) -> Result<(), String> {
    let mut m: Vec<(&Tensor, &mut [f32], usize)> = mats.iter_mut().map(|(t, o)| (*t, &mut **o, 0)).collect();
    matvec_many(x, 0, 1, &mut m)
}

/// matvec_multi for nb inputs at once (up to batch::FEW: the guesses of speculative decoding):
/// out_i[b·ld_i ..] = W_i · x[b·ldx ..] for b < nb, where (W_i, out_i, ld_i) are the mats.
/// Every weight row is read from memory once, and each of its blocks is unpacked once for up to
/// 4 inputs (simd.rs `*_many`; other types go input by input through dot_row). The per-input
/// sums are those of the single-input kernels, so the results are those of nb separate matvecs.
pub fn matvec_many(x: &[f32], ldx: usize, nb: usize, mats: &mut [(&Tensor, &mut [f32], usize)]) -> Result<(), String> {
    use crate::pool::SyncPtr;
    struct Part<'a> {
        t: &'a Tensor,
        out: SyncPtr<f32>,
        ld: usize, // distance between the outputs of two inputs
        rows: usize,
        unit: usize,  // rows per unit
        first: usize, // index of this matrix's first unit
    }
    let cols = mats.first().map(|m| m.0.cols()).unwrap_or(0);
    assert!(nb >= 1 && nb <= crate::batch::FEW && x.len() >= (nb - 1) * ldx + cols);
    let xs = |b: usize| &x[b * ldx..b * ldx + cols];
    let mut parts: Vec<Part> = Vec::with_capacity(mats.len());
    let mut acts: Vec<QAct> = (0..nb).map(|_| QAct::default()).collect();
    let mut q4k = false;
    let mut n_units = 0;
    for (t, out, ld) in mats.iter_mut() {
        let (t, ld): (&Tensor, usize) = (*t, *ld);
        let rows = t.rows();
        if t.cols() != cols {
            return Err(format!("matvec: {} has {} columns, not {cols}", t.name, t.cols()));
        }
        assert!(out.len() >= (nb - 1) * ld + rows);
        // weights in VRAM are multiplied there — any failure turns the GPU off and continues on the CPU
        if let Some(m) = &t.gpu {
            if crate::gpu::ready() {
                match (0..nb).try_for_each(|b| crate::gpu::matvec(m, t.typ, xs(b), &mut out[b * ld..b * ld + rows])) {
                    Ok(()) => continue,
                    Err(e) => {
                        eprintln!("[gpu] matvec failed on {}: {e} - falling back to CPU", t.name);
                        crate::gpu::disable();
                    }
                }
            }
        }
        let kind = match &t.rp {
            Some(Repacked::Q4K(_)) => {
                q4k = true;
                Act::Q8K
            }
            Some(Repacked::Q40(_)) => Act::Q8,
            Some(Repacked::Q6K(_)) => Act::Q8K,
            None => act_kind(t.typ, cols),
        };
        for (b, a) in acts.iter_mut().enumerate() {
            a.add(kind, xs(b));
        }
        let unit = unit_rows(rows);
        parts.push(Part { t, out: SyncPtr::new(out), ld, rows, unit, first: n_units });
        n_units += rows.div_ceil(unit);
    }
    if parts.is_empty() {
        return Ok(());
    }
    let bsp: Vec<Vec<i32>> = if q4k { acts.iter().map(|a| repack::q4kx8_bsums(&a.q8k, cols / 256)).collect() } else { Vec::new() };
    // several inputs: the kernels that unpack each weight block once for all of them
    #[cfg(target_arch = "x86_64")]
    let many = nb > 1 && crate::simd::avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let many = false;
    let (y8, y8k, bspr): (Vec<&[Q8Blk]>, Vec<&[Q8KBlk]>, Vec<&[i32]>) = if many {
        (acts.iter().map(|a| &a.q8[..]).collect(), acts.iter().map(|a| &a.q8k[..]).collect(), bsp.iter().map(|v| &v[..]).collect())
    } else {
        Default::default()
    };
    let fail = AtomicUsize::new(0); // 1 + index of a matrix with no kernel for its type
    // SAFETY (every write below): rows r0..r0+nr of every input belong to unit u alone, and the
    // asserts above keep them inside the output buffers
    let job = |u: usize| {
        let pi = parts.iter().rposition(|p| p.first <= u).unwrap();
        let p = &parts[pi];
        let r0 = (u - p.first) * p.unit;
        let nr = p.unit.min(p.rows - r0);
        let mut o8 = [[0.0f32; 8]; crate::batch::FEW];
        #[cfg(target_arch = "x86_64")]
        let put8 = |g: usize, o8: &[[f32; 8]]| {
            for (b, o) in o8.iter().enumerate() {
                unsafe { p.out.part(b * p.ld + g * 8, 8) }.copy_from_slice(o);
            }
        };
        match &p.t.rp {
            Some(Repacked::Q4K(v)) => {
                let nbk = cols / 256;
                for g in r0 / 8..(r0 + nr) / 8 {
                    let w = &v[g * nbk..(g + 1) * nbk];
                    #[cfg(target_arch = "x86_64")]
                    if many {
                        // SAFETY: AVX2 checked above; w and every input hold nbk blocks
                        unsafe { crate::simd::simd_call!(dot_q4kx8_many(w, &y8k, &bspr, &mut o8[..nb])) };
                        put8(g, &o8[..nb]);
                        continue;
                    }
                    for (b, a) in acts.iter().enumerate() {
                        repack::dot_q4kx8(w, &a.q8k, &bsp[b], unsafe { p.out.part(b * p.ld + g * 8, 8) });
                    }
                }
            }
            Some(Repacked::Q40(v)) => {
                let nbk = cols / 32;
                for g in r0 / 8..(r0 + nr) / 8 {
                    let w = &v[g * nbk..(g + 1) * nbk];
                    #[cfg(target_arch = "x86_64")]
                    if many {
                        // SAFETY: as above
                        unsafe { crate::simd::simd_call!(dot_q40x8_many(w, &y8, &mut o8[..nb])) };
                        put8(g, &o8[..nb]);
                        continue;
                    }
                    for (b, a) in acts.iter().enumerate() {
                        repack::dot_q40x8(w, &a.q8, unsafe { p.out.part(b * p.ld + g * 8, 8) });
                    }
                }
            }
            Some(Repacked::Q6K(v)) => {
                let nbk = cols / 256;
                for g in r0 / 8..(r0 + nr) / 8 {
                    let w = &v[g * nbk..(g + 1) * nbk];
                    #[cfg(target_arch = "x86_64")]
                    if many {
                        // SAFETY: as above
                        unsafe { crate::simd::simd_call!(dot_q6kx8_many(w, &y8k, &mut o8[..nb])) };
                        put8(g, &o8[..nb]);
                        continue;
                    }
                    for (b, a) in acts.iter().enumerate() {
                        repack::dot_q6kx8(w, &a.q8k, unsafe { p.out.part(b * p.ld + g * 8, 8) });
                    }
                }
            }
            None if nb == 1 => {
                // one input (token generation): the plain loop — short rows (Qwen 0.5B: 896
                // columns) feel any extra work per row
                let (t, kind, a, x) = (p.t, act_kind(p.t.typ, cols), &acts[0], xs(0));
                let stride = row_stride(t.typ, cols as u64) as usize;
                let ws = t.scale();
                let out = unsafe { p.out.part(r0, nr) };
                let done = i2s_groups(t, kind, a, r0, nr, |i, v| out[i] = v * ws);
                for (i, v) in out.iter_mut().enumerate().skip(done) {
                    let rb = &t.data[(r0 + i) * stride..(r0 + i + 1) * stride];
                    prefetch_row(rb);
                    match dot_row(t.typ, kind, rb, a, x) {
                        Some(s) => *v = s * ws,
                        None => fail.store(pi + 1, Ordering::Relaxed),
                    }
                }
            }
            None => {
                let (t, kind) = (p.t, act_kind(p.t.typ, cols));
                let stride = row_stride(t.typ, cols as u64) as usize;
                let ws = t.scale();
                let o = &mut o8[0];
                // I2_S: 4 rows × up to 4 inputs per kernel call (0 rows for the other types)
                // SAFETY: as above
                let done = i2s_groups_many(t, kind, &acts, r0, nr, |b, i, v| unsafe { p.out.set(b * p.ld + r0 + i, v * ws) });
                for r in r0 + done..r0 + nr {
                    let rb = &t.data[r * stride..(r + 1) * stride];
                    prefetch_row(rb);
                    if many && dot_row_many(t.typ, kind, rb, &y8, &y8k, &mut o[..nb]) {
                        for (b, &s) in o[..nb].iter().enumerate() {
                            unsafe { p.out.set(b * p.ld + r, s) };
                        }
                        continue;
                    }
                    for (b, a) in acts.iter().enumerate() {
                        match dot_row(t.typ, kind, rb, a, xs(b)) {
                            Some(s) => unsafe { p.out.set(b * p.ld + r, s * ws) },
                            None => fail.store(pi + 1, Ordering::Relaxed),
                        }
                    }
                }
            }
        }
    };
    crate::pool::for_each(n_units, job);
    match fail.load(Ordering::Relaxed) {
        0 => Ok(()),
        i => {
            let t = parts[i - 1].t;
            Err(format!("matvec: unsupported type {} in {}", type_name(t.typ), t.name))
        }
    }
}
