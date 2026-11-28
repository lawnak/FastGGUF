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
}

pub fn act_kind(typ: u32, cols: usize) -> Act {
    match typ {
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
            _ => {}
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// dot(W row, x) — None for a type without a kernel or dequantizer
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

/// rows per unit of work: about 8 units per thread, a multiple of 8 (the repacked row groups)
fn unit_rows(rows: usize) -> usize {
    let nt = crate::pool::threads().max(rayon::current_num_threads()).max(1);
    (rows / (nt * 8)).clamp(16, 256).next_multiple_of(8)
}

/// out = W · x  (rows of W in parallel)
pub fn matvec(t: &Tensor, x: &[f32], out: &mut [f32]) -> Result<(), String> {
    matvec_multi(x, &mut [(t, out)])
}

/// out_i = W_i · x for matrices that read the same x (Q/K/V, FFN gate/up), in one parallel loop:
/// x is quantized once, the threads start once instead of once per matrix, and the small
/// matrices (K/V) share the threads with the big one. Every row goes through the same kernel
/// as on its own, so the results are the same.
pub fn matvec_multi(x: &[f32], mats: &mut [(&Tensor, &mut [f32])]) -> Result<(), String> {
    struct Part<'a> {
        t: &'a Tensor,
        out: crate::pool::SyncPtr<f32>,
        rows: usize,
        unit: usize,  // rows per unit
        first: usize, // index of this matrix's first unit
    }
    let cols = mats.first().map(|m| m.0.cols()).unwrap_or(0);
    let x = &x[..cols];
    let mut parts: Vec<Part> = Vec::with_capacity(mats.len());
    let mut a = QAct::default();
    let mut q4k = false;
    let mut n_units = 0;
    for (t, out) in mats.iter_mut() {
        let rows = t.rows();
        let out = &mut out[..rows];
        if t.cols() != cols {
            return Err(format!("matvec: {} has {} columns, not {cols}", t.name, t.cols()));
        }
        // weights in VRAM are multiplied there — any failure turns the GPU off and continues on the CPU
        if let Some(m) = &t.gpu {
            if crate::gpu::ready() {
                match crate::gpu::matvec(m, t.typ, x, out) {
                    Ok(()) => continue,
                    Err(e) => {
                        eprintln!("[gpu] matvec failed on {}: {e} - falling back to CPU", t.name);
                        crate::gpu::disable();
                    }
                }
            }
        }
        match &t.rp {
            Some(Repacked::Q4K(_)) => {
                a.add(Act::Q8K, x);
                q4k = true;
            }
            Some(Repacked::Q40(_)) => a.add(Act::Q8, x),
            None => a.add(act_kind(t.typ, cols), x),
        }
        let unit = unit_rows(rows);
        parts.push(Part { t, out: crate::pool::SyncPtr::new(out), rows, unit, first: n_units });
        n_units += rows.div_ceil(unit);
    }
    if parts.is_empty() {
        return Ok(());
    }
    let bsp = if q4k { repack::q4kx8_bsums(&a.q8k, cols / 256) } else { Vec::new() };
    let fail = AtomicUsize::new(0); // 1 + index of a matrix with no kernel for its type
    let job = |u: usize| {
        let pi = parts.iter().rposition(|p| p.first <= u).unwrap();
        let p = &parts[pi];
        let r0 = (u - p.first) * p.unit;
        let nr = p.unit.min(p.rows - r0);
        // SAFETY: rows r0..r0+nr of this matrix belong to unit u alone
        let o = unsafe { p.out.part(r0, nr) };
        match &p.t.rp {
            Some(Repacked::Q4K(v)) => {
                let nb = cols / 256;
                for (gi, og) in o.chunks_exact_mut(8).enumerate() {
                    let g = r0 / 8 + gi;
                    repack::dot_q4kx8(&v[g * nb..(g + 1) * nb], &a.q8k, &bsp, og);
                }
            }
            Some(Repacked::Q40(v)) => {
                let nb = cols / 32;
                for (gi, og) in o.chunks_exact_mut(8).enumerate() {
                    let g = r0 / 8 + gi;
                    repack::dot_q40x8(&v[g * nb..(g + 1) * nb], &a.q8, og);
                }
            }
            None => {
                let (t, kind) = (p.t, act_kind(p.t.typ, cols));
                let stride = row_stride(t.typ, cols as u64) as usize;
                for (i, v) in o.iter_mut().enumerate() {
                    let r = r0 + i;
                    let rb = &t.data[r * stride..(r + 1) * stride];
                    prefetch_row(rb);
                    match dot_row(t.typ, kind, rb, &a, x) {
                        Some(s) => *v = s,
                        None => fail.store(pi + 1, Ordering::Relaxed),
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
