// Q4_K / Q6_K / Q4_0 weights re-arranged for single-token generation: 8 rows side by side, so one
// 32-byte load holds 4 weights of each of the 8 rows and each vector lane is one row from
// start to finish. Done at load time (FASTGGUF_REPACK=0 turns it off).
// Also the opt-in Q8_0 copy of a float output head (FASTGGUF_HEAD=q8, q8_0_copy).

use crate::quant::*;
use rayon::prelude::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4Kx8 {
    pub d: [u16; 8],              // fp16, one per row
    pub dmin: [u16; 8],
    pub sc: [[u8; 8]; 8],         // [sub-block][row] six-bit scales
    pub mn: [[[u8; 2]; 8]; 4],    // [sub-block pair][row][2] six-bit mins
    pub qs: [[[[u8; 4]; 8]; 8]; 4], // [pair j][step s][row][i]: the file's byte for value 4s+i
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q40x8 {
    pub d: [u16; 8],
    pub qs: [[[u8; 4]; 8]; 4], // [step s][row][i]
}

/// Q6_K, 8 rows: the same 210 bytes per row and block, laid out like Q4Kx8. Value v of a block is
/// its 6-bit q (0..63, the weight is d·sc·(q-32)); in pair j, step s covers values 64j+4s+i
/// (low nibble of ql, scale 4j+s/4) and 64j+32+4s+i (high nibble, scale 4j+2+s/4), i < 4.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q6Kx8 {
    pub d: [u16; 8],                // fp16, one per row
    pub sc: [[i8; 8]; 16],          // [scale of 16 values][row]
    pub ql: [[[[u8; 4]; 8]; 8]; 4], // [pair j][step s][row][i]: low 4 bits of both values
    pub qh: [[[[u8; 4]; 8]; 4]; 4], // [pair j][step pair t][row][i]: top 2 bits, step 2t in bits
                                    // 0-3 and 2t+1 in bits 4-7; per nibble: low value, high value
}

pub enum Repacked {
    Q4K(Vec<Q4Kx8>), // groups × blocks per row
    Q40(Vec<Q40x8>),
    Q6K(Vec<Q6Kx8>),
}

/// the 6-bit q of value v (0..256) of a Q6_K block (llama.cpp dequantize_row_q6_K)
fn q6_val(p: &[u8], v: usize) -> u8 {
    let (n, k, l) = (v / 128, v % 128 / 32, v % 32);
    let lo = (p[n * 64 + l + 32 * (k & 1)] >> (4 * (k >> 1))) & 0x0F;
    let hi = (p[128 + n * 32 + l] >> (2 * k)) & 3;
    lo | (hi << 4)
}

fn repack_q6k_group(src: &[u8], stride: usize, nb: usize, dst: &mut [Q6Kx8]) {
    for b in 0..nb {
        let o = &mut dst[b];
        for r in 0..8 {
            let p = &src[r * stride + b * 210..][..210];
            o.d[r] = rd_u16(p, 208);
            for k in 0..16 {
                o.sc[k][r] = p[192 + k] as i8;
            }
            for j in 0..4 {
                for s in 0..8 {
                    for i in 0..4 {
                        let (a, c) = (q6_val(p, 64 * j + 4 * s + i), q6_val(p, 64 * j + 32 + 4 * s + i));
                        o.ql[j][s][r][i] = (a & 0x0F) | ((c & 0x0F) << 4);
                        let nib = (a >> 4) | ((c >> 4) << 2);
                        o.qh[j][s / 2][r][i] |= nib << (4 * (s % 2));
                    }
                }
            }
        }
    }
}

fn repack_q4k_group(src: &[u8], stride: usize, nb: usize, dst: &mut [Q4Kx8]) {
    for b in 0..nb {
        for r in 0..8 {
            let p = &src[r * stride + b * 144..];
            let sm = unpack_scales_k4(&p[4..]);
            let o = &mut dst[b];
            o.d[r] = rd_u16(p, 0);
            o.dmin[r] = rd_u16(p, 2);
            for j in 0..8 {
                o.sc[j][r] = sm[j];
            }
            for q in 0..4 {
                o.mn[q][r] = [sm[8 + 2 * q], sm[9 + 2 * q]];
            }
            for j in 0..4 {
                for s in 0..8 {
                    o.qs[j][s][r].copy_from_slice(&p[16 + 32 * j + 4 * s..16 + 32 * j + 4 * s + 4]);
                }
            }
        }
    }
}

fn repack_q40_group(src: &[u8], stride: usize, nb: usize, dst: &mut [Q40x8]) {
    for b in 0..nb {
        for r in 0..8 {
            let p = &src[r * stride + b * 18..];
            dst[b].d[r] = rd_u16(p, 0);
            for s in 0..4 {
                dst[b].qs[s][r].copy_from_slice(&p[2 + 4 * s..6 + 4 * s]);
            }
        }
    }
}

/// re-arrange a [cols, rows] matrix if it qualifies; returns None otherwise
pub fn repack(typ: u32, data: &[u8], cols: usize, rows: usize) -> Option<Repacked> {
    if rows % 8 != 0 {
        return None;
    }
    let stride = row_stride(typ, cols as u64) as usize;
    let ng = rows / 8;
    if typ == T_Q4_K && cols % 256 == 0 {
        let nb = cols / 256;
        let zero = Q4Kx8 { d: [0; 8], dmin: [0; 8], sc: [[0; 8]; 8], mn: [[[0; 2]; 8]; 4], qs: [[[[0; 4]; 8]; 8]; 4] };
        let mut v = vec![zero; ng * nb];
        v.par_chunks_mut(nb).enumerate().for_each(|(g, dst)| repack_q4k_group(&data[g * 8 * stride..], stride, nb, dst));
        return Some(Repacked::Q4K(v));
    }
    if typ == T_Q4_0 && cols % 32 == 0 {
        let nb = cols / 32;
        let zero = Q40x8 { d: [0; 8], qs: [[[0; 4]; 8]; 4] };
        let mut v = vec![zero; ng * nb];
        v.par_chunks_mut(nb).enumerate().for_each(|(g, dst)| repack_q40_group(&data[g * 8 * stride..], stride, nb, dst));
        return Some(Repacked::Q40(v));
    }
    if typ == T_Q6_K && cols % 256 == 0 {
        let nb = cols / 256;
        let zero = Q6Kx8 { d: [0; 8], sc: [[0; 8]; 16], ql: [[[[0; 4]; 8]; 8]; 4], qh: [[[[0; 4]; 8]; 4]; 4] };
        let mut v = vec![zero; ng * nb];
        v.par_chunks_mut(nb).enumerate().for_each(|(g, dst)| repack_q6k_group(&data[g * 8 * stride..], stride, nb, dst));
        return Some(Repacked::Q6K(v));
    }
    None
}

/// a float matrix (F32 / F16 / BF16, [cols, rows]) as Q8_0 rows; None for other types or a row
/// length that is not a multiple of 32
pub fn to_q8_0(typ: u32, data: &[u8], cols: usize, rows: usize) -> Option<Vec<u8>> {
    if !matches!(typ, T_F32 | T_F16 | T_BF16) || cols % 32 != 0 || cols == 0 {
        return None;
    }
    let (src, dst) = (row_stride(typ, cols as u64) as usize, cols / 32 * 34);
    let mut out = vec![0u8; rows * dst];
    out.par_chunks_mut(dst).enumerate().for_each_init(
        || vec![0.0f32; cols],
        |x, (r, o)| {
            dequantize_row(typ, &data[r * src..(r + 1) * src], x);
            quantize_row_q8_0(x, o);
        },
    );
    Some(out)
}

/// FASTGGUF_HEAD=q8: a float output head (often the tied token_embd) as a Q8_0 tensor of its own,
/// so generation reads ~8.5 bits per weight instead of 16 (F16) and matvec / batch::matmul use the
/// Q8_0 kernels. The embedding lookup keeps the file's tensor. The bytes stay for the life of the
/// program, like the file's mmap (gguf.rs)
pub fn q8_0_copy(t: &crate::gguf::Tensor) -> Option<crate::gguf::Tensor> {
    if t.n_dims != 2 {
        return None;
    }
    let data: &'static [u8] = Box::leak(to_q8_0(t.typ, t.data, t.cols(), t.rows())?.into_boxed_slice());
    Some(crate::gguf::Tensor {
        name: format!("{} (Q8_0 copy)", t.name),
        typ: T_Q8_0,
        n_dims: 2,
        ne: t.ne,
        data,
        nbytes: data.len() as u64,
        rp: None,
        gpu: None,
    })
}

impl Repacked {
    pub fn bytes(&self) -> usize {
        match self {
            Repacked::Q4K(v) => v.len() * std::mem::size_of::<Q4Kx8>(),
            Repacked::Q40(v) => v.len() * std::mem::size_of::<Q40x8>(),
            Repacked::Q6K(v) => v.len() * std::mem::size_of::<Q6Kx8>(),
        }
    }
}

/// out[0..8] = dot(row r, y) for the 8 rows of one Q6_K group (portable version)
pub fn dot_q6kx8(blocks: &[Q6Kx8], y: &[Q8KBlk], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        return unsafe { crate::simd::simd_call!(dot_q6kx8(blocks, y, out)) };
    }
    let mut acc = [0.0f32; 8];
    for (b, bl) in blocks.iter().enumerate() {
        let yb = &y[b];
        for r in 0..8 {
            let mut sumi = 0i32;
            for j in 0..4 {
                for g in 0..2 {
                    // sub-blocks 4j+g (low nibbles) and 4j+2+g (high), with the -32 offset
                    let (sl, sh) = (4 * j + g, 4 * j + 2 + g);
                    let mut lo = -32 * yb.bsums[sl] as i32;
                    let mut hi = -32 * yb.bsums[sh] as i32;
                    for s in 4 * g..4 * g + 4 {
                        for i in 0..4 {
                            let v = bl.ql[j][s][r][i];
                            let h = bl.qh[j][s / 2][r][i] >> (4 * (s % 2));
                            let a = (v & 0x0F) | ((h & 3) << 4);
                            let c = (v >> 4) | ((h & 0x0C) << 2);
                            lo += a as i32 * yb.qs[64 * j + 4 * s + i] as i32;
                            hi += c as i32 * yb.qs[64 * j + 32 + 4 * s + i] as i32;
                        }
                    }
                    sumi += lo * bl.sc[sl][r] as i32 + hi * bl.sc[sh][r] as i32;
                }
            }
            acc[r] += fp16(bl.d[r]) * yb.d * sumi as f32;
        }
    }
    out[..8].copy_from_slice(&acc);
}

/// activation sums per 32 values for the Q4_K min term, two per int32 (low/high 16 bits)
pub fn q4kx8_bsums(y: &[Q8KBlk], nb: usize) -> Vec<i32> {
    let mut bsp = vec![0i32; nb * 4];
    for b in 0..nb {
        for p in 0..4 {
            let s0 = y[b].bsums[4 * p] as i32 + y[b].bsums[4 * p + 1] as i32;
            let s1 = y[b].bsums[4 * p + 2] as i32 + y[b].bsums[4 * p + 3] as i32;
            bsp[4 * b + p] = (((s1 as u16 as u32) << 16) | (s0 as u16 as u32)) as i32;
        }
    }
    bsp
}

/// out[0..8] = dot(row r, y) for the 8 rows of one Q4_K group (portable version)
pub fn dot_q4kx8(blocks: &[Q4Kx8], y: &[Q8KBlk], bsp: &[i32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        return unsafe { crate::simd::simd_call!(dot_q4kx8(blocks, y, bsp, out)) };
    }
    let mut acc = [0.0f32; 8];
    for (b, bl) in blocks.iter().enumerate() {
        for r in 0..8 {
            let (mut sumi, mut mi) = (0i32, 0i32);
            for j in 0..4 {
                let (mut lo, mut hi) = (0i32, 0i32);
                for s in 0..8 {
                    for i in 0..4 {
                        let v = bl.qs[j][s][r][i];
                        lo += (v & 0x0F) as i32 * y[b].qs[64 * j + 4 * s + i] as i32;
                        hi += (v >> 4) as i32 * y[b].qs[64 * j + 32 + 4 * s + i] as i32;
                    }
                }
                sumi += lo * bl.sc[2 * j][r] as i32 + hi * bl.sc[2 * j + 1][r] as i32;
            }
            for p in 0..4 {
                let w = bsp[4 * b + p] as u32;
                mi += bl.mn[p][r][0] as i32 * (w & 0xFFFF) as u16 as i16 as i32
                    + bl.mn[p][r][1] as i32 * (w >> 16) as u16 as i16 as i32;
            }
            acc[r] += fp16(bl.d[r]) * y[b].d * sumi as f32 - fp16(bl.dmin[r]) * y[b].d * mi as f32;
        }
    }
    out[..8].copy_from_slice(&acc);
}

/// out[0..8] for one Q4_0 group (portable version)
pub fn dot_q40x8(blocks: &[Q40x8], y: &[Q8Blk], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        return unsafe { crate::simd::simd_call!(dot_q40x8(blocks, y, out)) };
    }
    let mut acc = [0.0f32; 8];
    for (b, bl) in blocks.iter().enumerate() {
        for r in 0..8 {
            let mut si = 0i32;
            for s in 0..4 {
                for i in 0..4 {
                    let v = bl.qs[s][r][i];
                    si += ((v & 0x0F) as i32 - 8) * y[b].qs[4 * s + i] as i32
                        + ((v >> 4) as i32 - 8) * y[b].qs[16 + 4 * s + i] as i32;
                }
            }
            acc[r] += fp16(bl.d[r]) * y[b].d * si as f32;
        }
    }
    out[..8].copy_from_slice(&acc);
}
