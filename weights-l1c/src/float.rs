// SPDX-License-Identifier: GPL-3.0-only
// Context mixing for single bits, and the model of the scales and vectors.
use super::model::{norm, past, absorb, after, axpy, dot, first, identity, soften, sqrt, squash, squash4, ln4, stretch, stretch4};
use super::simd::*;
use core::ptr::null_mut;
use super::{Dec, Tensor, BOARD, CELLS, MIX};

/// Logistic mixing of four given inputs and four adaptive contexts: a cell of CELLS
/// holds a probability less a half and the number of its observations.
/// The contexts are hashes in CX, the weight sets are in MIX.
#[inline(never)]
pub unsafe extern "C" fn mix(dec: &mut Dec, given: v128, set: usize, truth: u32) -> u32 {
    let x = X.as_mut_ptr();
    v128_store(x as *mut v128, given);
    each!(j, 0, 4, {
        let at = CELLS.add(j << 19 | (CX[j].wrapping_mul(0xf4c43) >> 13) as usize);
        AT[j] = at;
        let n = (*at)[1];
        *x.add(4 + j) = stretch((*at)[0] * 0.999 + 0.5) * n / (n + 1.0);
    });
    let w = MIX.add(set * 8);
    let w2 = MIX.add((64 + (CX[0] & 0x7fff) as usize) * 8);
    let p = squash(dot(w, x, 8) + dot(w2, x, 8));
    let bit = dec.code(p, truth);
    #[cfg(feature = "quick")]
    {
        let cost = super::model::ln(if bit == 1 { p } else { 1.0 - p }) * 0.18033689;
        super::STAT[set] -= cost;
        super::STAT[64 + super::ID] -= cost;
    }
    axpy(w, x, (bit as f32 - p) / 250.0, 8);
    axpy(w2, x, (bit as f32 - p) / 250.0, 8);
    each!(j, 0, 4, {
        let c = AT[j];
        let [q, n] = *c;
        *c = [q + (bit as f32 - 0.5 - q) / (n + 1.05), n + 1.0 - n / 20.0];
    });
    bit
}
static mut X: [f32; 8] = [0.0; 8];
static mut AT: [*mut [f32; 2]; 4] = [null_mut(); 4];
pub static mut CX: [u32; 4] = [0; 4];

const D: usize = 20; // regression: a constant, D - 3 columns, the value above, the target
const LEN: usize = 1024;
/// By use (0 log width, 1 centre): the regression's vector and result.
static mut F: [[f32; D]; 2] = [[0.0; D]; 2];
static mut OUT: [f32; 2] = [0.0; 2];
static mut MEAN: [f32; N] = [0.0; N];
/// Component n of a vector of m from the ones before it: ridge regression, U' D U, see model.rs.
#[inline(never)]
unsafe fn infer(u: *const f32, x: *const f32, n: usize, m: usize) -> *mut f32 {
    let mean = first(&raw mut MEAN);
    mean.write_bytes(0, N);
    each!(j, 0, n, {
        after(mean, u, j, *x.add(j), m);
    });
    mean.add(n)
}

/// Columns in use of each part of the board: logarithms of what was decoded, one
/// column of LEN rows per vector, by length.
static mut USED: [usize; 8] = [0; 8];

/// Room for n columns; returns the first one behind them.
#[inline(never)]
unsafe fn columns(len: usize, n: usize) -> *mut f32 {
    let part = len >> 8;
    let top = USED.as_mut_ptr().add(part);
    *top += n;
    BOARD.add((part * 1500 + D + *top) * LEN)
}
/// The last weight tensor with rows of up to 192, whose rows tell something about the values that follow.
static mut SRC: *const Tensor = null_mut();
/// A row of SRC scaled to unit mean square, and what the regressions missed there.
const N: usize = 196;
static mut ROW: [f32; N] = [0.0; N];
/// The sum of the rows, scaled.
static mut DIR: [f32; N] = [0.0; N];
#[inline(never)]
unsafe fn load(row: usize) {
    let g = first(&raw mut ROW);
    g.write_bytes(0, N);
    let t = &*SRC;
    if row < t.rows {
        each!(c, 0, t.cols, {
            *g.add(c) = *t.data.add(row * t.cols + c) as i8 as f32;
        });
        norm(g);
    }
}
/// By tap: ridge from the first 193 to the last.
static mut LIKE: [[f32; N * N]; 4] = [[0.0; N * N]; 4];
/// Adds columns that describe the rows of a weight tensor.
pub unsafe fn describe(t: &Tensor) {
    if t.cols < 193 {
        SRC = t;
    }
    let mut at = columns(t.rows, 4);
    let n = t.cols as f32;
    let mut p = t.data as *const i8;
    each!(_n, 0, t.rows, {
        let mut s = i32x4_splat(0);
        each!(_n, 0, t.cols, {
            let v = (*p as i32).abs();
            s = i32x4_add(s, i32x4(v * v, v & 4, v & 1, v & 2));
            p = p.add(1);
        });
        s = ln4(f32x4_add(f32x4_div(f32x4_convert_i32x4(s), f32x4_splat(n)), f32x4_splat(0.02)));
        v128_store(X.as_mut_ptr() as *mut v128, s);
        each!(j, 0, 4, {
            *at.sub(j * LEN + LEN) = X[j];
        });
        at = at.add(1);
    });
}
/// Lower end of the values with these 15 upper bits: a float or a logarithm.
#[inline(never)]
fn place(v: u32, wide: bool) -> f32 {
    if wide {
        f32::from_bits(v.min(0x7f7f) << 16)
    } else {
        (v as f32 - 0.5) / 128.0 - 120.0
    }
}
/// Upper halves of floats, 16 bits from the top. Every bit splits an interval of
/// values in two; logistic distributions around the predicted centre give its odds.
pub unsafe fn floats(dec: &mut Dec, t: &Tensor, wide: bool, id: usize, _truth: *const u8) {
    // one column of the board, or one for each of four taps
    let conv = t.cols == 4;
    let (taps, len, skip, step) = if conv { (4, t.rows, 1, 4) } else { (t.rows, t.cols, t.cols, 1) };
    // vectors along the residual axis keep to themselves: the signed values of those before give the centre
    let axis = wide && id > 42;
    let base = columns(if axis { (id & 24) * 32 } else { len }, taps);
    let dir = first(&raw mut DIR);
    let mut x0 = 0f32; // where in 0..1 the last one of the rows in sorted order was
    each!(tap, 0, taps, {
        each!(r, 0, len, {
            let row = r + *t.ord.add(r) as usize;
            let cell = base.sub((taps - tap) * LEN).add(row);
            let key = id * 4 + tap;
            let cov = BOARD.add(7400 * LEN + key * 2 * D * D);
            let like = first(&raw mut LIKE[tap]);
            if r == 0 {
                // the tensors before count less; units with like rows are another matter in each
                identity(like, N, 1500.0);
            }
            for q in 0..2 {
                if r == 0 {
                    soften(cov.add(q * D * D), D, 0.3, 14.0);
                }
                // the board's columns; for the centre of a vector the taps before
                let near = q == 1 && wide;
                let mut from = if near { cell.add(1000 * LEN) } else { cell };
                let f = F[q].as_mut_ptr();
                *f = 3.0;
                *f.add(D - 2) = *cell.sub(1);
                each!(j, 1, D - 2, {
                    from = from.sub(LEN);
                    *f.add(j) = if near && conv && j > 3 { 0.0 } else { *from };
                });
                OUT[q] = *infer(cov.add(q * D * D), f, D - 1, D);
            }
            // units with like rows
            let g = first(&raw mut ROW);
            if r == 0 {
                dir.write_bytes(0, N);
                each!(i, 0, len, {
                    load(i);
                    axpy(dir, g, 0.006, 192);
                });
            }
            load(row);
            *g.add(192) = dot(g, dir, 192);
            *g.add(193) = 14.0;
            let guess = infer(like, g, 194, N);
            let lw = OUT[0];
            let s = squash(lw + *guess);
            let sd = s / (1.0 - s);
            let m = OUT[1] + *guess.add(1) * sd;
            let at = t.data.add(((row * step + tap * skip) * 2 + wide as usize) << wide as usize) as *mut u16;
            #[cfg(feature = "enc")]
            let real = *(_truth.add(at as usize - t.data as usize) as *const u16) as u32;
            #[cfg(not(feature = "enc"))]
            let real = 0;
            // a row's place in the order says most about the lower byte of its first tap
            let mut low = 0;
            let ranked = t.code & 0x20 != 0 && tap == 0;
            if ranked {
                if r % 64 == 0 {
                    x0 = 0.0;
                }
                low = (x0 * 32.0) as u32;
                loop {
                    let end = (low + 1) as f32 / 32.0;
                    let stop = dec.code(1.0 - past(end, x0, 64 - (r % 64) as i32), (real >> 3 & 31 == low) as u32) != 0;
                    x0 = if stop { (x0 + end) / 2.0 } else { end };
                    if stop {
                        break;
                    }
                    low += 1;
                }
            }
            let mut node = 1u32;
            let mut centre = m;
            for j in (0..16).rev() {
                let place = |v: u32| place(v, wide) - centre;
                let lo = (node << (j + 1)) & 0x7fff;
                let mid = if j == 15 { -m } else { place(lo + (1 << j)) };
                // mass on both sides of the middle, from the tail that keeps precision
                let k = f32x4_div(f32x4(2.86, 1.4, 0.55, 0.3), f32x4_splat(if mid > 0.0 { -sd } else { sd }));
                let z = |v: f32| f32x4_mul(f32x4_splat(v), k);
                let x = if j == 15 {
                    z(if wide { -mid.abs() } else { 0.0 })
                } else {
                    let half = squash4(z(mid));
                    let mass = |v: f32| f32x4_add(f32x4_abs(f32x4_sub(squash4(z(v)), half)), f32x4_splat(1e-9));
                    let (a, b) = (mass(place(lo)), mass(place(lo + (2 << j))));
                    // kept away from 0 and 1
                    let r = f32x4_div(b, f32x4_add(a, b));
                    stretch4(f32x4_add(f32x4_mul(r, f32x4_splat(0.999)), f32x4_splat(0.0005)))
                };
                let key = key as u32 | node << 9;
                CX = [key, node, j << 25 | key & 511, (*(cell.add(999 * LEN) as *const u32) & 0xff000000) | key]; // sign and exponent in the column before
                let bit = if ranked && j < 8 && j > 2 { low >> j - 3 & 1 } else { mix(dec, x, 16 << wide as usize | j as usize, real >> j & 1) };
                node = node * 2 + bit;
                if wide && node == 3 {
                    centre = -m;
                }
            }
            *at = node as u16;
            let lg = place(node & 0x3fff | 0x3800, false) + 0.00390625; // x / 128 - 120
            *cell = lg;
            *cell.add(1000 * LEN) = f32::from_bits(node << 16);
            let e = if wide { f32::from_bits(node << 16) } else { lg } - m;
            let e2 = e * e / (sd * sd);
            let rob = 11.0 / (10.0 + e2);
            let z = (rob * e2 - 1.0) * 0.75;
            *g.add(194) = z + *guess;
            *g.add(195) = e / sd * rob + *guess.add(1);
            each!(q, 0, 2, {
                let f = F[q].as_mut_ptr();
                *f.add(D - 1) = if q == 0 { lw + z } else { e + m };
                if q == 1 {
                    axpy(f, f, sqrt(rob / (sd * sd + 3e-5)) - 1.0, D);
                }
                absorb(cov.add(q * D * D), f, D);
            });
            absorb(like, g, N);
        });
    });
}
