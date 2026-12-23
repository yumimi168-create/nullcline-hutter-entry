// SPDX-License-Identifier: GPL-3.0-only
// Model of the magnitudes and signs of stream A, from lab-net and lab-sign, and the
// arithmetic all models share. Only + - * / and sqrt on
// f32, so every engine computes the same bits.
use super::{fill, zeroed, Dec, Tensor};
use super::net::*;
use super::simd::*;

pub fn all(x: f32) -> v128 {
    f32x4_splat(x)
}
/// a + b * c
fn fma(a: v128, b: v128, c: v128) -> v128 {
    f32x4_add(a, f32x4_mul(b, c))
}
#[inline(never)]
pub extern "C" fn ln4(x: v128) -> v128 {
    // x = m * 2^e with m from .7 to 1.41
    let k = i32x4_shr(i32x4_sub(x, i32x4_splat(0x3f3504f3)), 23);
    let m = i32x4_sub(x, i32x4_shl(k, 23));
    let e = f32x4_convert_i32x4(k);
    let one = all(1.0);
    let t = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
    let t2 = f32x4_mul(t, t);
    let s = fma(one, t2, fma(all(0.33333334), t2, all(0.21)));
    fma(f32x4_mul(e, all(0.6931472)), f32x4_add(t, t), s)
}
/// 1 / (1 + exp(-x))
#[inline(never)]
pub extern "C" fn squash4(x: v128) -> v128 {
    // exp(-x) = (1 - x / 1024) ^ 1024, 0 above
    let one = all(1.0);
    let mut y = f32x4_max(fma(one, x, all(-1.0 / 1024.0)), all(0.0));
    each!(_n, 0, 10, {
        y = f32x4_mul(y, y);
    });
    f32x4_div(one, f32x4_add(one, y))
}
#[inline(never)]
pub extern "C" fn stretch4(p: v128) -> v128 {
    ln4(f32x4_div(p, f32x4_sub(all(1.0), p)))
}
#[inline(never)]
pub fn ln(x: f32) -> f32 {
    f32x4_extract_lane::<0>(ln4(all(x)))
}
#[inline(never)]
pub fn squash(x: f32) -> f32 {
    f32x4_extract_lane::<0>(squash4(all(x)))
}
#[inline(never)]
pub fn stretch(p: f32) -> f32 {
    f32x4_extract_lane::<0>(stretch4(all(p)))
}
pub fn sqrt(x: f32) -> f32 {
    f32x4_extract_lane::<0>(f32x4_sqrt(all(x)))
}
/// d[i] += f * s[i]; n is rounded up to a multiple of 4.
#[inline(never)]
pub unsafe fn axpy(d: *mut f32, s: *const f32, f: f32, n: usize) {
    let f = f32x4_splat(f);
    let mut i = 0;
    while i < n {
        let q = d.add(i) as *mut v128;
        v128_store(q, f32x4_add(v128_load(q), f32x4_mul(v128_load(s.add(i) as *const v128), f)));
        i += 4;
    }
}

/// s += z z'.
#[inline(never)]
pub unsafe fn outer(s: *mut f32, z: *const f32, d: usize) {
    each!(a, 0, d, {
        axpy(s.add(a * d), z, *z.add(a), d);
    });
}

/// Starts S = lam I = U' D U, kept as U with D on its diagonal.
#[inline(never)]
pub unsafe fn identity(u: *mut f32, d: usize, lam: f32) {
    fill(u, d * d, 0.0);
    each!(j, 0, d, {
        *u.add(j * d + j) = lam;
    });
}

/// S counts for less from here on.
#[inline(never)]
pub unsafe fn soften(u: *mut f32, d: usize, keep: f32, add: f32) {
    each!(j, 0, d, {
        let q = u.add(j * d + j);
        *q = *q * keep + add;
    });
}

/// S += z z' in that form; z is lost.
#[inline(never)]
pub unsafe fn absorb(u: *mut f32, z: *mut f32, d: usize) {
    let mut a = 1f32;
    each!(j, 0, d, {
        let row = u.add(j * d);
        let from = (j + 1) & !3;
        let (p, dj) = (*z.add(j), *row.add(j));
        let new = dj + a * p * p;
        // z -= p row; row += p a / new z
        let (f, g) = (all(p), all(p * a / new));
        let mut i = from;
        while i < d {
            let (zi, ri) = (z.add(i) as *mut v128, row.add(i) as *mut v128);
            let r = v128_load(ri);
            let y = f32x4_sub(v128_load(zi), f32x4_mul(r, f));
            v128_store(zi, y);
            v128_store(ri, fma(r, y, g));
            i += 4;
        }
        a *= dj / new;
        *row.add(j) = new;
    });
}

/// Scales a vector to unit mean square.
#[inline(never)]
pub unsafe fn norm(x: *mut f32) {
    axpy(x, x, sqrt(192.0 / (dot(x, x, D) + 0.001)) - 1.0, D);
}
/// Component j turned out to be v: moves the predictions of the later ones.
pub unsafe fn after(p: *mut f32, l: *const f32, j: usize, v: f32, m: usize) {
    let from = j & !3;
    axpy(p.add(from), l.add(j * m + from), v - *p.add(j), m - from);
}

const F: usize = 8; // inputs of the sign
const IDS: usize = 40;

#[inline(never)]
fn hsum(d: v128) -> f32 {
    f32x4_extract_lane::<0>(d) + f32x4_extract_lane::<1>(d) + f32x4_extract_lane::<2>(d) + f32x4_extract_lane::<3>(d)
}

/// Sum of w[i] x[i]; n is rounded up to a multiple of 4.
pub unsafe fn dot(w: *const f32, x: *const f32, n: usize) -> f32 {
    let mut d = all(0.0);
    let mut i = 0;
    while i < n {
        d = fma(d, v128_load(w.add(i) as *const v128), v128_load(x.add(i) as *const v128));
        i += 4;
    }
    hsum(d)
}

const D: usize = 192; // residual components
const K: usize = 16; // inputs of the regression

/// Inverts a symmetric positive matrix of n x n in place (Gauss-Jordan).
#[inline(never)]
pub unsafe fn inverse(c: *mut f32, n: usize) {
    each!(i, 0, n, {
        let r = c.add(i * n);
        let d = 1.0 / *r.add(i);
        *r.add(i) = 1.0;
        axpy(r, r, d - 1.0, n);
        each!(k, 0, n, {
            if k != i {
                let q = c.add(k * n);
                let f = *q.add(i);
                *q.add(i) = 0.0;
                axpy(q, r, -f, n);
            }
        });
    });
}

const CAP: usize = 48128; // vectors in the bank
const NONE: usize = 0; // an empty one
const BL: usize = 16; // components between two searches
const R: usize = 16; // neighbours used at a time
const S: usize = 20; // with the present vector
const CUT: f32 = 0.000004; // neighbours per vector below which a tensor is not searched
/// All earlier vectors on the residual axis. Those that fit the known part of the present
/// one (its neighbours) predict its next component. (After lab-sign.)
// by cache lines: the search is limited by memory
#[repr(C, align(128))]
struct Bank {
    y: [u8; CAP * D / 2], // the vectors, [block of BL components][16 vectors][pair of components][16], 4 bits each
    t: [i16; CAP],        // the smallest product worth a look, before scaling
    row: [i8; CAP * D],
    inv: [f32; CAP],      // 1 / rms
    sums: Sums,
    lp: [f32; CAP],       // log prior odds of being a neighbour
    used: [f32; CAP],     // how often it was one
    k: usize,             // the present vector; the first 16 stay empty
    src: [[usize; 3]; 256], // first vector, role and layer of each tensor
    ns: usize,            // the present tensor
    hits: [[f32; 2]; IDS * IDS * 3], // neighbours and chances by role, source role, distance in layers
    g: [f32; D * S],      // the neighbours' components, S per component
    now: Now,
    last: Now,            // of the vector before
    sum: f32,
    products: [i8; BL * 16], // of the block searched for, with each value of 4 bits
    hot: usize,           // first of the vectors that may be neighbours by their place
}
#[repr(C)]
struct Sums {
    s: [i16; CAP],         // products with the present vector / 4
    off: [bool; CAP / 16], // sixteen that can be left out of the rest of the search
}
/// What a search starts from.
#[derive(Clone, Copy)]
struct Now {
    a: [f32; R * R + R],  // products of the neighbours with each other and with the present vector
    beta: [f32; S],
    beta0: [f32; S],      // where it starts and is held
    o: [f32; S],          // prior log odds
    q: [f32; R],          // how strongly the solution is held
    p: [f32; R],          // probability of being a neighbour
    id: [[usize; 2]; S],  // vector and tensor; the present one
}
static mut BANK: Bank = unsafe { core::mem::zeroed() };
/// The start of an array in BANK.
macro_rules! bank {
    ($($x:ident).+) => {
        first(&raw mut BANK.$($x).+)
    };
}
pub fn first<T, const N: usize>(a: *mut [T; N]) -> *mut T {
    a.cast()
}
/// Component c of vector k, scaled.
#[inline(never)]
unsafe fn at(k: usize, c: usize) -> f32 {
    *bank!(row).add(k * D + c) as f32 * *bank!(inv).add(k)
}
/// Log odds of the evidence of c components without a likeness.
#[inline(never)]
unsafe fn level(c: usize) -> f32 {
    -0.5 * ln(1.0 + c as f32 / 10.0)
}
impl Bank {
    /// Counts for the vectors of tensor j.
    #[inline(never)]
    unsafe fn class(j: usize) -> *mut [f32; 2] {
        let (s, n) = (*bank!(src).add(j), *bank!(src).add(BANK.ns));
        bank!(hits).add((n[1] * IDS + s[1]) * 3 + (n[2] - s[2]).min(2))
    }
    #[inline(never)]
    unsafe fn rate(j: usize) -> f32 {
        let h = *Bank::class(j);
        (h[0] + 0.3) / (h[1] + 6000.0)
    }
    /// Prior of vector k of tensor j.
    #[inline(never)]
    unsafe fn prior(j: usize, k: usize) {
        let mut l = ln(Bank::rate(j) + *bank!(used).add(k) / 5000.0);
        if k >= BANK.hot && ((k ^ BANK.k) & 62) * (BANK.k - k >> 3) == 0 {
            l = 0.0;
        }
        *bank!(lp).add(k) = l;
        *bank!(t).add(k) = (sqrt(if l < -3.3 { -3.3 - l } else { 0.0 }) * 1024.0 / (*bank!(inv).add(k) + 0.034)) as i32 as i16;
    }
    /// A tensor begins.
    unsafe fn open(role: usize, layer: usize) {
        BANK.k = if BANK.k == 0 { 16 } else { BANK.k + 15 & !15 };
        BANK.ns += 1;
        // the heads of a softmax layer share keys and values, and their rows go by rotary frequency
        BANK.hot = if layer & 3 == 0 && 0x20000088u64 >> role & 1 != 0 { BANK.k - (role == 7) as usize * 192 } else { CAP };
        *bank!(src).add(BANK.ns) = [BANK.k, role, layer];
        let mut j = 1;
        for k in 16..BANK.k {
            if (*bank!(src).add(j + 1))[0] <= k {
                j += 1;
            }
            Bank::prior(j, k);
        }
    }
    /// A vector begins.
    #[inline(never)]
    unsafe fn start() {
        (&raw mut BANK.sums).write_bytes(0, 1);
        (*bank!(src).add(BANK.ns + 1))[0] = BANK.k;
        (&raw mut BANK.last).copy_from_nonoverlapping(&raw const BANK.now, 1);
        Bank::empty();
        let mut i = 0;
        let to = BANK.k;
        for k in BANK.hot..to {
            Bank::prior(BANK.ns, k);
            if *bank!(lp).add(k) == 0.0 {
                *bank!(now.id).add(i) = [k, BANK.ns];
                i += 1;
            }
        }
        Bank::fetch(0, 0.0);
    }
    /// The candidates' components up to the next search, the products of the known part, and
    /// the solution to start from.
    #[inline(never)]
    unsafe fn fetch(c: usize, xinv: f32) {
        *bank!(inv).add(BANK.k) = xinv;
        BANK.now.id[R][0] = BANK.k;
        // the present vector is one more of them
        each!(i, 0, R + 1, {
            let k = (*bank!(now.id).add(i))[0];
            let mut j = 0;
            while k != NONE && j < c + BL {
                *bank!(g).add(j * S + i) = at(k, j);
                j += 1;
            }
            *bank!(now.o).add(i) = *bank!(lp).add(k);
            // rows 2j and 2j + 1 turn together: the solution of the one before, turned
            let odd = (k ^ BANK.k) & 1;
            let mut w = 0.0;
            each!(j, 0, R, {
                if (*bank!(last.id).add(j))[0] + 1 == k + odd * (2 - (k & 1) * 4) {
                    w = *bank!(last.beta).add(j);
                }
            });
            if odd != 0 {
                w = -w;
            }
            *bank!(now.beta0).add(i) = w;
            *bank!(now.beta).add(i) = w;
        });
        each!(i, 0, R + 1, {
            if (*bank!(now.id).add(i))[0] != NONE {
                product(bank!(now.a).add(i * R), bank!(g), S, R, bank!(g).add(i), S, c);
            }
        });
    }
    #[inline(never)]
    unsafe fn empty() {
        (&raw mut BANK.now).write_bytes(0, 1);
        BANK.lp[NONE] = -99.0;
    }
    /// Adds the block of components before c and picks the best candidates.
    unsafe fn search(c: usize, xinv: f32) {
        Bank::empty();
        let x = bank!(row).add(BANK.k * D);
        // log odds: b^2 / 2n + prior - ln(n / 10) / 2
        let half = 0.5 / (c as f32 + 10.0);
        let low = -5.0 - level(c);
        // products with each value of 4 bits, / 4
        let t = bank!(products);
        each!(j, 0, BL * 16, {
            let v = (j % 16 ^ 8) as i32 - 8;
            *t.add(j) = (*x.add(c - BL + j / 16) as i32 * v + 2 >> 2) as i8;
        });
        let mask = i8x16_splat((*bank!(src).add(1))[0] as i8 - 1); // 15; a constant would be made again every time
        let scale = 8.0 / (xinv * sqrt(half));
        // less is enough to stay in the search
        let near_scale = i16x8_splat((scale * c as f32 / (c as f32 + 56.0)) as i32 as i16);
        let scale = i16x8_splat(scale as i32 as i16);
        each!(j, 1, BANK.ns + 1, {
            let from = (*bank!(src).add(j))[0];
            let to = (*bank!(src).add(j + 1))[0];
            let mut u = if Bank::rate(j) < CUT { to } else { from };
            while u < to {
                if !*bank!(sums.off).add(u / 16) {
                    let mut y = bank!(y).add((c / BL - 1) * (CAP * 8) + u * 8) as *const v128;
                    let mut near = all(0.0);
                    let mut a = all(0.0);
                    each!(n, 0, BL / 2, {
                        let q = (t as *const v128).add(n * 2);
                        let v = v128_load(y);
                        a = i8x16_add_sat(a, i8x16_swizzle(v128_load(q), v128_and(v, mask)));
                        a = i8x16_add_sat(a, i8x16_swizzle(v128_load(q.add(1)), v128_and(u32x4_shr(v, 4), mask)));
                        y = y.add(1);
                    });
                    let mut any = all(0.0);
                    each!(h, 0, 2, {
                        let sp = (bank!(sums.s).add(u) as *mut v128).add(h);
                        let s = i16x8_add(v128_load(sp), i16x8_extend_low_i8x16(a));
                        a = i64x2_shuffle::<1, 1>(a, a);
                        v128_store(sp, s);
                        let need = i16x8_q15mulr_sat(v128_load((bank!(t).add(u) as *const v128).add(h)), scale);
                        let hit = i16x8_gt(i16x8_abs(s), need);
                        any = v128_or(any, hit);
                        near = v128_or(near, i16x8_gt(i16x8_abs(s), i16x8_q15mulr_sat(v128_load((bank!(t).add(u) as *const v128).add(h)), near_scale)));
                    });
                    if v128_any_true(any) {
                        for k in u..(u + 16).min(to) {
                            let b = *bank!(sums.s).add(k) as f32 * 4.0 * xinv * *bank!(inv).add(k);
                            let o = b * b * half + *bank!(lp).add(k);
                            let o = o - low;
                            if o > 0.0 {
                                // in place of the weakest
                                let mut w = 0;
                                each!(i, 1, R, {
                                    if *bank!(now.p).add(i) < *bank!(now.p).add(w) {
                                        w = i;
                                    }
                                });
                                if o > *bank!(now.p).add(w) {
                                    *bank!(now.p).add(w) = o;
                                    *bank!(now.id).add(w) = [k, j];
                                }
                            }
                        }
                    }
                    *bank!(sums.off).add(u / 16) = !v128_any_true(near);
                }
                u += 16;
            }
        });
        Bank::fetch(c, xinv);
    }
    /// Component c from the earlier ones, whose rms is 1 / xinv: a ridge regression on the
    /// neighbours, each held back by its odds; `sum` says how sure they are.
    unsafe fn predict(c: usize, xinv: f32) -> f32 {
        if c > 0 && c % BL == 0 {
            Bank::search(c, xinv);
        }
        if c % 2 == 0 {
            let base = level(c);
            each!(i, 0, R / 4, {
                let b = *(bank!(now.a) as *const v128).add(R * R / 4 + i);
                let o = *(bank!(now.o) as *const v128).add(i);
                let p = squash4(f32x4_add(f32x4_add(all(base), o), f32x4_mul(f32x4_mul(b, b), all(0.5 / (c as f32 + 10.0)))));
                *(bank!(now.p) as *mut v128).add(i) = p;
                *(bank!(now.q) as *mut v128).add(i) = f32x4_sub(f32x4_div(all(30.0), f32x4_add(p, all(1e-6))), all(20.0));
            });
            BANK.sum = dot(bank!(now.p), bank!(now.p), R);
            // Gauss-Seidel steps from the last solution
            let mut n = c % BL;
            loop {
                n += 4; // two where a search came first, else one
                step(bank!(now.a), bank!(now.beta), bank!(now.beta0), bank!(now.q));
                if n > 5 {
                    break;
                }
            }
        }
        dot(bank!(now.beta), bank!(g).add(c * S), R)
    }
    /// Component c of the present vector is v (rms 1).
    unsafe fn learn(c: usize, v: f32) {
        count(bank!(now.a), bank!(g).add(c * S), v);
    }
    /// The vector is complete: counts its neighbours and stores it.
    #[inline(never)]
    unsafe fn close(xinv: f32) {
        let mut sum = 1.0;
        each!(i, 0, R, {
            let p = bank!(now.p).add(i);
            *p /= 1.000001 - *p;
            sum += *p;
        });
        each!(i, 0, R, {
            let [k, j] = *bank!(now.id).add(i);
            let p = *bank!(now.p).add(i) / sum;
            (*Bank::class(j))[0] += p;
            *bank!(used).add(k) += p;
            Bank::prior(j, k);
        });
        each!(j, 1, BANK.ns + 1, {
            let to = (*bank!(src).add(j + 1))[0];
            (*Bank::class(j))[1] += (to - (*bank!(src).add(j))[0]) as f32;
        });
        let k = BANK.k;
        each!(c, 0, D, {
            *bank!(y).add(k + (k >> 4) * 112 + (c >> 4) * (CAP * 8) + (c >> 1 & 7) * 16) |= (*bank!(row).add(k * D + c) as u8 & 15) << c % 2 * 4;
        });
        *bank!(inv).add(k) = xinv;
        Bank::prior(BANK.ns, k);
        BANK.k += 1;
    }
}

/// Counts inputs x with result y in the matrix a and the vector b behind it.
#[inline(never)]
unsafe fn count(a: *mut f32, x: *const f32, y: f32) {
    axpy(a.add(R * R), x, y, R);
    outer(a, x, R);
}
/// A Gauss-Seidel step on a w = b, where w[i] is held to v[i] by q[i]. What is left of the equations
/// stays in a vector: reading back weights just written, four at a time, would stall.
#[inline(never)]
unsafe fn step(a: *const f32, w: *mut f32, v: *const f32, q: *const f32) {
    static mut E: [f32; R] = [0.0; R];
    let e = first(&raw mut E);
    product(e, a, R, R, w, 1, R);
    axpy(e, a.add(R * R), -1.0, R);
    each!(i, 0, R, {
        let r = a.add(i * R);
        let (q, w) = (*q.add(i), w.add(i));
        if q < 1e4 {
            let d = (q * (*v.add(i) - *w) - *e.add(i)) / (*r.add(i) + q);
            *w += d;
            axpy(e, r, d, R);
        }
    });
}
/// 4 for every weight of a regression.
static mut HOLD: [f32; K] = [0.0; K];

/// Regression on K inputs with a long and a short memory.
pub struct Reg {
    a: [[f32; K * K + K]; 2], // products of the inputs with each other and with the result
    w: [[f32; K]; 2],
    e: [f32; 3], // mean squares of what they leave, and of what RM[2] leaves
    k: usize,
}
/// The inputs and the predictions: slow, fast, and their mean, where the one that did better
/// lately counts more.
static mut RX: [f32; K] = [0.0; K];
static mut RM: [f32; 3] = [0.0; 3];
impl Reg {
    #[inline(never)]
    unsafe fn predict(&mut self) {
        if self.k % 2 == 0 {
            // one Gauss-Seidel step from the last weights, in turns; old counts fade every 16 values
            let t = self.k / 2 % 2;
            let fade = if t == 0 { -2.0 / 30000.0 } else { -2.0 / 500.0 };
            let a = first(&raw mut self.a[t]);
            // held to 0: the far end of the stack, which is never reached
            step(a, first(&raw mut self.w[t]), 16 as *const f32, first(&raw mut HOLD));
            if self.k % 16 < 4 {
                axpy(a, a, fade * 8.0, K * K + K);
            }
        }
        self.k += 1;
        let x = first(&raw mut RX);
        let (m, n) = (dot(first(&raw mut self.w[0]), x, K), dot(first(&raw mut self.w[1]), x, K));
        RM[0] = m;
        RM[1] = n;
        RM[2] = n + (m - n) * squash((self.e[1] - self.e[0]) * 35.0);
    }
    #[inline(never)]
    unsafe fn learn(&mut self, y: f32) {
        each!(t, 0, 3, {
            let e = y - RM[t];
            self.e[t] += (e * e - self.e[t]) / 100.0;
        });
        let x = first(&raw mut RX);
        each!(t, 0, 2, {
            count(first(&raw mut self.a[t]), x, y);
        });
    }
}

#[repr(C, align(64))]
pub struct Model {
    cov: [[f32; D * D]; IDS], // covariance factor per role; 0: this tensor's, 1: the layer's, others: groups of roles
    signs: [[f32; F]; IDS], // by role
    mean: [f32; IDS],
    dead: f32, // probability of an empty vector
    base: [usize; IDS],
    regs: [Reg; IDS],
}
/// Predictions, by covariance; the vector, scaled.
static mut PS: [[f32; D]; 9] = [[0.0; D]; 9];
/// By role: sums of (row of a unit in the peer) x (its vector here) / 192, older layers fade.
static mut MAP: [[f32; D * D]; IDS] = [[0.0; D * D]; IDS];
/// How often each value came in tensors with sorted rows, and all of them.
static mut COUNT: [f32; 17] = [0.0; 17];
static mut MODEL: Model = unsafe { core::mem::zeroed() };

/// Share of a value.
#[inline(never)]
unsafe fn odds(n: usize) -> f32 {
    (*first(&raw mut COUNT).add(n) + 1.0) / (COUNT[16] + 16.0)
}
/// Odds that n rows behind x0 all lie behind x.
#[inline(never)]
pub unsafe fn past(x: f32, x0: f32, mut n: i32) -> f32 {
    let mut y = 1.0;
    let mut r = (1.0 - f32x4_extract_lane::<0>(f32x4_max(all(x), all(x0)))) / (1.0 - x0);
    while n > 0 {
        if n & 1 != 0 {
            y *= r;
        }
        r *= r;
        n >>= 1;
    }
    y
}
/// Covariance factors in use: numbers of MODEL.cov.
static mut US: [usize; 6] = [0; 6];
#[inline(never)]
unsafe fn us(j: usize) -> *mut f32 {
    first(&raw mut MODEL.cov).add(*first(&raw mut US).add(j)) as *mut f32
}
/// Sum of the four taps of a unit.
#[inline(never)]
unsafe fn turned(t: *const Tensor, n: isize, unit: usize) -> f32 {
    hsum(v128_load(((*t.offset(n * 17)).data as *const v128).add(unit)))
}
impl Model {
    pub unsafe fn new() {
        Net::new();
        fill(first(&raw mut HOLD), K, 4.0);
        each!(i, 0, IDS, {
            MODEL.signs[i][0] = 2.0;
            MODEL.signs[i][1] = 1.0;
            MODEL.regs[i].e[2] = 1.0;
            MODEL.mean[i] = 3.5;
            identity(first(&raw mut MODEL.cov[i]), D, 200.0);
        });
    }

    /// Magnitude and sign of one weight after the other. Vectors lie on the residual axis: rows,
    /// or columns if `by_col`. A regression predicts the signed value from earlier vectors; the
    /// network sees the size of that prediction and statistics of the row and the column.
    #[cfg_attr(feature = "quick", allow(unused, unreachable_code))]
    pub unsafe fn weights(dec: &mut Dec, t: &Tensor, role: usize, layer: usize, _truth: *const u8) {
        #[cfg(feature = "quick")]
        {
            core::ptr::copy_nonoverlapping(_truth, t.data, t.rows * t.cols);
            return;
        }
        let out = t.data as *mut i8;
        #[cfg(feature = "enc")]
        let truth = _truth as *const i8;
        // the tensor whose vectors belong to the same units
        let mut pr = 1;
        let mut by_col = layer == 0 && t.rows < t.cols;
        if role == 7 || role == 11 {
            pr = role - 4;
        }
        if role == 29 {
            by_col = true;
            pr = 11;
        }
        // roles 18, 25, 35
        if 0x802040000u64 >> role & 1 != 0 {
            by_col = true;
            pr = role - 3;
        }
        let (nv, d) = if by_col { (t.cols, t.rows) } else { (t.rows, t.cols) };
        let (skip, step) = if by_col { (1, t.cols) } else { (t.cols, 1) };
        let place = |i: usize, c: usize| i * skip + c * step;
        let res = d == D;
        core::hint::assert_unchecked(role < IDS);
        if res {
            Bank::open(role, layer);
        }
        // covariance factors: of this tensor, of the layer so far, of this role in all layers
        US = [39, 1, role, 2 + by_col as usize, 5 + role / 32, 10];
        let nr = if res { 6 } else { 1 };
        if role == 3 {
            identity(us(1), D, 200.0);
        }
        identity(us(0), d, 100.0);
        if res {
            each!(u, 2, 6, {
                soften(us(u), D, 0.7, 60.0);
            });
        }
        let base = BANK.k * res as usize; // slot of the first vector
        MODEL.base[role] = base;
        let kin = pr > 1 && role != 11 || nv == 208; // like units there have like vectors here
        let sorted = t.code & 0x60 != 0;
        // the partner's order, all zero where it has none
        let ord = (*(t as *const Tensor).sub(if sorted { 0 } else { (role - pr) * 17 })).ord;
        let map = first(&raw mut MAP[role]);
        axpy(map, map, -0.5, D * D);
        let pb = if nv == 208 { 16 } else { *first(&raw mut MODEL.base).add(pr) }; // embeddings of the same bytes, too
        // the units so far: their rows in the tensor of role 32, and in this one
        let hist: *mut [[f32; D]; 2] = zeroed(nv);
        // sums over a column, the row, all: magnitude, zeros, sevens, odd values, sixes,
        // squares, value
        let col: *mut [f32; 8] = zeroed(d);
        let m0 = MODEL.mean[role] * 64.0;
        static mut GA: [f32; 8] = [0.0; 8];
        let ga = &mut *(&raw mut GA);
        *ga = [m0, 16.0, 0.64, 1.28, 8.32, 704.0, 0.0, 0.0];
        let mut gn = 64f32;
        let sw = first(&raw mut MODEL.signs[role]);
        let reg = &mut MODEL.regs[role];
        Net::tensor(role);
        // rows as numbers from 0 to 1 in sorted order: the last one
        let mut x0 = 0f32;
        let group = if nv == 1024 { 1023 } else { 63 };
        for i in 0..nv {
            let unit = i + *ord.add(i & group) as usize;
            // this one lies in lo .. lo + w
            let (mut lo, mut w) = (0f32, 1f32);
            let left = (group + 1) as i32 - i as i32; // rows not yet known, this one included
            #[allow(unused_mut)]
            let mut any = 0;
            #[cfg(feature = "enc")]
            for c in 0..d {
                any |= (*truth.add(place(unit, c)) != 0) as u32;
            }
            let empty = dec.code(MODEL.dead, 1 - any);
            MODEL.dead += (empty as f32 - MODEL.dead) / 50.0;
            if res {
                Bank::start();
            }
            let rn = i as f32;
            if empty != 0 {
                if res {
                    Bank::close(0.0);
                }
                continue;
            }
            (&raw mut PS).write_bytes(0, 1);
            let lag = |n: usize| if i < n || !res { NONE } else { BANK.k - n };
            // heads that share their values have only 64 of them
            let shared = role == 29 && layer & 3 == 0;
            let (peer, l64, l128) = (if pb == NONE { NONE } else { pb + (i & if shared { 63 } else { 1023 }) }, lag(64), lag(128));
            // convolutions may turn the sign of a unit
            let mut sign = 1f32;
            let mut turn = |n: isize| {
                sign *= turned(t, n, unit);
            };
            if role == 29 {
                turn(-15);
            }
            if role == 7 {
                turn(-1);
                turn(3);
            }
            sign = 1f32.copysign(sign);
            let ps = |j: usize| first(&raw mut PS[j]);
            let z = hist.add(i) as *mut f32;
            each!(c, 0, D, {
                *z.add(c) = at(peer, c) * sign;
            });
            if kin {
                // units with like rows there have like vectors here
                each!(c, 0, D, {
                    axpy(ps(8), map.add(c * D), *z.add(c), D);
                    // mlp.down follows the map of the output backwards, too
                    let back = first(&raw mut MAP[(role + 34) % IDS]);
                    *ps(8).add(c) += dot(back.add(c * D), z, D);
                });
                for j in 0..i {
                    let v = hist.add(j) as *const f32;
                    let g = dot(z, v, D) / 192.0;
                    let w = if pr - 2 > 9 { g * g * g.abs() * 5.0 } else if (i ^ j) < 64 { g } else { 0.0 };
                    axpy(ps(6), v.add(D), w, D);
                    axpy(ps(7), v.add(D), g, D);
                }
            }
            // these are what the value embeddings say through the unembedding
            let mut partner = z;
            if shared {
                partner = ps(8);
                let from = |ci: usize| (*(t as *const Tensor).sub(layer).add(ci * 17)).data as *const i8;
                let (ve, un) = (from(layer / 2 - 41), from(16));
                each!(n, 0, 208 * D, {
                    *ps(8).add(n % D) += (*ve.add(n / D * 64 + (unit & 63)) as i32 * *un.add(n) as i32) as f32;
                });
                norm(ps(8));
            }
            let mut rp = 0f32; // products with the peer
            let mut row = core::mem::zeroed::<[f32; 8]>();
            each!(c, 0, d, {
                core::hint::assert_unchecked(c < D);
                let k = c as f32;

                let cs = &mut *col.add(c);
                let rms = sqrt((row[5] + ga[5] / gn * 20.0) / (k + 20.0));
                let y = *partner.add(c);
                let near = if res { Bank::predict(c, 1.0 / rms) } else { 0.0 };
                *(first(&raw mut RX).add(8) as *mut [f32; 8]) = [
                    cs[6] / (i as f32 + 64.0), row[6] / (k + 64.0), y * rp / (k + 32.0), y,
                    near, near * BANK.sum, at(l64, c), if pr < 15 { at(l128, c) } else { PS[8][c] },
                ];
                each!(j, 0, 8, {
                    RX[j] = PS[j][c];
                });
                reg.predict();
                let [slow, _, mu] = RM;
                let e = reg.e[2];
                // around here: in the row and in the column
                let er = (row[7] + e * 20.0) / (k + 20.0) + (cs[7] + e * 50.0) / (rn + 50.0);

                let g = ga[0] / gn;
                let (g4, m) = (all(g), f32x4(40.0, 200.0, 30.0, 150.0));
                let mean = |s: v128, n: v128, m: v128| f32x4_div(f32x4_add(f32x4_div(s, g4), m), f32x4_add(n, m));
                let share = |s: *const f32, n: f32| {
                    let (s, q) = (v128_load(s.add(1) as *const v128), v128_load(ga.as_ptr().add(1) as *const v128));
                    ln4(f32x4_div(f32x4_add(s, all(3.0)), fma(all(3.0), q, all(n / gn))))
                };
                let a = mu.abs();
                let long = f32x4_extract_lane::<0>(mean(all(cs[0]), all(rn), all(1000.0)));
                *(first(&raw mut NET.y).add(H) as *mut [v128; I / 4]) = [
                    f32x4_mul(ln4(mean(f32x4(row[0], row[0], cs[0], cs[0]), f32x4(k, k, rn, rn), m)), all(5.0)),
                    f32x4_mul(ln4(f32x4(long, g * 0.3333, er, BANK.sum + 1.0)), f32x4(5.0, 5.0, 1.0, 1.0)),
                    share(row.as_ptr(), k),
                    share(cs.as_ptr(), rn),
                    f32x4(a, a * a, a * (1.0 - e), 1.0),
                ];
                #[cfg(feature = "enc")]
                let real = *truth.add(place(unit, c)) as i32;
                #[cfg(not(feature = "enc"))]
                let real = 0i32;
                let mut v;
                let b;
                if sorted && c < 8 && past(lo + w, x0, left) < past(lo, x0, left) * 0.95 {
                    let mut have = past(lo, x0, left);
                    let end = past(lo + w, x0, left);
                    // the least of the rows left lies here with odds that leave the network nothing
                    let mut from = lo;
                    let mut n = 0;
                    loop {
                        from += w * odds(n);
                        let next = past(from, x0, left);
                        if dec.code((have - next) / (have - end), (real & 15 == n as i32) as u32) != 0 {
                            break;
                        }
                        have = next;
                        n += 1;
                    }
                    v = (n as i32 ^ 8) - 8;
                } else {
                    Net::forward();
                    let mut node = 1usize;
                    while node < 8 {
                        let p = Net::node(node);
                        let bit = dec.code(p, real.unsigned_abs() >> 2 - node.ilog2() & 1);
                        Net::learn(node, bit, p);
                        node = node * 2 + bit as usize;
                    }
                    Net::finish();
                    let m = node as i32 - 8;
                    v = m;
                    let xc = m as f32 / rms;
                    if m != 0 {
                        let p = [slow / e, (mu - slow) / e, RX[0], RX[1], RX[2], RX[8], RX[9], RX[10]];
                        let ps = squash(dot(sw, p.as_ptr(), F) * xc);
                        let bit = dec.code(ps, (real > 0) as u32);
                        axpy(sw, p.as_ptr(), (bit as f32 - ps) / 170.0 * xc, F);
                        if bit == 0 {
                            v = -m;
                        }
                    }
                }
                b = v as usize & 15;
                // where the row lies, with this value
                let mut n = b;
                while n != 0 {
                    n -= 1;
                    lo += w * odds(n);
                }
                w *= odds(b);
                if sorted {
                    *first(&raw mut COUNT).add(b) += 1.0;
                    COUNT[16] += 1.0;
                }
                let m = v.abs();
                let xc = v as f32 / rms;
                *out.add(place(unit, c)) = v as i8;
                let add = [f32x4_convert_i32x4(i32x4(m, (m == 0) as i32, (m == 7) as i32, m & 1)), f32x4((m == 6) as u32 as f32, (m * m) as f32, xc, (xc - mu) * (xc - mu))];
                axpy(row.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                axpy(ga.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                axpy(cs.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                gn += 1.0;
                reg.learn(xc);

                rp += xc * y;
                if res {
                    *bank!(row).add(BANK.k * D + c) = v as i8;
                    Bank::learn(c, xc);
                }
                each!(j, 0, nr, {
                    after(first(&raw mut PS[j]), us(j), c, xc, d);
                });
            });
            x0 = lo + w * 0.5;
            // the whole vector, scaled to unit mean square
            let s = sqrt(d as f32 / row[5]);
            let z = z.add(D);
            each!(c, 0, d, {
                *z.add(c) = *out.add(place(unit, c)) as f32 * s;
            });
            if kin {
                each!(c, 0, D, {
                    axpy(map.add(c * D), z, *(z.sub(D).add(c)) / 192.0, D);
                });
            }
            if res {
                Bank::close(s);
            }
            each!(j, 0, nr, {
                let p = first(&raw mut PS[j]);
                p.copy_from_nonoverlapping(z, D);
                absorb(us(j), p, d);
            });
        }
        MODEL.mean[role] = ga[0] / gn;
    }
}
