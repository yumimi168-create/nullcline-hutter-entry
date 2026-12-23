// SPDX-License-Identifier: GPL-3.0-only
// A small online network for the magnitude bits. One hidden layer serves all tensors and
// learns by plain gradient steps. Its values and the inputs feed one logistic unit per
// node, with a shared set of weights plus one per role; these take Newton steps, with one
// matrix of second moments for all of them.
use super::fill;
use super::model::*;
use super::simd::*;

pub const I: usize = 20; // inputs, the last one is 1.0
pub const H: usize = 16; // hidden units
const O: usize = H + I; // inputs of the output layer
const SETS: usize = 41 * 8; // nodes of the shared set, then of each role
/// out = x m, for n rows of w values, 16 at a time; rows of m and values of x lie s and t apart.
#[inline(never)]
pub unsafe fn product(out: *mut f32, m: *const f32, s: usize, w: usize, x: *const f32, t: usize, n: usize) {
    let mut j = 0;
    while j < w {
        let (mut a, mut b, mut c, mut d) = (all(0.0), all(0.0), all(0.0), all(0.0));
        let mut i = 0;
        while i < n {
            let r = m.add(i * s + j) as *const v128;
            let y = all(*x.add(i * t));
            a = f32x4_add(a, f32x4_mul(y, v128_load(r)));
            b = f32x4_add(b, f32x4_mul(y, v128_load(r.add(1))));
            c = f32x4_add(c, f32x4_mul(y, v128_load(r.add(2))));
            d = f32x4_add(d, f32x4_mul(y, v128_load(r.add(3))));
            i += 1;
        }
        *(out.add(j) as *mut [v128; 4]) = [a, b, c, d];
        j += 16;
    }
}
pub struct Net {
    w: [f32; I * H],        // by input
    b: [f32; 40 * H],       // by role
    v: [f32; SETS * O],     // by set and node
    n: [f32; SETS],         // curvature by set and node: sum of p (1 - p)
    pub y: [f32; O],            // hidden values, then the inputs
    a: [f32; H],            // slope of the hidden values
    g: [f32; H],            // gradient of the hidden values
    s: [f32; O * O],        // second moments of y
    c: [f32; O * O + 12],    // their inverse
    z: [f32; O + 12],       // inverse * y
    role: usize,
    t: usize,
}
pub static mut NET: Net = unsafe { core::mem::zeroed() };
/// The start of an array in NET.
macro_rules! net {
    ($x:ident) => {
        first(&raw mut NET.$x)
    };
}
impl Net {
    pub unsafe fn new() {
        let mut s = 1u32;
        each!(i, 0, I * H, {
            s = s.wrapping_mul(1664525);
            NET.w[i] = s as i32 as f32 / 8589934592.0;
        });
        each!(i, 0, O, {
            NET.c[i * O + i] = 20.0;
        });
        fill(net!(n), 8, 3000.0);
    }
    /// Starts a tensor: its role learns fast again.
    pub unsafe fn tensor(role: usize) {
        NET.role = role;
        fill(net!(n).add((1 + role) * 8), 8, 3000.0);
    }
    pub unsafe fn forward() {
        let one = all(1.0);
        product(net!(y), net!(w), H, H, net!(y).add(H), 1, I);
        axpy(net!(y), net!(b).add(NET.role * H), 1.0, H);
        each!(j, 0, H / 4, {
            let y = (net!(y) as *mut v128).add(j);
            let a = v128_load(y);
            let d = f32x4_div(one, f32x4_add(one, f32x4_abs(a)));
            v128_store((net!(a) as *mut v128).add(j), f32x4_mul(d, d));
            v128_store(y, f32x4_mul(a, d));
        });
        fill(net!(g), H, 0.0);
        if NET.t % 16 == 0 {
            outer(net!(s), net!(y), O);
        }
        if NET.t % 1000 == 499 {
            Net::inverse();
        }
        NET.t += 1;
        product(net!(z), net!(c), O, O, net!(y), 1, O);
    }
    /// c = (s / count + ridge)^-1 by Gauss-Jordan; s then fades.
    unsafe fn inverse() {
        let c = net!(c);
        fill(c, O * O, 0.0);
        axpy(c, net!(s), 1.0 / *net!(s).add(O * O - 1), O * O);
        axpy(net!(s), net!(s), -0.002, O * O);
        each!(i, 0, O, {
            *c.add(i * O + i) += 0.001;
        });
        inverse(c, O);
    }
    /// Probability of a one.
    pub unsafe fn node(n: usize) -> f32 {
        squash(dot(net!(v).add(n * O), net!(y), O) + dot(net!(v).add(((1 + NET.role) * 8 + n) * O), net!(y), O))
    }
    pub unsafe fn learn(n: usize, bit: u32, p: f32) {
        let e = bit as f32 - p;
        each!(i, 0, 2, {
            let k = n + i * (1 + NET.role) * 8;
            let (rate, keep) = if i == 0 { (3.0, 0.999999) } else { (0.5, 0.99997) };
            let v = net!(v).add(k * O);
            axpy(net!(g), v, e, H);
            let c = net!(n).add(k);
            *c = *c * keep + p * (1.0 - p);
            axpy(v, net!(z), e * rate / *c, O);
        });
    }
    /// The hidden layer learns once per value.
    pub unsafe fn finish() {
        each!(h, 0, H, {
            *net!(g).add(h) *= *net!(a).add(h) * 0.0128;
        });
        axpy(net!(b).add(NET.role * H), net!(g), 1.0, H);
        each!(i, 0, I, {
            axpy(net!(w).add(i * H), net!(g), *net!(y).add(H + i), H);
        });
    }
}
