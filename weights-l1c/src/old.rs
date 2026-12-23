// Baseline decoder (../nullcline-hutter/weights-l1), used by the encoder only.
use super::{alloc as raw, fill, zeroed, TOP};
use core::arch::wasm32::unreachable;
use core::ptr::{copy_nonoverlapping, null_mut};
#[derive(Clone, Copy)]
struct Count {
    n0: u16,
    n1: u16,
}
const NEW: Count = Count { n0: 1, n1: 1 };
const HALF: u16 = 1024;

struct Dec {
    p: *const u8,
    end: *const u8,
    range: u32,
    code: u32,
}
impl Dec {
    /// `p` points behind the encoder's initial zero byte.
    unsafe fn new(p: *const u8, end: *const u8) -> Dec {
        let mut d = Dec { p, end, range: u32::MAX, code: 0 };
        for _ in 0..4 {
            d.shift();
        }
        d
    }
    unsafe fn shift(&mut self) {
        let b = if self.p < self.end {
            let b = *self.p;
            self.p = self.p.add(1);
            b
        } else {
            0
        };
        self.code = (self.code << 8) | b as u32;
    }
    #[inline(never)]
    unsafe fn split(&mut self, p: u32) -> u32 {
        let bound = (self.range >> 11) * p;
        let bit = (self.code >= bound) as u32;
        if bit == 0 {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        if LOG { *super::BITS.add(super::NBITS) = bit as u8; super::NBITS += 1; }
        while self.range < 1 << 24 {
            self.shift();
            self.range <<= 8;
        }
        bit
    }
    unsafe fn tree(&mut self, probs: *mut u16, bits: u32) -> u32 {
        let mut node = 1u32;
        for _ in 0..bits {
            let q = &mut *probs.add(node as usize);
            let bit = self.split(*q as u32);
            if bit == 0 {
                *q += (2048 - *q) >> 5;
            } else {
                *q -= *q >> 5;
            }
            node = node << 1 | bit;
        }
        node - (1 << bits)
    }
    unsafe fn cbit(&mut self, n: *mut Count, limit: u32) -> u32 {
        let n = &mut *n;
        let p = 2048 * n.n0 as u32 / (n.n0 as u32 + n.n1 as u32);
        let bit = self.split(p.clamp(1, 2047));
        if bit == 0 {
            n.n0 += 1;
        } else {
            n.n1 += 1;
        }
        if n.n0 as u32 + n.n1 as u32 > limit {
            n.n0 = (n.n0 >> 1).max(1);
            n.n1 = (n.n1 >> 1).max(1);
        }
        bit
    }
    unsafe fn ctree(&mut self, nodes: *mut Count, bits: u32, limit: u32) -> u32 {
        let mut node = 1u32;
        for _ in 0..bits {
            node = node << 1 | self.cbit(nodes.add(node as usize), limit);
        }
        node - (1 << bits)
    }
}

const NAMES: usize = 76;
const SLOTS: usize = 17; // no layer, then layers 0..15

#[derive(Clone, Copy)]
struct Name {
    text: *mut u8,
    len: usize,
    block: bool,
    head: [u8; 35], // dtype, ndim, dimensions, encoding
    head_len: usize,
    next: usize,
}
#[derive(Clone, Copy)]
pub struct Tensor {
    pub data: *mut u8,
    rows: usize,
    cols: usize,
    bytes: usize,
    head: [u8; 35], // the layers of one name may differ in shape
}

unsafe fn same(a: *const u8, b: *const u8, n: usize) -> bool {
    compare(a, b, n) == 0
}
unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let d = *a.add(i) as i32 - *b.add(i) as i32;
        if d != 0 {
            return d;
        }
    }
    0
}
unsafe fn contains(n: &Name, part: &[u8]) -> bool {
    (0..(n.len + 1).saturating_sub(part.len()))
        .any(|i| same(n.text.add(i), part.as_ptr(), part.len()))
}

/// Running statistics that pick one of 24 width contexts for the next value.
struct Width {
    cs: *mut u64,
    total: u64,
    seen: u64,
    rows: u64,
}
impl Width {
    unsafe fn bucket(&self, rs: u64, k: usize) -> usize {
        let m = ((self.total * 65536 + 64 * 190054) / (self.seen + 64)).max(1);
        let rr = (rs * 65536 + 64 * m) / (k as u64 + 64);
        let cc = (*self.cs.add(k) * 65536 + 64 * m) / (self.rows + 64);
        let b = 8 * rr * cc / (m * 65536);
        b.clamp(8, 31) as usize - 8
    }
    unsafe fn add(&mut self, k: usize, a: u64) {
        *self.cs.add(k) += a;
        self.total += a;
        self.seen += 1;
    }
}

fn div(a: i64, b: usize) -> i32 {
    a.div_euclid(b as i64) as i32
}
fn clip(v: i32) -> i32 {
    v.clamp(-256, 256)
}

struct Split {
    mag: Dec,
    sign: Dec,
    zero: Count,
    mt: *mut Count,
    st: *mut Count,
    par: *const i8,
}

/// Quantised weights of stream A: magnitudes first, then signs.
#[inline(never)]
unsafe fn split_values(s: &mut Split, t: Tensor, role: usize, peer: Option<(Tensor, bool)>) {
    let mark = TOP;
    let (rows, cols) = (t.rows, t.cols);
    let out = t.data as *mut i8;
    let live = raw(rows);
    for r in 0..rows {
        *live.add(r) = s.mag.cbit(&mut s.zero, 1023) as u8 ^ 1;
    }
    let mut w = Width { cs: zeroed(cols), total: 0, seen: 0, rows: 0 };
    let odd: *mut u64 = zeroed(cols);
    for r in 0..rows {
        if *live.add(r) == 0 {
            continue;
        }
        let (mut rs, mut ro) = (0u64, 0u64);
        for k in 0..cols {
            let b = w.bucket(rs, k);
            let o = ro * 64 / (k as u64 + 16) + *odd.add(k) * 64 / (w.rows + 16);
            let ob = if o < 4 { 0 } else if o < 16 { 1 } else { 2 };
            let sym = s.mag.ctree(s.mt.add(((role * 24 + b) * 3 + ob) * 8), 3, 2047);
            let v = (2 * (sym & 3) + (sym >> 2)) as u64;
            *out.add(r * cols + k) = v as i8;
            rs += v;
            w.add(k, v);
            ro += v & 1;
            *odd.add(k) += v & 1;
        }
        w.rows += 1;
    }

    let trans = rows < cols;
    let (rn, d) = if trans { (cols, rows) } else { (rows, cols) };
    let a: *mut i32 = zeroed(rn * d);
    let p: *mut i32 = zeroed(rn * d);
    for r in 0..rows {
        for c in 0..cols {
            let dst = if trans { c * d + r } else { r * d + c };
            *a.add(dst) = *out.add(r * cols + c) as i32;
            if let Some((q, flip)) = peer {
                let at = if flip { c * rows + r } else { r * cols + c };
                *p.add(dst) = *(q.data as *const i8).add(at) as i32;
            }
        }
    }
    let beta = s.par;
    s.par = s.par.add(7);
    let gram: *mut i32 = zeroed(d * d);
    let col: *mut i32 = zeroed(d);
    let pair_col: *mut i32 = zeroed(d);

    let mut r = 0;
    while r < rn {
        let nr = (rn - r).min(32);
        let mut row_s = [0i32; 32];
        let mut prow_s = [0i32; 32];
        let mut j = 0;
        while j < d {
            let nj = (d - j).min(8);
            for ri in 0..nr {
                let x = a.add((r + ri) * d);
                let y = p.add((r + ri) * d);
                for c in j..j + nj {
                    let av = *x.add(c);
                    if av == 0 {
                        continue;
                    }
                    let mut dot = 0i64;
                    for k in 0..j {
                        dot += *x.add(k) as i64 * *gram.add(k * d + c) as i64;
                    }
                    let b = *y.add(c);
                    let f = [
                        clip(div(8 * dot, r + 64)),
                        clip(div(64 * *col.add(c) as i64, r + 32)),
                        clip(div(64 * row_s[ri] as i64, j + 32)),
                        clip(b * 8),
                        clip(b * div(4 * *pair_col.add(c) as i64, r + 32)),
                        clip(b * div(4 * prow_s[ri] as i64, j + 32)),
                        16,
                    ];
                    let mut sum = 0i64;
                    for (i, v) in f.iter().enumerate() {
                        sum += *v as i64 * *beta.add(i) as i64;
                    }
                    let pred = div(sum * av as i64, 768).clamp(-16, 16);
                    if s.sign.cbit(s.st.add((33 * av + pred + 16) as usize), 4095) == 0 {
                        *x.add(c) = -av;
                    }
                }
            }
            for ri in 0..nr {
                for c in (r + ri) * d + j..(r + ri) * d + j + nj {
                    row_s[ri] += *a.add(c);
                    prow_s[ri] += *a.add(c) * *p.add(c);
                }
            }
            j += 8;
        }
        for ri in 0..nr {
            let x = a.add((r + ri) * d);
            let y = p.add((r + ri) * d);
            for c in 0..d {
                let v = *x.add(c);
                *col.add(c) += v;
                *pair_col.add(c) += v * *y.add(c);
                if v != 0 {
                    for k in 0..d {
                        *gram.add(c * d + k) += v * *x.add(k);
                    }
                }
            }
        }
        r += 32;
    }
    for r in 0..rows {
        for c in 0..cols {
            let src = if trans { c * d + r } else { r * d + c };
            *out.add(r * cols + c) = *a.add(src) as i8;
        }
    }
    release(mark);
}

/// The stored row order of a key tensor carries the first bytes of stream B.
unsafe fn row_order(t: Tensor, key: u8, x: *mut u32, nx: usize) {
    let rn = if key == 0x60 { 64 } else { t.rows };
    let g = if key & 0x20 != 0 { 64 } else { rn };
    let c = t.bytes / t.rows;
    let mut base = 0;
    while base < rn {
        for k in 0..g {
            let mut carry = 0u64;
            for j in k + 1..g {
                carry += (compare(t.data.add((base + j) * c), t.data.add((base + k) * c), c) < 0) as u64;
            }
            for i in 0..nx {
                carry += *x.add(i) as u64 * (g - k) as u64;
                *x.add(i) = carry as u32;
                carry >>= 32;
            }
        }
        base += g;
    }
}

pub static mut LOG: bool = false;
pub static mut TS: *mut Tensor = null_mut();
pub unsafe fn decode(blob: *const u8, blob_len: usize, out_len: usize) -> *mut u8 {
    // Header: magic, tensors, tensors in A, len A, carried bytes, len mag, len sign
    let u = |i: usize| (blob.add(8 + 4 * i) as *const u32).read_unaligned() as usize;
    let (count, in_a, len_a, carried, len_m, len_s) = (u(0), u(1), u(2), u(3), u(4), u(5));
    let a = blob.add(32);
    let end = blob.add(blob_len);
    let m = a.add(len_a);
    let sg = m.add(len_m);
    let mut dec = Dec::new(a, m);
    let mut split = Split {
        mag: Dec::new(m.add(1), sg),
        sign: Dec::new(sg.add(1), sg.add(len_s)),
        zero: NEW,
        mt: filled(4 * 24 * 3 * 8, NEW),
        st: filled(8 * 33, NEW),
        par: sg.add(len_s) as *const i8,
    };

    let nx = carried / 4 + 1;
    let x: *mut u32 = zeroed(nx);
    let (mut zrow, mut tname, mut tblock, mut tmeta) = (NEW, NEW, NEW, NEW);
    let cmeta = filled(65536, NEW);
    let cplane = filled(512, NEW);
    let plane = filled(1024, HALF);
    let bf_hi = filled(256, HALF);
    let bf_lo = filled(65536, HALF);
    let cint4 = filled(24 * 16, NEW);
    let f32_lo = filled(257 * 256, HALF);
    let char_trees: *mut *mut Count = zeroed(65536);
    let bf16c: *mut *mut u16 = zeroed(NAMES);
    let f32hc: *mut *mut Count = zeroed(NAMES);
    let mut meta_prev = 0usize;

    let none = Tensor { data: null_mut(), rows: 0, cols: 0, bytes: 0, head: [0; 35] };
    let tensors = filled(NAMES * SLOTS, none);
    TS = tensors;
    let names: *mut Name = zeroed(NAMES);
    let mut n_names = 0;
    let (mut prev, mut prev_blk) = (usize::MAX, usize::MAX);

    for i in 0..count {
        LOG = i < 593 || i > 594; // what the new first stream spells out
        if i == in_a {
            let tail = split.par as *const u8;
            let tail_len = end as usize - tail as usize;
            let b = raw(carried + tail_len);
            copy_nonoverlapping(x as *const u8, b, carried);
            copy_nonoverlapping(tail, b.add(carried), tail_len);
            dec = Dec::new(b, b.add(carried + tail_len));
            fill(cint4, 24 * 16, NEW);
            zrow = NEW;
            fill(f32_lo, 257 * 256, HALF);
            for c in 0..NAMES {
                if !(*bf16c.add(c)).is_null() {
                    fill(*bf16c.add(c), 257 * 256, HALF);
                }
                if !(*f32hc.add(c)).is_null() {
                    fill(*f32hc.add(c), 5 * 256, NEW);
                }
            }
        }

        macro_rules! meta {
            () => {{
                meta_prev = dec.ctree(cmeta.add(meta_prev * 256), 8, 255) as usize;
                meta_prev as u8
            }};
        }

        // Name: the one that followed last time, or spelled out.
        let mut blk = usize::MAX;
        let mut ci;
        if dec.cbit(&mut tname, 255) != 0 {
            ci = (*names.add(prev)).next;
            if (*names.add(ci)).block {
                blk = if dec.cbit(&mut tblock, 255) != 0 { prev_blk } else { prev_blk.wrapping_add(1) };
            }
        } else {
            let mut len = meta!() as usize;
            let nm = raw(256);
            let (mut c2, mut c1) = (0usize, 0usize);
            for k in 0..len {
                let slot = &mut *char_trees.add(c2 << 8 | c1);
                if slot.is_null() {
                    *slot = filled(256, NEW);
                }
                c2 = c1;
                c1 = dec.ctree(*slot, 8, 255) as usize;
                *nm.add(k) = c1 as u8;
            }
            if len > 7 && same(nm, b"blocks.".as_ptr(), 7) {
                let mut j = 7;
                let mut n = 0;
                while j < len && (*nm.add(j)).is_ascii_digit() {
                    n = n * 10 + (*nm.add(j) - b'0') as usize;
                    j += 1;
                }
                *nm.add(7) = b'#';
                for k in 0..len - j {
                    *nm.add(8 + k) = *nm.add(j + k);
                }
                len = len - j + 8;
                blk = n;
            }
            ci = 0;
            while ci < n_names {
                let n = &*names.add(ci);
                if n.len == len && same(n.text, nm, len) {
                    break;
                }
                ci += 1;
            }
            if ci == n_names {
                if ci == NAMES {
                    unreachable()
                }
                let n = &mut *names.add(ci);
                n.text = nm;
                n.len = len;
                n.block = blk != usize::MAX;
                n_names += 1;
            }
        }

        let name = &mut *names.add(ci);
        if dec.cbit(&mut tmeta, 255) == 0 {
            name.head[0] = meta!();
            name.head[1] = meta!();
            name.head_len = 3 + 4 * name.head[1] as usize;
            for k in 2..name.head_len {
                name.head[k] = meta!();
            }
        }
        if prev != usize::MAX {
            (*names.add(prev)).next = ci;
        }
        prev = ci;
        if blk != usize::MAX {
            prev_blk = blk;
        }

        let ndim = name.head[1] as usize;
        let dim = |d: usize| (name.head.as_ptr().add(2 + 4 * d) as *const u32).read_unaligned() as usize;
        let numel: usize = (0..ndim).map(dim).product();
        let rows = if ndim > 1 { dim(0) } else { 1 };
        let cols = numel / rows;
        let bytes = numel * match name.head[0] { 0 => 1, 1 => 2, _ => 4 };
        let code = name.head[name.head_len - 1];
        let (key, enc) = (code & 0x60, code & 0x1f);
        let slot = tensors.add(ci * SLOTS + blk.wrapping_add(1));
        if enc == 4 || enc == 5 {
            continue; // rope tables: computed from rope.inv_freq, not stored
        }
        let t = Tensor { data: zeroed(bytes), rows, cols, bytes, head: name.head };
        *slot = t;
        let data = t.data;

        if enc != 2 && enc != 3 { LOG = false; }
        match enc {
            6 if i < in_a => {
                let role = if contains(name, b".mlp.up.") { 0 }
                    else if contains(name, b".mlp.down.") { 1 }
                    else if contains(name, b".attention.") { 2 }
                    else { 3 };
                let mut peer = None;
                if blk != usize::MAX {
                    let want: &[u8] = if contains(name, b"mlp.down.weight.q") { b".mlp.up.weight.q" }
                        else if contains(name, b"n.key_projection.weight.q") { b"n.query_projection.weight.q" }
                        else if contains(name, b"n.value_projection.weight.q") { b"n.key_projection.weight.q" }
                        else { b"" };
                    if !want.is_empty() {
                        let mut pi = 0;
                        while pi < n_names && !contains(&*names.add(pi), want) {
                            pi += 1;
                        }
                        let q = *tensors.add(pi * SLOTS + blk + 1);
                        let flip = role == 1;
                        let (er, ec) = if flip { (q.cols, q.rows) } else { (q.rows, q.cols) };
                        if !q.data.is_null() && er == rows && ec == cols {
                            peer = Some((q, flip));
                        }
                    }
                }
                split_values(&mut split, t, role, peer);
            }
            6 => {
                let mark = TOP;
                let mut w = Width { cs: zeroed(cols), total: 0, seen: 0, rows: 0 };
                for r in 0..rows {
                    if dec.cbit(&mut zrow, 1023) != 0 {
                        continue;
                    }
                    let mut rs = 0;
                    for k in 0..cols {
                        let b = w.bucket(rs, k);
                        let v = dec.ctree(cint4.add(b * 16), 4, 4095) as i32 - 7;
                        *data.add(r * cols + k) = v as u8;
                        let abs = v.unsigned_abs() as u64;
                        rs += abs;
                        w.add(k, abs);
                    }
                    w.rows += 1;
                }
                release(mark);
            }
            8 | 10 => {
                let wide = enc == 10;
                let mut lo_trees = f32_lo;
                if wide {
                    if (*f32hc.add(ci)).is_null() {
                        *f32hc.add(ci) = filled(5 * 256, NEW);
                    }
                } else {
                    if (*bf16c.add(ci)).is_null() {
                        *bf16c.add(ci) = filled(257 * 256, HALF);
                    }
                    lo_trees = *bf16c.add(ci);
                }
                let bits = if i < in_a && key == 0 { if wide { 5 } else { 7 } } else { 8 };
                for k in 0..numel {
                    let hi = if wide {
                        dec.ctree((*f32hc.add(ci)).add((k % cols).min(4) * 256), 8, 255)
                    } else {
                        dec.tree(lo_trees, 8)
                    };
                    let lo = dec.tree(lo_trees.add(256 + hi as usize * 256), bits) << (8 - bits);
                    let at = if wide { 4 * k + 2 } else { 2 * k };
                    *data.add(at) = lo as u8;
                    *data.add(at + 1) = hi as u8;
                }
            }
            2 => {
                for k in 0..numel {
                    let hi = dec.tree(bf_hi, 8);
                    *data.add(2 * k) = dec.tree(bf_lo.add(hi as usize * 256), 8) as u8;
                    *data.add(2 * k + 1) = hi as u8;
                }
            }
            3 => {
                for k in 0..bytes {
                    let q = (k & 3) * 256;
                    *data.add(k) = if k & 3 < 2 {
                        dec.ctree(cplane.add(q), 8, 1023)
                    } else {
                        dec.tree(plane.add(q), 8)
                    } as u8;
                }
            }
            _ => unreachable(),
        }
        if key != 0 {
            row_order(t, key, x, nx);
        }
    }

    // Flat file: every stored tensor by name, then by layer.
    let out = raw(out_len);
    let mut at = 0;
    let mut put = |src: *const u8, n: usize| {
        if at + n > out_len {
            unreachable()
        }
        copy_nonoverlapping(src, out.add(at), n);
        at += n;
    };
    for c in 0..n_names {
        let n = &*names.add(c);
        for s in 0..SLOTS {
            let t = *tensors.add(c * SLOTS + s);
            if t.data.is_null() {
                continue;
            }
            put(&(n.len as u8), 1);
            put(n.text, n.len);
            put(&(s as u8), 1);
            put(t.head.as_ptr(), 2 + 4 * t.head[1] as usize);
            put(t.data, t.bytes);
        }
    }
    out
}

pub unsafe fn release(mark: usize) {
    ((mark + super::HEAP) as *mut u8).write_bytes(0, TOP - mark);
    TOP = mark;
}
pub unsafe fn filled<T: Copy>(n: usize, v: T) -> *mut T {
    let p = raw(n * core::mem::size_of::<T>()) as *mut T;
    fill(p, n, v);
    p
}
