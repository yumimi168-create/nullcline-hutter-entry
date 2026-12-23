// SPDX-License-Identifier: GPL-3.0-only
// Decoder for the Nullcline task "hutter-weights-1", derived from weights-l1:
// magnitudes, signs, floats and names have new models (model.rs, net.rs, float.rs), and one
// range coder replaces the separate streams. With the feature "enc" the same code
// is the encoder: every coding step gets the true bit and the model stays in step.
//
// weights-l1 is a Rust port, 2026, of the BFSGA002 reader in src/tf1/weights_io_compressed.cpp of
// cmix-neif-brainfreeze (Riley Leff), itself derived from cmix-neif (Marcus Wölk)
// and fx2-cmix-transformer (Vladimir Ivanov). Changes: no stamped name list, the
// rope tables are not computed, and the tensors are written as one flat file
// (the format is described in ../README.md).
//
// The blob is one stream of the range coder. In the baseline, the tensors IN_B.. come from a second
// stream, whose bytes sit in the order of the rows of the tensors before them. Here they are coded
// first; the baseline's models and its encoder (`twin`) then give those bytes, so the order of the
// rows is known, and sorted rows cost less (`past` in model.rs).
//
// Raw pointers keep the module small. A damaged blob can only make it trap or
// return wrong bytes: it has no access to anything outside its own memory.
#![no_std]
#![allow(static_mut_refs)]
#![allow(improper_ctypes_definitions)] // extern "C" passes v128 by value, which is smaller
use core::arch::wasm32::{f32x4_splat, unreachable};
use core::ptr::{copy_nonoverlapping, null_mut};
/// A loop from $a up to $n, which must be more than $a: smaller than `for`.
macro_rules! each {
    ($i:ident, $a:expr, $n:expr, $body:block) => {
        let mut $i = $a;
        loop {
            $body
            $i += 1;
            if $i == $n {
                break;
            }
        }
    };
}
mod simd {
    pub use core::arch::wasm32::*;
}
mod float;
mod model;
mod net;
use float::*;
use model::*;
#[cfg(feature = "enc")]
#[allow(dead_code)]
mod old;
/// The true bits of names, shapes and other bytes, in stream order.
#[cfg(feature = "enc")]
pub static mut BITS: *mut u8 = null_mut();
#[cfg(feature = "enc")]
pub static mut NBITS: usize = 0;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unreachable()
}

/// The whole memory exists from the start (see .cargo/config.toml), all zero: static
/// data below 64 MiB, then the bump allocator, then big tables at fixed places.
const HEAP: usize = 64 << 20;
const TREES: *mut [i32; 2] = (512 << 20) as *mut _;
const CELLS: *mut [f32; 2] = (712 << 20) as *mut _;
const BOARD: *mut f32 = (736 << 20) as *mut _;
const MIX: *mut f32 = (766 << 20) as *mut _;
static mut TOP: usize = 0;

/// Bump allocator of zeroed memory.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let at = TOP;
    TOP = (at + bytes + 15) & !15;
    (at + HEAP) as *mut u8
}
pub unsafe fn zeroed<T>(n: usize) -> *mut T {
    alloc(n * core::mem::size_of::<T>()) as *mut T
}
#[inline(never)]
pub unsafe fn fill<T: Copy>(p: *mut T, n: usize, v: T) {
    each!(i, 0, n, {
        *p.add(i) = v;
    });
}

#[derive(Clone, Copy)]
pub struct Dec {
    p: *const u8,
    range: u32,
    code: u32,
    #[cfg(feature = "enc")]
    low: u64,
    #[cfg(feature = "enc")]
    out: *mut u8,
    #[cfg(feature = "enc")]
    next: usize,
}
impl Dec {
    unsafe fn start(&mut self, p: *const u8) {
        #[cfg(feature = "enc")]
        {
            self.low = 0;
        }
        self.p = p;
        each!(_n, 0, 4, {
            self.shift();
        });
    }
    #[inline(never)]
    unsafe fn shift(&mut self) {
        self.code = (self.code << 8) | *self.p as u32;
        self.p = self.p.add(1);
    }
    /// Codes one bit that is 0 with probability bound / range.
    unsafe fn narrow(&mut self, bound: u32, _truth: u32) -> u32 {
        #[cfg(feature = "enc")]
        return self.encode(bound, _truth);
        #[cfg(not(feature = "enc"))]
        {
        let bit = (self.code >= bound) as u32;
        if bit == 0 {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        while self.range < 1 << 24 {
            self.shift();
            self.range <<= 8;
        }
        bit
        }
    }
    #[cfg(feature = "enc")]
    unsafe fn encode(&mut self, bound: u32, truth: u32) -> u32 {
        if truth == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        self.carry();
        while self.range < 1 << 24 {
            self.emit();
            self.range <<= 8;
        }
        truth
    }
    /// Ends a stream so that any bytes may follow.
    #[cfg(feature = "enc")]
    unsafe fn finish(&mut self) {
        self.low += 0xffff;
        self.carry();
        self.emit();
        self.emit();
    }
    #[cfg(feature = "enc")]
    unsafe fn carry(&mut self) {
        if self.low >> 32 != 0 {
            // carry into the bytes already written
            self.low &= 0xffff_ffff;
            let mut q = self.out;
            loop {
                q = q.sub(1);
                *q = (*q).wrapping_add(1);
                if *q != 0 {
                    break;
                }
            }
        }
    }
    #[cfg(feature = "enc")]
    unsafe fn emit(&mut self) {
        *self.out = (self.low >> 24) as u8;
        self.out = self.out.add(1);
        self.low = (self.low << 8) & 0xffff_ffff;
    }
    /// A bit that is 1 with probability p, moved 2^-20 away from 0 and 1; `truth` matters
    /// to the encoder only.
    pub unsafe fn code(&mut self, p: f32, truth: u32) -> u32 {
        self.narrow((self.range as u64 * ((1.0 - p) * 4294959104.0 + 4096.0) as u32 as u64 >> 32) as u32, truth)
    }
}

// TREES: adaptive cells of the baseline's models: two counts (stored less one), or one
// probability (stored less 1024) that moves by 1/32.
const CHARS: usize = 0; // by the two characters before
const BYTES: usize = 1 << 24; // by the byte before
const BF16: usize = BYTES + (1 << 16); // upper byte, then lower bytes
const FLAGS: usize = BF16 + 257 * 256;
const WIDTHS: usize = FLAGS + 256;
const LOW32: usize = WIDTHS + 256 * 2;
const PLANES: usize = LOW32 + 257 * 256;
const OWN: usize = PLANES + 1024; // by tensor

/// The baseline's encoder for its second stream, whose bytes gave the rows their order: the next
/// byte (null: off) and the range. The bytes from there on hold the lower end of the interval.
static mut TWIN: *mut u8 = null_mut();
static mut SPAN: u32 = u32::MAX;
unsafe fn twin(p: u32, bit: usize) {
    let mut bound = (SPAN >> 11) * p;
    SPAN = if bit == 0 { bound } else { SPAN - bound };
    if bit != 0 {
        let mut q = TWIN.add(3);
        while bound != 0 {
            bound += *q as u32;
            *q = bound as u8;
            bound >>= 8;
            q = q.sub(1);
        }
    }
    while SPAN < 1 << 24 {
        TWIN = TWIN.add(1);
        SPAN <<= 8;
    }
}
/// A symbol that `tree` need not decode, or -1.
static mut KNOWN: i32 = -1;
static mut DEC: Dec = IDLE;
const IDLE: Dec = Dec {
    p: null_mut(),
    range: u32::MAX,
    code: 0,
    #[cfg(feature = "enc")]
    low: 0,
    #[cfg(feature = "enc")]
    out: null_mut(),
    #[cfg(feature = "enc")]
    next: 0,
};
/// The last eight symbols, the last byte that was not a character, the tensor's name.
static mut PAST: u64 = 0;
static mut LAST: usize = 0;
pub static mut ID: usize = 0;

/// A symbol of `bits` bits. `limit` bounds the counts; 0 stands for the other kind.
/// In the first stream the old probability is one input of the mixer.
#[inline(never)]
unsafe fn tree(at: usize, bits: u32, limit: i32) -> usize {
    let mut node = 1usize;
    each!(n, 0, bits, {
        let q = TREES.add(at + node) as *mut i32;
        let n0 = *q + 1;
        let mut sum = n0 + *q.add(1) + 1;
        let mut p = n0 + 1023;
        if limit != 0 {
            core::hint::assert_unchecked(sum != 0);
            p = (2048 * n0 as u32 / sum as u32) as i32;
            p += (p == 0) as i32;
        }
        let bit = if KNOWN >= 0 {
            KNOWN as u32 >> (bits - 1 - n) & 1
        } else {
            // contexts: the last 6, 3 and 1 bytes, the tensor
            let mut past = PAST;
            each!(j, 0, 4, {
                CX[j] = (((past << 16).wrapping_mul(0x1e377) >> 32) as u32).wrapping_add(node as u32 * 0x2f0b4c4 + bits);
                past <<= 20;
            });
            CX[3] += ID as u32;
            #[cfg(feature = "enc")]
            let truth = {
                DEC.next += 1;
                *BITS.add(DEC.next - 1) as u32
            };
            #[cfg(not(feature = "enc"))]
            let truth = 0;
            let given = f32x4_splat(stretch(1.0 - p as f32 / 2048.0));
            mix(&mut DEC, given, at >> 24, truth)
        } as usize;
        if !TWIN.is_null() {
            twin(p as u32, bit);
        }
        if limit == 0 {
            *q += (if bit == 0 { 1024 } else { -993 } - *q) >> 5; // rounded towards zero
        } else {
            *q.add(bit) += 1;
            if sum >= limit {
                each!(j, 0, 2, {
                    sum = *q.add(j) + 1 >> 1;
                    *q.add(j) = sum - (sum != 0) as i32;
                });
            }
        }
        node = node << 1 | bit;
    });
    PAST = PAST << 8 | (node & 255) as u64;
    node - (1 << bits)
}
unsafe fn flag(which: usize) -> bool {
    tree(FLAGS + 4 * which, 1, 255) != 0
}
/// A byte in the context of the one before.
#[inline(never)]
unsafe fn byte() -> usize {
    LAST = tree(BYTES + LAST * 256, 8, 255);
    LAST
}

const NAMES: usize = 80;
const SLOTS: usize = 17; // no layer, then layers 0..15
const COUNT: usize = 595;
const IN_B: usize = 583;
const CARRIED: usize = 20349;

#[derive(Clone, Copy)]
pub struct Tensor {
    start: *mut u8,
    pub data: *mut u8,
    pub rows: usize,
    pub cols: usize,
    pub bytes: usize, // with the head in front of the data
    /// Of the row at each place in the sorted order, the number less the place.
    pub ord: *mut u32,
    pub code: usize, // encoding; 0: nothing left to decode
}
#[derive(Clone, Copy)]
struct Name {
    text: [u8; 128], // length, characters
    head: [u8; 12], // layer + 1, type, number of dimensions, dimensions, encoding
    hash: u32, // of the characters, digits of the layer left out
    next: usize, // the name that followed last time
}
static mut CARRY: [u32; CARRIED / 4 + 99] = [0; CARRIED / 4 + 99];


/// Quantised weights as the baseline codes them: 4 bits by the mean size of row and column. The values are known.
unsafe fn old_weights(t: &Tensor) {
    let cs: *mut u64 = zeroed(t.cols);
    // sums are multiples of 1/65536 from here on
    let div = |a: u64, b: u64| {
        core::hint::assert_unchecked(b != 0);
        a / b
    };
    let (mut total, mut seen, mut live) = (64 * 190054, 64, 64);
    let mut p = t.data;
    for _ in 0..t.rows {
        KNOWN = 0; // no row is empty
        tree(FLAGS + 12, 1, 1023);
        let mut rs = 0;
        each!(k, 0, t.cols, {
            let m = div(total, seen);
            let c = &mut *cs.add(k);
            let w = div(8 * div(rs + 64 * m, k as u64 + 64) * div(*c + 64 * m, live), m << 16);
            let v = *p as i8 as i32;
            KNOWN = v + 7;
            tree(WIDTHS + (w as usize).max(8).min(31) * 16, 4, 4095);
            p = p.add(1);
            let a = (v.unsigned_abs() as u64) << 16;
            rs += a;
            *c += a;
            total += a;
            seen += 1;
        });
        live += 1;
    }
}

/// The values of a tensor.
unsafe fn values(t: *mut Tensor, ci: usize, slot: usize) {
    #[cfg(feature = "enc")]
    let truth = (*old::TS.add((ci + (ci > 71) as usize * 2) * SLOTS + slot)).data as *const u8;
    #[cfg(not(feature = "enc"))]
    let truth = null_mut();
    let t = &*t;
    let enc = t.code & 0x1f;
    if enc == 6 {
        // one id per name; the few tensors outside the layers share one
        let role = if slot == 0 { 0 } else { ci - 22 };
        Model::weights(&mut DEC, t, role, slot, truth);
        describe(t);
    } else if enc > 7 {
        floats(&mut DEC, t, enc == 10, ci, truth);
    }
}
/// The tensors of a layer: the key's convolution (32) goes before its projection.
unsafe fn layer_values(tensors: *mut Tensor, slot: usize) {
    static ORDER: [u8; 27] = [33, 34, 35, 25, 26, 27, 28, 32, 29, 30, 31, 43, 44, 45, 46, 47, 48, 49, 50, 36, 37, 38, 39, 40, 41, 42, 24];
    each!(n, 0, 72, {
        let mut ci = n;
        if n > 23 && n < 51 {
            ci = ORDER[n - 24] as usize;
        }
        values(tensors.add(ci * SLOTS + slot), ci, slot);
    });
}

#[no_mangle]
pub unsafe extern "C" fn decode(blob: *const u8, _blob_len: usize, out_len: usize) -> *mut u8 {
    DEC.start(blob);
    fill(MIX, 64 * 8, 0.2);
    #[cfg(feature = "enc")]
    {
        DEC.out = ENC_OUT;
    }
    let tensors: *mut Tensor = zeroed(NAMES * SLOTS);
    let named: *mut Name = zeroed(NAMES);
    Model::new();
    let mut key: *mut *mut Tensor = zeroed::<*mut Tensor>(99).add(1);
    let (mut names, mut layer) = (0, 0);

    each!(i, 0, COUNT, {
        if i == IN_B {
            // the tensors outside the layers, then those of the baseline's second stream
            layer_values(tensors, 0);
            TWIN = CARRY.as_mut_ptr() as *mut u8;
        }

        // Name: the one that followed last time, or spelled out.
        let mut slot = 0;
        let mut ci;
        let last = &mut *named.add(ID);
        if flag(0) {
            ci = last.next;
            if (*named.add(ci)).head[0] != 0 {
                slot = layer + !flag(1) as usize;
            }
        } else {
            ID = NAMES;
            let mut n = byte();
            let new = (*named.add(names)).text.as_mut_ptr();
            let mut end = 0;
            let mut hash = 0u32;
            let mut number = 1;
            let mut past = 0;
            while n != 0 {
                n -= 1;
                let mut c = tree(CHARS + past * 256, 8, 255);
                past = (past << 8 | c) & 0xffff;
                if *new.add(1) == b'b' && c < 58 && c > 47 {
                    // the layer's number, written as one #
                    number = number * 10 + c - 57;
                    slot = number;
                    c = 35;
                    if *new.add(end) == b'#' {
                        end -= 1;
                    }
                } else {
                    hash = (hash + c as u32) * 31;
                }
                end += 1;
                *new.add(end) = c as u8;
            }
            *new = end as u8;
            (*named.add(names)).hash = hash;
            ci = 0;
            while (*named.add(ci)).hash != hash {
                ci += 1;
            }
            names += (ci == names) as usize;
        }
        last.next = ci;
        ID = ci;
        if slot != 0 {
            layer = slot;
        }

        let head = (*named.add(ci)).head.as_mut_ptr();
        *head = slot as u8;
        if !flag(2) {
            *head.add(1) = byte() as u8;
            *head.add(2) = byte() as u8;
            each!(k, 0, 4 * *head.add(2) as usize + 1, {
                *head.add(3 + k) = byte() as u8;
            });
        }
        let kind = (*head.add(1) as usize).min(2);
        let dims = *head.add(2) as usize;
        let end = head.add(4 * dims);
        let cols = (end.sub(1) as *const u32).read_unaligned() as usize;
        let rows = if dims == 2 { (head.add(3) as *const u32).read_unaligned() as usize } else { 1 };
        let code = *end.add(3);
        let width = cols << kind;
        let bytes = rows * width;
        core::hint::assert_unchecked(bytes != 0);
        let place = tensors.add(ci * SLOTS + slot);
        let data = alloc(bytes + 16).add(16);
        let start = data.sub(4 * dims + 3);
        copy_nonoverlapping(head, start, 4 * dims + 3);
        (*place).data = data;
        (*place).rows = rows;
        (*place).cols = cols;
        (*place).bytes = 4 * dims + 3 + bytes;
        (*place).start = start;
        let enc = code & 0x1f;
        (*place).code = code as usize;
        (*place).ord = zeroed(1024);
        if code & 0x60 != 0 {
            *key = place;
            key = key.add(1);
        }
        let known = enc > 5;
        if !known || !TWIN.is_null() {
            // the baseline's second stream comes from its models, once the values are here
            values(place, ci, slot);
            (*place).code = 0;
            if enc == 6 {
                old_weights(&*place);
            } else if enc == 3 {
                each!(k, 0, bytes, {
                    *data.add(k) = tree(PLANES + (k & 3) * 256, 8, if k & 2 == 0 { 1023 } else { 0 }) as u8;
                });
            } else {
                // floats and settings, two bytes at a time, the upper one first
                let mut q = data;
                while q < data.add(bytes) {
                    let mut at = if enc < 6 { BF16 } else { OWN + ci * 65792 };
                    let wide = enc == 10;
                    let from = q as usize - data as usize;
                    q = q.add(2 * wide as usize);
                    let mask = known as i32 - 1;
                    KNOWN = *q.add(1) as i32 | mask;
                    let hi = if wide { tree(at + from.min(16) * 64, 8, 255) } else { tree(at, 8, 0) };
                    if wide {
                        at = LOW32;
                    }
                    KNOWN = *q as i32 | mask;
                    *q = tree(at + 256 + hi * 256, 8, 0) as u8;
                    *q.add(1) = hi as u8;
                    q = q.add(2);
                }
            }
            KNOWN = -1;
        }
    });
    CARRY[CARRIED / 4] &= 255; // the number ends there
    // how many of the rows behind it come before a row, for the last row first
    loop {
        key = key.sub(1);
        if (*key).is_null() {
            break;
        }
        let t = &**key;
        let mut r = if t.code & 0x60 == 0x60 { 64 } else { t.rows };
        while r != 0 {
            r -= 1;
            let left = (!r & if t.rows == 1024 { 1023 } else { 63 }) as u64 + 1; // in the group
            let mut place = 0u64;
            let mut x = CARRY.as_mut_ptr().add(CARRIED / 4 + 1);
            while x > CARRY.as_mut_ptr() {
                x = x.sub(1);
                place = place << 32 | *x as u64;
                *x = (place / left) as u32;
                place %= left;
            }
            // those move up by one
            let mut at = t.ord.add(r);
            let mut back = 0u32;
            while back as u64 != place {
                *at = *at.add(1) + 1;
                at = at.add(1);
                back += 1;
            }
            *at = 0 - back;
        }
    }
    each!(slot, 1, SLOTS, {
        layer_values(tensors, slot);
    });

    // Flat file: every stored tensor by name, then by layer.
    let out = alloc(out_len);
    #[cfg(feature = "enc")]
    {
        DEC.finish();
        ENC_OUT = DEC.out;
    }
    let mut at = out;
    let mut put = |src: *const u8, n: usize| {
        core::hint::assert_unchecked(n != 0);
        copy_nonoverlapping(src, at, n);
        at = at.add(n);
    };
    each!(i, 0, NAMES * SLOTS, {
        let t = *tensors.add(i);
        if t.bytes != 0 {
            let n = (*named.add(i / SLOTS)).text.as_ptr();
            put(n, 1 + *n as usize);
            put(t.start, t.bytes);
        }
    });
    out
}

#[cfg(feature = "enc")]
static mut ENC_OUT: *mut u8 = null_mut();

/// `old_blob` is the baseline container; writes the new blob to `out` and returns its length.
#[cfg(feature = "enc")]
#[no_mangle]
pub unsafe extern "C" fn encode(old_blob: *const u8, old_len: usize, out: *mut u8) -> usize {
    BITS = alloc(1 << 24);
    old::decode(old_blob, old_len, 9530220);
    old::LOG = false;
    ENC_OUT = out;
    let flat = decode(out, 0, 9530220);
    FLAT = flat;
    ENC_OUT as usize - out as usize
}
/// Bytes spent by each weight set of the mixer, then by each name.
#[cfg(feature = "quick")]
#[no_mangle]
pub static mut STAT: [f32; 160] = [0.0; 160];
#[cfg(feature = "enc")]
static mut FLAT: *const u8 = null_mut();
/// What the encoder's own model reconstructed, for a quick comparison with the target.
#[cfg(feature = "enc")]
#[no_mangle]
pub unsafe extern "C" fn flat() -> *const u8 {
    FLAT
}

