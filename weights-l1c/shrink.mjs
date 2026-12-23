// Rewrites a module in fewer bytes with the same behaviour: node shrink.mjs in.wasm out.wasm
//  - no custom sections, no exports but memory, alloc and decode, no global that nothing uses
//  - every LEB128 at its shortest
//  - v128.const with equal lanes becomes a scalar constant and a splat
//  - "local.set x, local.get x" becomes "local.tee x"
//  - the locals used most get the numbers below 128
//  - functions with equal bodies are merged
//  - no zero for a local that is still zero
//  - no test for zero length around memory.copy and memory.fill (they do nothing then)
//  - constants added to an address move into the offset, and fixed addresses share a base.
//    This traps where the sum wraps around; decoding the blob once shows that it never does
//  - whole numbers in f32.const are converted from i32.const; other constants used often
//    become immutable globals
import { readFileSync, writeFileSync } from "node:fs";
const [src, dst] = process.argv.slice(2);
const b = readFileSync(src);
let i = 8;
const big = () => { let r = 0n, s = 0n, x; do { x = b[i++]; r |= BigInt(x & 127) << s; s += 7n; } while (x & 128); return { r, s, neg: x & 64 }; };
const u = () => Number(big().r);
const s = () => { const { r, s: n, neg } = big(); return neg ? r - (1n << n) : r; };
const U = (x) => { const o = []; do { const c = x % 128; x = Math.floor(x / 128); o.push(x ? c | 128 : c); } while (x); return o; };
const S = (x) => { const o = []; for (;;) { const c = Number(x & 127n); x >>= 7n; if ((x === 0n && !(c & 64)) || (x === -1n && c & 64)) { o.push(c); return o; } o.push(c | 128); } };
const sl = (a) => { let r = 0n, k = 0n; for (const c of a) { r |= BigInt(c & 127) << k; k += 7n; } return a[a.length - 1] & 64 ? r - (1n << k) : r; };
const vec = (a) => [...U(a.length), ...a.flat()];

const sec = {};
while (i < b.length) { const id = b[i++], n = u(); if (id) sec[id] = [i, i + n]; i += n; }
const at = (id, f) => { if (!sec[id]) return []; i = sec[id][0]; const n = u(), o = []; for (let k = 0; k < n; k++) o.push(f(k)); return o; };
const types = at(1, () => { const p = i++; for (let n = u(); n--;) i++; const q = i; for (let n = u(); n--;) i++; return { all: [...b.subarray(p, i)], params: b[p + 1], results: b[q] }; });
let funcs = at(3, () => u());
const globals = at(6, () => { const p = i; i += 2; while (b[i] !== 11) { i++; if (b[i - 1] === 0x41) s(); } i++; return [...b.subarray(p, i)]; });
const exps = at(7, () => { const n = u(), name = b.toString("latin1", i, i + n); i += n; const kind = b[i++]; return { name, kind, idx: u() }; }).filter((e) => /^[a-zA-Z]/.test(e.name));
if (sec[2] || sec[4] || sec[9]) throw new Error("imports, tables and elements are not handled");

// One instruction: { op, args: bytes after the opcode, x: index immediate }
const ins = () => {
  const op = b[i++];
  const raw = (n) => { const o = [...b.subarray(i, i + n)]; i += n; return o; };
  if (op === 0x02 || op === 0x03 || op === 0x04) { if (b[i] >= 0x40) return { op: [op], args: raw(1) }; return { op: [op], args: U(u()), type: 1 }; }
  if (op === 0x0c || op === 0x0d) return { op: [op], args: U(u()) };
  if (op === 0x0e) { const l = []; for (let n = u() + 1; n--;) l.push(U(u())); return { op: [op], args: [...U(l.length - 1), ...l.flat()] }; }
  if (op === 0x10) return { op: [op], call: u() };
  if (op >= 0x20 && op <= 0x22) return { op: [op], local: u() };
  if (op === 0x23 || op === 0x24) return { op: [op], global: u() };
  if (op >= 0x28 && op <= 0x3e) return { op: [op], args: [...U(u()), ...U(u())] };
  if (op === 0x3f || op === 0x40) return { op: [op], args: raw(1) };
  if (op === 0x41 || op === 0x42) return { op: [op], args: S(s()) };
  if (op === 0x43) return { op: [op], args: raw(4) };
  if (op === 0x44) return { op: [op], args: raw(8) };
  if (op === 0xfc) { const x = u(); if (x < 8) return { op: [op, x], args: [] }; if (x === 10) return { op: [op, x], args: raw(2) }; if (x === 11) return { op: [op, x], args: raw(1) }; throw new Error("0xfc " + x); }
  if (op === 0xfd) {
    const x = u(), o = [op, ...U(x)];
    if (x <= 11 || x === 92 || x === 93) return { op: o, args: [...U(u()), ...U(u())] };
    if (x === 12) return { op: o, args: raw(16), v128: 1 };
    if (x === 13) return { op: o, args: raw(16) };
    if (x >= 21 && x <= 34) return { op: o, args: raw(1) };
    if (x >= 84 && x <= 91) return { op: o, args: [...U(u()), ...U(u()), ...raw(1)] };
    return { op: o, args: [] };
  }
  if (op === 0x1c || op === 0xd0 || op === 0xd2 || op === 0x11 || op === 0xfe) throw new Error("opcode " + op);
  return { op: [op], args: [] };
};
const saved = { v128: 0, tee: 0, locals: 0, merged: 0, guard: 0, zero: 0, whole: 0, offset: 0, base: 0, global: 0 };
// Operands and results of an instruction; blocks are handled by the caller.
const arity = (x) => {
  const [o, y] = x.op;
  if (x.call !== undefined) { const t = types[funcs[x.call]]; return [t.params, t.results]; }
  if (o === 0x00 || o === 0x01 || o === 0x0c || o === 0x0f) return [0, 0];
  if (o === 0x0d || o === 0x0e || o === 0x1a || o === 0x21 || o === 0x24) return [1, 0];
  if (o === 0x1b) return [3, 1];
  if (o === 0x20 || o === 0x23 || o === 0x3f || (o >= 0x41 && o <= 0x44)) return [0, 1];
  if (o === 0x22 || o === 0x40 || (o >= 0x28 && o <= 0x35)) return [1, 1];
  if (o >= 0x36 && o <= 0x3e) return [2, 0];
  if (o === 0x45 || o === 0x50 || (o >= 0x67 && o <= 0x69) || (o >= 0x79 && o <= 0x7b) || (o >= 0x8b && o <= 0x91) || (o >= 0x99 && o <= 0x9f) || o >= 0xa7 && o < 0xfc) return [1, 1];
  if (o >= 0x46 && o <= 0xa6) return [2, 1];
  if (o === 0xfc) return y < 8 ? [1, 1] : [3, 0];
  const v = x.simd;
  if (v <= 10 || v === 92 || v === 93) return [1, 1];
  if (v === 11) return [2, 0];
  if (v === 12) return [0, 1];
  if (v === 13 || v === 14) return [2, 1];
  if (v >= 15 && v <= 20) return [1, 1];
  if ([21, 22, 24, 25, 27, 29, 31, 33].includes(v)) return [1, 1];
  if (v >= 23 && v <= 34) return [2, 1];
  if (v >= 84 && v <= 87) return [2, 1];
  if (v >= 88 && v <= 91) return [2, 0];
  if (v === 82) return [3, 1];
  if ([77, 83, 94, 95, 96, 97, 98, 99, 100, 103, 104, 105, 106, 116, 117, 122, 124, 125, 126, 127, 128, 129, 131, 132, 135, 136, 137, 138, 148, 160, 161, 163, 164, 167, 168, 169, 170, 192, 193, 195, 196, 199, 200, 201, 202, 224, 225, 227, 236, 237, 239].includes(v) || v >= 248) return [1, 1];
  return [2, 1];
};
const isMem = (x) => (x.op[0] >= 0x28 && x.op[0] <= 0x3e) || (x.op[0] === 0xfd && (x.simd <= 11 || x.simd === 92 || x.simd === 93 || (x.simd >= 84 && x.simd <= 91)));
const lebs = (a) => { const o = []; let r = 0, k = 1; for (const c of a) { r += (c & 127) * k; k *= 128; if (c < 128) { o.push(r); r = 0; k = 1; } } return o; };
// The loads and stores of a body with the index of the instruction that ends their address
const accesses = (code) => {
  const st = [], bl = [], out = [];
  code.forEach((x, n) => {
    const o = x.op[0];
    if (o === 4) st.pop();
    if (o >= 2 && o <= 4) { bl.push([st.length, x.args[0]]); return; }
    if (o === 5) { st.length = bl[bl.length - 1][0]; return; }
    if (o === 11) { const t = bl.pop(); if (t) { st.length = t[0]; if (t[1] !== 0x40) st.push(n); } return; }
    const [i, r] = arity(x), a = i ? st.splice(-i, i) : [];
    if (a.length < i || a.includes(undefined)) throw new Error("stack at " + n);
    if (isMem(x)) out.push([x, a[0]]);
    for (let j = 0; j < r; j++) st.push(n);
  });
  return out;
};
let bodies = at(10, (k) => {
  const end = u() + i, locals = [];
  for (let n = u(); n--;) { const c = u(), t = b[i++]; for (let j = 0; j < c; j++) locals.push(t); }
  let code = [];
  while (i < end) {
    let x = ins();
    if (x.op[0] === 0xfd) x.simd = lebs(x.op.slice(1))[0];
    if (x.v128) {
      const f = Buffer.from(x.args), w = f.readInt32LE(0);
      if ([4, 8, 12].every((q) => f.readInt32LE(q) === w)) {
        const a = [0x41, ...S(BigInt(w))], c = a.length <= 5 ? a : [0x43, ...f.subarray(0, 4)];
        saved.v128 += 18 - c.length - 2;
        code.push({ op: [c[0]], args: c.slice(1) });
        x = { op: [0xfd, c[0] === 0x41 ? 17 : 19], args: [], simd: 17 };
      }
    }
    const p = code[code.length - 1];
    if (x.op[0] === 0x20 && p?.op[0] === 0x21 && p.local === x.local) { p.op = [0x22]; saved.tee++; continue; }
    code.push(x);
  }
  // guards
  for (let e = 0; e < code.length; e++) {
    if (code[e].op[0] !== 0xfc || code[e].op[1] < 10 || code[e + 1].op[0] !== 0x0b) continue;
    let g = e, o;
    while (g > e - 12 && !(code[g].op[0] === 0x0d && code[g].args[0] === 0 && code[g - 1].op[0] === 0x45)) g--;
    if (g <= e - 12) continue;
    for (o = g - 2; o > 0 && ![2, 3, 4, 5, 11, 12, 13, 14, 15].includes(code[o].op[0]); o--);
    if (code[o].op[0] !== 2 || code[o].args[0] !== 0x40) continue;
    const c = code[g - 2];
    if (c.op[0] === 0x22) c.op = [0x21]; else if (c.op[0] !== 0x20) continue;
    code.splice(e + 1, 1);
    code.splice(c.op[0] === 0x20 ? g - 2 : g - 1, c.op[0] === 0x20 ? 3 : 2);
    code.splice(o, 1);
    e -= 4;
    saved.guard++;
  }
  // locals start as zero: outside of loops the first zero of a local needs no code, and
  // a later one none if the rest of the function can use a fresh local
  for (let n = 0, seen = new Set(), open = [], np = types[funcs[k]].params; n < code.length; n++) {
    const x = code[n], o = x.op[0];
    if (o === 3 || o === 2 || o === 4) open.push(o);
    if (o === 11) open.pop();
    const w = (o === 0x41 || o === 0x43) && x.args.every((q) => q === 0) ? code[n + 1].op[0] === 0xfd ? 2 : 1 : 0, y = code[n + w];
    if (w && !open.includes(3) && y.op[0] === 0x21 && y.local >= np) {
      let free = !seen.has(y.local);
      if (!free) {
        let d = 0, e = n + w;
        while (++e < code.length) { const q = code[e].op[0]; if (q >= 2 && q <= 4) d++; if (q === 5 && !d) break; if (q === 11 && !d--) break; }
        if (!code.slice(e).some((q) => q.local === y.local)) {
          const t = np + locals.length, from = y.local;
          locals.push(locals[from - np]);
          for (const q of code.slice(n, e)) if (q.local === from) q.local = t;
          free = true;
        }
      }
      if (free) { saved.zero += x.args.length + w + 2; code.splice(n, w + 1); n--; continue; }
    }
    if (o === 0x21 || o === 0x22) seen.add(x.local);
  }
  // whole numbers, also as divisors in place of a power of two below one
  for (let e = 0; e < code.length; e++) if (code[e].op[0] === 0x43) {
    let v = Buffer.from(code[e].args).readFloatLE(0);
    if (code[e + 1].op[0] === 0x94 && Math.abs(v) < 0.5 && Number.isInteger(Math.log2(Math.abs(v)))) { v = 1 / v; if (Math.abs(v) <= 8191) code[e + 1] = { op: [0x95], args: [] }; }
    if (v !== Math.trunc(v) || Object.is(v, -0) || Math.abs(v) > 8191) continue;
    code.splice(e, 1, { op: [0x41], args: S(BigInt(v)) }, { op: [0xb2], args: [] });
    saved.whole++;
  }
  // locals: by use, those of one type next to each other where it costs nothing
  const np = types[funcs[k]].params, used = new Map();
  for (const x of code) if (x.local >= np) used.set(x.local, (used.get(x.local) || 0) + 1);
  const sorted = [...used].sort((p, q) => q[1] - p[1]).map((x) => x[0]);
  const low = sorted.slice(0, Math.max(0, 128 - np)), high = sorted.slice(128 - np > 0 ? 128 - np : 0);
  const byType = (a) => [...a].sort((p, q) => locals[p - np] - locals[q - np] || p - q);
  const hs = byType(high), ls = byType(low), map = new Map();
  if (hs.length) { const t = locals[hs[0] - np]; ls.sort((p, q) => (locals[p - np] === t) - (locals[q - np] === t) || locals[p - np] - locals[q - np] || p - q); }
  const order = [...ls, ...hs], runs = [];
  order.forEach((x, n) => { map.set(x, np + n); const t = locals[x - np]; if (runs.length && runs[runs.length - 1][1] === t) runs[runs.length - 1][0]++; else runs.push([1, t]); });
  for (const x of code) if (x.local >= np) { const y = map.get(x.local); if (x.local > 127 && y < 128) saved.locals++; if (x.local < 128 && y > 127) saved.locals--; x.local = y; }
  return { runs, code };
});
// merge equal functions
const emit = (f, fn, gl) => {
  const c = f.code.map((x) => [...x.op, ...(x.args ?? U(x.call !== undefined ? fn(x.call) : x.global !== undefined ? gl(x.global) : x.local))]).flat();
  const h = [...U(f.runs.length), ...f.runs.map(([n, t]) => [...U(n), t]).flat()];
  return [...h, ...c];
};
if (process.env.HIST) {
  const h = {}, pr = {};
  let q = '';
  for (const f of bodies) for (const x of f.code) { const n = x.op.length + (x.args?.length ?? 1), k = x.op.join('.'); (h[k] ??= [0, 0])[0]++; h[k][1] += n; pr[q + ' ' + k] = (pr[q + ' ' + k] || 0) + 1; q = k; }
  console.log(Object.entries(h).sort((p, q) => q[1][1] - p[1][1]).slice(0, 28).map(([k, v]) => k + ':' + v).join('  '));
  console.log(Object.entries(pr).sort((p, q) => q[1] - p[1]).slice(0, 30).map(([k, v]) => k + ':' + v).join('  '));
}
if (process.env.CONST) {
  const h = {};
  for (const f of bodies) for (const x of f.code) if (x.op[0] === 0x41 || x.op[0] === 0x43) { const k = x.op[0] === 0x41 ? "i" + sl(x.args) : "f" + Buffer.from(x.args).readFloatLE(0); h[k] = (h[k] || 0) + 1; }
  console.log(Object.entries(h).filter(([k]) => k[0] === "f" || Math.abs(+k.slice(1)) > 8191).sort((p, q) => q[1] - p[1]).map((x) => x.join("x")).join(" "));
}
const to = bodies.map((_, k) => k), seen = new Map();
bodies.forEach((f, k) => { const key = funcs[k] + ":" + emit(f, (x) => to[x], (x) => x).join(); if (seen.has(key)) { to[k] = seen.get(key); saved.merged++; } else seen.set(key, k); });
const live = new Set(), visit = (k) => { k = to[k]; if (live.has(k)) return; live.add(k); for (const x of bodies[k].code) if (x.call !== undefined) visit(x.call); };
for (const e of exps) if (e.kind === 0) visit(e.idx);
const keep = [...live].sort((p, q) => p - q), fi = new Map(keep.map((k, n) => [k, n])), fn = (k) => fi.get(to[k]);
const gu = new Set(exps.filter((e) => e.kind === 3).map((e) => e.idx)); for (const k of keep) for (const x of bodies[k].code) if (x.global !== undefined) gu.add(x.global);
const gk = [...gu].sort((p, q) => p - q), gl = (g) => gk.indexOf(g);
// addresses: a constant added to one goes into the offset, fixed ones get a base near them
{
  const all = [], len = (x) => U(x).length;
  for (const k of keep) {
    const code = bodies[k].code, cut = new Set();
    for (const [x, n] of accesses(code)) {
      const [al, off] = lebs(x.args), rest = x.args.slice(U(al).length + len(off));
      const set = (o) => { x.args = [...U(al), ...U(o), ...rest]; };
      const p = code[n], c = code[n - 1];
      if (p.op[0] === 0x41) all.push({ p, a: Number(sl(p.args)) + off, set, now: 1 + p.args.length + len(off) });
      else if (p.op[0] === 0x6a && c.op[0] === 0x41 && sl(c.args) >= 0n) { set(off + Number(sl(c.args))); cut.add(p).add(c); saved.offset += c.args.length + 2 + len(off) - len(off + Number(sl(c.args))); }
    }
    bodies[k].code = code.filter((x) => !cut.has(x));
  }
  const others = {}, own = new Set(all.map((v) => v.p));
  for (const k of keep) for (const x of bodies[k].code) if (x.op[0] === 0x41 && !own.has(x) && x.args.length > 1) { const q = Number(sl(x.args)); others[q] = (others[q] || 0) + 1; }
  for (;;) {
    let best = [0];
    for (const q of [...all.map((v) => v.a), ...Object.keys(others).map(Number)]) {
      const l = S(BigInt(q)).length, own = (others[q] || 0) * (l - 1) - l - 4;
      if (q < 0) continue;
      const near = all.filter((v) => v.a >= q && v.now > 2 + len(v.a - q));
      const gain = near.reduce((t, v) => t + v.now - 2 - len(v.a - q), Math.min(own, 0));
      if (gain > best[0]) best = [gain, q, near];
    }
    if (!best[0]) break;
    for (const v of best[2]) { v.p.args = S(BigInt(best[1])); v.set(v.a - best[1]); v.now = 2 + len(v.a - best[1]); }
    saved.base += best[0];
  }
}
// constants as globals
{
  const c = new Map();
  const note = (k, type, xs, cost, init) => { const v = c.get(k) ?? c.set(k, { type, cost, init, xs: [] }).get(k); v.xs.push(xs); };
  for (const k of keep) {
    const code = bodies[k].code;
    code.forEach((x, n) => {
      if (x.op[0] !== 0x41 && x.op[0] !== 0x43) return;
      const y = code[n + 1], z = code[n + 2], splat = (q) => q.op[0] === 0xfd && (q.op[1] === 17 || q.op[1] === 19);
      const len = x.args.length + 1;
      if (splat(y)) { const w = x.op[0] === 0x43 ? x.args : [...Buffer.from(new Int32Array([Number(BigInt.asIntN(32, sl(x.args)))]).buffer)]; note("v" + w, 0x7b, [code, x, y], len + 2, [0xfd, 12, ...w, ...w, ...w, ...w]); return; }
      if (y.op[0] === 0xb2) {
        const w = [...Buffer.from(new Float32Array([Number(sl(x.args))]).buffer)];
        if (splat(z)) note("v" + w, 0x7b, [code, x, y, z], len + 3, [0xfd, 12, ...w, ...w, ...w, ...w]);
        else note("f" + w, 0x7d, [code, x, y], len + 1, [0x43, ...w]);
        return;
      }
      note(x.op[0] + ":" + x.args, x.op[0] === 0x41 ? 0x7f : 0x7d, [code, x], len, [x.op[0], ...x.args]);
    });
  }
  const best = [...c.values()].map((v) => ({ ...v, gain: v.xs.length * (v.cost - 2) - v.init.length - 3 })).filter((v) => v.gain > 0).sort((p, q) => q.gain - p.gain);
  for (const v of best) {
    if (gk.length > 126) break;
    globals.push([v.type, 0, ...v.init, 11]); gk.push(globals.length - 1); saved.global += v.gain;
    for (const [code, x, ...rest] of v.xs) {
      const n = code.indexOf(x);
      code.splice(n, 1 + rest.length, { op: [0x23], global: globals.length - 1 });
    }
  }
}
// types: only the used ones, equal ones once
const tu = [], ti = (t) => { const key = types[t].all.join(); let n = tu.findIndex((x) => x.join() === key); if (n < 0) { n = tu.length; tu.push(types[t].all); } return n; };
for (const k of keep) for (const x of bodies[k].code) if (x.type) x.args = U(ti(x.args[0]));
const fts = keep.map((k) => U(ti(funcs[k])));
const out = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0], section = (id, a) => { if (a.length) out.push(id, ...U(a.length), ...a); };
section(1, vec(tu)); section(3, vec(fts));
section(5, [...b.subarray(...sec[5])]);
if (gk.length) section(6, vec(gk.map((g) => globals[g])));
section(7, vec(exps.map((e) => [...U(e.name.length), ...Buffer.from(e.name), e.kind, ...U(e.kind === 0 ? fn(e.idx) : e.kind === 3 ? gl(e.idx) : e.idx)])));
section(10, vec(keep.map((k) => { const c = emit(bodies[k], fn, gl); return [...U(c.length), ...c]; })));
if (sec[11]) section(11, [...b.subarray(...sec[11])]);
writeFileSync(dst, Buffer.from(out));
console.log(`${b.length} -> ${out.length}`, JSON.stringify(saved));
