// Builds the new blob: node pack.mjs encoder.wasm old.c5 out.bin
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
const [wasm, oldPath, out] = process.argv.slice(2);
const old = readFileSync(oldPath);
const { exports: e } = (await WebAssembly.instantiate(readFileSync(wasm))).instance;
const put = (b) => { const p = e.alloc(b.length); new Uint8Array(e.memory.buffer).set(b, p); return p; };
const pOld = put(old), pOut = e.alloc(1 << 22), t = Date.now();
const n = e.encode(pOld, old.length, pOut);
writeFileSync(out, new Uint8Array(e.memory.buffer, pOut, n));
const flat = createHash("sha256").update(new Uint8Array(e.memory.buffer, e.flat(), 9530220)).digest("hex");
console.log(`blob ${n}, ${(Date.now() - t) / 1000} s, target ${flat === "fc4e4acc3f52937e88a513d33c7d75d36635b67d4ef0a4b88f43427a34acdaf2"}`);
if (process.env.IDS) console.log([...new Float32Array(e.memory.buffer, e.STAT.value + 256, 80)].map((x, i) => i + ":" + x.toFixed(0)).join(" "));
if (e.STAT) console.log([...new Float32Array(e.memory.buffer, e.STAT.value, 64)].map((x, i, a) => i ? x : a.reduce((p, q) => p + q)).map((x) => x.toFixed(0)).join(" "));
