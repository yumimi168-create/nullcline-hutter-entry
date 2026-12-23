# weights-l1c

Entry for the Nullcline task `hutter-weights-1`. GPL-3.0-only, derived from `weights-l1`
in <https://github.com/taiwancapex/nullcline-hutter> and, through it, from
cmix-neif-brainfreeze.

| | Baseline | weights-l1b | weights-l1c (entry 7) | This entry |
|---|---|---|---|---|
| Blob | 3,223,848 | 3,209,288 | 3,158,316 | 3,158,104 |
| Decoder | 7,999 | 13,571 | 13,377 | 13,377 |
| Total | 3,231,847 | 3,222,859 | 3,171,693 | 3,171,481 |

- `src/model.rs`: magnitude and sign of one weight after the other. A regression predicts the signed value from
  ridges along the residual axis, fixed partners and a bank of all earlier vectors.
  `src/net.rs`: the small online network for the magnitude bits.
- `src/float.rs`: scales and vectors. Two ridge regressions on earlier vectors and row statistics give the centre and
  the width of a distribution, whose bit probabilities are mixed with adaptive contexts. The same mixer codes names and
  shapes.
- `src/lib.rs`: container, range coder, and the old models. The baseline hides 20,349 bytes in the row orders of four
  kinds of matrices. The nine tensors in those bytes come first, coded with the new models; the baseline's models then
  rebuild the hidden bytes, which give the row orders, so those rows are coded in sorted order.
- `src/old.rs`: the baseline's decoder, its unpacker in the encoder only. It supplies the values to encode.

```sh
cargo build --release --target-dir target/dec
cargo build --release --features enc --target-dir target/enc
node shrink.mjs target/dec/wasm32-unknown-unknown/release/weights_l1c.wasm target/decoder.wasm
node pack.mjs target/enc/wasm32-unknown-unknown/release/weights_l1c.wasm BASELINE.c5 target/out.bin
```

`full.sh` does this and runs the verifier. `shrink.mjs` is our own rewriter of the finished module (no wasm-opt).
The LLVM switches in `.cargo/config.toml` come from `flagsearch.py` and belong to rustc 1.96.0: another
compiler gives another size, but the same output. `quick.sh`: blob without magnitudes and signs, and the decoder's size, in
seconds. `enc.sh`: whole blob without the verdict.

Decoding needs 768 MiB and about 35 s of CPU time in Node 24 on an i5-13420H (limit: 120 s).
