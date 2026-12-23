#!/bin/sh
# whole blob, the size of the decoder and the time to decode (no verdict)
cd "$(dirname "$0")"
cargo build --release --features enc --target-dir target/enc 2>&1 | grep -E "^error" -A9
cargo build --release --target-dir target/dec 2>&1 | grep -E "^error" -A9
node shrink.mjs target/dec/wasm32-unknown-unknown/release/weights_l1c.wasm target/d.wasm
node pack.mjs target/enc/wasm32-unknown-unknown/release/weights_l1c.wasm ../upstream/*.c5 target/e.bin
[ -z "$DEC" ] || node ../lab-net/wasm/dec.mjs target/d.wasm target/e.bin
