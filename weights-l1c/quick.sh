#!/bin/sh
# blob without magnitudes and signs, and the size of the decoder
cd "$(dirname "$0")"
cargo build --release --features quick --target-dir target/quick 2>&1 | grep -E "^error" -A9
cargo build --release --target-dir target/dec 2>&1 | grep -E "^(error|warning: unused)" -A9
node pack.mjs target/quick/wasm32-unknown-unknown/release/weights_l1c.wasm ../upstream/*.c5 target/q.bin
node shrink.mjs target/dec/wasm32-unknown-unknown/release/weights_l1c.wasm target/d.wasm
