#!/bin/sh
cd "$(dirname "$0")"
cargo build --release --target-dir target/dec 2>&1 | grep -E "^error" -A9
node shrink.mjs target/dec/wasm32-unknown-unknown/release/weights_l1c.wasm target/d.wasm
