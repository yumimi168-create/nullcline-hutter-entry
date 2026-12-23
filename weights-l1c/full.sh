#!/bin/sh
# full.sh [target directory]: decoder, encoder, blob and verdict
cd "$(dirname "$0")"
T=${1:-target}
V=${NULLCLINE:-../../nullcline}/causes/hutter  # checkout of taiwancapex/nullcline
cargo build --release --target-dir $T/dec 2>&1 | grep -E "^(error|warning)" -A9
cargo build --release --features enc --target-dir $T/enc 2>&1 | grep -E "^(error|warning)" -A9
node shrink.mjs $T/dec/wasm32-unknown-unknown/release/weights_l1c.wasm $T/decoder.wasm
node pack.mjs $T/enc/wasm32-unknown-unknown/release/weights_l1c.wasm ../upstream/*.c5 $T/out.bin
date +%s; node $V/verify.mjs --task $V/tasks/hutter-weights-1.json --decoder $T/decoder.wasm --blob $T/out.bin | grep -v result_json; date +%s
