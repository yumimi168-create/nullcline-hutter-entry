#!/usr/bin/env python
# Greedy search of LLVM switches for the smallest decoder after shrink.mjs.
# python flagsearch.py [switch ...]: starts from the given ones. About 3 s per build.
import re, subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
BASE = "-C target-feature=+simd128 -C link-arg=--initial-memory=805306368 -C link-arg=--max-memory=805306368 -C link-arg=-zstack-size=8192"
C = """disable-lsr enable-gvn-hoist enable-gvn-sink enable-pre=false enable-load-pre=false jump-threading-threshold=0
jump-threading-threshold=1 phi-node-folding-threshold=0 phi-node-folding-threshold=1 phi-node-folding-threshold=3 disable-licm-promotion
licm-mssa-optimization-cap=0 disable-lftr replexitval=never enable-newgvn two-entry-phi-node-folding-threshold=1
two-entry-phi-node-folding-threshold=8 scev-cheap-expansion-budget=0 scev-cheap-expansion-budget=2 indvars-widen-indvars=false
sink-common-insts inline-threshold=0 inline-threshold=20 inline-threshold=40 inline-threshold=60 inline-threshold=100 disable-machine-licm
instcombine-code-sinking=false instcombine-max-sink-users=1 cgp-icmp-eq2icmp-st combiner-global-alias-analysis
combiner-tokenfactor-inline-limit=0 simplifycfg-hoist-common=false disable-cgp-branch-opts
disable-loop-idiom-all disable-loop-idiom-memset disable-cgp disable-cgp-select2branch cgp-optimize-phi-types disable-complex-addr-modes
addr-sink-using-gep=false join-liveintervals=false disable-early-taildup disable-tail-duplicate enable-tail-merge=false tail-merge-threshold=1000
disable-branch-fold disable-machine-cse disable-machine-sink disable-peephole aggressive-ext-opt enable-constraint-elimination=false
rotation-max-header-size=0 rotation-max-header-size=1 enable-misched disable-block-placement disable-ssc enable-loop-flatten
enable-dfa-jump-thread enable-gvn-memdep=false enable-memcpyopt-without-libcalls sroa-skip-mem2reg speculate-one-expensive-inst=false
spec-exec-max-speculation-cost=0 simplifycfg-sink-common=false simplifycfg-merge-cond-stores=false bonus-inst-threshold=0
simplifycfg-require-and-preserve-domtree licm-max-num-uses-traversed=0 max-num-inline-blocks=1 partial-inlining-extra-penalty=0
enable-split-backedge-in-load-pre=false enable-loopinterchange indvars-post-increment-ranges=false indvars-predicate-loops=false verify-indvars
disable-separate-const-offset-from-gep reassociate-geps-verify-no-dead-code extra-vectorizer-passes enable-merge-functions
sink-freq-percent-threshold=0 machine-sink-split-probability-threshold=0 enable-machine-outliner=never cse-using-non-local=true""".split()
C = list(dict.fromkeys(C))
def size(fl):
    env = dict(os.environ, RUSTFLAGS=BASE + "".join(" -C llvm-args=--" + f for f in fl))
    r = subprocess.run("cargo build --release --target-dir target/flags".split(), env=env, capture_output=True)
    if r.returncode: return None
    o = subprocess.run(["node", "shrink.mjs", "target/flags/wasm32-unknown-unknown/release/weights_l1c.wasm", "target/f.wasm"], capture_output=True, text=True).stdout
    return int(re.search(r"-> (\d+)", o)[1])
now = sys.argv[1:]
best = size(now)
print(best, now, flush=True)
while True:
    tried = []
    for c in list(C):
        if c in now: trial = [x for x in now if x != c]
        else: trial = [x for x in now if x.split("=")[0] != c.split("=")[0]] + [c]
        n = size(trial)
        if n is None: C.remove(c); print("unknown", c, flush=True); continue
        tried.append((n, c, trial))
    n, c, trial = min(tried)
    C = [x for x in C if any(t[1] == x and t[0] != best for t in tried)] or C  # drop the ones without effect
    if n >= best: break
    best, now = n, trial
    print(best, " ".join(now), flush=True)
