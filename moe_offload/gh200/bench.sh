#!/usr/bin/env bash
# Step 4 (Phase 5.5): prefill/decode throughput and peak HBM, baseline vs MoE offload budgets vs existing CPU MoE modes
# Run on a GH200 node:  MODEL=/path/to/gpt-oss-120b.gguf bash moe_offload/gh200/bench.sh
# Output: moe_offload/gh200/results/bench.txt
source "$(dirname "$0")/common.sh"
: "${MODEL:?set MODEL to the gpt-oss-120b GGUF}"
exec > >(tee "$RES/bench.txt") 2>&1
set -x
date; hostname; git -C "$REPO" log -1 --oneline
OFF=(--moe-offload-counts "$COUNTS")
BB=(-m "$MODEL" -ngl 99 -fit off -lv 4 -c 16384 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,4,16)

bench() { # name, extra args...
    local name=$1; shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$RES/bench_$name.mem" &
    local smi=$!
    "$BIN/llama-batched-bench" "${BB[@]}" "$@" > "$RES/bench_$name.log" 2>&1
    local rc=$?
    kill "$smi"; wait "$smi" 2>/dev/null
    { set +x; } 2>/dev/null
    echo "== $name (exit code $rc), peak HBM used: $(sort -n "$RES/bench_$name.mem" | tail -1) MiB"
    grep -E "MoE offload: (total|placed)" "$RES/bench_$name.log"
    grep -E "^\|" "$RES/bench_$name.log"
    set -x
}

bench base
bench off40 "${OFF[@]}" --moe-offload-gpu-budget-gib 40
bench off28 "${OFF[@]}" --moe-offload-gpu-budget-gib 28
bench off16 "${OFF[@]}" --moe-offload-gpu-budget-gib 16
bench off0  "${OFF[@]}" --moe-offload-gpu-experts 0
bench all_gpu_placed "${OFF[@]}" --moe-offload-gpu-experts 4608
bench cpu_moe --cpu-moe
bench n_cpu_moe18 --n-cpu-moe 18
date
