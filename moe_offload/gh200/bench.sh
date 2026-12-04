#!/usr/bin/env bash
# Step 4: throughput (prefill + decode) and peak memory, llama-batched-bench
# env: MODEL (required), COUNTS (default: SYNTHETIC counts), BUDGETS (GiB list), NPL (batch sizes)
# Output: moe_offload/gh200/results/step4.txt (+ results/step4/)
source "$(dirname "$0")/env.sh"
MODEL=${MODEL:?set MODEL=/path/to/model.gguf}
COUNTS=${COUNTS:-$REPO/moe_offload/SYNTHETIC_counts_gpt-oss-120b.json}
BUDGETS=${BUDGETS:-"40 20 5"}
NPL=${NPL:-1,4,16}
OUT=$RES/step4
mkdir -p "$OUT"
exec > >(tee "$RES/step4.txt") 2>&1
date; hostname; echo "MODEL=$MODEL COUNTS=$COUNTS BUDGETS=$BUDGETS NPL=$NPL"
[[ "$COUNTS" == *SYNTHETIC* ]] && echo "NOTE: SYNTHETIC counts: the hit rates and speeds do not reflect real routing"

sampler() { # pid file: GPU MiB used (nvidia-smi) and node MiB of the process (numastat), every second
    while kill -0 "$1" 2>/dev/null; do
        echo "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(numastat -p "$1" 2>/dev/null | awk '$1=="Total"{print $2, $3}')" >> "$2"
        sleep 1
    done
}

bench() { # name args...
    local name=$1; shift
    echo; echo "==================== $name: $*"
    rm -f "$OUT/$name.mem"
    "$BIN/llama-batched-bench" -lv 4 -m "$MODEL" -ngl 999 -c 16384 -b 2048 -ub 512 -npp 512 -ntg 128 -npl "$NPL" "$@" > "$OUT/$name.log" 2>&1 &
    local pid=$!
    sampler $pid "$OUT/$name.mem" &
    wait $pid; echo "exit code: $?"
    grep -E 'weighted GPU hit rate|in GPU memory, .* in CPU memory' "$OUT/$name.log" | tail -2
    grep -E '^\|' "$OUT/$name.log"
    awk 'BEGIN{g=0;n0=0;n1=0} {if($1>g)g=$1; if($2>n0)n0=$2; if($3>n1)n1=$3} END{printf "peak: nvidia-smi used %d MiB, process node0 %.0f MiB, node1(HBM) %.0f MiB\n", g, n0, n1}' "$OUT/$name.mem"
}

bench baseline
for b in $BUDGETS; do
    bench "offload_${b}gib" --moe-offload-counts "$COUNTS" --moe-offload-gpu-budget-gib "$b"
done
bench ncmoe18 -ncmoe 18
bench cpu_moe --cpu-moe

echo "==== done: $RES/step4.txt"
