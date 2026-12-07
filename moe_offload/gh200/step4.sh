#!/usr/bin/env bash
# Round trip 4: real routing counts (from the MoE cache trace), held-out hit rate, correctness, and benchmark
# against the existing offload modes. Run from the repository root on a GH200 node:
#   [MODEL=...] [BUDGET_MIB=14523] [BUDGET2_MIB=34855] bash moe_offload/gh200/step4.sh
set -u
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf}
BUILD=${BUILD:-build-gh200}
RES=moe_offload/gh200/results
out=$RES/step4.txt
logs=$RES/step4-logs
mkdir -p "$logs"
TOOL=moe_offload/moe_offload_tool.py
ORACLE=${ORACLE:-../.claude/skills/implement-moe-offload/scripts/plan_placement.py}
BUDGET_MIB=${BUDGET_MIB:-14523}   # 25% of the expert bytes of gpt-oss-120b MXFP4
BUDGET2_MIB=${BUDGET2_MIB:-34855} # 60%

# calibration text (counts) and evaluation text (perplexity, held-out hit rate) do not overlap
CALIB=$logs/calib.txt
EVAL=$logs/eval.txt
cat tools/*/README.md examples/*/README.md > "$CALIB"
cat README.md docs/*.md > "$EVAL"

trace_counts() { # name text -> $logs/name.counts.json, the experts selected while evaluating text
    LLAMA_MOE_CACHE_TRACE=$logs/$1.trace "$BUILD"/bin/llama-perplexity -m "$MODEL" -f "$2" -c 512 --chunks 32 -b 512 -ub 32 \
        --cpu-moe --moe-cache-mib 4096 > "$logs/$1.trace.log" 2>&1
    echo "trace $1: exit $?"
    python3 -I $TOOL trace2counts "$logs/$1.trace" -o "$logs/$1.counts.json"
    rm -f "$logs/$1.trace"
}

{
    set -x
    date -Is; hostname; git rev-parse HEAD
    cmake --build "$BUILD" -j "$(nproc)" --target llama-perplexity llama-batched-bench 2>&1 | grep -E 'error|FAILED' | head

    # 1. real routing counts on the calibration text, and on the evaluation text for the held-out hit rate
    trace_counts calib "$CALIB"
    trace_counts eval  "$EVAL"
    REAL=$logs/calib.counts.json
    SYN=$(ls $RES/step3-logs/*.SYNTHETIC_counts.json | head -1)

    # 2. placement and correctness with the real counts
    for b in $BUDGET_MIB $BUDGET2_MIB; do
        "$BUILD"/bin/llama-perplexity -m "$MODEL" -f "$EVAL" -c 512 --chunks 16 -b 512 -v --moe-offload-counts "$REAL" --moe-cache-mib $b > "$logs/ppl_real_$b.log" 2>&1
        grep -E 'Final estimate|placed_buffer_verify|verify: before unmap|policy global' "$logs/ppl_real_$b.log" | cut -c1-260
        python3 -I $TOOL check "$REAL" "$logs/ppl_real_$b.log" --budget-mib $b --oracle "$ORACLE"
        python3 -I $TOOL hitrate "$logs/eval.counts.json" "$logs/ppl_real_$b.log"
    done
    "$BUILD"/bin/llama-perplexity -m "$MODEL" -f "$EVAL" -c 512 --chunks 16 -b 512 -v --moe-offload-counts "$SYN" --moe-cache-mib $BUDGET_MIB > "$logs/ppl_syn_$BUDGET_MIB.log" 2>&1
    python3 -I $TOOL hitrate "$logs/eval.counts.json" "$logs/ppl_syn_$BUDGET_MIB.log"

    # 3. benchmark: prompt 512 tokens, 128 generated, 1/8/32 parallel sequences
    BB="-npp 512 -ntg 128 -npl 1,8,32 -c 20480"
    set +x
    declare -A CFG=(
        [a_baseline_all_gpu]=""
        [b_offload_25_real]="--moe-offload-counts $REAL --moe-cache-mib $BUDGET_MIB"
        [c_offload_60_real]="--moe-offload-counts $REAL --moe-cache-mib $BUDGET2_MIB"
        [d_offload_25_synthetic]="--moe-offload-counts $SYN --moe-cache-mib $BUDGET_MIB"
        [e_existing_cpu_moe]="--cpu-moe"
        [f_existing_n_cpu_moe_27]="--n-cpu-moe 27"
        [g_existing_cpu_moe_cache_25]="--cpu-moe --moe-cache-mib $BUDGET_MIB"
    )
    for name in $(printf '%s\n' "${!CFG[@]}" | sort); do
        echo "== $name: ${CFG[$name]}"
        "$BUILD"/bin/llama-batched-bench -m "$MODEL" $BB ${CFG[$name]} > "$logs/bench_$name.log" 2>&1 &
        pid=$! peak=0
        while kill -0 $pid 2>/dev/null; do
            smi=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
            [ "${smi:-0}" -gt "$peak" ] && peak=$smi
            sleep 1
        done
        wait $pid; echo "exit $?, peak nvidia-smi memory.used $peak MiB"
        grep -E '^\|' "$logs/bench_$name.log"
        grep -E 'model buffer size|tensor_buft_overrides already set' "$logs/bench_$name.log" | cut -c1-200
    done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines); full logs in $logs"
