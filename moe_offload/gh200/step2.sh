#!/usr/bin/env bash
# Round trip 2: end-to-end check of MoE offload for every format at once, default settings plus the offload options only.
# Run from the repository root on a GH200 node, after step1.sh:
#   [MODEL_MXFP4=...] [MODEL_BF16=...] [MODEL_FP8=...] [COUNTS_<FMT>=counts.json] bash moe_offload/gh200/step2.sh
# Formats without a model are reported as MISSING. Without COUNTS_<FMT>, SYNTHETIC counts are generated (functional test only).
# Budgets: 25% and 60% of the expert bytes of each model.
set -u
cd "$(dirname "$0")/../.."
BUILD=${BUILD:-build-gh200}
RES=moe_offload/gh200/results
out=$RES/step2.txt
logs=$RES/step2-logs
mkdir -p "$logs"
ORACLE=${ORACLE:-../.claude/skills/implement-moe-offload/scripts/plan_placement.py}
TOOL=moe_offload/moe_offload_tool.py
declare -A MODELS=(
    [MXFP4]=${MODEL_MXFP4:-../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf}
    [BF16]=${MODEL_BF16:-}
    [FP8]=${MODEL_FP8:-}
)

TEXT=$logs/ppl_text.txt
cat README.md docs/*.md > "$TEXT"

# samples HBM (nvidia-smi) and the pages of the process per NUMA node (numastat) while a command runs
run_sampled() {
    local name=$1; shift
    "$@" > "$logs/$name.log" 2>&1 &
    local pid=$! peak_smi=0
    rm -f "$logs/$name.numastat"
    while kill -0 $pid 2>/dev/null; do
        local smi; smi=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "${smi:-0}" -gt "$peak_smi" ] && peak_smi=$smi
        numastat -p $pid 2>/dev/null | grep -E '^Total' >> "$logs/$name.numastat"
        sleep 0.5
    done
    wait $pid
    local rc=$?
    local peak_numa; peak_numa=$(awk '{for (i = 2; i < NF; i++) if ($i + 0 > m[i] + 0) m[i] = $i} END {s = ""; for (i = 2; i < NF; i++) s = s " node" (i - 2) "=" (m[i] + 0) "MiB"; print s}' "$logs/$name.numastat" 2>/dev/null)
    echo "$name: exit $rc, peak nvidia-smi memory.used ${peak_smi} MiB, peak process pages per NUMA node:${peak_numa}"
}

{
    date -Is; hostname; git rev-parse HEAD
    cmake --build "$BUILD" -j "$(nproc)" --target llama-completion llama-perplexity test-moe-placement 2>&1 | grep -E 'error|FAILED' | head -20
    for b in llama-completion llama-perplexity; do [ -x "$BUILD/bin/$b" ] || { echo "missing $BUILD/bin/$b"; exit 1; }; done

    for fmt in MXFP4 BF16 FP8; do
        MODEL=${MODELS[$fmt]}
        echo; echo "######## $fmt: ${MODEL:-<not given>}"
        if [ -z "$MODEL" ] || [ ! -r "$MODEL" ]; then echo "$fmt: MISSING model, format not tested"; continue; fi
        ls -la "$MODEL"
        cvar=COUNTS_$fmt; COUNTS=${!cvar:-}
        if [ -z "$COUNTS" ]; then
            COUNTS=$logs/$fmt.SYNTHETIC_counts.json
            python3 -I $TOOL synth "$MODEL" -o "$COUNTS"
        fi

        # expert bytes of the model, from a run with a 1 MiB budget (every expert in host memory)
        "$BUILD"/bin/llama-completion -m "$MODEL" -p hi -n 1 -no-cnv -v --moe-offload-counts "$COUNTS" --moe-cache-mib 1 > "$logs/$fmt.probe.log" 2>&1
        total_mib=$(grep 'llama_moe_placement_print: policy' "$logs/$fmt.probe.log" | tail -1 | sed -E 's/.*in device memory \(([0-9.]+) MiB\), [0-9]+ in host memory \(([0-9.]+) MiB\).*/\1 \2/' | awk '{printf "%d", $1 + $2}')
        if [ -z "$total_mib" ] || [ "$total_mib" -le 0 ]; then echo "$fmt: probe failed"; tail -20 "$logs/$fmt.probe.log"; continue; fi
        B1=$((total_mib * 25 / 100)); B2=$((total_mib * 60 / 100))
        echo "$fmt: experts ${total_mib} MiB; budgets $B1 and $B2 MiB"
        grep -E 'llama_moe_offload_alloc|verify|MoE offload|error|wrong' "$logs/$fmt.probe.log" | head -10
        grep -E 'Tensor types|type +[a-z0-9_]+: +[0-9]+ tensors|file type' "$logs/$fmt.probe.log" | head -8

        PPL="-m $MODEL -f $TEXT -c 512 --chunks 16 -b 512 -v"
        run_sampled $fmt.ppl_base "$BUILD"/bin/llama-perplexity $PPL
        run_sampled $fmt.ppl_off1 "$BUILD"/bin/llama-perplexity $PPL --moe-offload-counts "$COUNTS" --moe-cache-mib $B1
        run_sampled $fmt.ppl_off2 "$BUILD"/bin/llama-perplexity $PPL --moe-offload-counts "$COUNTS" --moe-cache-mib $B2
        for r in ppl_base ppl_off1 ppl_off2; do
            echo "== $fmt.$r"
            grep -E 'llama_moe_offload_alloc|verify:|wrong NUMA|mbind|POPULATE|MoE offload|common_fit|fit_params|overrid' "$logs/$fmt.$r.log" | cut -c1-300 | head -12
            grep -E 'llama_moe_placement_print: (policy|device)' "$logs/$fmt.$r.log" | cut -c1-300
            grep -E 'model buffer size' "$logs/$fmt.$r.log"
            grep -E 'Final estimate' "$logs/$fmt.$r.log"
        done
        python3 -I $TOOL check "$COUNTS" "$logs/$fmt.ppl_off1.log" --budget-mib $B1 --policy global --oracle "$ORACLE"
        python3 -I $TOOL check "$COUNTS" "$logs/$fmt.ppl_off2.log" --budget-mib $B2 --policy global --oracle "$ORACLE"

        # greedy text
        GEN=(-m "$MODEL" -p "The history of the GH200 superchip begins" -n 64 --temp 0 --seed 1 -no-cnv)
        "$BUILD"/bin/llama-completion "${GEN[@]}"                                                > "$logs/$fmt.gen_base.txt" 2> "$logs/$fmt.gen_base.log"
        "$BUILD"/bin/llama-completion "${GEN[@]}" --moe-offload-counts "$COUNTS" --moe-cache-mib $B1 > "$logs/$fmt.gen_off1.txt" 2> "$logs/$fmt.gen_off1.log"
        "$BUILD"/bin/llama-completion "${GEN[@]}" --moe-offload-counts "$COUNTS" --moe-cache-mib $B2 > "$logs/$fmt.gen_off2.txt" 2> "$logs/$fmt.gen_off2.log"
        for g in gen_base gen_off1 gen_off2; do [ -s "$logs/$fmt.$g.txt" ] || { echo "$fmt.$g: no text"; tail -5 "$logs/$fmt.$g.log"; }; done
        head -c 400 "$logs/$fmt.gen_base.txt"; echo
        cmp "$logs/$fmt.gen_base.txt" "$logs/$fmt.gen_off1.txt" && echo "$fmt greedy: off1 == baseline"
        cmp "$logs/$fmt.gen_base.txt" "$logs/$fmt.gen_off2.txt" && echo "$fmt greedy: off2 == baseline"
        grep -E 'eval time' "$logs"/$fmt.gen_*.log
    done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines); full logs in $logs"
