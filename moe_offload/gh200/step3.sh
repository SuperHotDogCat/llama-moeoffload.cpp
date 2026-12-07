#!/usr/bin/env bash
# Round trip 3: end-to-end check of MoE offload with a real model.
# Run from the repository root on a GH200 node, after step2.sh:
#   MODEL=/path/model.gguf [COUNTS=counts.json] [BUDGET_MIB=N] [BUDGET2_MIB=N] bash moe_offload/gh200/step3.sh
# Without COUNTS, SYNTHETIC counts are generated (functional test only).
# Defaults: BUDGET_MIB = 25% and BUDGET2_MIB = 60% of the expert bytes of the model.
set -u
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf}
BUILD=${BUILD:-build-gh200}
RES=moe_offload/gh200/results
out=$RES/step3.txt
logs=$RES/step3-logs
mkdir -p "$logs"
ORACLE=${ORACLE:-../.claude/skills/implement-moe-offload/scripts/plan_placement.py}
TOOL=moe_offload/moe_offload_tool.py
POLICY=${POLICY:-global}

# perplexity text: fixed, from the repository docs
TEXT=$logs/ppl_text.txt
cat README.md docs/*.md > "$TEXT"

# samples HBM (nvidia-smi) and the pages of the process on each NUMA node (numastat) while a command runs
run_sampled() {
    local name=$1; shift
    "$@" > "$logs/$name.log" 2>&1 &
    local pid=$! peak_smi=0 peak_numa=""
    while kill -0 $pid 2>/dev/null; do
        local smi; smi=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "${smi:-0}" -gt "$peak_smi" ] && peak_smi=$smi
        numastat -p $pid 2>/dev/null | grep -E '^Total' >> "$logs/$name.numastat"
        sleep 0.5
    done
    wait $pid
    local rc=$?
    peak_numa=$(awk '{for (i = 2; i < NF; i++) if ($i + 0 > m[i] + 0) m[i] = $i} END {s = ""; for (i = 2; i < NF; i++) s = s " node" (i - 2) "=" (m[i] + 0) "MiB"; print s}' "$logs/$name.numastat" 2>/dev/null)
    echo "$name: exit $rc, peak nvidia-smi memory.used ${peak_smi} MiB, peak process pages per NUMA node:${peak_numa}"
}

{
    set -x
    date -Is; hostname; git rev-parse HEAD
    ls -la "$MODEL" || exit 1
    cmake --build "$BUILD" -j "$(nproc)" --target llama-completion llama-perplexity test-moe-placement 2>&1 | grep -E 'error|FAILED' | head -20
    for b in llama-completion llama-perplexity test-moe-placement; do [ -x "$BUILD/bin/$b" ] || { echo "missing $BUILD/bin/$b"; exit 1; }; done

    if [ -z "${COUNTS:-}" ]; then
        COUNTS=$logs/$(basename "$MODEL" .gguf).SYNTHETIC_counts.json
        python3 -I $TOOL synth "$MODEL" -o "$COUNTS"
    fi

    # expert bytes of the model, from a placement dry run with a tiny budget (placement log only)
    "$BUILD"/bin/llama-completion -m "$MODEL" -p hi -n 1 -no-cnv -v --moe-offload-counts "$COUNTS" --moe-cache-mib 1 > "$logs/probe.log" 2>&1
    total_mib=$(grep 'llama_moe_placement_print: policy' "$logs/probe.log" | tail -1 | sed -E 's/.*in device memory \(([0-9.]+) MiB\), [0-9]+ in host memory \(([0-9.]+) MiB\).*/\1 \2/' | awk '{printf "%d", $1 + $2}')
    if [ -z "$total_mib" ] || [ "$total_mib" -le 0 ]; then
        echo "probe failed: no placement summary in $logs/probe.log"; tail -20 "$logs/probe.log"; exit 1
    fi
    BUDGET_MIB=${BUDGET_MIB:-$((total_mib * 25 / 100))}
    BUDGET2_MIB=${BUDGET2_MIB:-$((total_mib * 60 / 100))}
    echo "experts: ${total_mib} MiB; budgets ${BUDGET_MIB} and ${BUDGET2_MIB} MiB"
    grep -E 'MoE offload|placed|error' "$logs/probe.log" | head -20

    COMMON="-m $MODEL"
    PPL="-f $TEXT -c 512 --chunks 16 -b 512"
    GEN=(-p "The history of the GH200 superchip begins" -n 64 --temp 0 --seed 1 -no-cnv)
    OFF1="--moe-offload-counts $COUNTS --moe-cache-mib $BUDGET_MIB --moe-offload-policy $POLICY"
    OFF2="--moe-offload-counts $COUNTS --moe-cache-mib $BUDGET2_MIB --moe-offload-policy $POLICY"

    # 1. placement and page residency (verify after load and before unmap, i.e. after the run), default settings + offload options only
    set +x
    run_sampled ppl_off1 "$BUILD"/bin/llama-perplexity $COMMON $PPL $OFF1 -v
    run_sampled ppl_off2 "$BUILD"/bin/llama-perplexity $COMMON $PPL $OFF2 -v
    run_sampled ppl_base "$BUILD"/bin/llama-perplexity $COMMON $PPL -v
    set -x
    for r in ppl_off1 ppl_off2; do
        echo "== $r"
        grep -E 'ggml_backend_cuda_dev_placed_buffer_type_new|ggml_backend_cuda_placed_buffer_verify|verify|wrong node|misplaced|mbind|POPULATE|MoE offload|common_fit|fit_params' "$logs/$r.log" | head -30
        grep -E 'llama_moe_placement_print: (policy|device)' "$logs/$r.log" | tail -3
        grep -E 'model buffer size|CUDA0_Placed' "$logs/$r.log" | head -10
        grep -E 'Final estimate|estimated PPL' "$logs/$r.log"
    done
    echo "== baseline (default launch, no offload)"
    grep -E 'model buffer size|common_fit|overrid' "$logs/ppl_base.log" | head -12
    grep -E 'Final estimate|estimated PPL' "$logs/ppl_base.log"

    python3 -I $TOOL check "$COUNTS" "$logs/ppl_off1.log" --budget-mib "$BUDGET_MIB"  --policy "$POLICY" --oracle "$ORACLE"
    python3 -I $TOOL check "$COUNTS" "$logs/ppl_off2.log" --budget-mib "$BUDGET2_MIB" --policy "$POLICY" --oracle "$ORACLE"

    # 2. CUDA memory errors in the placed-buffer unit test
    CS=$(command -v compute-sanitizer || ls /usr/local/cuda/bin/compute-sanitizer 2>/dev/null)
    if [ -n "$CS" ]; then "$CS" --tool memcheck --leak-check full "$BUILD"/bin/test-moe-placement 2>&1 | tail -8; else echo "compute-sanitizer not found"; fi

    # 3. greedy text, offload at two budgets vs baseline
    "$BUILD"/bin/llama-completion $COMMON "${GEN[@]}" $OFF1 > "$logs/gen_off1.txt" 2> "$logs/gen_off1.log"
    "$BUILD"/bin/llama-completion $COMMON "${GEN[@]}" $OFF2 > "$logs/gen_off2.txt" 2> "$logs/gen_off2.log"
    "$BUILD"/bin/llama-completion $COMMON "${GEN[@]}"       > "$logs/gen_base.txt" 2> "$logs/gen_base.log"
    for g in gen_off1 gen_off2 gen_base; do [ -s "$logs/$g.txt" ] || { echo "$g produced no text:"; tail -5 "$logs/$g.log"; }; done
    cat "$logs/gen_off1.txt"; echo
    cmp "$logs/gen_off1.txt" "$logs/gen_off2.txt" && echo "greedy text: offload budget 1 == budget 2"
    cmp "$logs/gen_off1.txt" "$logs/gen_base.txt" && echo "greedy text: offload == baseline"
    grep -E 'eval time|prompt eval' "$logs"/gen_*.log
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines); full logs in $logs"
