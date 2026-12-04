#!/usr/bin/env bash
# Step 3: end-to-end check with llama-server.
#   outputs with offload == outputs without, placement == plan_placement.py, numa pages stay on their node.
# env: MODEL (required), COUNTS (default: SYNTHETIC counts), PORT
# Output: moe_offload/gh200/results/step3.txt (+ results/step3/ with logs)
source "$(dirname "$0")/env.sh"
MODEL=${MODEL:?set MODEL=/path/to/gpt-oss-120b MXFP4 .gguf (first split if split)}
COUNTS=${COUNTS:-$REPO/moe_offload/SYNTHETIC_counts_gpt-oss-120b.json}
NUM_EXPERTS=${NUM_EXPERTS:-128}
PORT=${PORT:-8471}
OUT=$RES/step3
mkdir -p "$OUT"
exec > >(tee "$RES/step3.txt") 2>&1
ORACLE="python3 $REPO/moe_offload/plan_placement.py"
COMPARE="python3 $REPO/moe_offload/compare_placement.py"
NUMACHK="python3 $REPO/moe_offload/check_numa_maps.py"

date; hostname; echo "os: $ENV_OS, container: $ENV_CTR, build OS: $(cat "$BUILD/.build_os" 2>/dev/null || echo unknown)"; echo "MODEL=$MODEL"; echo "COUNTS=$COUNTS"
[[ "$COUNTS" == *SYNTHETIC* ]] && echo "NOTE: using SYNTHETIC counts (functional test only)"
case "$MODEL" in /*) ;; *) MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL") ;; esac
[ -f "$MODEL" ] || { echo "FATAL: MODEL not found: $MODEL"; exit 1; }
for b in llama-server llama-completion llama-perplexity; do
    "$BIN/$b" --version >/dev/null 2>&1 || { echo "FATAL: $BIN/$b does not run:"; "$BIN/$b" --version 2>&1 | head -3; exit 1; }
done
echo "preflight OK (MODEL=$MODEL)"
cd "$REPO"; git log -1 --format='%H' 2>/dev/null; git status --short | grep -v '^??' | head

PROMPTS=("The capital of France is" "def fibonacci(n):" "Explain the theory of relativity in simple terms." "List three prime numbers greater than 100:")

wait_health() {
    for _ in $(seq 1 600); do
        curl -sf --noproxy "*" "http://127.0.0.1:$PORT/health" >/dev/null && return 0
        kill -0 "$1" 2>/dev/null || return 1
        sleep 1
    done
    return 1
}

complete() { # prompt n_predict -> content
    python3 - "$1" "$2" "$PORT" <<'PY'
import json, sys, urllib.request
p, n, port = sys.argv[1], int(sys.argv[2]), sys.argv[3]
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", method="POST",
    data=json.dumps({"prompt": p, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False}).encode(),
    headers={"Content-Type": "application/json"})
r = json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=600))
print(json.dumps(r["content"]))
t = r.get("timings", {})
print(f"# predicted_per_second={t.get('predicted_per_second')}", file=sys.stderr)
PY
}

mem_report() { # pid label
    echo "--- memory ($2): nvidia-smi used = $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    numastat -p "$1" 2>/dev/null | grep -E 'Node|Total' | tail -2
}

run_case() { # name expect_numa extra-args...
    local name=$1 numa=$2; shift 2
    echo; echo "==================== case $name: $*"
    "$BIN/llama-server" -lv 4 -m "$MODEL" -ngl 999 -c 4096 -np 1 --port "$PORT" "$@" > "$OUT/$name.server.log" 2>&1 &
    local pid=$!
    if ! wait_health $pid; then
        echo "CASE $name: SERVER FAILED TO START"
        grep -iE 'error|moe offload|failed' "$OUT/$name.server.log" | tail -20
        kill $pid 2>/dev/null; wait $pid 2>/dev/null
        return 1
    fi
    grep -E 'MoE offload|moe_get_device_info|alloc_buffer_n: CUDA' "$OUT/$name.server.log" | grep -v 'layer ' | head -20
    grep -E 'alloc_buffer_n: blk' "$OUT/$name.server.log" | head -4
    echo "(per-layer and per-tensor lines: $OUT/$name.server.log)"
    mem_report $pid "after load"
    [ "$numa" = 1 ] && $NUMACHK $pid
    local i=0
    for p in "${PROMPTS[@]}"; do
        complete "$p" 64 > "$OUT/$name.p$i.txt" 2>>"$OUT/$name.timing.txt"
        i=$((i+1))
    done
    for _ in $(seq 1 10); do complete "Write a long story about a dragon." 256 >/dev/null 2>>"$OUT/$name.timing.txt"; done
    echo "decode speeds (tok/s): $(grep -o 'predicted_per_second=[0-9.]*' "$OUT/$name.timing.txt" | cut -d= -f2 | tr '\n' ' ')"
    mem_report $pid "after warm-up"
    [ "$numa" = 1 ] && { echo "numa_maps after warm-up:"; $NUMACHK $pid; }
    kill $pid; wait $pid 2>/dev/null
    if [ "$name" != baseline ]; then
        local same=1
        for j in $(seq 0 $((${#PROMPTS[@]}-1))); do
            if cmp -s "$OUT/baseline.p$j.txt" "$OUT/$name.p$j.txt"; then echo "prompt $j: IDENTICAL"; else echo "prompt $j: DIFFERENT"; same=0; diff "$OUT/baseline.p$j.txt" "$OUT/$name.p$j.txt" | head -4; fi
        done
        [ $same = 1 ] && echo "CASE $name OUTPUTS: IDENTICAL to baseline" || echo "CASE $name OUTPUTS: DIFFERENT from baseline"
    fi
}

# set only now, right before the servers start: local HTTP to llama-server must not go through a site proxy
export no_proxy=127.0.0.1,localhost${no_proxy:+,$no_proxy} NO_PROXY=127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}
echo "no_proxy=$no_proxy"
OPTS=(--moe-offload-counts "$COUNTS")
HALF=$(( 36 * NUM_EXPERTS / 2 ))

run_case baseline 0
grep -c 'MoE offload' "$OUT/baseline.server.log" | sed 's/^/baseline "MoE offload" log lines (expect 0): /'

run_case half_auto 1 "${OPTS[@]}" --moe-offload-gpu-experts $HALF --moe-offload-placement-out "$OUT/half_auto.placement.json"
$ORACLE "$COUNTS" --num-experts $NUM_EXPERTS --gpu-experts $HALF --granularity "$(getconf PAGESIZE)" -o "$OUT/half_auto.expected.json" >/dev/null
$COMPARE "$OUT/half_auto.expected.json" "$OUT/half_auto.placement.json"

run_case perlayer_down 1 "${OPTS[@]}" --moe-offload-gpu-experts-per-layer 16 --moe-offload-numa-rounding gpu-down --moe-offload-placement-out "$OUT/perlayer_down.placement.json"
$ORACLE "$COUNTS" --num-experts $NUM_EXPERTS --gpu-experts-per-layer 16 -o "$OUT/perlayer_down.expected.json" >/dev/null
$COMPARE "$OUT/perlayer_down.expected.json" "$OUT/perlayer_down.placement.json"

run_case budget20 1 "${OPTS[@]}" --moe-offload-gpu-budget-gib 20 --moe-offload-placement-out "$OUT/budget20.placement.json"
EB=$(grep -o 'mean expert size [0-9]*' "$OUT/budget20.server.log" | tail -1 | awk '{print $4}')
echo "expert bytes from log: $EB"
$ORACLE "$COUNTS" --num-experts $NUM_EXPERTS --gpu-budget-gib 20 --expert-bytes "$EB" --granularity "$(getconf PAGESIZE)" -o "$OUT/budget20.expected.json" | grep -E 'gpu_gib|warning'
$COMPARE "$OUT/budget20.expected.json" "$OUT/budget20.placement.json"

run_case half_uvm 0 "${OPTS[@]}" --moe-offload-gpu-experts $HALF --moe-offload-backend uvm

echo; echo "==================== negative: counts numbered from 1 instead of 0 (must fail loudly)"
python3 -c "
import json,sys; d=json.load(open('$COUNTS')); json.dump({str(int(k)+1): v for k, v in d.items()}, open('$OUT/shifted_counts.json','w'))"
timeout 120 stdbuf -oL -eL "$BIN/llama-completion" -lv 4 -no-cnv -m "$MODEL" -ngl 999 -n 1 -p hi --moe-offload-counts "$OUT/shifted_counts.json" --moe-offload-gpu-experts 10 < /dev/null > "$OUT/shifted.log" 2>&1
echo "exit code: $? (expect non-zero)"; grep -m2 -E 'MoE offload' "$OUT/shifted.log"

echo; echo "==================== perplexity: baseline vs offload (must be equal)"
cat README.md docs/build.md > "$OUT/ppl.txt"
for c in baseline offload; do
    extra=(); [ $c = offload ] && extra=("${OPTS[@]}" --moe-offload-gpu-experts $HALF)
    "$BIN/llama-perplexity" -lv 4 -m "$MODEL" -ngl 999 -f "$OUT/ppl.txt" -c 512 --chunks 8 "${extra[@]}" > "$OUT/ppl.$c.log" 2>&1
    echo "$c: $(grep -E 'Final estimate' "$OUT/ppl.$c.log")"
done

echo "==== done: $RES/step3.txt"
