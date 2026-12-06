#!/usr/bin/env bash
# Round trip 3: end-to-end check with a real model.
#   1. placement in the startup log == plan_placement.py on the same counts and budget
#   2. greedy output with offload == without offload
#   3. llama-server with only the offload options (default settings otherwise): starts, serves, HBM peak during load,
#      memory per NUMA node / HBM before and after warm-up (placement holds), all placed buffers released at exit
#
# Usage (repo root, GH200 node):
#   bash moe_offload/gh200/step3_e2e.sh MODEL.gguf [COUNTS.json]
# Without COUNTS, SYNTHETIC counts are generated (functional test only).
# BUDGET (default: 25% of the experts) is the llama.cpp budget option, e.g. BUDGET="--moe-offload-gpu-budget-gib 20".
# EXTRA are more llama.cpp options for every run, e.g. EXTRA="-c 8192". BUILD_DIR as in step2.
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
mkdir -p "$res"
out="$res/step3.txt"
exec > >(tee "$out") 2>&1
echo "step3 started $(date -Is) on $(hostname)"
. "$here/gpu_idle_guard.sh"
gpu_idle_guard
# never leave the server or the HBM sampler running, also when interrupted
srv=; smi=
trap 'kill $srv $smi 2>/dev/null' EXIT

MODEL="${1:?usage: step3_e2e.sh MODEL.gguf [COUNTS.json]}"
COUNTS="${2:-}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
set -x

python3 "$repo/moe_offload/make_synthetic_counts.py" "$MODEL" -o "$res/counts.SYNTHETIC.json"
info="$res/counts.SYNTHETIC.json.model.json"
cat "$info"
if [ -z "$COUNTS" ]; then
  COUNTS="$res/counts.SYNTHETIC.json"
  echo "NOTE: using SYNTHETIC counts"
fi
E=$(python3 -c "import json; print(json.load(open('$info'))['n_expert'])")
L=$(python3 -c "import json; print(len(json.load(open('$info'))['layers']))")
B=$(python3 -c "import json; print(json.load(open('$info'))['uniform_expert_bytes'] or '')")
BUDGET="${BUDGET:---moe-offload-gpu-experts $(( L * E / 4 ))}"
read -r -a BUDGET_ARGS <<< "$BUDGET"
OFFLOAD=(--moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" ${POLICY:+--moe-offload-policy $POLICY} ${BACKEND:+--moe-offload-backend $BACKEND})

: ==== oracle ====
case "${BUDGET_ARGS[0]}" in
  --moe-offload-gpu-experts)           ORACLE=(--gpu-experts "${BUDGET_ARGS[1]}") ;;
  --moe-offload-gpu-experts-per-layer) ORACLE=(--gpu-experts-per-layer "${BUDGET_ARGS[1]}") ;;
  --moe-offload-gpu-budget-gib)        ORACLE=(--gpu-budget-gib "${BUDGET_ARGS[1]}" --expert-bytes "$B") ;;
esac
python3 "$repo/moe_offload/plan_placement.py" "$COUNTS" --num-experts "$E" ${B:+--expert-bytes $B} "${ORACLE[@]}" \
    ${POLICY:+--policy $POLICY} --granularity "$(getconf PAGESIZE)" -o "$res/expected_placement.json"

: ==== 1+2. placement log and greedy output, offload on and off ====
PROMPT="The history of the Grace Hopper superchip begins with"
GEN=(-m "$MODEL" -p "$PROMPT" -n 128 --temp 0 -s 1 -no-cnv -lv 4 "${EXTRA_ARGS[@]}")
"$build/bin/llama-completion" "${GEN[@]}" "${OFFLOAD[@]}" > "$res/e2e_offload.txt" 2> "$res/e2e_offload.log"
echo "offload rc=$?"
"$build/bin/llama-completion" "${GEN[@]}" > "$res/e2e_base.txt" 2> "$res/e2e_base.log"
echo "baseline rc=$?"
grep -E "placed_buffer_type_new|load_moe_offload|MoE offload|model buffer size|all placed buffers|error" "$res/e2e_offload.log" | grep -v "moe_offload blk" | tail -30
grep -E "moe_offload blk" "$res/e2e_offload.log" | tail -n "$L" | head -8
grep -E "model buffer size|offloaded|fit" "$res/e2e_base.log" | tail -10
python3 "$repo/moe_offload/compare_placement.py" "$res/e2e_offload.log" "$res/expected_placement.json"
if cmp -s "$res/e2e_offload.txt" "$res/e2e_base.txt"; then echo "OUTPUT IDENTICAL"; else echo "OUTPUT DIFFERS"; diff <(tr ' ' '\n' < "$res/e2e_base.txt") <(tr ' ' '\n' < "$res/e2e_offload.txt") | head -20; fi

: ==== 3. llama-server with only the offload options ====
port=$(( 18000 + RANDOM % 1000 ))
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > "$res/hbm_samples.csv" &
smi=$!
"$build/bin/llama-server" -m "$MODEL" --port "$port" -lv 4 "${EXTRA_ARGS[@]}" "${OFFLOAD[@]}" > "$res/server.log" 2>&1 &
srv=$!
for i in $(seq 1 600); do
  curl --noproxy '*' -sf "http://127.0.0.1:$port/health" >/dev/null && break
  kill -0 $srv 2>/dev/null || break
  sleep 1
done
curl --noproxy '*' -s "http://127.0.0.1:$port/health"; echo
kill $smi
awk -F', ' '{ if ($2 > m[$1]) m[$1] = $2 } END { for (g in m) print "peak HBM during load, GPU " g ": " m[g] " MiB" }' "$res/hbm_samples.csv"

node_mem() {
  echo "--- $1"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
  command -v numastat >/dev/null && numastat -p $srv
  python3 - "$srv" <<'EOF'
import re, sys
tot = {}
for line in open(f"/proc/{sys.argv[1]}/numa_maps"):
    kb = int(re.search(r"kernelpagesize_kB=(\d+)", line).group(1)) if "kernelpagesize_kB" in line else 4
    for n, p in re.findall(r" N(\d+)=(\d+)", line):
        tot[int(n)] = tot.get(int(n), 0) + int(p) * kb
for n in sorted(tot):
    print(f"numa_maps node {n}: {tot[n] / 2**20:.2f} GiB")
EOF
}
node_mem "after load"
for i in 1 2 3; do
  curl --noproxy '*' -s "http://127.0.0.1:$port/completion" -d "{\"prompt\": \"$PROMPT\", \"n_predict\": 64, \"temperature\": 0}" | head -c 300; echo
done
node_mem "after warm-up (placement must be unchanged)"
grep -E "placed_buffer_type_new|MoE offload|model buffer size|fit|error|warn" "$res/server.log" | grep -v "moe_offload blk" | tail -30
kill -INT $srv
wait $srv
echo "server exit rc=$?"
grep -E "all placed buffers released|placed" "$res/server.log" | tail -5

set +x
echo "step3 finished $(date -Is); output in $out"
