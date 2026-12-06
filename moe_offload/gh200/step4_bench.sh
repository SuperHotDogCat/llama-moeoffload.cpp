#!/usr/bin/env bash
# Round trip 4: prefill / decode speed and peak HBM: default launch (everything on the GPU if it fits), MoE offload at
# several budgets, and the existing CPU offload (--cpu-moe).
# Usage (repo root, GH200 node):
#   BUDGETS="10 20 40" bash moe_offload/gh200/step4_bench.sh MODEL.gguf COUNTS.json
# BUDGETS are GiB per GPU. NPL = parallel sequences (default 1,4,16). EXTRA as in step3.
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
mkdir -p "$res"
out="$res/step4.txt"
exec > >(tee "$out") 2>&1
echo "step4 started $(date -Is) on $(hostname)"
. "$here/gpu_idle_guard.sh"
gpu_idle_guard

MODEL="${1:?usage: step4_bench.sh MODEL.gguf COUNTS.json}"
COUNTS="${2:?usage: step4_bench.sh MODEL.gguf COUNTS.json}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
NPL="${NPL:-1,4,16}"
BENCH=(-m "$MODEL" -npp 512 -ntg 128 -npl "$NPL" -c 16384 -lv 4 "${EXTRA_ARGS[@]}")

run() {
  local name="$1"; shift
  echo "==== $name: $*"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > "$res/bench_$name.hbm" &
  local smi=$!
  "$build/bin/llama-batched-bench" "${BENCH[@]}" "$@" > "$res/bench_$name.txt" 2> "$res/bench_$name.log"
  echo "rc=$?"
  kill $smi
  awk -F', ' '{ if ($2 > m[$1]) m[$1] = $2 } END { for (g in m) print "peak HBM GPU " g ": " m[g] " MiB" }' "$res/bench_$name.hbm"
  grep -E "MoE offload:|fit" "$res/bench_$name.log" | tail -3
  grep -E "^\|" "$res/bench_$name.txt"
}

run baseline
for gib in ${BUDGETS:-10 20 40}; do
  run "offload_${gib}gib" --moe-offload-counts "$COUNTS" --moe-offload-gpu-budget-gib "$gib"
done
run cpu_moe --cpu-moe

echo "step4 finished $(date -Is); output in $out"
