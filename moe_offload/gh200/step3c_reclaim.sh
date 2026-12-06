#!/usr/bin/env bash
# Round trip 3c, follow-up of step3b:
#   1. probe: do pages mbind'ed to the HBM node move away when cudaMalloc later needs HBM? GPU read bandwidth of egm memory
#   2. llama-completion with the numa backend, small vs default context (KV cache allocated after the weights):
#      device-range pages on another node at exit (GGML_CUDA_PLACED_VERIFY=1)
# Usage (repo root, GH200 node, GPU idle):
#   bash moe_offload/gh200/step3c_reclaim.sh MODEL.gguf [COUNTS.json]
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
out="$res/step3c.txt"
exec > >(tee "$out") 2>&1
echo "step3c started $(date -Is) on $(hostname)"
. "$here/gpu_idle_guard.sh"

MODEL="${1:?usage: step3c_reclaim.sh MODEL.gguf [COUNTS.json]}"
COUNTS="${2:-$res/counts.SYNTHETIC.json}"
BUDGET="${BUDGET:---moe-offload-gpu-experts 1152}"
read -r -a BUDGET_ARGS <<< "$BUDGET"
set -x
gpu_idle_guard
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

: ==== 1. probe: reclaim and egm bandwidth ====
tmp=$(mktemp -d)
nvcc -O2 -o "$tmp/placement_probe" "$here/placement_probe.cu" -lcuda && PROBE_EXTRA=1 "$tmp/placement_probe"
rm -rf "$tmp"

: ==== 2. numa residency vs context size ====
GEN=(-m "$MODEL" -p "The history of the Grace Hopper superchip begins with" -n 32 --temp 0 -s 1 -no-cnv -lv 4
     --moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" --moe-offload-backend numa)
for ctx in 512 0; do
  GGML_CUDA_PLACED_VERIFY=1 "$build/bin/llama-completion" "${GEN[@]}" -c $ctx > "$res/reclaim_c$ctx.txt" 2> "$res/reclaim_c$ctx.log"
  echo "c=$ctx rc=$?"
  grep -E "projected|KV buffer size|compute buffer size|verify:" "$res/reclaim_c$ctx.log"
done

set +x
echo "step3c finished $(date -Is); output in $out"
