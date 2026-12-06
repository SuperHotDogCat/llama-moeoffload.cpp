#!/usr/bin/env bash
# Round trip 3e: the THP fix (numa regions use MADV_NOHUGEPAGE)
#   1. test-placed-buffer incl. the new numa_thp regression test; then with the fix disabled (must FAIL numa_thp)
#   2. gpt-oss with the numa backend: 0 MiB of device ranges on other nodes, no "resident before placement"
#      warning, output identical to the step3 baseline
# Usage (repo root, GH200 node, GPU idle):
#   bash moe_offload/gh200/step3e_thp_fix.sh MODEL.gguf [COUNTS.json]
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
out="$res/step3e.txt"
exec > >(tee "$out") 2>&1
echo "step3e started $(date -Is) on $(hostname)"
. "$here/gpu_idle_guard.sh"

MODEL="${1:?usage: step3e_thp_fix.sh MODEL.gguf [COUNTS.json]}"
COUNTS="${2:-$res/counts.SYNTHETIC.json}"
BUDGET="${BUDGET:---moe-offload-gpu-experts 1152}"
read -r -a BUDGET_ARGS <<< "$BUDGET"
set -x
gpu_idle_guard

: ==== rebuild ====
cmake --build "$build" -j"${JOBS:-$(nproc)}" --target test-placed-buffer test-moe-offload llama-completion llama-server llama-batched-bench \
    > "$res/step3e_build.log" 2>&1
echo "build rc=$?"
grep -E "error|warning:" "$res/step3e_build.log" | head -20

: ==== 1. unit tests, fix on, then fix off ====
"$build/bin/test-moe-offload" | tail -6
"$build/bin/test-placed-buffer" -v 2>&1 | grep -vE "placed_buffer_free_buffer"
echo "--- fix disabled (GGML_CUDA_PLACED_ALLOW_THP=1): numa_thp must FAIL"
GGML_CUDA_PLACED_ALLOW_THP=1 "$build/bin/test-placed-buffer" -v 2>&1 | grep -vE "placed_buffer_free_buffer" | grep -E "numa_thp|ranges,|THP|FAIL|failures"

: ==== 2. gpt-oss, numa backend ====
GGML_CUDA_PLACED_VERIFY=1 "$build/bin/llama-completion" -m "$MODEL" -p "The history of the Grace Hopper superchip begins with" \
    -n 128 --temp 0 -s 1 -no-cnv -lv 4 --moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" --moe-offload-backend numa \
    > "$res/thpfix.txt" 2> "$res/thpfix.log"
echo "rc=$?"
grep -E "resident before placement" "$res/thpfix.log" | head -5
grep -E "verify:|load time|eval time|all placed buffers" "$res/thpfix.log"
cmp -s "$res/thpfix.txt" "$res/e2e_base.txt" && echo "OUTPUT IDENTICAL to step3 baseline" || echo "OUTPUT DIFFERS"
grep -E "load time" "$res/e2e_offload.log" "$res/e2e_base.log"

set +x
echo "step3e finished $(date -Is); output in $out"
