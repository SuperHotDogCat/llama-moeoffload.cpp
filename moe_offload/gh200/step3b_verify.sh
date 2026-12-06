#!/usr/bin/env bash
# Round trip 3b, follow-up of step3 (same model, counts and budget):
#   1. what used ~22 GB of HBM before llama.cpp started (other processes, page cache on the HBM node)
#   2. where the pages of every placed range are at exit (GGML_CUDA_PLACED_VERIFY=1), numa backend
#   3. the egm backend end to end: greedy output == step3 baseline
# Usage (repo root, GH200 node, after step3):
#   bash moe_offload/gh200/step3b_verify.sh MODEL.gguf [COUNTS.json]
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
out="$res/step3b.txt"
exec > >(tee "$out") 2>&1
echo "step3b started $(date -Is) on $(hostname)"

MODEL="${1:?usage: step3b_verify.sh MODEL.gguf [COUNTS.json]}"
COUNTS="${2:-$res/counts.SYNTHETIC.json}"
BUDGET="${BUDGET:---moe-offload-gpu-experts 1152}"
read -r -a BUDGET_ARGS <<< "$BUDGET"
set -x

: ==== rebuild ====
cmake --build "$build" -j"${JOBS:-$(nproc)}" --target llama-completion llama-server llama-batched-bench > "$res/step3b_build.log" 2>&1
echo "build rc=$?"
grep -E "error|warning:" "$res/step3b_build.log" | head -20

: ==== 1. HBM in use before llama.cpp starts ====
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi
numastat -m | grep -E "Node|MemTotal|MemFree|MemUsed|FilePages|AnonPages|Shmem|KReclaimable|SUnreclaim|HugePages_Total"
grep -E "^(Cached|Buffers|AnonPages|Shmem):" /proc/meminfo

GEN=(-m "$MODEL" -p "The history of the Grace Hopper superchip begins with" -n 128 --temp 0 -s 1 -no-cnv -lv 4)

: ==== 2. page residency of the placed ranges, numa ====
GGML_CUDA_PLACED_VERIFY=1 "$build/bin/llama-completion" "${GEN[@]}" --moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" \
    --moe-offload-backend numa > "$res/verify_numa.txt" 2> "$res/verify_numa.log"
echo "numa rc=$?"
grep -E "placed_buffer_type_new|boundaries rounded|MoE offload:|verify|all placed buffers|error" "$res/verify_numa.log"
grep -oE "gpu_gib=[0-9.]+" "$res/verify_numa.log" | awk -F= '{ s += $2 } END { printf "device ranges per the placement log: %.3f GiB = %.2f MiB\n", s, s * 1024 }'
cmp -s "$res/verify_numa.txt" "$res/e2e_base.txt" && echo "numa OUTPUT IDENTICAL to step3 baseline" || echo "numa OUTPUT DIFFERS"

: ==== 3. egm backend end to end ====
"$build/bin/llama-completion" "${GEN[@]}" --moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" \
    --moe-offload-backend egm > "$res/verify_egm.txt" 2> "$res/verify_egm.log"
echo "egm rc=$?"
grep -E "placed_buffer_type_new|boundaries rounded|MoE offload:|model buffer size|projected|eval time|all placed buffers|error" "$res/verify_egm.log"
python3 "$repo/moe_offload/compare_placement.py" "$res/verify_egm.log" "$res/expected_placement.json"
cmp -s "$res/verify_egm.txt" "$res/e2e_base.txt" && echo "egm OUTPUT IDENTICAL to step3 baseline" || echo "egm OUTPUT DIFFERS"
grep -E "eval time" "$res/verify_numa.log" "$res/e2e_base.log"

: ==== HBM after ====
nvidia-smi --query-gpu=index,memory.used --format=csv
set +x
echo "step3b finished $(date -Is); output in $out"
