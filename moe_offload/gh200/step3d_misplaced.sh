#!/usr/bin/env bash
# Round trip 3d: why 131 MiB of the device ranges land on the host node (deterministic, independent of context size)
#   1. kernel facts: THP / large folio (mTHP) settings, memory zones of the HBM node
#   2. placement_replay: the same ranges, mbind + memcpy only (no llama.cpp, no CUDA), with and without MADV_NOHUGEPAGE
#   3. llama-completion with GGML_CUDA_PLACED_VERIFY=2: node of every page per tensor right after its data is written,
#      and at release, with samples of the misplaced pages
# Usage (repo root, GH200 node, GPU idle):
#   bash moe_offload/gh200/step3d_misplaced.sh MODEL.gguf [COUNTS.json]
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
res="$here/results"
out="$res/step3d.txt"
exec > >(tee "$out") 2>&1
echo "step3d started $(date -Is) on $(hostname)"
. "$here/gpu_idle_guard.sh"

MODEL="${1:?usage: step3d_misplaced.sh MODEL.gguf [COUNTS.json]}"
COUNTS="${2:-$res/counts.SYNTHETIC.json}"
BUDGET="${BUDGET:---moe-offload-gpu-experts 1152}"
read -r -a BUDGET_ARGS <<< "$BUDGET"
set -x
gpu_idle_guard

: ==== 1. kernel facts ====
uname -r
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
for d in /sys/kernel/mm/transparent_hugepage/hugepages-*; do echo "$d: $(cat "$d/enabled" 2>/dev/null)"; done
grep -E "^Node 1|zone" /proc/zoneinfo | grep -A1 -E "Node 1," | head -12
grep -E "AnonHugePages|FileHugePages" /sys/devices/system/node/node1/meminfo /sys/devices/system/node/node0/meminfo

: ==== 2. replay without llama.cpp ====
tmp=$(mktemp -d)
g++ -O2 -std=c++17 -o "$tmp/placement_replay" "$here/placement_replay.cpp"
python3 "$here/replay_ranges.py" "$MODEL" "$(getconf PAGESIZE)" > "$tmp/ranges.txt"
grep -c "^R" "$tmp/ranges.txt"
"$tmp/placement_replay" "$tmp/ranges.txt" 1 0
"$tmp/placement_replay" "$tmp/ranges.txt" 1 0 nohuge
rm -rf "$tmp"

: ==== 3. llama.cpp, verify per tensor after load and at release ====
cmake --build "$build" -j"${JOBS:-$(nproc)}" --target llama-completion > "$res/step3d_build.log" 2>&1
echo "build rc=$?"
grep -E "error|warning:" "$res/step3d_build.log" | head -20
GGML_CUDA_PLACED_VERIFY=2 "$build/bin/llama-completion" -m "$MODEL" -p "The history of the Grace Hopper superchip begins with" \
    -n 16 --temp 0 -s 1 -no-cnv -lv 4 -c 4096 --moe-offload-counts "$COUNTS" "${BUDGET_ARGS[@]}" --moe-offload-backend numa \
    > "$res/misplaced.txt" 2> "$res/misplaced.log"
echo "rc=$?"
grep -cE "verify: blk\." "$res/misplaced.log"
grep -E "verify: blk\." "$res/misplaced.log" | grep -vE " 0.00 MiB on other nodes, 0.00 MiB not present; host ranges: [0-9.]+ MiB on node 0, 0.00 MiB on other nodes" | head -12
grep -E "verify: blk\..*misplaced" "$res/misplaced.log" | head -6
grep -E "verify: at release" "$res/misplaced.log"

set +x
echo "step3d finished $(date -Is); output in $out"
