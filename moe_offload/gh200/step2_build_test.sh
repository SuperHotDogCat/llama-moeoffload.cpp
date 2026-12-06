#!/usr/bin/env bash
# Round trip 2: CUDA build, CPU unit test, placed buffer test on the GPU (+ compute-sanitizer), existing MUL_MAT_ID kernel test.
# Run on a GH200 compute node from the repo root:  bash moe_offload/gh200/step2_build_test.sh
# BUILD_DIR (default build-gh200) and JOBS (default nproc) may be set.
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$repo/build-gh200}"
mkdir -p "$here/results"
out="$here/results/step2.txt"
exec > >(tee "$out") 2>&1
echo "step2 started $(date -Is) on $(hostname)"
set -x

git -C "$repo" log -1 --oneline
git -C "$repo" status --short | head -30
nvcc --version | tail -2
cmake --version | head -1

cmake -S "$repo" -B "$build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON > "$here/results/step2_cmake.log" 2>&1 || tail -40 "$here/results/step2_cmake.log"
time cmake --build "$build" -j"${JOBS:-$(nproc)}" --target \
    llama-completion llama-server llama-batched-bench test-moe-offload test-placed-buffer test-backend-ops \
    > "$here/results/step2_build.log" 2>&1
build_rc=$?
grep -E "error|warning:" "$here/results/step2_build.log" | grep -v "^--" | head -40
[ $build_rc -eq 0 ] || tail -40 "$here/results/step2_build.log"

: ==== CPU unit test: selection vs plan_placement.py, page rounding ====
"$build/bin/test-moe-offload"

: ==== placed buffer on the GPU: numa and egm, mul_mat_id vs CPU, page nodes, alloc/free loop ====
"$build/bin/test-placed-buffer" -v

: ==== leak check of the CUDA allocations of the egm kind ====
if command -v compute-sanitizer >/dev/null; then
  compute-sanitizer --tool memcheck --leak-check full "$build/bin/test-placed-buffer" 2>&1 | tail -25
else
  echo "compute-sanitizer not found"
fi

: ==== existing MUL_MAT_ID kernel test, unchanged code path ====
"$build/bin/test-backend-ops" test -o MUL_MAT_ID -b CUDA0 2>&1 | tail -5

set +x
echo "step2 finished $(date -Is); output in $out"
