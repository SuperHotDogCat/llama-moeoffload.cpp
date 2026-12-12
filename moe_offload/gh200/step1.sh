#!/usr/bin/env bash
# Round trip 1: GH200 environment, CUDA build, unit test (with the GPU part), sanitizer, regression of the default path.
# Run from the repository root on a GH200 node: bash moe_offload/gh200/step1.sh
set -u
cd "$(dirname "$0")/../.."
out=moe_offload/gh200/results/step1.txt
mkdir -p "$(dirname "$out")"
BUILD=${BUILD:-build-gh200}
JOBS=${JOBS:-$(nproc)}
{
    echo "date: $(date -Is)  host: $(hostname)  commit: $(git rev-parse HEAD 2>/dev/null)"
    git status --short | head -40

    # 1. environment (read-only): driver NUMA mode, ATS, NUMA nodes, THP, UVM migration knobs
    bash moe_offload/gh200/step1_env_check.sh
    cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null | sed 's/^/THP: /'
    cat /proc/sys/kernel/numa_balancing 2>/dev/null | sed 's/^/numa_balancing: /'
    getconf PAGESIZE | sed 's/^/page size: /'

    set -x
    # 2. build; a cache configured under another path of the same directory (/home/... vs /workspace/...) is rejected by cmake, so start over
    if [ -f "$BUILD/CMakeCache.txt" ] && ! grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD" "$BUILD/CMakeCache.txt"; then
        grep CMAKE_HOME_DIRECTORY "$BUILD/CMakeCache.txt"
        rm -rf "$BUILD"
    fi
    cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_CURL=OFF
    time cmake --build "$BUILD" -j "$JOBS" --target llama-completion llama-perplexity llama-batched-bench test-moe-placement test-llama-archs test-backend-ops test-arg-parser 2>&1 \
        | grep -E 'error|warning: |FAILED' | head -100
    echo "build exit: ${PIPESTATUS[0]}"

    # 3. unit test: selection vs plan_placement.py, page ranges, mapping, count file,
    #    mul_mat_id (F32, BF16, Q4_0, Q8_0, MXFP4) on a placed mapping wrapped as a plain CUDA0 buffer vs CPU,
    #    page check after load and after compute, free while kernels are queued, live bytes back to 0
    "$BUILD"/bin/test-moe-placement 2>&1 | grep -vE '^\s*$' | tail -120
    echo "test-moe-placement exit: ${PIPESTATUS[0]}"

    # 4. CUDA memory errors and leaks (mmap/mbind memory is checked by the live byte counter in the test)
    CS=$(command -v compute-sanitizer || ls /usr/local/cuda/bin/compute-sanitizer 2>/dev/null)
    if [ -n "$CS" ]; then "$CS" --tool memcheck --leak-check full "$BUILD"/bin/test-moe-placement 2>&1 | tail -12; else echo "compute-sanitizer not found"; fi

    # 5. regression of the default path on CUDA
    "$BUILD"/bin/test-backend-ops -o MUL_MAT_ID -b CUDA0 2>&1 | tail -4
    "$BUILD"/bin/test-llama-archs -a '^(qwen3moe|deepseek2|gpt-oss|llama)$' 2>&1 | tail -20
    "$BUILD"/bin/test-arg-parser 2>&1 | tail -2
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"
