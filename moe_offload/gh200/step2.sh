#!/usr/bin/env bash
# Round trip 2: CUDA build, placed-buffer unit test (with the GPU part), sanitizer, regression of the default path.
# Run from the repository root on a GH200 node: bash moe_offload/gh200/step2.sh
set -u
cd "$(dirname "$0")/../.."
out=moe_offload/gh200/results/step2.txt
mkdir -p "$(dirname "$out")"
BUILD=${BUILD:-build-gh200}
JOBS=${JOBS:-$(nproc)}

{
    set -x
    date -Is; hostname; git rev-parse HEAD; git status --short | head -50
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

    # 1. build
    cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_CURL=OFF
    time cmake --build "$BUILD" -j "$JOBS" --target llama-cli llama-server llama-perplexity llama-bench test-moe-placement test-llama-archs test-backend-ops 2>&1 | grep -E 'error|warning: |FAILED|Linking CXX executable bin/(test-moe|llama-cli)' | head -100
    echo "build exit: ${PIPESTATUS[0]}"

    # 2. unit test: selection vs plan_placement.py, page ranges, count file, mul_mat_id on a placed buffer vs CPU
    #    (the ggml log shows the NUMA nodes, mbind failures and the page check of each placed buffer)
    "$BUILD"/bin/test-moe-placement 2>&1 | grep -vE '^\s*$' | tail -80
    echo "test-moe-placement exit: ${PIPESTATUS[0]}"

    # 3. CUDA memory errors and leaks (mmap/mbind memory is checked by the live byte counter in the test)
    if command -v compute-sanitizer >/dev/null; then
        compute-sanitizer --tool memcheck --leak-check full "$BUILD"/bin/test-moe-placement 2>&1 | tail -25
    else
        echo "compute-sanitizer not found"
    fi

    # 4. regression of the default path on CUDA: mul_mat_id kernels and MoE architectures
    "$BUILD"/bin/test-backend-ops -o MUL_MAT_ID -b CUDA0 2>&1 | tail -5
    "$BUILD"/bin/test-llama-archs -a '^(qwen3moe|deepseek2|gpt-oss|llama)$' 2>&1 | tail -30
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"
