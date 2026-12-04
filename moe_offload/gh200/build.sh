#!/usr/bin/env bash
# configure + build the CUDA tools, the unit test and the placed buffer test (Release, sm_90)
set -x
source "$(dirname "$0")/common.sh"
nvcc --version | tail -1
cmake -S "$REPO" -B "$BUILD" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON || exit 1
time cmake --build "$BUILD" -j "$(nproc)" --target llama-completion llama-perplexity llama-server llama-batched-bench test-moe-offload test-backend-ops || exit 1
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
g++ -std=c++17 -O2 -Wall -I "$REPO/include" -I "$REPO/ggml/include" -I "$CUDA_HOME/include" \
    "$REPO/moe_offload/gh200/test_placed_buffer.cpp" -o "$BIN/test_placed_buffer" \
    -L "$BIN" -lllama -lggml -lggml-base -L "$CUDA_HOME/lib64" -lcudart -lcuda -Wl,-rpath,"$BIN" || exit 1
echo BUILD OK
