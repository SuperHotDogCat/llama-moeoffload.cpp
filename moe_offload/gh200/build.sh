#!/usr/bin/env bash
# configure + build llama.cpp with CUDA for GH200 (sm_90) into $BUILD
source "$(dirname "$0")/env.sh"
set -x
cd "$REPO"
[ -n "$CMAKE" ] || { echo "no working cmake on PATH (set CMAKE=/path/to/cmake)"; which -a cmake; exit 1; }
echo "env: $ENV_OS, container: $ENV_CTR, BUILD=$BUILD"
"$CMAKE" --version | head -1
command -v nvcc >/dev/null || { echo "nvcc not on PATH (load the CUDA module / use a CUDA image)"; exit 1; }
nvcc --version | tail -2; ${CXX:-g++} --version | head -1
git log -1 --format='%H %s' 2>/dev/null; git status --short | head -30
"$CMAKE" -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_BUILD_TESTS=ON -DGGML_NATIVE=ON || exit 1
"$CMAKE" --build "$BUILD" -j "$(nproc)" --target llama-server llama-completion llama-perplexity llama-batched-bench test-moe-offload > "$BUILD/build.log" 2>&1
rc=$?
grep -E 'error|warning: |FAILED' "$BUILD/build.log" | tail -40
[ $rc = 0 ] || { echo "cmake --build failed (rc=$rc), tail of $BUILD/build.log:"; tail -20 "$BUILD/build.log"; exit 1; }
"$BIN/llama-server" --version 2>&1 | tail -2
test -x "$BIN/llama-server" && test -x "$BIN/test-moe-offload"
echo "$ENV_OS (container: $ENV_CTR)" > "$BUILD/.build_os" 2>/dev/null || true
