#!/usr/bin/env bash
# CPU unit test + backend probe + MoE buffer type test on the GPU
source "$(dirname "$0")/env.sh"
set -x
cd "$REPO"
"$BIN/test-moe-offload" 2>&1 | tail -5

TMP=$(mktemp -d)
nvcc -O2 -o "$TMP/backend_probe" moe_offload/gh200/backend_probe.cu -lcuda && "$TMP/backend_probe"

g++ -O2 -std=c++17 -o "$TMP/moe_buft_test" moe_offload/gh200/moe_buft_test.cpp -I ggml/include -L "$BIN" -lggml -lggml-base -Wl,-rpath,"$BIN" || echo "moe_buft_test: BUILD FAILED"
for cfg in "numa gpu-up misaligned" "numa gpu-down misaligned" "auto gpu-up misaligned" "uvm gpu-up misaligned" "egm gpu-up misaligned" "egm gpu-up aligned" "auto gpu-up aligned"; do
    "$TMP/moe_buft_test" $cfg 2>&1 | grep -vE '^ggml_cuda_init|^  Device'
done
rm -rf "$TMP"
