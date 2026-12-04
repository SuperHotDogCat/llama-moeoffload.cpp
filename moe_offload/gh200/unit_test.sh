#!/usr/bin/env bash
# CPU unit test, oracle comparison, placed buffer test on the GPU, existing MUL_MAT_ID op tests
set -x
source "$(dirname "$0")/common.sh"
"$BIN/test-moe-offload" | tail -7
python3 "$REPO/moe_offload/check_oracle.py" "$BIN/test-moe-offload" 300
"$BIN/test_placed_buffer"
echo "test_placed_buffer exit code: $?"
"$BIN/test-backend-ops" test -o MUL_MAT_ID -b CUDA0 2>&1 | tail -4
