#!/usr/bin/env bash
# Step 2 (Phases 4-5): build, unit tests, placed buffer test, then the end-to-end check if MODEL is set.
# Run on a GH200 node from anywhere:  MODEL=/path/to/gpt-oss-120b.gguf bash moe_offload/gh200/step2.sh
# Output: moe_offload/gh200/results/step2.txt (+ e2e_*/ppl_*/server_* logs next to it)
source "$(dirname "$0")/common.sh"
exec > >(tee "$RES/step2.txt") 2>&1
set -x
date; hostname
git -C "$REPO" rev-parse --abbrev-ref HEAD; git -C "$REPO" log -1 --oneline; git -C "$REPO" status --short | head -30
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
bash "$REPO/moe_offload/gh200/build.sh" > "$RES/build.log" 2>&1
echo "build exit code: $?"; tail -5 "$RES/build.log"
grep -E "error|warning: " "$RES/build.log" | grep -v "^--" | head -20
bash "$REPO/moe_offload/gh200/unit_test.sh"
if [ -n "${MODEL:-}" ]; then
    ls -la "$MODEL"
    bash "$REPO/moe_offload/gh200/e2e_check.sh"
else
    echo "MODEL not set: end-to-end check skipped"
fi
date
