#!/usr/bin/env bash
# Step 3: rerun only the end-to-end check (no rebuild).
# Run on a GH200 node from the repo root:  MODEL=/path/to/gpt-oss-120b.gguf bash moe_offload/gh200/step3_e2e.sh
# Output: moe_offload/gh200/results/step3.txt
source "$(dirname "$0")/common.sh"
exec > >(tee "$RES/step3.txt") 2>&1
date; hostname; echo "no_proxy=$no_proxy"
bash "$REPO/moe_offload/gh200/e2e_check.sh"
date
