#!/usr/bin/env bash
# Step 2: build + unit tests. Output: moe_offload/gh200/results/step2.txt
source "$(dirname "$0")/env.sh"
exec > >(tee "$RES/step2.txt") 2>&1
date; hostname; echo "env: $ENV_OS, container: $ENV_CTR, BUILD=$BUILD"; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
bash "$REPO/moe_offload/gh200/build.sh" && echo "BUILD OK" || echo "BUILD FAILED"
bash "$REPO/moe_offload/gh200/unit_test.sh"
echo "==== done: $RES/step2.txt"
