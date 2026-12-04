#!/usr/bin/env bash
# Rebuild in the current environment, run unit tests (step 2), then the e2e check (step 3).
# usage: MODEL=../gptoss-120b/gpt-oss-120b-MXFP4.gguf [COUNTS=...] bash moe_offload/gh200/step23.sh
source "$(dirname "$0")/env.sh"
: "${MODEL:?set MODEL=/path/to/gpt-oss-120b-MXFP4.gguf}"
bash "$REPO/moe_offload/gh200/step2.sh"
if ! grep -q '^BUILD OK' "$RES/step2.txt"; then echo "step 2 build failed, not running step 3 (see $RES/step2.txt)"; exit 1; fi
MODEL="$MODEL" bash "$REPO/moe_offload/gh200/e2e_check.sh"
