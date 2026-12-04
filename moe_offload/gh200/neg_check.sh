#!/usr/bin/env bash
# Negative test (counts numbered from 1 instead of 0): must exit non-zero quickly with a "MoE offload" error.
# Diagnoses the step-3 hang: line-buffered output, stdin closed, backtrace if still alive after 60 s.
# usage: MODEL=../gptoss-120b/gpt-oss-120b-MXFP4.gguf bash moe_offload/gh200/neg_check.sh
# Output: moe_offload/gh200/results/neg.txt (+ results/neg/)
source "$(dirname "$0")/env.sh"
MODEL=${MODEL:?set MODEL=/path/to/gpt-oss-120b-MXFP4.gguf}
COUNTS=${COUNTS:-$REPO/moe_offload/SYNTHETIC_counts_gpt-oss-120b.json}
OUT=$RES/neg; mkdir -p "$OUT"
exec > >(tee "$RES/neg.txt") 2>&1
date; hostname; echo "os: $ENV_OS, BUILD=$BUILD"; command -v gdb || echo "(no gdb)"
python3 -c "
import json; d=json.load(open('$COUNTS')); json.dump({str(int(k)+1): v for k, v in d.items()}, open('$OUT/shifted_counts.json','w'))"
SHIFT=(--moe-offload-counts "$OUT/shifted_counts.json" --moe-offload-gpu-experts 10)

run() { # name cmd...
    local name=$1; shift
    echo; echo "==================== $name: $*"
    local t0=$SECONDS
    stdbuf -oL -eL "$@" < /dev/null > "$OUT/$name.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
    if kill -0 $pid 2>/dev/null; then
        echo "STILL RUNNING after 60 s (pid $pid), state: $(ps -o stat=,wchan:32= -p $pid)"
        echo "--- last log lines:"; tail -8 "$OUT/$name.log"
        echo "--- kernel stack:"; cat /proc/$pid/stack 2>&1 | head -15
        if command -v gdb >/dev/null; then
            echo "--- gdb backtrace (main + threads, top frames):"
            gdb -p $pid -batch -ex "thread apply all bt 12" 2>/dev/null | grep -E '^Thread|^#' | head -80
        fi
        kill -INT $pid; sleep 5; kill -0 $pid 2>/dev/null && { echo "SIGINT ignored, SIGKILL"; kill -9 $pid; }
        wait $pid 2>/dev/null; echo "RESULT $name: HANG (exit $?)"
        return
    fi
    wait $pid; local rc=$?
    echo "exit code $rc after $((SECONDS - t0)) s"
    grep -m2 -E 'MoE offload' "$OUT/$name.log"
    echo "--- last log lines:"; tail -4 "$OUT/$name.log"
    if [ $rc -ne 0 ] && grep -q 'MoE offload: .*not a MoE layer' "$OUT/$name.log"; then echo "RESULT $name: PASS"; else echo "RESULT $name: FAIL"; fi
}

run completion       "$BIN/llama-completion" -lv 4 -no-cnv -m "$MODEL" -ngl 999 -n 1 -p hi "${SHIFT[@]}"
run completion_nofit "$BIN/llama-completion" -lv 4 -no-cnv -m "$MODEL" -ngl 999 -n 1 -p hi -fit off "${SHIFT[@]}"
run server           "$BIN/llama-server" -lv 4 -m "$MODEL" -ngl 999 -c 4096 --port 8472 "${SHIFT[@]}"
echo "==== done: $RES/neg.txt"
