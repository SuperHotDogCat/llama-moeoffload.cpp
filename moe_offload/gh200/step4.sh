#!/usr/bin/env bash
# Round trip 4: is the 8/32-sequence decode gap to L5 caused by this design or by upstream changes since L5's commit?
# Runs the L5 binary (placed buffer type, commit 90a6562) and this binary alternately, twice, with the same real counts and budget.
# Run from the repository root on a GH200 node, after step3.sh: bash moe_offload/gh200/step4.sh
set -u
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf}
L6=${BUILD:-build-gh200}/bin/llama-batched-bench
L5=${L5_BENCH:-../../llamacpp5/llama.cpp/build-gh200/bin/llama-batched-bench}
COUNTS=moe_offload/gh200/results/step3-logs/calib.counts.json
RES=moe_offload/gh200/results
out=$RES/step4.txt
logs=$RES/step4-logs
mkdir -p "$logs"
BB="-npp 512 -ntg 128 -npl 1,8,32 -c 20480"
{
    date -Is; hostname; git rev-parse HEAD
    ls -la "$L5" "$L6" "$COUNTS" || exit 1
    nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv
    for rep in 1 2; do
        for bin in L5 L6; do
            exe=${!bin}
            for cfg in offload25 cache25 baseline; do
                case $cfg in
                    offload25) opts="--moe-offload-counts $COUNTS --moe-cache-mib 14523" ;;
                    cache25)   opts="--cpu-moe --moe-cache-mib 14523" ;;
                    baseline)  opts="" ;;
                esac
                name=${bin}_${cfg}_$rep
                "$exe" -m "$MODEL" $BB $opts > "$logs/$name.log" 2>&1
                echo "== $name: exit $?"
                grep -E '^\| +512' "$logs/$name.log" | awk -F'|' '{printf "  B=%-3s PP %8s t/s  TG %8s t/s\n", $4+0, $7, $9}'
                grep -E 'llama_moe_offload_alloc|placed_buffer|hit rate|verify: after load' "$logs/$name.log" | cut -c1-220 | head -3
            done
        done
    done
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"
