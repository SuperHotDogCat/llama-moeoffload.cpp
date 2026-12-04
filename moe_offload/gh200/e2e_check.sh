#!/usr/bin/env bash
# Round trip 3: end-to-end check with a real model: same output with offload off and on, placement equal to the oracle,
# pages on the right NUMA nodes after the runs, device memory use.
# usage (repo root, GH200 node): MODEL=/path/to/model.gguf [COUNTS=...] bash moe_offload/gh200/e2e_check.sh
cd "$(dirname "$0")/../.." || exit 1
source moe_offload/gh200/env.sh
: "${MODEL:?set MODEL to the GGUF file (first split)}"
COUNTS=${COUNTS:-moe_offload/counts_SYNTHETIC_gpt-oss-120b.json}
OUT=$RES/step3_e2e.txt
PROMPT="The history of the Grace Hopper superchip begins with"
COMMON="-m $MODEL -ngl 999 -fit off --seed 1"

# run NAME CMD...: runs CMD, samples device memory and /proc/PID/numa_maps while it runs
run() {
  local name=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $RES/e2e_${name}_smi.txt 2>/dev/null &
  local smi=$!
  [ -x "$1" ] || { echo "[$name] missing binary $1"; kill $smi; return 1; }
  "$@" > $RES/e2e_${name}.out 2> $RES/e2e_${name}.log &
  local pid=$! first=""
  while kill -0 $pid 2>/dev/null; do
    if cp /proc/$pid/numa_maps $RES/e2e_${name}_numa_maps.tmp 2>/dev/null; then
      if [ -z "$first" ] && grep -q "bind:" $RES/e2e_${name}_numa_maps.tmp; then cp $RES/e2e_${name}_numa_maps.tmp $RES/e2e_${name}_numa_maps.first; first=1; fi
      mv $RES/e2e_${name}_numa_maps.tmp $RES/e2e_${name}_numa_maps.last
    fi
    sleep 2
  done
  wait $pid; local rc=$?
  kill $smi 2>/dev/null
  echo "[$name] rc=$rc peak device memory $(sort -n $RES/e2e_${name}_smi.txt | tail -1) MiB"
  grep -E "MoE offload: (expert size|[0-9]+ of|CUDA[0-9]: placed)|MoE offload: blk.0.ffn|error|failed" $RES/e2e_${name}.log | head -12
}

{
  echo "date: $(date -Is) model: $MODEL counts: $COUNTS"
  ls -la $MODEL
  PPL_TEXT=$RES/ppl_text.txt
  cat README.md docs/build.md docs/*.md 2>/dev/null | head -c 400000 > $PPL_TEXT

  for cfg in base off20 pl32; do
    case $cfg in
      base)  OPT="" ;;
      off20) OPT="--moe-offload-counts $COUNTS --moe-offload-gpu-budget-gib 20" ;;
      pl32)  OPT="--moe-offload-counts $COUNTS --moe-offload-gpu-experts-per-layer 32 --moe-offload-numa-rounding gpu-down" ;;
    esac
    echo "==== $cfg: $OPT"
    LLAMA_MOE_OFFLOAD_DUMP=$RES/placement_${cfg}.json run ${cfg}_gen $BIN/llama-completion $COMMON $OPT -no-cnv --temp 0 -n 96 -p "$PROMPT" --no-display-prompt
    run ${cfg}_ppl $BIN/llama-perplexity $COMMON $OPT -f $PPL_TEXT -c 512 --chunks 16 -b 512
    grep -E "Final estimate" $RES/e2e_${cfg}_ppl.out $RES/e2e_${cfg}_ppl.log | head -2
    if [ "$cfg" != base ]; then
      echo "-- placement vs oracle"
      case $cfg in
        off20) python3 moe_offload/compare_placement.py $RES/placement_${cfg}.json $COUNTS --gpu-budget-gib 20 ;;
        pl32)  python3 moe_offload/compare_placement.py $RES/placement_${cfg}.json $COUNTS --gpu-experts-per-layer 32 ;;
      esac
      echo "-- pages after load (first snapshot) and at the end of the perplexity run"
      [ -f $RES/e2e_${cfg}_ppl_numa_maps.first ] && python3 moe_offload/numa_maps_check.py $RES/e2e_${cfg}_ppl_numa_maps.first
      [ -f $RES/e2e_${cfg}_ppl_numa_maps.last ]  && python3 moe_offload/numa_maps_check.py $RES/e2e_${cfg}_ppl_numa_maps.last
      echo "-- output vs base"
      if [ -s $RES/e2e_base_gen.out ] && cmp -s $RES/e2e_base_gen.out $RES/e2e_${cfg}_gen.out; then echo "GENERATION_IDENTICAL=PASS"; else echo "GENERATION_IDENTICAL=FAIL"; diff <(fold -w 100 $RES/e2e_base_gen.out) <(fold -w 100 $RES/e2e_${cfg}_gen.out) | head -10; fi
      ppl_base=$(cat $RES/e2e_base_ppl.out $RES/e2e_base_ppl.log | grep -oE "\[[0-9]+\][0-9.]+" | tr '\n' ' ')
      ppl_cfg=$(cat $RES/e2e_${cfg}_ppl.out $RES/e2e_${cfg}_ppl.log | grep -oE "\[[0-9]+\][0-9.]+" | tr '\n' ' ')
      echo "ppl chunks base: $ppl_base"; echo "ppl chunks $cfg: $ppl_cfg"
      if [ -n "$ppl_base" ] && [ "$ppl_base" = "$ppl_cfg" ]; then echo "PPL_IDENTICAL=PASS"; else echo "PPL_IDENTICAL=FAIL"; fi
    fi
  done
  echo "==== base generation"
  head -c 600 $RES/e2e_base_gen.out; echo
} 2>&1 | tee $OUT
echo "Wrote $OUT"
