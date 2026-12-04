#!/usr/bin/env bash
# Round trip 4: prefill / decode speed and peak device memory: all on GPU, MoE offload at several budgets, and the existing --n-cpu-moe.
# usage (repo root, GH200 node): MODEL=/path/to/model.gguf [COUNTS=...] [BUDGETS="40 20 10"] [NCMOE="36 18"] bash moe_offload/gh200/bench.sh
cd "$(dirname "$0")/../.." || exit 1
source moe_offload/gh200/env.sh
: "${MODEL:?set MODEL to the GGUF file (first split)}"
COUNTS=${COUNTS:-moe_offload/counts_SYNTHETIC_gpt-oss-120b.json}
BUDGETS=${BUDGETS:-"40 20 10"}
NCMOE=${NCMOE:-"36 18"}
OUT=$RES/step4_bench.txt
BENCH="-lv 4 -ngl 999 -fit off -c 20480 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,8,32"

bench() {
  local name=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $RES/bench_${name}_smi.txt 2>/dev/null &
  local smi=$!
  [ -x $BIN/llama-batched-bench ] || { echo "missing $BIN/llama-batched-bench"; kill $smi; return 1; }
  $BIN/llama-batched-bench -m $MODEL $BENCH "$@" > $RES/bench_${name}.out 2> $RES/bench_${name}.log
  local rc=$?
  kill $smi 2>/dev/null
  echo "==== $name ($*) rc=$rc peak device memory $(sort -n $RES/bench_${name}_smi.txt | tail -1) MiB"
  grep -E "MoE offload: ([0-9]+ of|CUDA[0-9]: placed)" $RES/bench_${name}.log
  cat $RES/bench_${name}.out $RES/bench_${name}.log | grep -E "^\|" | awk '!seen[$0]++'
}

{
  echo "date: $(date -Is) model: $MODEL counts: $COUNTS"
  bench base
  for b in $BUDGETS; do
    bench off${b} --moe-offload-counts $COUNTS --moe-offload-gpu-budget-gib $b
  done
  for n in $NCMOE; do
    bench ncmoe${n} --n-cpu-moe $n
  done
} 2>&1 | tee $OUT
echo "Wrote $OUT"
