#!/usr/bin/env bash
# Round trip 2: build, CPU unit tests, oracle comparison, GPU placed-buffer test, probe; then the e2e check if MODEL is set.
# usage (repo root, GH200 node): [MODEL=/path/to/gpt-oss-120b.gguf] bash moe_offload/gh200/step2_build_test.sh
cd "$(dirname "$0")/../.." || exit 1
source moe_offload/gh200/env.sh
OUT=$RES/step2.txt
{
  echo "date: $(date -Is) host: $(hostname) commit: $(git rev-parse --short HEAD) changed files: $(git status --short | wc -l)"
  cat $RES/env_$(basename $BUILD).txt
  nvcc --version | tail -1

  echo "==== configure + build"
  $CMAKE -B $BUILD -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release > $RES/step2_configure.log 2>&1
  echo "configure rc=$?"; tail -3 $RES/step2_configure.log
  $CMAKE --build $BUILD -j $(nproc) --target llama-completion llama-perplexity llama-batched-bench llama-cli test-moe-offload test-backend-ops > $RES/step2_build.log 2>&1
  BUILD_RC=$?
  echo "build rc=$BUILD_RC"
  grep -nE "error|warning: .*(placed|moe.offload)" $RES/step2_build.log | head -60
  if [ $BUILD_RC -ne 0 ]; then tail -30 $RES/step2_build.log; echo "BUILD=FAIL"; else echo "BUILD=PASS"; fi

  echo "==== CPU unit test"
  $BIN/test-moe-offload; echo "rc=$?"
  echo "==== oracle comparison"
  python3 moe_offload/oracle_compare.py $BIN 300; echo "rc=$?"

  echo "==== GPU placed-buffer test"
  g++ -O2 -std=c++17 -Iggml/include -Iinclude -Isrc -I$CUDA_HOME/include moe_offload/gh200/test_placed_buffer.cpp \
      -L$BIN -lllama -lggml -lggml-base -L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda -Wl,-rpath,$BIN \
      -o $BIN/test-placed-buffer && $BIN/test-placed-buffer; echo "rc=$?"

  echo "==== existing MUL_MAT_ID backend tests (CUDA vs CPU)"
  timeout 1200 $BIN/test-backend-ops -o MUL_MAT_ID -b CUDA0 2>&1 | tail -5

  echo "==== placement probe (fixed)"
  nvcc -O2 -o $BIN/probe_placement moe_offload/gh200/probe_placement.cu -lcuda && $BIN/probe_placement 0

  echo "==== uvm module parameters"
  for p in uvm_ats_mode uvm_perf_access_counter_migration_enable uvm_disable_sam_migration uvm_perf_access_counter_threshold; do
    echo "$p=$(cat /sys/module/nvidia_uvm/parameters/$p 2>&1)"
  done
} 2>&1 | tee $OUT
echo "Wrote $OUT"

if ! grep -q "BUILD=PASS" $OUT; then
  echo "build failed: e2e check skipped"
elif [ -n "${MODEL:-}" ]; then
  bash moe_offload/gh200/e2e_check.sh
else
  echo "MODEL is not set: e2e check skipped"
fi
