#!/usr/bin/env bash
# Round trip 1: environment probe on a GH200 node. Run from the llama.cpp repo root.
# Output: moe_offload/gh200/results/step1.txt
cd "$(dirname "$0")/../.." || exit 1
OUT=moe_offload/gh200/results/step1.txt
mkdir -p "$(dirname "$OUT")"
{
  echo "date: $(date -Is)  host: $(hostname)  commit: $(git rev-parse HEAD 2>/dev/null)"
  bash moe_offload/gh200/gh200_env_check.sh
  echo; echo "==== extra ===="
  set -x
  cmake --version | head -1
  gcc --version | head -1
  ls -d /usr/include/numaif.h /usr/include/numa.h 2>&1
  ldconfig -p | grep -E 'libnuma|libcuda\.so' 
  cat /proc/sys/kernel/numa_balancing 2>&1
  cat /sys/module/nvidia_uvm/parameters/uvm_perf_access_counter_mimc_migration_enable 2>&1
  ls /sys/module/nvidia_uvm/parameters/ 2>&1 | tr '\n' ' '; echo
  cat /proc/driver/nvidia/params 2>/dev/null | grep -iE 'cdmm|numa' 
  ulimit -l
  nvidia-smi topo -m 2>&1
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  set +x
  echo; echo "==== placement probe ===="
  mkdir -p moe_offload/gh200/build
  if nvcc -O2 -o moe_offload/gh200/build/probe_placement moe_offload/gh200/probe_placement.cu -lcuda; then
    ndev=$(nvidia-smi -L | wc -l)
    for d in $(seq 0 $((ndev-1))); do moe_offload/gh200/build/probe_placement "$d"; done
  else
    echo "probe build failed"
  fi
} 2>&1 | tee "$OUT"
echo "Wrote $OUT"
