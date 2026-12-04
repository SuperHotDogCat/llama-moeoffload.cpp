#!/usr/bin/env bash
# Step 1: GH200 environment + backend probe. Run on a GH200 compute node from the repo root.
# Output: moe_offload/gh200/results/step1.txt
set -u
cd "$(dirname "$0")"
mkdir -p results
OUT=results/step1.txt
exec > >(tee "$OUT") 2>&1
set -x
date
hostname
bash ./gh200_env_check.sh

{ set +x; } 2>/dev/null
echo; echo "==== build tools ===="
set -x
cmake --version | head -1
gcc --version | head -1
nvcc --version | tail -2
nvidia-smi --query-gpu=compute_cap --format=csv
ls /usr/include/numaif.h /usr/include/numa.h 2>&1
ldconfig -p | grep -E 'libnuma|libcuda\.so' | head
cat /proc/sys/kernel/numa_balancing 2>&1
cat /sys/module/nvidia_uvm/parameters/uvm_perf_access_counter_migration_enable 2>&1
grep -H . /sys/module/nvidia/parameters/NVreg_* 2>/dev/null | grep -iE 'cdmm|egm|numa' | head
nvidia-smi -q | grep -iE 'MIG Mode|Persistence|Addressing' | sort -u
ulimit -l
free -g
numastat -m 2>/dev/null | head -12

{ set +x; } 2>/dev/null
echo; echo "==== backend probe ===="
set -x
TMP=$(mktemp -d)
nvcc -O2 -o "$TMP/backend_probe" backend_probe.cu -lcuda && "$TMP/backend_probe"
rm -rf "$TMP"
{ set +x; } 2>/dev/null
echo "==== done: $OUT ===="
