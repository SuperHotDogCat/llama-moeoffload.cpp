#!/usr/bin/env bash
# Step 1 (Phase 1): GH200 environment check + backend feasibility probe.
# Run on a GH200 compute node from the llama.cpp repo root:
#   bash moe_offload/gh200/step1_env_check.sh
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
echo; echo "==== extra: toolchain ===="
set -x
which nvcc cmake gcc g++ ninja
cmake --version | head -1
gcc --version | head -1
nvcc --version | tail -2
echo "CUDA_HOME=${CUDA_HOME:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

{ set +x; } 2>/dev/null
echo; echo "==== extra: driver / UVM params (access-counter migration settings) ===="
set -x
grep -iE 'egm|numa|ats|cdmm' /proc/driver/nvidia/params 2>/dev/null
grep -H . /sys/module/nvidia_uvm/parameters/* 2>/dev/null | grep -iE 'access_counter|ats|migrat|numa|thrash'
nvidia-smi -q | grep -iE -A2 'egm|numa|addressing' | head -40
nvidia-smi topo -m
cat /proc/cmdline
cat /proc/self/cgroup
ulimit -l
grep -H MemTotal /sys/devices/system/node/node*/meminfo
grep -H . /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null
cat /proc/sys/kernel/numa_balancing 2>/dev/null

{ set +x; } 2>/dev/null
echo; echo "==== extra: backend feasibility probe ===="
set -x
NVCC_BIN="$(readlink -f "$(command -v nvcc)" 2>/dev/null)"
INC="$(dirname "$(dirname "$NVCC_BIN")")/include"
DEFS=""
grep -q 'CU_MEM_LOCATION_TYPE_HOST_NUMA\b' "$INC/cuda.h" && DEFS="$DEFS -DHAVE_HOST_NUMA_LOC"
grep -q 'CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID\b' "$INC/cuda.h" && DEFS="$DEFS -DHAVE_HOST_NUMA_ID"
grep -q 'CU_DEVICE_ATTRIBUTE_NUMA_ID\b' "$INC/cuda.h" && DEFS="$DEFS -DHAVE_NUMA_ID"
TMPD="$(mktemp -d)"
if nvcc -O2 -std=c++17 -arch=sm_90 $DEFS -o "$TMPD/probe_backends" probe_backends.cu -lcuda; then
    "$TMPD/probe_backends"
    echo "probe exit code: $?"
else
    echo "PROBE COMPILE FAILED"
fi
rm -rf "$TMPD"

{ set +x; } 2>/dev/null
echo; echo "==== done: $(date) ===="
