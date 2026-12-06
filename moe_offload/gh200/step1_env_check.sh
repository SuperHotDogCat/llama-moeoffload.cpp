#!/usr/bin/env bash
# Round trip 1: GH200 environment check and placement probe. Changes nothing outside a temp dir.
# Run on a GH200 compute node from the repo root:  bash moe_offload/gh200/step1_env_check.sh
set -u
# local server traffic must bypass the site proxy
export no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/results"
out="$here/results/step1.txt"
exec > >(tee "$out") 2>&1
echo "step1 started $(date -Is) on $(hostname)"
set -x

bash "$here/gh200_env_check.sh"

: ==== extra facts ====
nproc
cat /proc/driver/nvidia/version
modinfo -p nvidia 2>/dev/null | grep -i coherent
cat /proc/sys/kernel/numa_balancing
nvidia-smi topo -m
for n in /sys/devices/system/node/node*; do echo "$n: $(grep MemTotal "$n/meminfo")"; done
command -v numastat
ulimit -l
gcc --version | head -1
cmake --version | head -1
command -v ninja
echo "CUDA_HOME=${CUDA_HOME:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
git -C "$here/../.." log -1 --oneline

: ==== placement probe ====
if command -v nvcc >/dev/null; then
  tmp="$(mktemp -d)"
  nvcc -O2 -o "$tmp/placement_probe" "$here/placement_probe.cu" -lcuda && "$tmp/placement_probe"
  rm -rf "$tmp"
else
  echo "nvcc not found: load the CUDA module and rerun"
fi
set +x
echo "step1 finished $(date -Is); output in $out"
