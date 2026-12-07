#!/usr/bin/env bash
# Round trip 1: GH200 environment and build prerequisites. Read-only.
# Run from the repository root on a GH200 node: bash moe_offload/gh200/step1.sh
set -u
cd "$(dirname "$0")/../.."
out=moe_offload/gh200/results/step1.txt
mkdir -p "$(dirname "$out")"
{
    echo "date: $(date -Is)  host: $(hostname)  commit: $(git rev-parse HEAD 2>/dev/null)"
    bash moe_offload/gh200/step1_env_check.sh

    printf '\n==== Build prerequisites ====\n'
    for t in cmake gcc g++ ninja nvcc numactl numastat; do
        printf '%-9s %s\n' "$t" "$(command -v "$t" >/dev/null && "$t" --version 2>&1 | head -n1 || echo MISSING)"
    done
    for h in /usr/include/numaif.h /usr/include/numa.h; do
        [ -r "$h" ] && echo "$h: present" || echo "$h: MISSING (libnuma-devel / libnuma-dev)"
    done
    ls -l /usr/lib*/libnuma.so* /usr/lib/*-linux-gnu/libnuma.so* 2>/dev/null || echo "libnuma.so: not found"

    printf '\n==== Kernel memory policy / migration knobs ====\n'
    cat /proc/sys/kernel/numa_balancing 2>/dev/null | sed 's/^/numa_balancing: /'
    cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null | sed 's/^/THP defrag: /'
    grep -iE 'uvm|ats|access_counter' /proc/driver/nvidia/params 2>/dev/null
    for p in /sys/module/nvidia_uvm/parameters/*; do
        [ -r "$p" ] && printf '%s=%s\n' "$(basename "$p")" "$(cat "$p")"
    done 2>/dev/null | grep -iE 'access_counter|migrat|ats' || true

    printf '\n==== Free memory per NUMA node ====\n'
    for n in /sys/devices/system/node/node*; do
        printf '%s: ' "$(basename "$n")"; grep -E 'MemTotal|MemFree' "$n/meminfo" | awk '{printf "%s=%s%s ", $3, $4, $5} END {print ""}'
    done
    nvidia-smi topo -m 2>/dev/null
} > "$out" 2>&1
echo "wrote $out ($(wc -l < "$out") lines)"
