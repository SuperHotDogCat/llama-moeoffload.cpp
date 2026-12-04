#!/usr/bin/env python3
"""Summarize /proc/PID/numa_maps: bytes per (memory policy, node) for mappings with a bind policy.

usage: numa_snapshot.py PID
A placed numa buffer is one mapping per run: bind:<gpu node> runs must have pages only on the GPU node, bind:<cpu node> only on the CPU node.
"""
import collections
import re
import sys

pid = sys.argv[1]
tot = collections.Counter()
foreign = collections.Counter()
n_maps = collections.Counter()
for line in open(f"/proc/{pid}/numa_maps"):
    fields = line.split()
    policy = fields[1]
    if not policy.startswith("bind:"):
        continue
    kb = int(re.search(r"kernelpagesize_kB=(\d+)", line).group(1)) if "kernelpagesize_kB" in line else 4
    want = set(policy[5:].split(","))
    n_maps[policy] += 1
    for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
        b = int(pages) * kb * 1024
        tot[(policy, node)] += b
        if node not in want:
            foreign[(policy, node)] += b
for (policy, node), b in sorted(tot.items()):
    print(f"  {policy:8s} mappings={n_maps[policy]:5d} on N{node}: {b / 2**30:8.3f} GiB")
print("  pages on a node other than the bound node:", "none" if not foreign else dict(foreign))
