#!/usr/bin/env python3
"""Sum the pages of the mbind ranges of a process by NUMA node, from a copy of /proc/<pid>/numa_maps.
A page of a bind:X range on another node means that placement did not hold. usage: numa_maps_check.py NUMA_MAPS"""
import re, sys
tot = {}
for line in open(sys.argv[1]):
    m = re.search(r"\bbind:(\d+)\b", line)
    if not m:
        continue
    want = int(m.group(1))
    kb = int(re.search(r"kernelpagesize_kB=(\d+)", line).group(1)) if "kernelpagesize_kB" in line else 4
    d = tot.setdefault(want, {})
    for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
        d[int(node)] = d.get(int(node), 0) + int(pages) * kb
bad = 0
for want, d in sorted(tot.items()):
    total = sum(d.values())
    other = total - d.get(want, 0)
    bad += other
    print(f"bind:{want}: {total / 2**20:.3f} GiB resident, on node {want}: {d.get(want, 0) / 2**20:.3f} GiB, elsewhere: {other / 2**20:.3f} GiB {dict(sorted(d.items()))}")
if not tot:
    print("no bind ranges found")
print("NUMA_PLACEMENT_HELD=" + ("PASS" if tot and bad == 0 else "FAIL"))
