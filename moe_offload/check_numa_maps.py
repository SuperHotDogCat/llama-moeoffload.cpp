#!/usr/bin/env python3
"""Check /proc/<pid>/numa_maps of a process using the numa backend.
Every VMA with an mbind policy (bind:N) must hold pages only on node N.
Prints the pages per policy and node, in GiB."""
import re
import sys
from collections import defaultdict

pid = sys.argv[1]
bad = 0
tot = defaultdict(int)  # (policy node, page node) -> bytes
n_vma = defaultdict(int)
for line in open(f"/proc/{pid}/numa_maps"):
    m = re.search(r"\bbind:(\d+)\b", line)
    if not m:
        continue
    want = int(m.group(1))
    ps = re.search(r"kernelpagesize_kB=(\d+)", line)
    page = int(ps.group(1)) * 1024 if ps else 4096
    n_vma[want] += 1
    for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
        node, pages = int(node), int(pages)
        tot[(want, node)] += pages * page
        if node != want:
            bad += 1
            print(f"MIGRATED: {line.strip()}")
for (want, node), b in sorted(tot.items()):
    print(f"bind:{want} VMAs={n_vma[want]}: pages on node {node}: {b / 2**30:.3f} GiB")
print("NUMA PLACEMENT OK" if bad == 0 else f"NUMA PLACEMENT VIOLATED in {bad} VMA(s)")
sys.exit(1 if bad else 0)
