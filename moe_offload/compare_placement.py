#!/usr/bin/env python3
"""Compare the placement llama.cpp logs at load time with plan_placement.py's expected placement.

Usage: python3 moe_offload/compare_placement.py LOG expected_placement.json
Reads the "moe_offload blk.N dev=... gpu_ids=[...]" lines (selection before granularity rounding; the rounding is logged
separately as the device byte deviation). Exits 1 on any difference.
"""
import json
import re
import sys

LINE = re.compile(r"moe_offload blk\.(\d+) dev=(\S+) gpu=(\d+) cpu=(\d+) gpu_gib=([\d.]+) cpu_gib=([\d.]+) hit=([\d.]+) gpu_ids=\[([\d,]*)\]")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    got = {}
    with open(sys.argv[1], errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                got[int(m.group(1))] = sorted(int(x) for x in m.group(8).split(",") if x)
    with open(sys.argv[2]) as f:
        exp = {int(l): v["gpu"] for l, v in json.load(f)["layers"].items()}

    if not got:
        sys.exit("no moe_offload lines in the log")
    bad = 0
    for l in sorted(set(got) | set(exp)):
        if got.get(l) != exp.get(l):
            bad += 1
            print(f"blk.{l}: log {got.get(l)} != expected {exp.get(l)}")
    print(f"{len(got)} layers in log, {len(exp)} expected, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
