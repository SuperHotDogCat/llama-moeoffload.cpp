#!/usr/bin/env python3
"""Compare the placement logged by llama.cpp (MoE offload lines) with plan_placement.py.

usage: compare_placement.py LOG COUNTS -- <plan_placement budget args, e.g. --gpu-budget-gib 16 [--policy per-layer]>
The expert size is taken from the log, so the GiB budget converts the same way.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

log, counts = sys.argv[1], sys.argv[2]
budget = sys.argv[sys.argv.index("--") + 1:]
text = open(log, errors="replace").read()

m = re.search(r"MoE offload: policy = \S+, GPU experts = \d+ of \d+, expert size = (\d+) B", text)
if not m:
    sys.exit("no MoE offload placement in the log")
expert_bytes = m.group(1)


def expand(s):
    res = []
    for part in filter(None, s.split(",")):
        a, _, b = part.partition("-")
        res.extend(range(int(a), int(b or a) + 1))
    return res


logged = {int(l): expand(ids) for l, ids in re.findall(r"MoE offload: layer +(\d+): .*gpu experts = \[([0-9,\-]*)\]", text)}
n_expert = int(re.search(r"GPU experts = \d+ of (\d+)", text).group(1)) // len(logged)

with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "expected.json")
    plan = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plan_placement.py")
    summary = subprocess.run([sys.executable, plan, counts, "--num-experts", str(n_expert), "--expert-bytes", expert_bytes,
                              "--granularity", str(os.sysconf("SC_PAGESIZE")), "-o", out] + budget,
                             check=True, capture_output=True, text=True).stdout
    expected = {int(l): v["gpu"] for l, v in json.load(open(out))["layers"].items()}

bad = [l for l in expected if expected[l] != logged.get(l)]
print("oracle summary:", " ".join(summary.split()))
print(f"layers compared: {len(expected)}, mismatches: {len(bad)}")
for l in bad[:5]:
    print(f"  layer {l}: expected {expected[l]}\n           logged   {logged.get(l)}")
print("PLACEMENT_MATCH" if not bad and len(logged) == len(expected) else "PLACEMENT_MISMATCH")
