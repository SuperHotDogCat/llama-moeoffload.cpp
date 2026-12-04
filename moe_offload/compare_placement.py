#!/usr/bin/env python3
"""Compare the placement written by --moe-offload-placement-out with plan_placement.py output.
Exit code 0 if the GPU expert set of every layer is the same."""
import json
import sys

exp = json.load(open(sys.argv[1]))
got = json.load(open(sys.argv[2]))
bad = 0
for l, v in exp["layers"].items():
    g = got["layers"].get(l)
    if g is None:
        print(f"layer {l}: missing in {sys.argv[2]}")
        bad += 1
        continue
    if sorted(v["gpu"]) != sorted(g["gpu"]):
        a, b = set(v["gpu"]), set(g["gpu"])
        print(f"layer {l}: expected-only {sorted(a - b)}, got-only {sorted(b - a)}")
        bad += 1
extra = set(got["layers"]) - set(exp["layers"])
if extra:
    print(f"layers only in {sys.argv[2]}: {sorted(extra, key=int)}")
    bad += len(extra)
es, gs = exp["summary"], got["summary"]
print(f"expected: gpu_experts={es['gpu_experts']} hit_rate={es['weighted_gpu_hit_rate']}")
print(f"got:      gpu_experts={gs['gpu_experts']} hit_rate={gs['weighted_gpu_hit_rate']}")
print("PLACEMENT MATCH" if bad == 0 else f"PLACEMENT MISMATCH in {bad} layer(s)")
sys.exit(1 if bad else 0)
