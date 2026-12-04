#!/usr/bin/env python3
"""Write a SYNTHETIC routing-count file {layer_id: {expert_id: count}} for functional tests only.

Counts follow a Zipf-like law with a different random expert order per layer. They do not reflect
the real routing of any model, so hit rates and speeds measured with them say nothing about real use.
"""
import argparse
import json
import random

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--layers", required=True, help="layer ids (absolute blk.N), e.g. 0-35 or 1,2,5-9")
ap.add_argument("--experts", type=int, required=True)
ap.add_argument("--tokens", type=int, default=100000, help="routed tokens per layer (times top-k ignored)")
ap.add_argument("--zipf", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("-o", "--output", required=True)
args = ap.parse_args()

layers = []
for part in args.layers.split(","):
    a, _, b = part.partition("-")
    layers += list(range(int(a), int(b or a) + 1))

rng = random.Random(args.seed)
out = {}
for l in layers:
    order = list(range(args.experts))
    rng.shuffle(order)
    w = [1.0 / (r + 1) ** args.zipf for r in range(args.experts)]
    s = sum(w)
    out[str(l)] = {str(e): int(round(args.tokens * w[r] / s)) for r, e in enumerate(order)}

with open(args.output, "w") as f:
    json.dump(out, f)
print(f"wrote SYNTHETIC counts: {len(layers)} layers x {args.experts} experts -> {args.output}")
