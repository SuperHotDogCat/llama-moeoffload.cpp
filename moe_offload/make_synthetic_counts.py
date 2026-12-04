#!/usr/bin/env python3
"""Write a SYNTHETIC routing-count file {layer: {expert: count}} for functional tests only.

Counts follow a Zipf-like popularity with a random expert order per layer, so the placement is non-trivial
(hot experts are scattered, runs alternate between GPU and host). Hit rates and speeds measured with it say
nothing about real routing. Layer ids are absolute block indices (blk.N).
"""
import argparse
import json
import random

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--layers", type=str, required=True, help="layer ids, e.g. 0-35 or 3-60")
ap.add_argument("--num-experts", type=int, required=True)
ap.add_argument("--tokens", type=int, default=100000, help="routed tokens per layer")
ap.add_argument("--top-k", type=int, default=4)
ap.add_argument("--zipf-s", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("-o", "--output", required=True)
args = ap.parse_args()

lo, hi = (int(x) for x in args.layers.split("-"))
rng = random.Random(args.seed)
weights = [1.0 / (r + 1) ** args.zipf_s for r in range(args.num_experts)]
total_w = sum(weights)
counts = {}
for layer in range(lo, hi + 1):
    order = list(range(args.num_experts))
    rng.shuffle(order)
    n = args.tokens * args.top_k
    counts[str(layer)] = {str(order[r]): int(round(n * w / total_w)) for r, w in enumerate(weights)}
with open(args.output, "w") as f:
    json.dump(counts, f, indent=0)
print(f"wrote {args.output}: layers {lo}-{hi}, {args.num_experts} experts (SYNTHETIC)")
