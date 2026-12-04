#!/usr/bin/env python3
"""SYNTHETIC routing counts for functional tests only (not real routing statistics).
Zipf-like counts with a random expert order per layer. usage: make_synthetic_counts.py N_LAYERS N_EXPERTS OUT.json [FIRST_LAYER]"""
import json, random, sys
n_layer, n_expert, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = random.Random(20261204)
counts = {}
for l in range(first, first + n_layer):
    order = list(range(n_expert))
    rng.shuffle(order)
    counts[str(l)] = {str(e): int(1_000_000 / (rank + 1) ** 0.9) for rank, e in enumerate(order)}
with open(out, "w") as f:
    json.dump(counts, f)
