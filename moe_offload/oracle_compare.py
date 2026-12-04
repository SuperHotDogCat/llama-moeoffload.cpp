#!/usr/bin/env python3
"""Compare the C++ expert selection (test-moe-offload in oracle mode) with plan_placement.py on random count files.

usage: python3 moe_offload/oracle_compare.py BUILD_BIN_DIR [N_CASES]
"""
import json
import os
import random
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
bin_dir = sys.argv[1]
n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 200
test_bin = os.path.join(bin_dir, "test-moe-offload")
oracle = os.path.join(here, "plan_placement.py")

rng = random.Random(1234)
fails = 0
with tempfile.TemporaryDirectory() as tmp:
    for case in range(n_cases):
        E = rng.choice([4, 8, 32, 128])
        first = rng.choice([0, 1, 3])
        L = rng.randint(1, 8)
        layers = list(range(first, first + L))
        style = rng.choice(["int", "float", "ties", "sparse", "zipf"])
        counts = {}
        for l in layers:
            d = {}
            for e in range(E):
                if style == "sparse" and rng.random() < 0.6:
                    continue
                if style == "ties":
                    d[str(e)] = rng.randint(0, 3)
                elif style == "float":
                    d[str(e)] = round(rng.random() * 100, 3)
                elif style == "zipf":
                    d[str(e)] = int(1e6 / (1 + ((e * 7 + l) % E)) ** 1.1)
                else:
                    d[str(e)] = rng.randint(0, 1000)
            counts[str(l)] = d
        cpath = os.path.join(tmp, f"c{case}.json")
        with open(cpath, "w") as f:
            json.dump(counts, f)

        mode = rng.choice(["n", "k", "gib"])
        policy = rng.choice(["global", "per-layer"])
        if mode == "n":
            budget = ["--gpu-experts", str(rng.randint(0, L * E + 3))]
        elif mode == "k":
            budget = ["--gpu-experts-per-layer", str(rng.randint(0, E))]
        else:
            eb = rng.choice([13219200, 884736 * 3, 1000])
            gib = round(rng.random() * L * E * eb / 2**30, 4)
            budget = ["--gpu-budget-gib", str(gib), "--expert-bytes", str(eb)]

        opath = os.path.join(tmp, f"o{case}.json")
        cpp_path = os.path.join(tmp, f"p{case}.json")
        subprocess.run([sys.executable, oracle, cpath, "--num-experts", str(E), "--policy", policy, *budget, "-o", opath],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([test_bin, cpath, "--num-experts", str(E), "--policy", policy, *budget, "-o", cpp_path], check=True)
        with open(opath) as f:
            o = json.load(f)
        with open(cpp_path) as f:
            p = json.load(f)
        ok = o["policy"] == p["policy"] and set(o["layers"]) == set(p["layers"]) and all(
            o["layers"][l]["gpu"] == p["layers"][l]["gpu"] for l in o["layers"])
        if not ok:
            fails += 1
            print(f"MISMATCH case {case}: E={E} L={L} style={style} policy={policy} budget={budget}")
print(f"{n_cases - fails}/{n_cases} cases match plan_placement.py")
sys.exit(1 if fails else 0)
