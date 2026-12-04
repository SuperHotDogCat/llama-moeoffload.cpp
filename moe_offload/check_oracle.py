#!/usr/bin/env python3
"""Compare the C++ expert selection (test-moe-offload --oracle) with plan_placement.py on random count files.

usage: check_oracle.py PATH/TO/test-moe-offload [N_CASES]
CPU only. Counts are small integers so that ties are frequent.
"""
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "plan_placement.py")


def main():
    exe = sys.argv[1]
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rng = random.Random(1234)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in range(n_cases):
            E = rng.randint(1, 40)
            n_layers = rng.randint(1, 8)
            first = rng.randint(0, 3)
            layers = sorted(rng.sample(range(first, first + 3 * n_layers), n_layers))
            counts = {}
            for l in layers:
                d = {}
                for e in range(E):
                    if rng.random() < 0.8:
                        d[str(e)] = rng.choice([rng.randint(0, 5), rng.randint(0, 1000), round(rng.random() * 10, 3)])
                if not d:
                    d["0"] = 0
                counts[str(l)] = d
            path = os.path.join(tmp, "counts.json")
            with open(path, "w") as f:
                json.dump(counts, f)

            kind = rng.choice(["n", "k", "gib"])
            policy = rng.choice(["global", "per-layer"])
            expert_bytes = rng.randint(1, 50) * 1_000_003
            if kind == "n":
                budget = ["--gpu-experts", str(rng.randint(0, n_layers * E + 3))]
            elif kind == "k":
                budget = ["--gpu-experts-per-layer", str(rng.randint(0, E + 1))]
            else:
                budget = ["--gpu-budget-gib", f"{rng.uniform(0, n_layers * E * expert_bytes / 2**30 * 1.1):.4f}"]
            common = ["--num-experts", str(E), "--expert-bytes", str(expert_bytes), "--policy", policy] + budget

            out = os.path.join(tmp, "expected.json")
            subprocess.run([sys.executable, ORACLE, path, "-o", out] + common, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(out) as f:
                expected = {l: v["gpu"] for l, v in json.load(f)["layers"].items()}
            got = json.loads(subprocess.run([exe, "--oracle", "--counts", path] + common, check=True,
                                            capture_output=True, text=True).stdout)["layers"]
            if got != expected:
                failures += 1
                print(f"case {case}: MISMATCH E={E} layers={layers} {' '.join(common)}")
                for l in expected:
                    if expected[l] != got.get(l):
                        print(f"  layer {l}: expected {expected[l]} got {got.get(l)}")
    print(f"{n_cases - failures}/{n_cases} cases match plan_placement.py")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
