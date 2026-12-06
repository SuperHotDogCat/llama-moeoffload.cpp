#!/usr/bin/env python3
"""SYNTHETIC routing counts for functional tests only (not real routing statistics).

Reads a GGUF model, finds the MoE layers (blk.N.ffn_{gate,up,down,gate_up}_exps.weight) and writes
  <out>                 {layer: {expert: count}}  Zipf-like counts over a random expert order per layer
  <out>.model.json      {"n_expert": E, "layers": [...], "expert_bytes": {layer: bytes}, "uniform_expert_bytes": B or null}
Layer = block index N of blk.N, expert = index in the layer (the llama.cpp convention of --moe-offload-counts).

Usage: python3 moe_offload/make_synthetic_counts.py MODEL.gguf -o counts.SYNTHETIC.json [--seed 0]
For split GGUF files pass every part.
"""
import argparse
import importlib.util
import json
import os
import random
import re
import struct
import sys

# gguf-py's constants module has the type sizes and needs no numpy (the gguf package does)
_spec = importlib.util.spec_from_file_location(
    "gguf_constants", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py", "gguf", "constants.py"))
_constants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_constants)
QUANT_SIZES = {int(k): v for k, v in _constants.GGML_QUANT_SIZES.items()}

EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")


def gguf_tensors(path):
    """yield (name, ne, n_bytes) from the GGUF header"""
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]  # noqa: E731
        rd_str = lambda: f.read(rd("Q")).decode("utf-8")  # noqa: E731
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        rd("I")  # version
        n_tensors, n_kv = rd("Q"), rd("Q")
        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def skip_value(vt):
            if vt == 8:
                rd_str()
            elif vt == 9:
                at, n = rd("I"), rd("Q")
                for _ in range(n):
                    skip_value(at)
            else:
                rd(scalar[vt])

        for _ in range(n_kv):
            rd_str()
            skip_value(rd("I"))
        for _ in range(n_tensors):
            name = rd_str()
            ne = [rd("Q") for _ in range(rd("I"))]
            ttype = rd("I")
            rd("Q")  # offset
            block, type_size = QUANT_SIZES[ttype]
            n = 1
            for d in ne:
                n *= d
            yield name, ne, n // block * type_size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.1, help="Zipf exponent")
    args = ap.parse_args()

    n_expert = None
    expert_bytes = {}
    for path in args.model:
        for name, ne, n_bytes in gguf_tensors(path):
            m = EXPS.match(name)
            if not m:
                continue
            layer = int(m.group(1))
            e = int(ne[2])
            if n_expert is not None and e != n_expert:
                sys.exit(f"{name}: {e} experts, other tensors have {n_expert}")
            n_expert = e
            expert_bytes[layer] = expert_bytes.get(layer, 0) + n_bytes // e
    if not expert_bytes:
        sys.exit("no MoE expert tensors found")

    rng = random.Random(args.seed)
    counts = {}
    for layer in sorted(expert_bytes):
        order = list(range(n_expert))
        rng.shuffle(order)
        counts[str(layer)] = {str(e): int(round(1e6 / (rank + 1) ** args.alpha)) for rank, e in enumerate(order)}

    with open(args.output, "w") as f:
        json.dump(counts, f, indent=1)
    sizes = set(expert_bytes.values())
    info = {"n_expert": n_expert, "layers": sorted(expert_bytes), "expert_bytes": {str(k): v for k, v in sorted(expert_bytes.items())},
            "uniform_expert_bytes": sizes.pop() if len(sizes) == 1 else None, "synthetic": True}
    with open(args.output + ".model.json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"SYNTHETIC counts: {len(counts)} MoE layers ({min(expert_bytes)}..{max(expert_bytes)}), {n_expert} experts, "
          f"expert bytes per layer: {'uniform ' + str(info['uniform_expert_bytes']) if info['uniform_expert_bytes'] else 'mixed'} -> {args.output}")


if __name__ == "__main__":
    main()
