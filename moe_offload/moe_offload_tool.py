#!/usr/bin/env python3
"""Helpers for checking MoE offload (--moe-offload-counts) end to end.

  synth MODEL.gguf -o COUNTS.json      write SYNTHETIC routing counts (Zipf-like) for every MoE layer of the model;
                                       only for functional tests, the file name should say SYNTHETIC
  trace2counts TRACE -o COUNTS.json   routing counts from a MoE cache trace (LLAMA_MOE_CACHE_TRACE=file with --cpu-moe --moe-cache-mib N);
                                       the cache looks up experts only for ubatches of up to 32 tokens, so use -ub 32 to count prompt tokens too
  hitrate COUNTS.json LOG              share of the expert selections in COUNTS (e.g. traced on other text) that the placement in LOG
                                       serves from device memory
  check COUNTS.json LOG                compare the placement that llama.cpp logged (llama_moe_placement_print lines)
        --budget-mib N --policy P      with the reference selection; exits 1 on any difference
        [--oracle plan_placement.py]   with uniform expert sizes, also runs the reference script and requires the same result
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile

EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(up|down|gate|gate_up)_(ch|)exps\.weight$")
LOG_RE = re.compile(r"llama_moe_placement_print: layer +(\d+): (?:device (\d+): +(\d+) experts in device memory .*?, +(\d+) in host memory.*expert bytes (\d+), device experts: (\S+)|not placed)")


def gguf_tensor_shapes(path):
    """{name: ne} from the header of a GGUF file (split files: pass the first one)"""
    import struct
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]  # noqa: E731
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        rd("I")
        n_tensors, n_kv = rd("Q"), rd("Q")

        def skip(t):
            if t == 8:
                f.seek(rd("Q"), 1)
            elif t == 9:
                at, n = rd("I"), rd("Q")
                if at in scalar:
                    f.seek(scalar[at] * n, 1)
                else:
                    for _ in range(n):
                        skip(at)
            else:
                f.seek(scalar[t], 1)

        for _ in range(n_kv):
            f.seek(rd("Q"), 1)
            skip(rd("I"))
        shapes = {}
        for _ in range(n_tensors):
            name = f.read(rd("Q")).decode()
            shapes[name] = [rd("Q") for _ in range(rd("I"))]
            rd("I")
            rd("Q")
    return shapes


def moe_layers(model_path):
    """sorted MoE layer ids and n_expert, from the expert weight tensors"""
    layers, n_expert = set(), None
    for name, ne in gguf_tensor_shapes(model_path).items():
        m = EXPS_RE.match(name)
        if not m:
            continue
        if n_expert not in (None, ne[2]):
            sys.exit(f"{name}: {ne[2]} experts, other tensors have {n_expert}")
        n_expert = ne[2]
        layers.add(int(m.group(1)))
    if not layers:
        sys.exit(f"{model_path}: no MoE expert tensors")
    return sorted(layers), n_expert


def cmd_synth(args):
    layers, n_expert = moe_layers(args.model)
    rng = random.Random(args.seed)
    out = {}
    for il in layers:
        perm = list(range(n_expert))
        rng.shuffle(perm)
        out[str(il)] = {str(e): round(1e6 / (rank + 1) ** 1.1, 3) for rank, e in enumerate(perm)}
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"wrote SYNTHETIC counts for {len(layers)} MoE layers x {n_expert} experts to {args.output}")


def cmd_trace2counts(args):
    import struct
    with open(args.trace, "rb") as f:
        data = f.read()
    if data[:4] != b"MCT1":
        sys.exit(f"{args.trace}: not a MoE cache trace (MCT1)")
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v

    _, _, n_group = take("III")
    layers, n_expert = [], None
    for _ in range(n_group):
        _, e, n_layers = take("III")
        n_expert = e
        layers += list(take(f"{n_layers}I"))
        take("ddQQQ")
        n_tensors, = take("I")
        take(f"{n_tensors}Q")
    counts = {il: [0] * n_expert for il in layers}
    n_rec = 0
    while pos < len(data):
        il, _, n_ids = take("iii")
        for e in take(f"{n_ids}i"):
            if 0 <= e < n_expert:
                counts[il][e] += 1
        n_rec += 1
    with open(args.output, "w") as f:
        json.dump({str(il): {str(e): c for e, c in enumerate(v)} for il, v in sorted(counts.items())}, f)
    total = sum(sum(v) for v in counts.values())
    print(f"{n_rec} lookups, {total} expert selections over {len(layers)} layers x {n_expert} experts -> {args.output}")


def parse_ranges(s):
    if s == "none":
        return []
    res = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        res.extend(range(int(a), int(b or a) + 1))
    return res


def expected(layers, placed, n_expert, counts, budget, policy):
    """port of llama_moe_placement_select for one device"""
    cnt = {il: {int(e): float(c) for e, c in counts[str(il)].items()} for il in layers}
    res = {il: [] for il in placed}
    if policy == "global":
        pairs = sorted(((cnt[il].get(e, 0.0), il, e) for il in placed for e in range(n_expert)), key=lambda t: (-t[0], t[1], t[2]))
        used = 0
        for _, il, e in pairs:
            if used + layers[il] > budget:
                break
            used += layers[il]
            res[il].append(e)
    else:
        k = min(n_expert, budget // sum(layers[il] for il in placed))
        for il in placed:
            res[il] = sorted(sorted(range(n_expert), key=lambda e: (-cnt[il].get(e, 0.0), e))[:k])
    return {il: sorted(v) for il, v in res.items()}


def cmd_hitrate(args):
    with open(args.counts) as f:
        counts = json.load(f)
    on_dev, total = 0.0, 0.0
    with open(args.log, errors="replace") as f:
        for line in f:
            m = LOG_RE.search(line)
            if m and m.group(2) is not None:
                dev = set(parse_ranges(m.group(6)))
                for e, c in counts.get(m.group(1), {}).items():
                    total += c
                    on_dev += c if int(e) in dev else 0.0
    print(f"device hit rate of {args.log} on {args.counts}: {on_dev / total if total else 0.0:.4f}")


def cmd_check(args):
    with open(args.counts) as f:
        counts = json.load(f)
    logged, devices, layers, n_expert = {}, set(), {}, None
    with open(args.log, errors="replace") as f:
        for line in f:
            m = LOG_RE.search(line)
            if m and m.group(2) is not None:
                il = int(m.group(1))
                logged[il] = parse_ranges(m.group(6))
                layers[il] = int(m.group(5))
                devices.add(int(m.group(2)))
                n_expert = int(m.group(3)) + int(m.group(4))
    if not logged:
        sys.exit(f"{args.log}: no llama_moe_placement_print layer lines")
    if len(devices) > 1:
        sys.exit("more than one device: the per-device budget split is not checked by this script")

    budget = args.budget_mib * 1024 * 1024
    placed = sorted(logged)
    exp = expected(layers, placed, n_expert, counts, budget, args.policy)

    bad = 0
    if args.oracle and len({layers[il] for il in placed}) == 1 and placed == sorted(int(k) for k in counts):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "p.json")
            subprocess.run([sys.executable, args.oracle, args.counts, "--num-experts", str(n_expert), "--policy", args.policy,
                            "--gpu-budget-gib", repr(budget / 2**30), "--expert-bytes", str(layers[placed[0]]), "-o", out],
                           check=True, stdout=subprocess.DEVNULL)
            with open(out) as f:
                oracle = {int(il): v["gpu"] for il, v in json.load(f)["layers"].items()}
        for il in placed:
            if oracle[il] != exp[il]:
                print(f"layer {il}: port differs from plan_placement.py: {exp[il]} vs {oracle[il]}")
                bad += 1
        print(f"plan_placement.py: {'same' if not bad else 'DIFFERENT'} result as the port for {len(placed)} layers")
    elif args.oracle:
        print("plan_placement.py skipped: expert sizes differ between layers or some layers are not placed; checked against the port only")

    for il in placed:
        if logged[il] != exp[il]:
            print(f"layer {il}: logged {logged[il]} expected {exp[il]}")
            bad += 1
    n_dev = sum(len(v) for v in logged.values())
    print(f"{len(placed)} placed layers, {n_dev} experts in device memory, {bad} mismatches")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("model")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--seed", type=int, default=1)
    tc = sub.add_parser("trace2counts")
    tc.add_argument("trace")
    tc.add_argument("-o", "--output", required=True)
    h = sub.add_parser("hitrate")
    h.add_argument("counts")
    h.add_argument("log")
    c = sub.add_parser("check")
    c.add_argument("counts")
    c.add_argument("log")
    c.add_argument("--budget-mib", type=int, required=True)
    c.add_argument("--policy", choices=["global", "per-layer"], default="global")
    c.add_argument("--oracle")
    args = ap.parse_args()
    {"synth": cmd_synth, "trace2counts": cmd_trace2counts, "hitrate": cmd_hitrate, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
