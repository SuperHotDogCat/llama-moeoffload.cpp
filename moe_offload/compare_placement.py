#!/usr/bin/env python3
"""Compare the placement that llama.cpp wrote (LLAMA_MOE_OFFLOAD_DUMP) with plan_placement.py on the same counts and budget.
usage: compare_placement.py DUMP.json COUNTS.json (--gpu-experts N | --gpu-experts-per-layer K | --gpu-budget-gib X) [--policy P]"""
import json, os, subprocess, sys, tempfile
dump_path, counts_path, *budget = sys.argv[1:]
with open(dump_path) as f:
    dump = json.load(f)
here = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as tmp:
    exp_path = os.path.join(tmp, "expected.json")
    cmd = [sys.executable, os.path.join(here, "plan_placement.py"), counts_path, "--num-experts", str(dump["num_experts"]),
           "--expert-bytes", str(dump["expert_bytes"]), *budget, "-o", exp_path]
    print("oracle:", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True)
    with open(exp_path) as f:
        exp = json.load(f)
bad = [l for l in exp["layers"] if exp["layers"][l]["gpu"] != dump["layers"].get(l, {}).get("gpu")]
extra = set(dump["layers"]) - set(exp["layers"])
print(f"policy: llama {dump['policy']} oracle {exp['policy']}")
print(f"layers compared: {len(exp['layers'])}, mismatching: {len(bad)} {bad[:10]}, only in llama: {sorted(extra)}")
for t in dump.get("tensors", [])[:3]:
    print(f"tensor {t['name']}: {t['backend']} gran {t['gran']} gpu bytes {t['effective_gpu_bytes']} requested {t['requested_gpu_bytes']} runs {len(t['runs'])}")
dev = [t["effective_gpu_bytes"] - t["requested_gpu_bytes"] for t in dump.get("tensors", [])]
if dev:
    print(f"effective - requested GPU bytes over {len(dev)} tensors: total {sum(dev)} B, max per tensor {max(dev, key=abs)} B")
ok = not bad and not extra and dump["policy"] == exp["policy"]
print("PLACEMENT_MATCH=" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
