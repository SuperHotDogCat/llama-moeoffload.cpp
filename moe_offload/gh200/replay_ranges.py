#!/usr/bin/env python3
# placed ranges of the expert tensors of a GGUF, in buffer order, as llama_moe_offload_ranges computes them (gpu-up)
# for placement_replay.cpp. Usage: replay_ranges.py MODEL.gguf GRANULARITY [N_TENSORS] [expected_placement.json]
import json, sys, struct, importlib.util, os
repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
spec = importlib.util.spec_from_file_location("msc", repo + "/moe_offload/make_synthetic_counts.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def tensors(path):
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        rd_str = lambda: f.read(rd("Q")).decode()
        f.read(4); rd("I"); nt, nkv = rd("Q"), rd("Q")
        sc = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        def sk(vt):
            if vt == 8: rd_str()
            elif vt == 9:
                at, n = rd("I"), rd("Q")
                for _ in range(n): sk(at)
            else: rd(sc[vt])
        for _ in range(nkv): rd_str(); sk(rd("I"))
        for _ in range(nt):
            name = rd_str(); ne = [rd("Q") for _ in range(rd("I"))]; t = rd("I"); rd("Q")
            yield name, ne, t
model, G, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 30
place = json.load(open(sys.argv[4] if len(sys.argv) > 4 else repo + "/moe_offload/gh200/results/expected_placement.json"))["layers"]
E = 128
up = lambda x: (x + G - 1) // G * G
dn = lambda x: x // G * G
base = 0; k = 0
for name, ne, t in tensors(model):
    mm = m.EXPS.match(name)
    if not mm: continue
    if k == N: break
    k += 1
    il = int(mm.group(1)); block, ts = m.QUANT_SIZES[t]
    n = 1
    for d in ne: n *= d
    nbytes = n // block * ts
    pad = ((512 - ne[0] % 512) // block * ts) if ne[0] % 512 else 0
    alloc = nbytes + pad; slab = nbytes // E; total = up(alloc)
    gpu = set(place[str(il)]["gpu"])
    runs = []
    for e in range(E):
        d = e in gpu
        if runs and runs[-1][1] == d: runs[-1][0] = (e + 1) * slab
        else: runs.append([(e + 1) * slab, d])
    runs[-1][0] = total
    prev = 0
    print("T", base, nbytes, alloc, name)
    for i, (end0, d) in enumerate(runs):
        b = prev
        end = total if i + 1 == len(runs) else (up(end0) if d else dn(end0))
        end = min(max(end, b), total); prev = end
        if end > b: print("R", base + b, end - b, int(d))
    base += total
print("END", base)
