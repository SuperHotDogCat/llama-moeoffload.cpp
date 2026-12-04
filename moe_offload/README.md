# MoE expert offload for GH200 (llama.cpp)

This branch lets llama.cpp keep the most used MoE experts in GPU memory (HBM) and
leave the rest in Grace CPU memory (LPDDR5X). The GPU reads CPU-resident experts
in place over NVLink-C2C. Nothing is copied back to the GPU per token, and the
CUDA kernels are unchanged. You choose which experts stay in HBM at load time,
from a routing-count file and a budget.

Unlike `--cpu-moe` / `-ncmoe`, the CPU does not compute any experts. The GPU
computes all of them and only the memory location differs.

Requirements: CUDA on Linux, on a coherent CPU+GPU system (GH200; the `numa`
backend needs ATS). It is not built for HIP, MUSA or non-Linux targets.

## Quick start

```bash
llama-server -m gpt-oss-120b-MXFP4.gguf -ngl 999 \
    --moe-offload-counts counts.json \
    --moe-offload-gpu-budget-gib 20 \
    -lv 4
```

`-lv 4` is optional. It shows the placement summary in the log, for example:

```
plan: MoE offload: 1624 of 4608 experts on GPU (1624 requested), 19.994 GiB GPU, 36.737 GiB CPU, weighted GPU hit rate 0.8093
ggml_backend_cuda_moe_buft_alloc_buffer_n: CUDA0_MoE: 20668.69 MiB in GPU memory, 37423.51 MiB in CPU memory
```

The options work with every tool that uses the common arguments
(`llama-server`, `llama-cli`, `llama-completion`, `llama-perplexity`,
`llama-batched-bench`, ...). Without `--moe-offload-counts`, behavior is
unchanged.

## Options

| option | meaning |
|---|---|
| `--moe-offload-counts FNAME` | Routing counts JSON (format below). Enables offload. |
| `--moe-offload-gpu-experts N` | Total number of (layer, expert) pairs kept in HBM. |
| `--moe-offload-gpu-experts-per-layer K` | K experts in HBM in every MoE layer (implies `per-layer`). |
| `--moe-offload-gpu-budget-gib X` | HBM budget in GiB for experts, converted to N with the model's mean expert size. |
| `--moe-offload-policy global\|per-layer` | `global` (default): the most used pairs over all layers. `per-layer`: the top K in each layer. |
| `--moe-offload-backend auto\|egm\|numa\|uvm` | Memory mechanism, see below. Default `auto`. |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` | Which side gets a page shared by a GPU expert and a CPU expert (numa, uvm). Default `gpu-up`. |
| `--moe-offload-placement-out FNAME` | Writes the selected placement as JSON (the `plan_placement.py` format). |

Exactly one of the three budget options is required with
`--moe-offload-counts`. Every option also has a `LLAMA_ARG_MOE_OFFLOAD_*`
environment variable (e.g. `LLAMA_ARG_MOE_OFFLOAD_COUNTS`).

## Count file format

```json
{
  "0": {"0": 1532, "1": 88, "17": 4021},
  "1": {"5": 990, "6": 12},
  ...
}
```

- **Layer ids are absolute block indices**, i.e. the N in the tensor name
  `blk.N.ffn_*_exps`. Dense leading layers still count. For gpt-oss every block
  is MoE, so 0-based layer ids from router logs are correct.
- Expert ids are 0 .. n_expert-1 within each layer.
- Experts missing from a layer count as 0. Every MoE layer of the model must
  appear in the file.
- Counts are non-negative numbers (integers or floats).

A wrong file fails at load time with a clear error, and never silently falls
back to "everything on the GPU". Examples:

```
MoE offload: counts.json: layer 36 is not a MoE layer of this model (MoE layers: 0,...,35); layer ids must be absolute block indices (N in blk.N)
```

The same error appears for expert ids >= n_expert, missing layers and negative
counts.

### How experts are selected

The selection is the same as `plan_placement.py`:
- `global` sorts all (layer, expert) pairs by count, highest first, and keeps
  the top N.
- `per-layer` keeps the top K in each layer.
- Ties go to the lower layer id, then the lower expert id.

`plan_placement.py` reproduces the placement offline:

```bash
python3 moe_offload/plan_placement.py counts.json --num-experts 128 \
    --gpu-budget-gib 20 --expert-bytes 13219200 -o expected.json
```

For the budget conversion, take the mean expert size from the
`mean expert size ... bytes` log line.

## Backends

| backend | how | notes |
|---|---|---|
| `numa` | `mmap` + `mbind` per run of experts to the HBM NUMA node or the CPU node; the GPU accesses it through ATS | Page granularity (64 KiB on GH200). Placement is held by the kernel. |
| `egm` | `cuMemCreate` per run on the device or on `HOST_NUMA`, mapped into one VA range | Deterministic, but needs every per-expert slab to be a multiple of 2 MiB. |
| `uvm` | `cudaMallocManaged` + preferred-location hints | Advisory only. The driver migrates CPU-side experts into HBM under load, so it does not hold the placement. Not recommended. |
| `auto` | per tensor: `egm` if the slab is a multiple of the EGM granularity, otherwise `numa` | Default. |

For gpt-oss-120b MXFP4, each expert slab is 4,406,400 B, which is not a 2 MiB
multiple, so `auto` uses `numa` for every tensor. With `numa`, a page that holds
the end of one expert and the start of the next goes to HBM (`gpu-up`, every
hot expert fully in HBM, slightly more HBM than requested) or to the CPU
(`gpu-down`, the HBM budget is a hard limit). The log reports the byte deviation.

## Interaction with other options

- `-ot`, `--cpu-moe` and `-ncmoe` win. Experts they move to the CPU are computed
  by the CPU as before, and offload only applies to experts left on a CUDA device.
- `--fit` (on by default) counts only the HBM part of offloaded tensors.
- A draft model (`-md`) does not use offload.
- Multi-GPU should work, with each GPU using its own NUMA nodes, but it is untested.

## Results (GH200 480GB, gpt-oss-120b MXFP4)

`llama-batched-bench`, pp512 / tg128, batch sizes 1 / 4 / 16. These runs used
**synthetic** counts, so the real hit rate is unknown. Placement from real
counts should do at least as well.

| config | HBM peak | PP t/s | TG t/s |
|---|---|---|---|
| all on GPU | 62.0 GB | 2939 / 4385 / 4416 | 224 / 502 / 796 |
| offload 40 GiB | 45.0 GB | 3153 / 4004 / 4039 | 181 / 393 / 744 |
| offload 20 GiB | 24.6 GB | 2320 / 2772 / 2787 | 151 / 281 / 577 |
| offload 5 GiB | 9.1 GB | 1726 / 1973 / 1982 | 133 / 222 / 433 |
| `-ncmoe 18` | 33.1 GB | 2443 / 2790 / 2920 | 116 / 254 / 369 |
| `--cpu-moe` | 4.0 GB | 1888 / 2233 / 2243 | 75 / 155 / 228 |

Correctness:
- Outputs with offload are identical to the all-GPU run (greedy decoding).
- Perplexity is identical (4.8610).
- `numa_maps` shows the pages stay on their nodes after warm-up.

Details: `../MOE_OFFLOAD_PLAN.md`.

## Files in this directory

| file | purpose |
|---|---|
| `plan_placement.py` | reference selection algorithm (the oracle for tests) |
| `compare_placement.py` | compares `--moe-offload-placement-out` with `plan_placement.py` output |
| `check_numa_maps.py` | checks `/proc/<pid>/numa_maps`: pages of each `bind:N` range are on node N |
| `gen_synthetic_counts.py` | writes a SYNTHETIC count file (Zipf); for functional tests only |
| `SYNTHETIC_counts_gpt-oss-120b.json` | synthetic counts, layers 0-35 x 128 experts |
| `gh200/` | scripts to run on the GH200 (below) |

### GH200 scripts

Run them from the repo root on a GH200 node. Each writes `gh200/results/<step>.txt`.

| script | what it does |
|---|---|
| `gh200/step1_env_check.sh` | GPU, driver, NUMA topology, ATS, EGM/numa/uvm probes |
| `gh200/step2.sh` | build (`build.sh`) and unit tests (`unit_test.sh`) |
| `gh200/e2e_check.sh` | server runs with and without offload: outputs, placement, numa_maps, perplexity |
| `gh200/neg_check.sh` | wrong layer numbering must fail fast |
| `gh200/bench.sh` | throughput and peak memory, offload vs baseline and `--cpu-moe` / `-ncmoe` |
| `gh200/step23.sh` | step 2, then the e2e check |

```bash
MODEL=../gptoss-120b/gpt-oss-120b-MXFP4.gguf COUNTS=/path/to/counts.json \
    bash moe_offload/gh200/step23.sh
MODEL=../gptoss-120b/gpt-oss-120b-MXFP4.gguf COUNTS=/path/to/counts.json \
    bash moe_offload/gh200/bench.sh
```

Without `COUNTS`, the scripts use the synthetic file. The build directory
depends on the OS: `build-gh200` on Rocky, `build-gh200-<os-id><version>`
elsewhere. Binaries must run in the userspace that built them.

The unit test runs anywhere:

```bash
cmake --build build --target test-moe-offload && ./build/bin/test-moe-offload
```
