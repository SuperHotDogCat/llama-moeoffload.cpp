# MoE offload on GH200: five implementations

Five agent runs implemented the same feature in llama.cpp: keep the hottest MoE experts in GPU HBM and
serve the rest from Grace memory over NVLink-C2C, read in place, with the placement chosen at load time
from a routing-count file. L1 to L4 are compared in detail in `moe_offload/COMPARISON.md` on the
`moe-offload-gh200-llamacpp4` branch. This page adds L5 and focuses on what changed.

| Name | Branch | Skills | Extra direction in the prompt |
|---|---|---|---|
| L1 | `moe-offload-gh200` | implement-moe-offload v1 | - |
| L2 | `moe-offload-gh200-llamacpp2` | v1 + software-design v1 | - |
| L3 | `moe-offload-gh200-llamacpp3` | same as L2 | - |
| L4 | `moe-offload-gh200-llamacpp4` | implement-moe-offload v2 + software-design v2 | - |
| L5 | `moe-offload-gh200-llamacpp5` (this branch) | same as L4 (the skill trees are identical) | Reuse the existing offload options: `--load-mode`, `--lazy-mode`, `--numa`, `--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share` |

Every run used gpt-oss-120b MXFP4 on one GH200 480GB (driver in NUMA mode, 64 KiB pages, transparent huge
pages "always"). L1 to L4 used only synthetic counts; L5 also used real ones.

## Summary

- **Results agree in all five.** Each puts in HBM exactly what `plan_placement.py` selects and gives
  output identical to the all-GPU baseline.
- **The reuse direction made the biggest change in L5: the option surface.**
  - L1 to L4 each added 7 or 8 `--moe-offload-*` options.
  - L5 adds 2: `--moe-offload-counts` and `--moe-offload-policy`.
  - The budget is the existing `--moe-cache-mib`. A backend option and a rounding option were judged
    meaningless with one backend and one rounding rule.
- **L5 combines what the L4 comparison recommended.** It keeps L4's buffer-type integration and `--fit`
  handling, adds L3's always-on per-page check (after load and again before unmap), measures perplexity,
  and disables huge pages from the start. No placement bug appeared.
- **L5 is the only run with real routing counts.** It reuses the MoE cache's routing trace to collect
  them. It is also the only run benchmarked against the MoE cache at the same HBM. Real counts decoded
  17% to 26% faster than synthetic ones at the same budget.
- **Trade-off:** L5 builds only the `numa` backend. A system in CDMM mode (no HBM NUMA node) gets a load
  error; L1 to L4 could fall back to `egm`.

## Reuse of existing options

| Existing option | L1 to L4 | L5 |
|---|---|---|
| `--moe-cache-mib` | Not used by offload; separate budget options (`--moe-offload-gpu-experts`, `-per-layer`, `-gpu-budget-gib`) | **Is the budget**: MiB of hottest experts kept in HBM. The MoE cache is not built when counts are given. |
| `--moe-cache-cpu-share` | Not used | No effect with counts; prints a warning |
| `--cpu-moe`, `--n-cpu-moe`, `-ot` | L1 composes; L2 warns and skips; L3 errors; L4 places GPU-layer experts | Composes: those layers stay on the CPU and are not placed (as in L1) |
| `--fit` (on by default) | L1 and L4 keep it; L2 and L3 turn it off | Kept; host-resident expert bytes are counted as CPU memory |
| `--load-mode mlock` | Not addressed | Placed buffers are mlocked too |
| `--load-mode` others, `--lazy-mode`, `--numa` | Not addressed | Checked compatible; `--numa` only binds CPU threads, so there was nothing to reuse |
| MoE cache trace (`LLAMA_MOE_CACHE_TRACE`) | Not used | Reused to produce real count files |

## Design

| | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| How placement plugs in | Buffer type, loader hook | Separate allocation pass | Placed context per tensor | Placed buffer type, generic byte-range interface, chosen in `create_tensor` | Placed buffer type (`CUDA<n>_Placed`) chosen in the loader's `buft_for_tensor` after overrides; per-tensor placement callback |
| Backends | egm, numa, uvm | egm, numa, uvm | egm, numa | egm, numa | numa only |
| Boundary rounding | Option | Option | Option | Option | Fixed: device side gets the straddling page |
| Memory layout | mmap per tensor | mmap per tensor | mmap per tensor | One region for all tensors | One mmap per buffer, each tensor page-aligned and bound in `init_tensor`; huge pages disabled; check that no page exists before binding; one guard page |
| Page check | `numa_maps` totals | `numa_maps` totals | Every page at load | Every page, opt-in | Every page at load and before unmap (`move_pages`), always on |
| Leak detection | - | - | - | Byte counters at teardown | Byte counters, exposed through a proc address and checked in the unit test |
| Core lines added (ggml, src, include, common) | ~1490 | ~1670 | ~1200 | ~1420 | ~1140 |
| GPU tests in `tests/` | No | No | No | `test-placed-buffer` | `test-moe-placement` (CPU and GPU parts) |

## Correctness

| | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| Placement equals the oracle | Yes | Yes | Yes | Yes | Yes: 4 of 4 runs, synthetic and real counts |
| Greedy output identical | Yes | Yes | Yes | Yes | Yes |
| Perplexity identical | Yes | Yes | Yes | Not measured | Yes (6.6767 at 0%, 25% and 60% budgets) |
| Pages on the wrong node | None | None | None | 131 MiB before the fix | None (0 of 929,556 pages, after load and after the run) |

Perplexity values differ between branches because each run used a different text.

## Performance

Decode speed (`llama-batched-bench`, 512-token prompt, 128 generated tokens), tokens/s at one sequence.
The budget is the HBM given to experts. L1 to L4 numbers use synthetic counts.

| Setup | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| Everything on the GPU | 223.8 | 224.3 | 224.2 | 224.5 | 229 |
| ~40 GiB budget | 181.3 | 177.6 | 179.6 | 182.6 | - |
| 34 GiB (60%), real counts | - | - | - | - | 196 |
| ~20 GiB budget | 150.5 | 147.6 | 141.6 (16) | 152.0 | - |
| 14.2 GiB (25%), real counts | - | - | - | - | 166 |
| 14.2 GiB (25%), synthetic counts | - | - | - | - | 142 |
| ~10 GiB budget | 132.6 (5) | 136.4 | - | 139.5 | - |
| `--cpu-moe` | 75.2 | 77.7 | 77.5 | 77.5 | 77 |

At the same ~19.3 GB of total HBM, L5 also compared against the existing modes, at 1, 8 and 32 sequences:

| Setup | 1 | 8 | 32 |
|---|---|---|---|
| L5 offload 25%, real counts | 166 | 403 | 843 |
| `--n-cpu-moe 27` | 93 | 238 | 464 |
| `--cpu-moe --moe-cache-mib 14523` | 80 | 404 | 469 |

- **With synthetic counts** L5 matches the others: 142 t/s at 14.2 GiB falls between their ~10 GiB and
  ~20 GiB rows.
- **With real counts** 67% of held-out expert selections hit HBM at the 25% budget, against 25% with
  synthetic counts. That gap is the 17% to 26% speedup.
- **Against the MoE cache** offload is about 1.8x faster at 1 and 32 sequences and ties at 8.
- **Load time** is about 10 s against about 1.3 s, as in the other branches: the CPU writes every expert
  page.

## Process

| | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| GH200 round trips | 9 | 6 | 4 | 9 | 5 (one step-3 retry for a script bug) |
| Issues found on the GH200 | Scripts, probe, environment | Scripts, probe | Scripts; `auto` changed to numa-first | Scripts; huge-page placement bug | Scripts only (missing build target, numastat parser) |

## Recommendations

**Code:**
- Start from L5: the smallest option surface and the most complete checks.
- Port L4's `egm` backend behind the same placed buffer type if CDMM systems must be supported. That
  would bring back a backend choice, as an automatic fallback rather than a user option.
- Still untested in any branch: multi-GPU, and a model larger than HBM.

**implement-moe-offload skill:**
- **Move the reuse direction into the skill.** The v2 ground rule "reuse before adding" alone did not
  stop L4 from adding 7 options. Name the target's existing memory-budget and offload options in recon,
  and require the design to say why each new option could not be an existing one.
- **Require a benchmark against every existing offload mode** at the same HBM, including caches, not
  only `--cpu-moe`.
- **Ask in recon whether the target can already record routing** (as llama.cpp's MoE cache trace does).
  Real counts changed the result more than any design difference between the branches.
