# MoE offload on GH200: four implementations, four skill setups

Four agent runs implemented the same feature in llama.cpp with different skill setups. The feature keeps
the hottest MoE experts in GPU HBM and serves the rest from Grace memory over NVLink-C2C, read in place;
which experts go where is chosen at load time from a routing-count file. This page compares the four.

| Name | Branch in this repo | Skills used |
|---|---|---|
| L1 | `moe-offload-gh200` | implement-moe-offload v1 |
| L2 | `moe-offload-gh200-llamacpp2` | implement-moe-offload v1 + software-design v1 |
| L3 | `main` | same as L2 (only the environment-check script was fixed) |
| L4 | `moe-offload-gh200-llamacpp4` (this branch) | implement-moe-offload v2 + software-design v2 |

- **implement-moe-offload v2 adds:**
  - ground rules (classify the repository, offload during load, ask about quantization methods that
    reallocate weights, keep default settings working with `--fit` as the named example, leak and error
    detection, reuse before adding, multi-GPU);
  - repository archetypes;
  - "prefer the numa backend".
- **software-design v2 adds:** C++ and CUDA references.
- **L2 vs L3** used the same skills, so comparing them shows how much two runs vary on their own.

All numbers come from each branch's `MOE_OFFLOAD_PLAN.md` and its GH200 result files. Every run used
gpt-oss-120b MXFP4 on one GH200 480GB (driver in NUMA mode, 64 KiB pages, transparent huge pages
"always"), with **synthetic** routing counts.

## Summary

- **Same results.** All four put the experts in HBM that the reference `plan_placement.py` selects, give
  greedy output identical to the run with everything on the GPU, and use numa pages for gpt-oss. Their
  speeds are the same within noise.
- **Architecture varied more than results.** L2 and L3 had the same skills but chose different designs.
- **Adding software-design (L1 to L2 and L3)** gave cleaner selection code (pure functions, kept out of
  ggml), but both runs dropped the buffer-type integration and turned `--fit` off.
- **The v2 ground rules (L4)** gave the best fit with llama.cpp: `--fit` keeps working with a correct
  memory breakdown, leak counters are checked at teardown, and GPU tests live in the tree.
- **L4 also produced the only placement bug of the four.** Its single-region layout let a 512 MiB
  transparent huge page keep 131 MiB of HBM experts in CPU memory. It is fixed and covered by a
  regression test.

## Design

| | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| How placement plugs in | New buffer type `CUDA<n>_MoE`, chosen by a hook in the loader's buffer-type choice | No buffer type: a separate pass allocates the expert tensors after they are created | No buffer type: the loader gives each expert tensor its own placed context | New placed buffer type with a generic interface in `ggml-backend.h` (byte ranges per tensor), chosen in `create_tensor` |
| `--fit` (on by default) | Works (counts only HBM bytes) | Turned off | Turned off | Works; the memory breakdown moves the CPU part to the CPU line |
| `-ot`, `--cpu-moe`, `-ncmoe` | Compose (those layers are not placed) | Skipped with a warning | Error | Placement applies to expert weights in GPU layers |
| Backends | egm, numa, uvm | egm, numa, uvm | egm, numa | egm, numa (user choice) |
| What `auto` picks | egm if the expert size is a multiple of 2 MiB, else numa | numa first (changed after measuring) | numa first (changed after measuring) | numa first from the start |
| egm when experts are not 2 MiB-aligned | Error | Rounds boundaries | Error | Rounds boundaries |
| Memory layout | One mmap per tensor; ranges bound, then pages filled at once | One mmap per tensor | One mmap per tensor; ranges bound, pages filled, every page checked | One region for all tensors; each tensor's ranges bound when it is initialized |
| Core code added (ggml, src, include, common) | ~1490 lines | ~1670 lines | ~1200 lines | ~1420 lines |
| GPU tests | `moe_offload/gh200/` | `moe_offload/gh200/` | `moe_offload/gh200/` | `tests/test-placed-buffer` |

## Correctness

| | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| Placement equals the oracle | Yes | Yes (36/36 layers) | Yes (36/36) | Yes (36/36) |
| Greedy output identical | Yes | Yes | Yes | Yes (numa and egm) |
| Perplexity identical | Yes (4.8610) | Yes (5.1653) | Yes (5.3762) | Not measured |
| How page placement was checked | `numa_maps` totals per node | `numa_maps` totals per node | Every page at load, always on; also `numa_maps` | Every page, opt-in (`GGML_CUDA_PLACED_VERIFY`); warning if pages exist before binding |
| Pages on the wrong node | None | None | None | 131 MiB (0.9%) before the fix, none after |
| egm tested end to end with gpt-oss | No | No | No | Yes: correct, 54 t/s (CPU-side egm memory reads at 90 GB/s vs 385 GB/s for numa) |

The perplexity values differ between branches because each run used a different text and chunk count.
Within each branch, offload and baseline gave the same value.

### The L4 placement bug

- **Sequence:**
  1. L4 binds the whole region to CPU memory first, then binds each tensor's ranges as that tensor is
     initialized.
  2. Initialization zeroes a quantized tensor's row padding. That first write landed in a 512 MiB-aligned
     block that reached into the next tensor, which wasn't bound yet.
  3. The kernel backed the block with one 512 MiB huge page in CPU memory.
  4. Binding the next tensor's HBM ranges returned success but did not move the huge page.
- **Size:** one tensor lost 23 of its 24 HBM ranges to CPU memory, 131 MiB in total.
- **Why L1 to L3 avoided it:** each tensor has its own mmap with every range bound before any page is
  touched.
- **Detection:** L3's always-on page check would have caught it at load. L4 found it while investigating
  a 0.9% gap between the planned and measured HBM use.
- **Fix:**
  - disable huge pages on the region before binding;
  - warn when a range already has pages when it is bound;
  - regression test `numa_thp`, which fails with the fix disabled (6143 misplaced pages) and passes with
    it.

## Performance

Generation speed with one sequence (`llama-batched-bench`, 512-token prompt, 128 generated tokens). The
budget is the HBM given to experts.

| Setup | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| Everything on the GPU | 223.8 | 224.3 | 224.2 | 224.5 |
| ~40 GiB budget | 181.3 | 177.6 | 179.6 | 182.6 |
| ~20 GiB budget | 150.5 (20) | 147.6 (20) | 141.6 (16) | 152.0 (20) |
| ~10 GiB budget | 132.6 (5) | 136.4 (10) | - | 139.5 (10) |
| `--cpu-moe` | 75.2 | 77.7 (`-ncmoe 36`) | 77.5 | 77.5 |

- **Batch sizes:** L1, L3 and L4 also measured 4 and 16 sequences; L2 measured 8 and 32 instead.
- **Peak HBM** follows the budget in every branch, for example about 45 GiB at the 40 GiB budget against
  about 62 GiB with everything on the GPU.
- **Load time** is 7 to 11 s with numa offload in every branch, against about 1 s without offload: the CPU
  writes all expert pages.
- **Synthetic counts:** the benchmark's real routing is unrelated to them, so the effective HBM hit rate
  is roughly the fraction of expert bytes in HBM. Real routing statistics should do better at the same
  budget.

## Process

| | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| GH200 round trips | 9 | 6 | 4 | 9 (5 spent on the huge-page bug) |
| Issues found on the GH200 | Script, probe and environment fixes only | Script and probe fixes only | Script fixes; egm-first `auto` changed to numa-first | Script fixes; leftover-process guard; huge-page placement bug |

## Recommendations

**Code:**
- take L4's interface and `--fit` handling;
- add L3's always-on page check at load;
- measure perplexity as L1 to L3 did.

**implement-moe-offload skill:**
- require a per-page placement check after load for every placed range (aggregate `numa_maps` totals can
  hide a 1% error);
- add a perplexity comparison to the correctness checks;
- add to the backend guide: disable transparent huge pages on numa regions, or bind every range before
  any page is touched, since `mbind` does not move pages that are part of a huge page.
