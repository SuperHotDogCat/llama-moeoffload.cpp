# MoE offload on GH200: six implementations

Six agent runs implemented the same feature in llama.cpp: keep the most used MoE experts in GPU HBM, serve the rest
from Grace memory over NVLink-C2C read in place, and choose the placement at load time from a routing-count file.
L1 to L5 are compared in `moe_offload/COMPARISON.md` on the `moe-offload-gh200-llamacpp4` and
`moe-offload-gh200-llamacpp5` branches. This page adds L6 and focuses on what changed.

| Name | Branch | Extra direction in the prompt |
|---|---|---|
| L1 | `moe-offload-gh200` | - |
| L2 | `moe-offload-gh200-llamacpp2` | - |
| L3 | `moe-offload-gh200-llamacpp3` | - |
| L4 | `moe-offload-gh200-llamacpp4` | - |
| L5 | `moe-offload-gh200-llamacpp5` | Reuse the existing offload options |
| L6 | `moe-offload-gh200-llamacpp6` (this branch) | Change only how the physical memory is allocated, use the GH200 UVA/ATS, keep the design and the diff small; say whether a new buffer type is needed |

L5 and L6 used the same skill trees. Every run used gpt-oss-120b MXFP4 on the same GH200 480GB (driver in NUMA mode,
64 KiB pages, transparent huge pages "always").

## Summary

- **L6 adds no buffer type.** L1 to L5 each added a "placed" buffer type and then had to make the scheduler,
  `supports_op`, the debug asserts, the loader and `--fit` accept it. L6 implements the existing ggml device hook
  `buffer_from_host_ptr` for CUDA. The resulting buffer has the plain `CUDA0` buffer type, so nothing in the
  scheduler or the kernels changes.
- **The ggml part shrinks from 393-816 lines to 73.** The NUMA mapping moves from ggml into `src/`, as plain host
  C++, so the total core diff is 871 lines against 1143-1486.
- **Results agree with L1 to L5.** Placement equals `plan_placement.py`, no page is on the wrong node, and output is
  identical to the all-GPU run.
- **Speed is not lower.** Run alternately with the same counts on the same machine, L6 decodes 1-6% faster than
  the L5 binary (round trip 4, below).
- **Same gaps as L5:** only the `numa` backend (a CDMM system gets a load error); only MXFP4 was run end to end.

## How placement plugs in

| | L1 to L4 | L5 | L6 |
|---|---|---|---|
| Buffer type for placed experts | New placed buft (egm/numa/uvm) | New `CUDA<n>_Placed` buft | **None: the existing `CUDA0` buft** |
| How the expert tensors get there | Loader routing or a separate allocation pass | Loader `buft_for_tensor` picks the placed buft | Same context and buft as before; the expert tensors are allocated first in a wrapped mapping, the rest goes through `ggml_backend_alloc_ctx_tensors_from_buft` as usual (it skips allocated tensors) |
| What ggml-cuda knows about placement | Everything (callback, mbind, page check) | Everything | Nothing: it reads the pointer it is given, and reports its NUMA nodes |
| ggml interface added | New buft API, typedefs | 5 proc typedefs | 1 proc typedef (`ggml_backend_dev_get_numa_nodes`); the `buffer_from_host_ptr` hook already existed |
| Dense weights | cudaMalloc | cudaMalloc | cudaMalloc |
| `--fit` | Kept (L1, L4) or turned off (L2, L3) | Kept; host bytes counted as CPU memory | Kept; same accounting |

`caps.buffer_from_host_ptr` stays false in L6, as Vulkan does, so llama never wraps its model mmap in a CUDA
buffer. The default path is unchanged.

## Design

| | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| Backends | egm, numa, uvm | egm, numa, uvm | egm, numa | egm, numa | numa | numa |
| Boundary rounding | Option | Option | Option | Option | Fixed: device gets the straddling page | Fixed: same |
| Memory layout | mmap per tensor | mmap per tensor | mmap per tensor | One region for all tensors | One mmap per buffer, each tensor page-aligned, guard page | One mmap per context for its expert tensors, 128-byte alignment; the same rounding rule handles boundaries between tensors |
| Order of binding | At allocation | At allocation | At allocation | Lazily (huge-page bug) | In `init_tensor`, per tensor | Every range of the mapping bound, then populated, before any tensor is allocated |
| Page check | `numa_maps` totals | `numa_maps` totals | Every page at load | Every page, opt-in | Every page after load and before unmap | Every page after load and before unmap |
| Leak detection | - | - | - | Byte counters | Byte counters | Byte counters, plus `compute-sanitizer` (0 leaks, 0 errors) |
| Where the mapping code lives | ggml | ggml | ggml | ggml | ggml (`placed.cu`) | src (`llama-moe-placement.cpp`), unit-tested on x86 without a GPU |
| New options | 7-8 | 7-8 | 7-8 | 7-8 | 2 | 2 (the same: `--moe-offload-counts`, `--moe-offload-policy`; budget = `--moe-cache-mib`) |

## Size

Lines added, `git diff --numstat` from each branch's upstream base (`git merge-base HEAD master`):

| | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| ggml | 816 | 518 | 393 | 672 | 594 | **73** |
| src | 415 | 632 | 598 | 547 | 434 | 681 |
| include | 42 | 37 | 46 | 38 | 22 | 22 |
| common | 213 | 170 | 165 | 159 | 93 | 95 |
| **core total** | 1486 | 1357 | 1202 | 1416 | 1143 | **871** |
| tests | 425 | 311 | 404 | 551 | 389 | 431 |

These totals differ slightly from the L5 page, which mixed counting methods. L6's src part is larger than L5's,
because the NUMA mapping (about 200 lines) moved there from ggml. The selection code and the common options are
L5's, reused.

## Correctness

| | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| Placement equals the oracle | Yes | Yes | Yes | Yes | Yes | Yes: 4 of 4 runs, synthetic and real counts |
| Greedy output identical | Yes | Yes | Yes | Yes | Yes | Yes |
| Perplexity identical | Yes | Yes | Yes | Not measured | Yes | Yes (6.5236 at 0%, 25% and 60%) |
| Pages on the wrong node | None | None | None | 131 MiB before the fix | None | None (0 of 929476, after load and after the run) |
| GPU unit test | No | No | No | `test-placed-buffer` | F32/Q4_0/Q8_0 | F32/BF16/Q4_0/Q8_0/MXFP4, plus free with kernels in flight |

Perplexity values differ between branches because each run used a different text.

## Performance

Decode, `llama-batched-bench -npp 512 -ntg 128`, tokens/s at one sequence. L1 to L4 used synthetic counts.

| Setup | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| Everything on the GPU | 223.8 | 224.3 | 224.2 | 224.5 | 229 | 249 |
| 34 GiB (60%), real counts | - | - | - | - | 196 | 206 |
| 14.2 GiB (25%), real counts | - | - | - | - | 166 | 171 |
| 14.2 GiB (25%), synthetic counts | - | - | - | - | 142 | 143 |
| `--cpu-moe` | 75.2 | 77.7 | 77.5 | 77.5 | 77 | 73 |

The baselines differ because each branch is on a different upstream commit (L6: 2026-12-12).

At the same ~19.3 GB of total HBM, L6 against the existing modes, at 1, 8 and 32 sequences:

| Setup | 1 | 8 | 32 |
|---|---|---|---|
| L6 offload 25%, real counts | **171** | 382 | **763** |
| `--n-cpu-moe 27` | 91 | 209 | 453 |
| `--cpu-moe --moe-cache-mib 14523` | 77 | **427** | 468 |

- Offload is 1.9x `--n-cpu-moe` at 1 sequence and 1.6x the MoE cache at 32. **At 8 sequences the MoE cache is
  about 10% faster**; in L5 they tied (404 vs 403).
- Held-out hit rate at 25%: 0.675 with real counts, 0.247 with synthetic ones (L5: 0.672 / 0.247).

### L5 against L6, same counts, same machine (round trip 4)

The step-3 numbers above looked lower than L5's at 8 and 32 sequences (382 / 763 vs 403 / 843). To separate the
design from upstream changes, the L5 binary and the L6 binary ran alternately, twice, with the same count file and
budget. Decode t/s, mean of 2 runs (each pair within 1%):

| | 1 | 8 | 32 |
|---|---|---|---|
| L5 binary, offload 25% | 160.9 | 365.9 | 752.4 |
| **L6 binary, offload 25%** | **170.7** | **379.9** | **759.8** |
| L5 binary, MoE cache 25% | 77.3 | 406.2 | 465.5 |
| L6 binary, MoE cache 25% | 74.5 | 419.8 | 467.8 |

- With the same placement, L6 is 1-6% faster than L5, and prefill is equal within 1%. Removing the buffer type cost
  nothing.
- The earlier gap came from the count files. Each branch traced the "same" calibration text at its own commit, and
  the READMEs and the routing changed between them. On L6's counts, the L5 binary drops to 366 / 752.
- The MoE cache wins at 8 sequences with both binaries, so this is a property of static placement on these counts,
  not of either implementation.

## Process

| | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| GH200 round trips | 9 | 6 | 4 | 9 | 5 (one step-3 retry) | 4 (one step-1 retry) |
| Issues found on the GH200 | Scripts, probe, environment | Scripts, probe | Scripts; `auto` changed to numa-first | Scripts; huge-page placement bug | Scripts only | Scripts only: a stale CMake cache from another mount path |

L6 reused L1 to L5's results for the environment (NUMA mode, ATS, 64 KiB pages, THP), so its first round trip
combined the build, the unit test and the end-to-end run. No code changed after the first GH200 run: the later round
trips only measured.

## Trade-offs of L6

- **ggml cannot place experts by itself.** The NUMA policy lives in llama. Another ggml user would have to build its
  own mapping and wrap it with `buffer_from_host_ptr`. L1 to L5 kept it reusable inside ggml-cuda.
- **The load log is misleading.** `load_tensors` prints the wrapped mapping as "CUDA0 model buffer size =
  58092.25 MiB", including its Grace part. The `llama_moe_offload_alloc` line just before it gives the real split.
- **The CUDA buffer copies into pageable memory.** It relies on ATS for `cudaMemcpy`, `cudaMemset` and kernel
  access to host addresses, without `cudaHostRegister`. The hook refuses devices without ATS.

## Recommendations

- **Start from L6** for the smallest ggml change and diff, with L5's option surface and checks.
- **Fix the load log** so that the wrapped buffer shows its device and host parts.
- **If CDMM systems must be supported,** add an `egm` mapping behind the same `llama_moe_mapping` interface; the
  CUDA side stays the same.
- **Still untested in every branch:** BF16 and FP8 end to end, multi-GPU, and a model larger than HBM.
- **Compare branches on one count file.** Counts traced at different commits differ enough to move decode speed by
  more than the design differences between branches.
