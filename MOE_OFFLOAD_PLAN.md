# MoE offload on GH200 (L6): plan and log

## Arguments

- target: `llama.cpp`. `llamacpp6/` was empty, so this is a fresh shallow clone of https://github.com/ggml-org/llama.cpp.
- `--interactive`: yes. The agent cannot run anything on the GH200. The user runs `moe_offload/gh200/*.sh` there and pastes back `moe_offload/gh200/results/*.txt`.
- User direction: implement offload by **changing only how physical memory is allocated**, with the GH200 UVA/ATS, keeping the software design as it is and the diff small. Answer whether a new buffer type is needed, and if the simple way is impossible, say why.

## Phase 0: target

- Clone: `llamacpp6/llama.cpp`, commit `bbad387cf9a58ed19722e3a14ea7bdf35331f067` (2026-12-12, "ui: open the /cwd suggestions above the chat form (#34473)").
- Branch: `moe-offload-gh200` (nothing committed). Repo rules (AGENTS.md): ask before commit or push; commit trailer `Assisted-by:`; ASCII only; short comments.
- Sync to the GH200 (user, 2026-12-12): shared filesystem as in L5; the container sees `/home/c64088` as `/workspace`. Separate build dir `build-gh200`.

## Phase 1: environment (taken from L5, `llamacpp5/llama.cpp/moe_offload/gh200/results/step1.txt`, 2026-12-07, host `gh1`)

- 1x GH200 480GB, driver 620.70.10, CUDA 13.4/13.5, aarch64, kernel 5.14 with 64 KiB pages.
- `CoherentGPUMemoryMode: numa`: HBM is NUMA node 1 (no CPUs), Grace is node 0. ATS: `pageableMemoryAccess=1`, `usesHostPageTables=1`.
- THP `always` (512 MiB PMD), so `MADV_NOHUGEPAGE` is mandatory. `numa_balancing=0`.
- Round trip 1 re-runs the env check together with the build, in case anything changed.

## Phase 2: recon (paths relative to the commit above)

Same structure as L5's recon (`llamacpp5/.../MOE_OFFLOAD_PLAN.md` 2.1 to 2.10), checked against this tree:

- Expert tensors: `blk.N.ffn_{gate,up,down,gate_up}_exps.weight`, `ne[2] = n_expert` is the slowest dimension. Kernel: `GGML_OP_MUL_MAT_ID`.
- Weight allocation: `src/llama-model.cpp:2042-2127`, one buffer per (buft, ctx) through `ggml_backend_alloc_ctx_tensors_from_buft` (`:2099`). The mmap path `ggml_backend_dev_buffer_from_host_ptr` is used only when `props.caps.buffer_from_host_ptr` is true (`:2062-2070`).
- `ggml_backend_buft_alloc_buffer_n_default` skips tensors that already have `data` (`ggml/src/ggml-backend.cpp:70,113`), and returns NULL when none are left.
- CUDA buffer: `ggml/src/ggml-cuda/ggml-cuda.cu:1032-1307`. The context always calls `cudaFree(dev_ptr)`. The device hook `buffer_from_host_ptr` is NULL and `caps.buffer_from_host_ptr = false` (`:4150`, `:4795`).
- Precedent: Vulkan implements the `buffer_from_host_ptr` hook but reports `caps.buffer_from_host_ptr = false` (`ggml-vulkan.cpp:17866,18687`), so llama never wraps its mmap with it.
- The scheduler runs an op on CUDA only if `supports_buft` accepts the weight's buft (identity with the CUDA buft). This is why L1 to L5 had to register their new buft everywhere.
- Loader async upload (`src/llama-model-loader.cpp:1765-1800`): only for the device's default buft.
- `cudaPointerGetAttributes` is used only in `internal-ops.cu:483`, for the MoE cache host side, not for weights.
- Quantization: CUDA has no extra (repacking) buffer types. BF16, F8_E4M3 (with `*.scale` companion tensors) and MXFP4 all use `mul_mat_id` on the loaded layout.
- `--fit` (on by default) uses `llama_model::memory_breakdown` (`src/llama-model.cpp:2656`).
- Existing options: `--cpu-moe`, `--n-cpu-moe`, `-ot`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--load-mode`, `--fit`. See the reuse table below.
- Models found on disk: only `llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf`. No BF16 or FP8 MoE GGUF.

## Phase 3: design (confirmed by the user 2026-12-12)

### Answer to the user's question: no new buffer type is needed

Why L1 to L5 added one: the CUDA buffer type owns `cudaMalloc`, and its physical pages cannot be moved to Grace per expert. They needed a buffer whose memory comes from somewhere else, and they assumed that meant a new buft. That new buft then had to be accepted by `supports_buft`, `supports_op`, the debug asserts and `--fit`, and the loader had to route tensors to it. Most of the extra lines came from that.

ggml already has the hook for "a buffer of this device over memory someone else allocated": `ggml_backend_dev_buffer_from_host_ptr`. Its buffer has the **existing** `CUDA0` buft. On GH200 (ATS), the pointer the GPU uses is the host virtual address itself. So the CUDA backend changes only where the buffer's pointer comes from. The scheduler, kernels, CUDA graphs, the async loader and `supports_buft` are unchanged.

Physical placement is decided by the OS when a page is first touched. llama `mmap`s the expert region, binds each run of experts to the HBM node or the Grace node with `mbind`, and only then lets the loader write the weights. Pages materialise on the bound node as they are loaded. This is the user's "swap the pointer, decide the physical memory when it loads".

What cannot be removed, and why:
1. **Per-expert placement needs one virtual range with mixed physical backing.** `mul_mat_id` reads expert `e` at `data + e*nb[2]`. Swapping `tensor->data` per tensor can only move whole layers (that is `-ot` with GPU compute). The mixed range is `mmap` plus `mbind` (or CUDA VMM, which is 2 MiB granular and about 4x slower on Grace).
2. **The CUDA buffer must accept memory it did not `cudaMalloc`.** That is the `buffer_from_host_ptr` hook plus a "not owned" flag, about 30 lines.
3. **The HBM NUMA node number is known only to CUDA** (`cudaDevAttrNumaId`, `cudaDevAttrHostNumaId`). llama needs it for `mbind`, through one `get_proc_address` function.
4. **`mbind` must happen before the first touch**, page-aligned, with THP off. CUDA `init_tensor` writes the row padding of quantized tensors, so binding comes before `ggml_backend_tensor_alloc`, not inside the loader.
5. **The policy part is inherent to the feature**, not to the buft: count file, selection (port of `plan_placement.py`), options, `--fit` accounting, page-residency check. L5's tested code is reused here.

### Mechanism

```
load_tensors()
  done_getting_tensors
  placement = llama_moe_placement_select(counts, expert tensors in GPU-default-buft contexts, budget)   (pure)
  for each (buft, ctx):
    if ctx has placed expert tensors and !no_alloc:
      layout: offsets of the expert tensors (buft alignment and alloc size), runs = per-expert GPU/CPU byte ranges
      ranges = llama_moe_page_ranges(runs, page, GPU_UP)                                               (pure)
      m = llama_numa_mapping(size, ranges, hbm_node, host_node)   mmap, NOHUGEPAGE, mbind all, POPULATE_WRITE
      buf = ggml_backend_dev_buffer_from_host_ptr(cuda_dev, m.addr(), size)    -> buft is plain CUDA0
      ggml_backend_tensor_alloc(buf, t, m.addr() + off) for each expert tensor
    buf2 = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)   as today, for the rest (cudaMalloc)
  load_all_data()   unchanged
  verify every page (move_pages), log
```

- Ownership: `llama_model::impl` owns the mappings, declared before `ctxs_bufs` so they are released after the buffers. A wrapped CUDA buffer waits for the device in `free_buffer`, so nothing reads the range after it is unmapped. The mapping destructor checks the pages once more, unmaps, and updates a live-bytes counter.
- Backend: `numa` only (proven on this GH200 by L5). No backend option. On a system without NUMA mode or ATS: load error naming the requirement.
- Rounding: named constant `GPU_UP`. Every selected expert is fully in HBM, with at most one extra page per boundary. No option.

### Options (reuse table)

| Existing option | With `--moe-offload-counts` |
|---|---|
| `--moe-cache-mib N` | **Reused**: the HBM budget (MiB) for the hottest experts, split over GPUs like the layers. The LRU cache is not built. |
| `--moe-cache-cpu-share` | No effect, prints a warning. |
| `--cpu-moe`, `--n-cpu-moe`, `-ot` | Compose: those layers stay CPU-computed and are not placed. |
| `--fit` (on) | Adapted: `memory_breakdown` counts the Grace-placed expert bytes as host memory. |
| `--load-mode` mmap/none/dio | Compatible as is: the loader writes into the wrapped buffer as into any CUDA buffer. |
| `--load-mode mlock` | Reused: the mapping is mlocked too. |
| `--split-mode row`/`tensor` | Incompatible: load error. |
| speculative draft | The draft does not inherit the counts. |

New options: 2, `--moe-offload-counts FNAME` and `--moe-offload-policy global|per-layer`. Budget, backend and rounding add none.

### Estimated size

About 600 core lines (ggml, src, include, common), against 1140 to 1670 in L1 to L5. The ggml part is about 50 lines, with no new buffer type and no new public header types besides one proc typedef.

### User answers (2026-12-12)

1. Design: confirmed ("go ahead").
2. BF16 and FP8 checkpoints: NOT ANSWERED yet. The scripts take `MODEL_BF16` / `MODEL_FP8` paths; until they are given, the work is incomplete for those formats.
3. Count-file ids: absolute block index (`blk.N`), global expert id 0..n_expert-1, every MoE layer must be listed (same as L5).
4. Sync: shared filesystem (same as L5).

## Phase 4: implementation (2026-12-12)

### Files (core: 11 files, +871/-9; ggml part: 77 lines)
- `ggml/include/ggml-backend.h` (+3): proc typedef `ggml_backend_dev_get_numa_nodes_t`.
- `ggml/src/ggml-cuda/ggml-cuda.cu` (+74): the CUDA buffer context gets `owned` (a wrapped buffer does not `cudaFree` and waits for the device in its destructor); device hook `buffer_from_host_ptr` implemented (needs ATS, returns a buffer of the **existing** CUDA buft); `caps.buffer_from_host_ptr` stays false, so llama's mmap path is unchanged; proc `ggml_backend_dev_get_numa_nodes` (`cudaDevAttrNumaId`, `cudaDevAttrHostNumaId`, checks ATS and NUMA mode, error names `NVreg_CoherentGPUMemoryMode=numa`).
- `include/llama.h` (+22): `llama_moe_offload_policy`, `llama_moe_expert_count`, 4 fields in `llama_model_params` (same as L5).
- `src/llama-moe-placement.{h,cpp}` (new, 514): L5's selection and log (unchanged); `llama_moe_page_ranges` (pure, any runs, `LLAMA_MOE_DEVICE_UP` constant); `llama_moe_mapping` (sole owner: mmap, `MADV_NOHUGEPAGE`, `mbind` every range before any touch, `MADV_POPULATE_WRITE`, `move_pages` check, live-bytes counter, munmap; errors name the call, args and errno).
- `src/llama-model.cpp` (+169): selection after `done_getting_tensors` (expert `.weight` tensors in a GPU's default-buft context), `llama_moe_offload_alloc` (layout with the buft's alignment and alloc size, wrap, `ggml_backend_tensor_alloc`; the rest of the context still goes through `ggml_backend_alloc_ctx_tensors_from_buft`), mlock reuse, page check after load, `memory_breakdown` moves host expert bytes to the CPU buft (for `--fit`), split-mode row/tensor error. Teardown order: buffers freed, then munlock, then munmap.
- `common/{arg.cpp,common.cpp,common.h,speculative.cpp}` (+97): same as L5 (`--moe-offload-counts`, `--moe-offload-policy`, `--moe-cache-mib` as the budget, count-file loader, draft clears the counts).
- `tests/test-moe-placement.cpp` (+424, from L5): selection vs oracle, page ranges, mapping (runs on x86 too), counts file; GPU part: mul_mat_id for F32/BF16/Q4_0/Q8_0/MXFP4 on a wrapped placed mapping vs CPU, page check, free with kernels in flight, live bytes back to 0.
- `moe_offload/`: `moe_offload_tool.py` and testdata from L5; `gh200/step1.sh` (env + build + unit test + sanitizer + regression), `step2.sh` (e2e, all formats), `step3.sh` (real counts + benchmark, from L5 step4).

Why 871 lines rather than ~600: the selection/log (L5, ~220) and the mapping with error handling and the page check (~200) are bigger than estimated. The part the new design removes is the buft: L5 spent ~480 lines on `placed.cu/.cuh` + buft glue in `ggml-cuda.cu` + loader routing; here it is 77.

### Local results (x86, CPU build `build-x86`, `GGML_NATIVE=OFF` because the local assembler lacks AVX-VNNI)
- Build: clean, no warnings.
- `test-moe-placement`: 6 pass (86 assertions), GPU part skipped. `test-arg-parser`: OK. `test-llama-archs` (qwen3moe, gpt-oss, deepseek2, llama) on CPU: 5/5 pass.
- Oracle: `plan_placement.py --gpu-experts 9` on `synthetic_counts_small.json` gives the test's expected sets.
- CLI: counts without `--moe-cache-mib` -> argument error; bad expert key -> error naming it.
- `ggml-cuda.cu` compiled with nvcc 13.3 (sm_90) on this machine: no errors or warnings (not linked or run).

## Phase 5: verification [GH200]

### Round trip 1, attempt 1 (2026-12-12 21:07, host `gh1`, `results/step1.txt`, `step2.txt`): build did not run
- Environment as in L5: `CoherentGPUMemoryMode: numa`, ATS (`pageableMemoryAccess=1`, `usesHostPageTables=1`), `hostNumaId=0`, node 1 = 97280 MB HBM without CPUs, node 0 = 489905 MB, page size 64 KiB, THP `always`, `numa_balancing=0`.
- `cmake` refused `build-gh200`: its cache had been configured at 21:06 under `/home/c64088/...`, while the container sees the directory as `/workspace/...`. No binary was built, so the unit test, sanitizer and regression did not run, and step2 stopped at "missing build-gh200/bin/llama-completion". No result about the implementation.
- Fix: step1.sh now removes a build directory whose cache was configured under another source path.

### Round trip 1, attempt 2 (2026-12-12 21:08-21:25, `results/step1.txt`, `results/step2.txt`): PASS for MXFP4
step1:
- CUDA build (`build-gh200`, sm_90): `build exit: 0`, no errors or warnings.
- `test-moe-placement`: 7/7 tests, 177 assertions, 0 failures, 0 skipped. The GPU part ran `mul_mat_id` for F32, BF16, Q4_0, Q8_0 and MXFP4 x n_tokens 1/7/64 on a placed mapping wrapped as a plain `CUDA0` buffer (experts 0,3,6,9,12 on node 1, the rest on node 0), and matched the CPU. Every page was on its node after load, after compute and before unmap. The buffer and mapping were freed with the graph in flight, and the live bytes went back to 0.
- `compute-sanitizer --tool memcheck --leak-check full`: 0 bytes leaked, 0 errors.
- Default path: `test-backend-ops -o MUL_MAT_ID -b CUDA0` OK; `test-llama-archs` 17/17 (including Host experts and MoE cache); `test-arg-parser` OK.

step2, gpt-oss-120b MXFP4 (36 MoE layers x 128 experts, 58092 MiB of experts), SYNTHETIC counts, default settings plus the offload options only:

| | baseline | offload 14523 MiB (25%) | offload 34855 MiB (60%) |
|---|---|---|---|
| experts in HBM (requested) | all | 1151 (14510.44 MiB) | 2764 (34845.23 MiB) |
| HBM part of the mapping (effective) | - | 14671.44 MiB (5178 boundaries, +161.00 MiB) | 35051.12 MiB (6586 boundaries, +205.89 MiB) |
| Grace part of the mapping | - | 43420.81 MiB | 23041.12 MiB |
| process pages on node 1, peak (numastat) | 0 | 14671.4 MiB | 35051.1 MiB |
| peak nvidia-smi | 61029 MiB | 17599 MiB | 37985 MiB |
| pages on the wrong node, after load / before unmap | - | 0 / 0 of 929476 | 0 / 0 of 929476 |
| vs plan_placement.py | - | 0 mismatches | 0 mismatches |
| PPL (docs text, c=512, 16 chunks) | 6.5236 +/- 0.26931 | 6.5236 | 6.5236 |
| greedy 64 tokens | reference | identical | identical |
| decode, 1 sequence (llama-completion) | 249.6 t/s | 145.5 t/s | 174.7 t/s |

- The numastat node-1 bytes equal the effective HBM bytes of the mapping. `nvidia-smi` 17599 = 14671 placed + 1759 dense `CUDA0` (cudaMalloc) + KV/compute. Load-time peak equals steady state.
- `--fit` stayed on and fitted without changes, in every run.
- The 1 MiB probe put all 108 expert tensors on node 0: 929476 pages correct.
- Decode speeds use synthetic counts (hit rates 0.7952 / 0.9276 are predictions on random counts), so they are not representative; step3 uses real counts.
- Cosmetic: `load_tensors` prints the wrapped mapping as "CUDA0 model buffer size = 58092.25 MiB" (the whole mapping, including its Grace part), next to the 1759.48 MiB cudaMalloc buffer. The `llama_moe_offload_alloc` line just before it gives the split.
- Load takes about 9 s vs about 1.3 s (as in L5): the CPU writes and populates every expert page. Node 0 peak 104 GB = file page cache (mmap) + Grace experts.
- BF16 and FP8: MISSING (no model given). The work stays incomplete until they pass.

### Round trip 3 (2026-12-12, `results/step3.txt`): real counts and benchmark
Real counts from the existing MoE cache trace (`LLAMA_MOE_CACHE_TRACE`, `--cpu-moe --moe-cache-mib 4096 -ub 32`): 2.33 M expert selections per text; calibration = tools/examples READMEs, held-out = docs.

| placement | predicted hit rate (calib) | held-out hit rate | PPL | wrong pages, load / after run | vs plan_placement.py |
|---|---|---|---|---|---|
| real, 14523 MiB (25%) | 0.7771 | 0.6746 | 6.5236 | 0 / 0 of 929476 | 0 mismatches |
| real, 34855 MiB (60%) | 0.9683 | 0.9218 | 6.5236 | 0 / 0 | 0 mismatches |
| synthetic, 14523 MiB | - | 0.2472 | - | - | - |

`llama-batched-bench -npp 512 -ntg 128 -npl 1,8,32 -c 20480`, default settings plus the listed options:

| config | peak HBM (MiB) | PP t/s B=1 / 8 / 32 | TG t/s B=1 / 8 / 32 |
|---|---|---|---|
| a. baseline, all on GPU | 62748 | 3242 / 4431 / 4448 | 248.6 / 665.6 / 1174.1 |
| b. offload 25%, real counts | 19325 | 2319 / 2892 / 2901 | **170.8** / 382.2 / **762.9** |
| c. offload 60%, real counts | 39683 | 3022 / 3999 / 4020 | 206.3 / 517.1 / 1034.0 |
| d. offload 25%, synthetic | 19316 | 1945 / 2323 / 2335 | 142.9 / 300.9 / 645.8 |
| e. `--cpu-moe` | 4733 | 1837 / 2191 / 2186 | 73.2 / 177.3 / 384.7 |
| f. `--n-cpu-moe 27` | 19275 | 2068 / 2467 / 2468 | 90.6 / 209.3 / 452.6 |
| g. `--cpu-moe --moe-cache-mib 14523` | 19249 | 1888 / 2315 / 2266 | 76.6 / **426.8** / 468.2 |

- At the same ~19.3 GB HBM, offload (b) decodes 1.89x `--n-cpu-moe 27` at 1 sequence and 1.63x the MoE cache at 32. At 8 sequences the **MoE cache is faster (426.8 vs 382.2, -10%)**; in L5 the two tied (404 vs 403).
- Prefill is 1.12-1.25x the best existing mode. Real vs synthetic counts: +20% / +27% / +18% decode.
- Against L5 (different upstream commit): baseline 248.6/665.6/1174 vs L5 229.2/623.1/1162; offload 25% 170.8/382.2/762.9 vs L5 165.6/403.1/842.6. Relative to its own baseline, this run is lower at B=32 (0.65 vs 0.73). Cause unknown: this design, or upstream changes between 90a6562 (L5) and bbad387. Round trip 4 (`step4.sh`) runs the L5 binary and this binary alternately with the same counts to separate the two.

### Round trip 4 (2026-12-12 21:20, `results/step4.txt`): the gap to L5 is not the design
L5 binary (commit 90a6562, placed buffer type) and this binary (bbad387, wrapped CUDA0 buffer), alternately, twice, same real counts (`step3-logs/calib.counts.json`), same 14523 MiB budget. TG t/s, mean of 2 runs (each run within 1%):

| | B=1 | B=8 | B=32 |
|---|---|---|---|
| L5 offload 25% | 160.9 | 365.9 | 752.4 |
| **L6 offload 25%** | **170.7** | **379.9** | **759.8** |
| L5 MoE cache 25% | 77.3 | 406.2 | 465.5 |
| L6 MoE cache 25% | 74.5 | 419.8 | 467.8 |
| L5 baseline | 229.5 | 624.7 | 1162.8 |
| L6 baseline | 248.2 | 665.8 | 1178.9 |

- With the same counts, this design decodes 1-6% faster than L5's buffer type (prefill equal within 1%). The earlier gap (L5 reported 403 / 843 t/s) came from L5's own counts file: the trace on the "same" calibration text differs between the two commits (the READMEs and the routing changed), and L5's binary drops to 366 / 752 t/s on this run's counts.
- The MoE cache beating offload at 8 sequences (+7 to +11%) holds for both binaries, so it is a property of static placement on these counts, not of this implementation.
- Upstream gained 8% at B=1 and 7% at B=8 on the all-GPU baseline between the two commits.

## Phase 6: report (2026-12-12)

User decision (2026-12-12): stop at MXFP4. **The work is incomplete for BF16 and FP8**: neither was run end to end, because there is no model. The unit test covers BF16 `mul_mat_id` on a placed mapping (passed on the GH200), but not F8_E4M3 and its `*.scale` tensors (they stay in the cudaMalloc buffer by design: only `.weight` expert tensors are placed).

| format | model | kernel | placement = oracle | pages after serving | output = offload off | decode B=1 (25% / 60%) |
|---|---|---|---|---|---|---|
| MXFP4 | gpt-oss-120b | `mul_mat_id` (MMVQ/MMQ) | PASS (0 mismatches, synthetic and real) | PASS (0 of 929476 wrong) | PASS (PPL 6.5236, greedy identical) | 170.8 / 206.3 t/s (all GPU 248.6) |
| BF16 | - | - | NOT RUN | NOT RUN | NOT RUN | - |
| FP8 | - | - | NOT RUN | NOT RUN | NOT RUN | - |

Untested: multi-GPU (only 1 GPU), a model larger than HBM, `--load-mode mlock` with offload, the HIP/MUSA builds (code guarded, not compiled).
