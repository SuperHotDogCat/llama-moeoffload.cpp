# MoE offload on GH200 - working plan and log

## Arguments
- Skill: `implement-moe-offload`, raw args: `llama.cpp --interactive First look at skills/README.md`
- Target: `llama.cpp` (software name), cloned from https://github.com/ggml-org/llama.cpp (shallow)
- Mode: `--interactive`. The agent runs on an x86_64 login host without a GPU. The user runs all [GH200] steps and pastes back the results.
- Extra text "First look at skills/README.md": done. `.claude/skills/README.md` requires the `software-design` skill before any code change. It was loaded, and the Design checkpoint is below.
- Repo rules: `AGENTS.md` / `CLAUDE.md` were read. Code style: ASCII only, short comments. Commit trailer: `Assisted-by:`. Ask before any commit or push. There is no `AGENTS.local.md`.

## Phase 0 - target
- Path: `/home/c64088/moeoffloadexperimenttest/llamacpp3/llama.cpp`
- Base commit: `017c3a785bf2118947b3593f5f7696d4225f0306` (2026-12-04, "ggml-et : fix global barrier shire fan-out ...")
- Branch: `moe-offload-gh200` (nothing committed)
- Sync to the GH200: **shared filesystem** (same path on the GH200 node).
- Model: **gpt-oss-120b** (GGUF, MXFP4 experts). Its path on the GH200 is passed as `MODEL=...` to the scripts.
- Count data: **none yet**. A synthetic file will be generated and clearly marked. Layer ids use the **absolute block index**.
- Toolchains seen on the login host: x86 CUDA 12.8.1 at `/work/opt/local/software/x86_64/core/cuda/12.8.1`, and an aarch64 enroot image `torch-2.14.0-develop` with CUDA 13.4. The probe compiles with nvcc 12.8, and both `cuda.h` versions have `CU_MEM_LOCATION_TYPE_HOST_NUMA`, `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` and `CU_DEVICE_ATTRIBUTE_NUMA_ID`.

## Phase 1 - environment [GH200]
- Script: `moe_offload/gh200/step1_env_check.sh`. It wraps the bundled `gh200_env_check.sh`, adds driver/UVM parameters, and runs `probe_backends.cu`. The probe allocates a mixed DEVICE/HOST_NUMA VMM range (egm) and an mbind'ed range (numa), then checks GPU reads, copy paths, bandwidth, and page migration after 200 GPU read passes.
- Output: `moe_offload/gh200/results/step1.txt`
- Status: **done 2026-12-04 22:19 JST on host `gh1`. PROBE OVERALL: OK**

### Phase 1 results
- **Platform:**
  - Ubuntu 24.04 userland, kernel `5.14.0-741.28.1.el9_9.aarch64+64k`, **page size 65536**, THP always
  - `numa_balancing=disable`, cgroup `/`, `ulimit -l` unlimited
- **GPU:**
  - 1x GH200 480GB, 97,871 MiB HBM (95.0 GiB usable in torch), cc 9.0
  - driver 620.70.10 (driver API 13.5), toolkit 13.4 (`/usr/local/cuda-13.4`), cmake 3.31.6, gcc 13.3, ninja
- **Memory topology:**
  - Addressing mode ATS. `pageableMemoryAccess=1`, `usesHostPageTables=1`.
  - Driver params: `CoherentGPUMemoryMode: "numa"`, `EnableNUMA: 1`. nvidia-smi reports "EGM: disabled", but this did not block `cuMemCreate(HOST_NUMA)`.
  - NUMA: node 0 = 72 CPUs + 489,905 MB LPDDR5X, **node 1 = HBM, no CPUs, 97,280 MB**, nodes 2-8 empty. `gpuMemNumaId=1`, `hostNumaId=0`.
  - UVM: `uvm_perf_access_counter_migration_enable=-1` (driver default), `uvm_ats_mode=1`.
- **egm:** granularity DEVICE 2 MiB / HOST_NUMA 2 MiB (min = rec). A mixed G/C/G/C 128 MiB range works: H2D copy OK, GPU sum matches. `cuMemSetAccess` for the HOST_NUMA location is OK, and the CPU can read the host chunks.
  - Bandwidth on 32 MiB chunks: 166 GB/s DEVICE vs 63 GB/s HOST. The chunks are too small to compare with the numa numbers.
- **numa:**
  - mbind with an unaligned addr returns EINVAL, as expected. After CPU first touch, the GPU half has 8192/8192 pages on node1 and the CPU half 8192/8192 on node0.
  - GPU reads match. Bandwidth on 512 MiB halves: **HBM-node pages 1326 GB/s, CPU-node pages 360 GB/s**.
  - **No migration** after 200 GPU passes over the CPU half, and none after the copies.
  - `cudaMemcpy` (pageable source) into CPU-node pages, `cudaMemcpyAsync` (pinned source) into GPU-node pages, and `cudaMemsetAsync` across the boundary all work with correct data.
- **Consequences:**
  - Both egm and numa are available. `auto` first used egm for slabs that are multiples of 2 MiB and numa otherwise (changed after step 2, see "auto prefers numa" below). For gpt-oss that means numa for all 3 expert tensors either way.
  - The CUDA buffer's copy and memset paths work on mbind'ed memory, so the placed buffer reuses the normal CUDA buffer interface unchanged.
  - gpt-oss-120b (about 61 GiB of weights) fits in 95 GiB of HBM, so an all-GPU baseline is possible.

## Phase 2 - recon (commit 017c3a7)
1. Expert tensors (gpt-oss, `src/models/openai-moe.cpp:44-54`):
   - `blk.N.ffn_{gate,up}_exps.weight` ne = {2880, 2880, 128} and `ffn_down_exps.weight` {2880, 2880, 128}, MXFP4 (17 B per 32 values).
   - In ggml order `ne[2] = n_expert` is the slowest dimension, so each expert is one contiguous slab: 2880*2880/32*17 = **4,406,400 B**. That is not a multiple of 2 MiB (remainder 212,096), 64 KiB (remainder 15,488) or 4 KiB.
   - Per expert per layer (3 tensors): 13,219,200 B. All experts: 36 x 128 x 13.2 MB = **56.73 GiB**.
   - Companions: `ffn_*_exps.bias` f32 {2880, 128} = 1.4 MiB each (op ADD_ID). They stay on the GPU. Any `*.scale` tensors for MUL_MAT_ID weights stay with their weight's buft (`src/llama-model.cpp:2531-2563`) and stay on the GPU.
   - Generic: every `create_tensor` with `llm_tensor_info.op == GGML_OP_MUL_MAT_ID` (`ffn_{gate,up,down,gate_up}_exps`, `src/llama-model.cpp:4192-4207`).
2. Ids: GGUF `blk.N` = absolute block index, the same as HF `model.layers.N`. This matches the user's convention. Expert ids are global (llama.cpp has no expert parallelism, and each layer lives on exactly one device in layer split mode).
3. Allocation:
   - `llama_model_loader::create_tensor` (`src/llama-model-loader.cpp:1213`) picks a buft per tensor (`:1389-1440`, `-ot` overrides first) and puts the tensor in one ggml context per `ctx_key {buft, lazy}` (`src/llama-model-loader.h:150`).
   - `llama_model::load_tensors` (`src/llama-model.cpp:2018-2105`) then makes one buffer per context with `ggml_backend_alloc_ctx_tensors_from_buft` (`:2075`). That function allocates **all** tensors of the context (`ggml/src/ggml-backend.cpp:173`), so placed tensors need their own context.
   - CUDA does not support `buffer_from_host_ptr` (`ggml-cuda.cu:4134`), so CUDA weights always go through the alloc path, also with mmap.
   - Loading: `load_all_data` (`src/llama-model-loader.cpp:1733`) uses `ggml_backend_tensor_set` (mmap, `:1918`) or pinned staging plus `ggml_backend_tensor_set_async` (`:1975`). Both end in `cudaMemcpyAsync(H2D)` into `tensor->data`.
4. Kernel: `GGML_OP_MUL_MAT_ID` in ggml-cuda (mmq / mmvq / mmf). The weights are read through `src0->data` plus the strides `nb02`. Nothing calls `cudaPointerGetAttributes` on weights.
   - The CUDA backend identifies its buffers by `iface.free_buffer` (`ggml-cuda.cu:1045`) and buffer types by `get_name` (`:1281`). Device support is `buft_is_cuda && buft->device == dev` (`:4693`).
   - So a buffer that uses the **normal CUDA buft and CUDA buffer interface**, with a different backing allocation, needs no kernel or scheduler changes.
   - Quantized tensors get tail padding (`MATRIX_ROW_PADDING`, `:1309-1323`), which `init_tensor` zeroes with `cudaMemsetAsync` (`:1054-1069`). The placed size must use `ggml_backend_buft_get_alloc_size`.
5. Post-load movers:
   - CPU repack/extra bufts apply to CPU only.
   - `--moe-cache-mib` (`common/arg.cpp:2763`, `src/llama-moe-cache.cpp`) only caches **host-resident** experts (`llama_moe_cache_is_host_weight`), so it ignores GPU-buft placed tensors.
   - `--fit` (`common/arg.cpp:2876`, on by default) runs a `no_alloc` pass and would count placed experts as full GPU memory, so it must be disabled when offload is on.
   - CUDA graphs: pointers are stable, so they are fine.
   - `-sm row` uses a split buft, which is not supported (fail loudly).
6. Existing offload: `-ot/--override-tensor`, `-cmoe/--cpu-moe`, `-ncmoe` put experts in **CPU** buffers, where they are **computed on the CPU**. `--moe-cache-mib` uploads CPU experts on a miss. All of these stay as they are.
   - Our feature: experts stay in the CUDA buft (GPU computes) but their storage is split between HBM and LPDDR.

## Phase 3 - design (CONFIRMED by the user 2026-12-04: "design OK")

### Options (common/arg.cpp -> common_params -> llama_model_params.moe_offload)
| Option | Env | Type / default | Meaning |
|---|---|---|---|
| `--moe-offload-counts PATH` | `LLAMA_ARG_MOE_OFFLOAD_COUNTS` | path, unset | JSON `{layer: {expert: count}}`. Layer = absolute block index (`blk.N`), expert = global id in [0, n_expert). Its presence enables offload. |
| `--moe-offload-gpu-experts N` | `..._GPU_EXPERTS` | int | total (layer, expert) pairs kept in HBM |
| `--moe-offload-gpu-experts-per-layer K` | `..._GPU_EXPERTS_PER_LAYER` | int | K per layer (implies policy per-layer) |
| `--moe-offload-gpu-budget-gib X` | `..._GPU_BUDGET_GIB` | float | HBM bytes for placed expert tensors |
| `--moe-offload-policy global\|per-layer` | `..._POLICY` | global | as in `plan_placement.py` |
| `--moe-offload-backend auto\|egm\|numa` | `..._BACKEND` | auto | `uvm` is not built in v1, so it is absent from the option |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` | `..._NUMA_ROUNDING` | gpu-up | owner of pages that straddle a GPU/CPU boundary |

- Exactly one budget option is required with `--moe-offload-counts`. A budget option without counts is an error. With offload on, `--fit` is turned off with an info log.
- Parsing at the edge: `common` parses the JSON with the vendored nlohmann/json into typed triples `{layer, expert, count}`. It rejects non-integer keys, non-object layers, and negative, NaN or non-numeric counts, naming the offending key. libllama gets no JSON dependency.

### Public C API (include/llama.h), [EXPERIMENTAL]
```c
enum llama_moe_offload_budget  { LLAMA_MOE_OFFLOAD_BUDGET_NONE, _GPU_EXPERTS, _GPU_EXPERTS_PER_LAYER, _GPU_GIB };
enum llama_moe_offload_policy  { LLAMA_MOE_OFFLOAD_POLICY_GLOBAL, _PER_LAYER };
enum llama_moe_offload_backend { LLAMA_MOE_OFFLOAD_BACKEND_AUTO, _EGM, _NUMA };
enum llama_moe_offload_rounding{ LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, _GPU_DOWN };
struct llama_moe_offload_count { int32_t layer; int32_t expert; double count; };
struct llama_moe_offload_params {
    const struct llama_moe_offload_count * counts; size_t n_counts; // NULL/0 = disabled
    enum llama_moe_offload_budget budget_type; double budget;       // N, K or GiB
    enum llama_moe_offload_policy policy;
    enum llama_moe_offload_backend backend;
    enum llama_moe_offload_rounding numa_rounding;
};
// llama_model_params gains: struct llama_moe_offload_params moe_offload;  (default: disabled)
```

### Modules
1. **`src/llama-moe-offload.{h,cpp}`** (new, internal to libllama). It is a pure core with no I/O and is unit-tested on the CPU.
   - `select(counts, moe_layers, n_expert, budget, policy) -> placement {layer -> on_gpu[E]}`. It is a port of `plan_placement.py`: same sort key `(-count, layer, expert)`, missing experts count as 0, and per-layer `k = N / L`.
   - Validation that fails loudly:
     - the file's layer set must equal the model's MoE layer set exactly (lists missing/unknown ids, which catches the off-by-N and MoE-index mistakes)
     - expert id >= n_expert
     - duplicate (layer, expert)
     - a negative budget
   - GiB budget: `N = floor(X * 2^30 / expert_bytes)`, where `expert_bytes` is the placed bytes of one expert in one layer (sum of slabs of all placed tensors). If layers differ, it is the ceiling of the mean. The value is logged, so the oracle can be rerun with `--expert-bytes`.
   - `align_runs(on_gpu[E], slab, total_bytes, gran, rounding) -> [{begin, end, gpu}]`. This is the page-snapping algorithm from `backends.md` section 3. Every boundary is snapped once, the runs are contiguous, cover `[0, round_up(total, gran))`, and empty runs are dropped. It also reports the GPU-byte deviation. egm uses the same function with `gran` = VMM granularity, where it must be exact (zero deviation) or the tensor is rejected.
   - Report: the per-layer GPU/CPU expert count and GiB, the weighted hit rate, and a per-tensor backend decision with its reason.
2. **Backend mechanism in ggml-cuda** (new file `ggml/src/ggml-cuda/placed-buffer.{cu,cuh}`), exposed only through `ggml_backend_reg_get_proc_address`. libllama stays backend-agnostic. It uses the same pattern as `ggml_backend_split_buffer_type`, with new generic typedefs in `ggml/include/ggml-backend.h`:
   ```c
   enum ggml_backend_placed_kind { GGML_BACKEND_PLACED_EGM, GGML_BACKEND_PLACED_NUMA };
   struct ggml_backend_placed_run { size_t begin, end; bool on_device; };
   // 0 = kind not available on this device (e.g. no ATS, HBM not a NUMA node, no HOST_NUMA VMM)
   typedef size_t (*ggml_backend_placed_granularity_t)(ggml_backend_dev_t dev, enum ggml_backend_placed_kind kind);
   // runs must be aligned to the granularity and cover [0, size); returns NULL on failure (logged)
   typedef ggml_backend_buffer_t (*ggml_backend_placed_buffer_alloc_t)(ggml_backend_dev_t dev, enum ggml_backend_placed_kind kind, const struct ggml_backend_placed_run * runs, size_t n_runs);
   ```
   - The returned buffer uses the device's **normal CUDA buft and buffer interface**. `ggml_backend_cuda_buffer_context` gets an owned backing object whose destructor releases it (`cuMemUnmap` + `cuMemAddressFree`, or `munmap`) instead of calling `cudaFree`. Everything else (`is_cuda`, `supports_buft`, `set_tensor`, kernels) is unchanged.
   - egm: one `cuMemAddressReserve`, then `cuMemCreate(DEVICE | HOST_NUMA(hostNumaId))` + `cuMemMap` per run, and `cuMemSetAccess(device)`.
   - numa: `mmap`, then raw `mbind` syscalls (`<linux/mempolicy.h>`, no libnuma dependency) per run to `CU_DEVICE_ATTRIBUTE_NUMA_ID` (HBM node) or `HOST_NUMA_ID`, `MPOL_BIND | MF_STRICT | MF_MOVE`.
     - It asserts that `addr % page == 0` and `len % page == 0`.
     - It prefaults with `MADV_POPULATE_WRITE` (touch fallback), then checks placement with `move_pages`. A mismatch is an error.
3. **Hook in the loader**:
   - `ctx_key` gains `placed`. `create_tensor` sets it when offload is on and the tensor is a MUL_MAT_ID weight whose selected buft is a GPU device's default buft. A MUL_MAT_ID weight that lands anywhere else (CPU via -ngl/-ot/-cmoe, or a split buft) is an error when offload is on.
   - In `load_tensors`, after `done_getting_tensors` and before buffer creation, the placement is computed once.
   - For a `placed` context, each tensor gets its own placed buffer (`ggml_backend_tensor_alloc` at base). With `no_alloc`, the existing dummy path is used.
   - Everything else in the loop is unchanged. With the option absent, nothing changes (`placed` is always false).

### Backend decision table (gpt-oss-120b, to be confirmed by Phase 1)
| tensor | slab B | % 2 MiB | % 64 KiB | auto -> |
|---|---|---|---|---|
| ffn_gate_exps | 4,406,400 | 212,096 | 15,488 | numa (if Phase 1 says viable), else error with the reason |
| ffn_up_exps | 4,406,400 | 212,096 | 15,488 | numa |
| ffn_down_exps | 4,406,400 | 212,096 | 15,488 | numa |
- Forced `egm` on gpt-oss fails loudly, because padding the expert stride or grouping experts is out of scope for v1.
- numa rounding: `gpu-up` by default. The HBM overshoot is at most `#boundaries x page`, and with 64 KiB pages and 128 experts that is at most 128 x 64 KiB = 8 MiB per tensor.

### Mapping layout
Option 1 (one run per same-placement span). There is no expert permutation and no router change.

### Multi-GPU
Layer split only. Each layer's tensors are on one device, and each placed buffer uses that device's NUMA nodes. Selection is global across all layers. `-sm row` is an error.

### Non-goals v1
uvm, egm padding or grouping, runtime re-placement, prefetch, online profiling, fit-aware estimation, and a count collector.

### Tests
- `tests/test-moe-offload.cpp` (ctest, CPU only):
  - selection cases whose expected sets were produced with `plan_placement.py`
  - `align_runs` with 4 KiB and 64 KiB pages, gpu-up and gpu-down, a run shorter than a page, and aligned slabs
  - validation errors
- A CLI mode of that test plus `moe_offload/check_oracle.sh` compares against `plan_placement.py` on random count files.

### Design checkpoint (software-design skill)
1. Data:
   - The counts file is user-owned and read once at load by common. It becomes a typed triple list, with at most L*E = 4,608 entries for gpt-oss.
   - The placement is derived and stored only in the loader while loading. It is logged, never persisted.
   - The runs are derived per tensor and owned by the buffer context until free.
2. Types:
   - The budget is a closed enum plus a value. Policy, backend and rounding are closed enums.
   - Runs are only produced by `align_runs` (aligned by construction), and the backend re-checks alignment.
3. Owner:
   - the selection and alignment policy: the new `llama-moe-offload` module
   - the memory mechanism: ggml-cuda
   - the CLI: common
4. Interface: llama.h gains one params struct. ggml-backend.h gains two proc typedefs. ggml-cuda gains two proc names. The loader's internal API is unchanged apart from `ctx_key.placed`.
5. Direction: common -> llama -> ggml (proc address). Nothing points back.
6. Coupling: libllama does not include ggml-cuda headers; it finds the mechanism by proc name.
7. Size: `load_tensors` gains a single call into the new module plus one branch in the buffer loop.
8. Alternative considered: a new ggml buffer **type** "CUDA0_placed" chosen through `-ot`. It was rejected because a buft only sees a total size at alloc time, not per-tensor expert boundaries, and a second buft would need `supports_buft` and scheduler changes.
9. Mechanism (bug fixes): none (new feature).
10. Functional core:
    - pure: select, validate, align_runs, report
    - shell: common's JSON read, ggml-cuda's VMM/mbind calls
    - Resources are owned by the buffer context destructor, which is the single release path.

## Phase 4 - implement (done 2026-12-04, not committed)

### Changed files
| File | Change |
|---|---|
| `include/llama.h` | enums `llama_moe_offload_{budget,policy,backend,rounding}`, `struct llama_moe_offload_count`, `struct llama_moe_offload_params`, field `llama_model_params.moe_offload` |
| `ggml/include/ggml-backend.h` | `enum ggml_backend_placed_kind`, `struct ggml_backend_placed_run`, proc typedefs `ggml_backend_placed_granularity_t`, `ggml_backend_placed_buffer_alloc_t` |
| `ggml/src/ggml-cuda/placed-buffer.{cu,cuh}` (new) | egm (`cuMemAddressReserve` + `cuMemCreate(DEVICE / HOST_NUMA)` per run + `cuMemSetAccess`) and numa (`mmap` + raw `mbind` syscall per run + `MADV_POPULATE_WRITE` + `move_pages` check). Validates that runs are contiguous and aligned to the granularity (returns NULL on bad input). The destructor syncs the device, then unmaps. |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_buffer_context.placed` (owns the memory instead of `cudaFree`). Procs `ggml_backend_placed_granularity` and `ggml_backend_placed_buffer_alloc` return a buffer with the **normal CUDA buft + interface**. |
| `src/llama-moe-offload.{h,cpp}` (new) | pure core: `validate_counts`, `resolve_budget`, `select` (port of plan_placement.py), `align_runs`, `choose_backend`. Shell: `llama_moe_offload_alloc` (one placed buffer per expert tensor, logs) |
| `src/llama-model-loader.{h,cpp}` | `ctx_key.placed`, `place_expert_weights`, `placed_tensors`. In `create_tensor`, a MUL_MAT_ID weight goes to a placed context when offload is on, or throws if it is not in a GPU default buft. |
| `src/llama-model.cpp` | Sets `ml.place_expert_weights`. Calls `llama_moe_offload_alloc` once before buffer creation. The placed context branch in the buffer loop takes the per-tensor buffers. Default params added. |
| `common/{common.h,common.cpp,arg.cpp}` | 7 options and env vars. The JSON is parsed at the edge with `common_json`. Exactly one budget is required. `--fit` is turned off when offload is on. Conversion to `mparams.moe_offload`. |
| `tests/test-moe-offload.cpp` (new) + `tests/CMakeLists.txt` | CPU unit test, plus an `--oracle` mode for the plan_placement comparison |
| `moe_offload/` (new) | `plan_placement.py` (vendored oracle), `check_oracle.py`, `make_synthetic_counts.py`, `counts/SYNTHETIC_gpt-oss-120b_zipf.json` (**synthetic**: Zipf s=1, seed 0, 100k tokens x top-4 per layer, layers 0-35, 128 experts), and `gh200/` scripts |

- Default behavior: without `--moe-offload-counts`, `place_expert_weights` is false and `ctx_key.placed` is always false, so the code path is unchanged.
- Known limitations (v1):
  - `memory_breakdown()` and the "model buffer size" log count placed buffers fully as the CUDA buffer type, including their host part. Use the `MoE offload: placed expert buffers: X GiB device, Y GiB host` line instead.
  - `llama-bench` has its own argument parser and gets no options, so use `llama-batched-bench`.
  - A speculative draft model inherits the offload options from the copied `common_params`, so a MoE draft model would get the same counts and fail validation.

### Local results (x86 login host, CPU-only build + compile check of the CUDA files with nvcc 12.8 for sm_90)
- libllama, llama-common, llama-cli and llama-completion build with **no warnings**. `placed-buffer.cu` and `ggml-cuda.cu` compile with nvcc 12.8 for sm_90, and both the egm and numa paths are compiled in (checked with `nm`).
- `test-moe-offload`: **24 tests, 76,711 assertions, 0 failures**:
  - selection hand cases (ties, missing experts, per-layer, GiB, clamping)
  - validation errors
  - backend choice
  - align_runs with gpt-oss slabs at 4 KiB and 64 KiB pages, both rounding rules, a run shorter than a page, aligned slabs, and 300 random patterns checked for invariants
- `check_oracle.py`: **300/300 random cases match plan_placement.py**. The cases cover all budget types and both policies, with frequent ties.
- Regression check (offload off): `test-llama-archs` **all 162 tests passed** (builds every architecture through the modified `create_tensor` and buffer loop), and `test-batch-alloc` passed.
- CLI error paths were checked by hand: a budget without counts, counts without a budget, two budgets, a non-integer expert key, a negative count, a non-object root, a missing file and `--moe-offload-backend uvm`. All are rejected with a message naming the problem.
- Expected placement on the synthetic counts (plan_placement.py, expert_bytes 13,219,200):

| budget | GPU experts | GPU GiB | host GiB | weighted hit rate |
|---|---|---|---|---|
| 16 GiB | 1299 | 15.99 | 40.74 | 0.769 |
| 28 GiB | 2274 | 28.00 | 28.74 | 0.871 |
| 40 GiB | 3249 | 40.00 | 16.73 | 0.936 |

## Phase 5 - verify [GH200]
- Step 2 = `MODEL=... bash moe_offload/gh200/step2.sh` (`build.sh` + `unit_test.sh` + `e2e_check.sh`) -> `results/step2.txt`.
- **Run 1 (2026-12-04 22:3x-22:46):**
  - Setup: model `../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf` (63.4 GB, single file). On the GH200 the repo is at `/workspace/moeoffloadexperimenttest/llamacpp3/llama.cpp`.
  - Build OK.
  - Unit test: 24/24 pass. Oracle comparison: 300/300.
  - `test_placed_buffer`: **PASS (0 failures)**. `test-backend-ops -o MUL_MAT_ID` on CUDA0: OK.

  **Placed buffer test, all on CUDA0:**
  | case | runs / rounded boundaries | gpu-byte delta | mul_mat_id (1/32/512 tok) | misplaced before/after 200 runs | 1 token x 4 experts: normal / placed-dev / placed-host |
  |---|---|---|---|---|---|
  | numa mxfp4 2880x2880x32 gpu-up | 26 / 25 | +884,096 | bitwise equal | 0 / 0 | 1213 / 1220 / 330 GB/s |
  | numa mxfp4 gpu-down | 26 / 25 | -754,304 | bitwise equal | 0 / 0 | 1210 / 1130 / 311 GB/s |
  | numa q4_K 2048x768x64 gpu-up | 51 / 25 | +819,200 | bitwise equal | 0 / 0 | 627 / 634 / 260 GB/s |
  | egm f16 1024x1024x32 | 26 / 0 | 0 | bitwise equal | 0 / 0 | 1056 / 1063 / **86** GB/s |
  | numa f16 1024x1024x32 | 26 / 0 | 0 | bitwise equal | 0 / 0 | 1052 / 1059 / 279 GB/s |

  - **Finding 1:** HBM pages reached through numa/ATS are as fast as cudaMalloc memory.
  - **Finding 2:** host experts on **egm read at about 86 GB/s, versus about 280-330 GB/s on numa**, about 3x slower on the same shape. So `auto` should probably prefer numa even when egm is exact. This needs a decision.
  - egm with 64 KiB runs is rejected cleanly, with an error and no crash.
  - Alloc/free x20 (512 MiB device + 512 MiB host): device free returned to 96,651 MiB for both kinds, so no leak. With one numa buffer alive, cudaMemGetInfo dropped 1,024 MiB (expected about 512). To look at in step 3.
  - **e2e:**
    - All 4 offload runs (gib16, per-layer 40 gpu-down, all host, all GPU) exit 0 with text IDENTICAL to the baseline.
    - Perplexity is identical: 5.3762 +/- 0.55548 for both.
    - Decode: base 226 tok/s, off16 143 tok/s (from the completion logs).
    - The 3 error-path runs fail loudly as intended. Example: forced egm gives "expert size 4406400 B is not a multiple of the egm granularity 2097152 B ...".
    - **However, the "MoE offload:" placement lines are missing from the logs.** libllama INFO logs are hidden at the default log level, so compare_placement had nothing to read. Fix: the scripts now pass `-lv 4`.
    - The server stage hung at the warm-up HTTP request, which went through the HTTP proxy. Fix: `common.sh` now exports `no_proxy`/`NO_PROXY=localhost,127.0.0.1` (requested by the user).
- **Step 3 (`step3_e2e.sh`, 2026-12-04 22:49-22:51, `results/step3.txt`): ALL PASS**
  - **Placement = oracle:** `compare_placement.py` gives PLACEMENT_MATCH (36/36 layers) for global `--gpu-budget-gib 16` (1299 experts, hit rate 0.768760) and for `--gpu-experts-per-layer 40` (1440, 0.787486).
  - **Effective placement (logged):**
    - gib16 gpu-up: 1877 boundaries rounded per tensor kind, +58.751 MiB GPU per kind (3 kinds), 16.166 GiB device + 40.570 GiB host.
    - k40 gpu-down: 1972 boundaries, -61.504 MiB per kind, 17.549 GiB device + 39.186 GiB host.
  - **Correctness:** greedy text (96 tokens) is IDENTICAL to the baseline for gib16, k40 gpu-down, all-host (0 GPU experts) and all-GPU (4608). Perplexity (README.md, c=512, 3 chunks) is 5.3762 +/- 0.55548 for both base and gib16.
  - **Real placement after server warm-up (3 x 128-token requests), numa_maps:** bind:1 has 2837 mappings, 16.166 GiB, all on N1. bind:0 has 2840 mappings, 40.570 GiB, all on N0. **No page is on a foreign node.**
  - **HBM (nvidia-smi):** base 60,965 MiB vs gib16 19,260 MiB, a drop of 41,705 MiB = 40.73 GiB, which matches 40.57 GiB on the host (HBM NUMA-node pages are counted by nvidia-smi).
  - **Error paths:** forced egm gives "expert size 4406400 B is not a multiple of the egm granularity ...". Counts with layers 1-36 give "MoE layers of the model: [0-35], not MoE layers: [36], MoE layers without counts: [0]". `--cpu-moe` gives "expert weight blk.0.ffn_gate_exps.weight is in buffer type CPU ...". All exit with code 1.
  - **Speed, rough (llama-completion, 7-token prompt, 95 decode tokens):**
    | config | decode tok/s | prompt tok/s | load time |
    |---|---|---|---|
    | base | 225.7 | 360 | 1.1 s |
    | all-GPU placed (numa) | 215.7 | 355 | 13.7 s |
    | gib16 | 142.3 | 207 | 9.2 s |
    | k40 gpu-down | 143.7 | 210 | 9.3 s |
    | all-host | 125.1 | 164 | 7.2 s |
    - Server warm-up decode: base about 204 tok/s, gib16 about 134 tok/s.
  - **Observations:**
    1. Experts that are all on the GPU through numa pages decode 4.5% slower than with cudaMalloc, although the micro test showed equal bandwidth. The likely cause is GPU TLB reach (64 KiB system pages vs 2 MiB VMM pages) over 56 GiB.
    2. Load is slower, from mbind + populate + move_pages verification (8-13 s vs 1 s with a warm page cache).
    3. All-host is only 45% slower than base, so decode is not purely bound by expert bandwidth for this model.
- **Step 4 (`bench.sh`, 2026-12-04 22:53-22:56, `results/bench.txt`): all 8 configs exit 0.**
  llama-batched-bench, PP 512, TG 128. Hit rate = weighted GPU hit rate from the SYNTHETIC counts.
  | config | HBM peak MiB | hit rate | PP t/s B=1 | TG t/s B=1 | TG t/s B=4 | TG t/s B=16 |
  |---|---|---|---|---|---|---|
  | base (cudaMalloc) | 62,030 | - | 3339 | 224.2 | 505.1 | 796.9 |
  | all_gpu_placed (numa, all HBM) | 63,037 | 1.000 | 3346 | 219.7 | 496.2 | 627.5 |
  | off40 (40.18 GiB dev) | 45,081 | 0.936 | 3131 | 179.6 | 378.6 | 728.1 |
  | off28 (28.21 GiB dev) | 32,786 | 0.871 | 2686 | 160.4 | 314.2 | 643.6 |
  | off16 (16.17 GiB dev) | 20,469 | 0.769 | 2079 | 141.6 | 250.3 | 519.8 |
  | off0 (all host, GPU reads over C2C) | 3,911 | 0.000 | 1577 | 124.0 | 200.3 | 372.9 |
  | --n-cpu-moe 18 (CPU computes 18 layers) | 33,167 | - | 2417 | 117.8 | 257.9 | 373.1 |
  | --cpu-moe (CPU computes all experts) | 4,077 | - | 1871 | 77.5 | 160.4 | 233.4 |
  - **Same HBM, offload vs existing feature:** off28 (32.8 GB) vs `--n-cpu-moe 18` (33.2 GB): TG +36% (B=1), +22% (B=4), +73% (B=16); PP +11%.
  - **No HBM for experts:** off0 vs `--cpu-moe`: TG +60% (B=1), +25% (B=4), +60% (B=16); PP -16% (CPU-side prompt path is faster than GPU reads over C2C for PP).
  - all_gpu_placed vs base: equal at B=1 and B=4 (-2%), but -21% TG at B=16. Hypothesis: GPU TLB reach with 64 KiB system pages over 56 GiB. Not investigated.
  - Caveat: the counts are synthetic (Zipf, not measured on this model), so the selected "hot" experts are not the experts that the model really routes to most. The real HBM hit rate is about the GPU byte fraction (0.71 / 0.50 / 0.28), not the logged value. Real counts should give higher speed at the same budget.

## Phase 6 - follow-up changes (2026-12-04, after step 4, not rerun on the GH200)

- **auto prefers numa** (user decision): `llama_moe_offload_choose_backend` returns numa when the device supports it, and egm only when numa is unavailable and the slab is a multiple of the egm granularity. Reason: step 2 measured host egm reads at about 86 GB/s and host numa reads at 280-330 GB/s. No effect on gpt-oss-120b (numa before and after). Unit test and log reasons updated.
- **Draft model**: `common_base_params_to_speculative` clears `moe_offload_counts`, so a draft model does not inherit offload (the counts belong to the main model).
- Local check after the change: CPU build without warnings, test-moe-offload 0 failures.
- Comparison with the two other implementations of the same task: `moe_offload/COMPARISON.md`.
