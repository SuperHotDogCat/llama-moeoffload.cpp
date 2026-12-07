# MoE offload on GH200: plan and log

## Arguments

- target: `llama.cpp` (software name) -> shallow clone of https://github.com/ggml-org/llama.cpp
- `--interactive`: yes. The agent cannot run anything on the GH200. The user runs `moe_offload/gh200/*.sh` there and pastes `moe_offload/gh200/results/*.txt` back.
- User request: reuse the processing of the existing offload options `--load-mode`, `--lazy-mode`, `--numa`, `--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share` where possible.

## Phase 0: target

- Clone: `/home/c64088/moeoffloadexperimenttest/llamacpp5/llama.cpp`, commit `90a6562cd4bdf1b920af4e129f37ca3ef0347684` (2026-12-07, "Pin host experts when MOE cache is enabled with -lm auto (#33612)"). Shallow, single squashed commit.
- Branch: `moe-offload-gh200` (nothing committed). Repo rules (AGENTS.md): ask before commit/push/PR; commit trailer `Assisted-by:`, not `Co-authored-by:`; ASCII only in code; short comments.
- Sync to GH200: shared filesystem (same path on the GH200 node `gh1`).

## Phase 1: environment [GH200]

- Script: `moe_offload/gh200/step1.sh` (wraps the bundled `step1_env_check.sh` + build prerequisites, libnuma headers, THP, numa_balancing, UVM params). Output: `moe_offload/gh200/results/step1.txt`.
- Results (2026-12-07, host `gh1`, `results/step1.txt`):
  - 1x NVIDIA GH200 480GB, driver 620.70.10, CUDA UMD 13.5, nvcc 13.4, aarch64, Ubuntu 24.04, kernel 5.14 `+64k`.
  - `CoherentGPUMemoryMode: "numa"`: HBM is NUMA node 1 (97280 MB, no CPUs), Grace LPDDR is node 0 (489905 MB). Nodes 2-8 empty.
  - ATS: `pageableMemoryAccess=1 usesHostPageTables=1`, `hostNumaId=0`, `hostNumaVmmSupported=1`; `CU_MEM_LOCATION_TYPE_HOST_NUMA` present.
  - Page size 64 KiB. THP `[always]` (PMD huge page 512 MiB): `MADV_NOHUGEPAGE` mandatory. `numa_balancing=0`. `uvm_perf_access_counter_migration_enable=-1` (driver default): migration risk, verify after the run.
  - libnuma headers present, but not needed (raw `mbind`/`move_pages` syscalls).
- Backend decision: `numa` is viable for every tensor (NUMA mode + HBM node with memory + ATS). v1 implements only `numa`; no `--moe-offload-backend` option (see Phase 3).

## Phase 2: recon (paths relative to the commit above)

### 2.1 Expert tensors and layout
- Names: `blk.N.ffn_{gate,up,down}_exps.weight`, fused `blk.N.ffn_gate_up_exps.weight`, also `_chexps` (regex `LLM_FFN_EXPS_REGEX`, `common/common.h:1296`). Shape in ggml order `{n_ff, n_embd, n_expert}` / `{n_embd, n_ff, n_expert}`: `ne[2] = n_expert` is the slowest dim, so each expert is one contiguous slab of `nb[2]` bytes. Kernel op: `GGML_OP_MUL_MAT_ID`.
- Companion tensors: matmul scales (`*.scale` for NVFP4-like types) follow their weight's buft (`src/llama-model-loader.cpp:1295-1306`); expert biases `ffn_*_exps.bias` `{n_ff, n_expert}` are used by `ADD_ID` and get their own buft (small, stay on the GPU).

### 2.2 Layer and expert ids
- Layer id at load is `tn.bid` = absolute transformer block index (dense leading layers count, `hparams.n_layer_dense_lead`, `src/llama-hparams.h:121`). Same convention as `--n-cpu-moe` (`blk.<i>` for i < N).
- Expert id: global 0..n_expert-1 (llama.cpp has no expert parallelism; layer split puts whole layers on one GPU).
- Count-file convention: PENDING (question to the user). Proposed: absolute block index, global expert id, i.e. the same as `--n-cpu-moe` and the GGUF tensor names.

### 2.3 Allocation point and load path
- Per-layer buft lists: `make_cpu_buft_list` `src/llama-model.cpp:1358`, `make_gpu_buft_list` `:1420`, layer->device `:1957-1983` (`pimpl->dev_layer`), `create_tensor` `:2544`.
- Buft choice per tensor: `llama_model_loader::create_tensor` `src/llama-model-loader.cpp:1213-1548`, lambda `buft_for_tensor` `:1251-1448`: lazy tensors -> CPU early (`:1362`), then user overrides (`:1389-1414`, first regex match wins), then `select_weight_buft` (`:1164`, which test-allocates a 0-byte buffer and asks `supports_op`).
- One ggml context per buft (`ctx_for_buft` `:1219`). Allocation: `src/llama-model.cpp:2050-2144`; mmap wrap via `buffer_from_host_ptr` only for the CPU device; otherwise `ggml_backend_alloc_ctx_tensors_from_buft` (`:2107`); no_alloc (fit dry run) uses a 0-byte dummy (`:2101`).
- Copy-in: `load_all_data` `src/llama-model-loader.cpp:1733-2063`. A non-default buft always takes the synchronous `ggml_backend_tensor_set` path (from the mmap, or from a reused host `read_buf`); the async pinned-staging path is only used for the device default buft (`:1784-1788`). No temporary GPU buffers during load besides that.

### 2.4 Kernel path
- `ggml_cuda_mul_mat_id` `ggml/src/ggml-cuda/ggml-cuda.cu:2335+` (MMVQ / MMVF / MMQ / MMF / cuBLAS fallback) reads `src0->data` with strides; no `cudaPointerGetAttributes`, no ownership checks. MMQ reads past row ends: CUDA buffers pad quantized rows to 512 (`get_alloc_size` `:1315-1332`) and zero the padding in `init_tensor` (`:1060-1080`).
- Blocker: the scheduler only runs an op on CUDA if `ggml_backend_cuda_device_supports_buft` accepts the weight's buft (`ggml-cuda.cu:4715-4719`): today only the CUDA device buft of the same device (identity check `ggml_backend_buft_is_cuda`, `:1286`). A buft defined elsewhere makes the scheduler copy the whole weight each time (`ggml-backend.cpp:1319-1340`, `:843-865`).
- Debug-only asserts on buffer types in `graph_evaluate_and_capture` (`ggml-cuda.cu:3471-3486`) also need the new buft.
- `ggml_backend_cuda_set/get_tensor_async` assert the exact default CUDA buft (`:2999-3037`): never called on weights by the loader for a non-default buft (see 2.3).

### 2.5 Things that move weights after load
- CUDA has no extra (repack) bufts (`grep extra_bufts ggml-cuda` = none). Repack/AMX/KleidiAI exist only on the CPU device. No post-load reallocation of CUDA weights.
- `--moe-cache-mib`: copies host experts into its own device banks (not in place) - only for layers whose exps are in a host buffer (`src/llama-moe-cache.cpp:337-341`, `:828-872`).
- CUDA graphs bake pointers; the placed VA range is stable for the model's life.

### 2.6 Quantization methods that reallocate weights
- None on CUDA (see 2.5). All GGUF types use the same `mul_mat_id` kernels on the original buffer. Question for the user: not needed.

### 2.7 Existing offload features, archetype, reuse analysis
Archetype B (CPU offload exists, the CPU computes; op offload uploads for batches >= 32). Changing the execution device is easy: there is one decision point (`supports_buft` for the weight's buft), so the GPU keeps computing as soon as the expert tensor sits in a buft the CUDA device accepts.

| Existing option | What it does (code) | Reusable for GH200 offload? |
|---|---|---|
| `--cpu-moe`, `--n-cpu-moe N` (`common/arg.cpp:2746-2761`, `common/common.h:1302-1315`) | push regex overrides `blk.i.ffn_*_exps -> CPU buft`; loader honors them first (`llama-model-loader.cpp:1389`) | The *mechanism* (exps regex, loader buft selection) yes. The *options* no: they mean "CPU computes these layers' experts", per layer, and any override disables `--fit` (`common/fit.cpp:571-572`). Keep them working unchanged; they win over placement for the layers they name. |
| `--moe-cache-mib N` (`common/arg.cpp:2763`, context param `include/llama.h:409`) | per-GPU LRU cache of host experts, copies misses in; budget split over GPUs like the layers (`llama-moe-cache.cpp:896-924`) | Its *meaning* ("GPU memory in MiB for the experts kept in the CPU, split over the GPUs like the layers") is exactly the HBM budget. Candidate for the byte budget (question to the user). Its code is not reusable for zero-copy: it copies into separate banks and is created after the model (context param). |
| `--moe-cache-cpu-share F` | share of cache misses computed on the CPU | No meaning for static placement (no misses). Unaffected for host layers. |
| `--load-mode` (`common/arg.cpp:2677`; `llama-model-loader.cpp:564`, `llama-model.cpp:1873-1892`) | mmap / none / mlock / mmap+mlock / dio | Compatible as is: placed tensors are filled with synchronous `ggml_backend_tensor_set` in every mode. Reuse `mlock` modes: `mlock` the placed host pages too. With `mmap` the file pages of placed tensors stay in the page cache after the copy (reclaimable; possible RAM doubling during load on big models). |
| `--lazy-mode` (`llama-model-loader.cpp:1185-1211`) | per-layer token embeddings read on demand through mmap | Unrelated tensors; lazy tensors pick the CPU buft before any override (`:1362`). Compatible, nothing to reuse but the "own ctx key" pattern. |
| `--numa` (`ggml/src/ggml-cpu/ggml-cpu.c:646-736`, `llama-mmap.cpp:714,749`) | CPU thread affinity + disables mmap prefetch; no memory placement anywhere in the repo | Not reusable: values are CPU thread strategies; overloading them with memory placement would mix two meanings. Compatible. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (`ggml-cuda.cu:163,204-230`) | all CUDA buffers via `cudaMallocManaged` | Not per-tensor; leave alone. |
| CUDA VMM pool (`ggml-cuda.cu:671-829`), `CU_CHECK` (`common.cuh:251`) | reserve/create/map/setAccess for compute scratch | Reuse its code style and `CU_CHECK` for the `egm` backend. |

### 2.8 Features that touch memory or placement (defaults)
| Feature | Default | Behavior with a placed (partly host-backed) expert buft |
|---|---|---|
| `--fit` (`common/fit.cpp`) | on | Measures memory by buft device from a no_alloc dry run (`llama_model::memory_breakdown` `src/llama-model.cpp:2655`). A placed buft has device = CUDA, so all its bytes would count as HBM -> fit would push layers to the CPU. Must be adapted (attribute host bytes to the host). Refuses when user overrides are set: so placement must not be expressed as an override. |
| op offload (`GGML_OP_OFFLOAD_MIN_BATCH` 32) | on | Not triggered: the weight's backend is CUDA, not the CPU. |
| CUDA graphs | on | Compatible (stable pointers). |
| pipeline parallelism | on with >1 GPU | Disabled by overrides or the MoE cache (`llama-context.cpp:562-568`); placement uses neither. Compatible. |
| `--moe-cache-mib` | off | Only host-buffer layers (`is_host`); a placed buft reports `is_host = false`, so the cache never claims placed layers. |
| `pin_mapped_weights` (`llama-model.cpp:2674`) | MoE cache + `-lm auto` only | Not involved. |
| `--split-mode tensor` (meta backend) | off | Unsupported with placement: fail at startup. |
| `--split-mode row` | off | No CUDA split buft in this tree; fail at startup if combined. |
| `--no-host` | off | Unrelated. |

### 2.9 Parallelism
- Layer split across GPUs (default): each layer on one device (`dev_layer`). Each device gets its own placed buft and its own CPU NUMA node (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`). Budget split over devices like `--moe-cache-mib` does (by `tensor_split` or free memory).
- Tensor split (meta backend): unsupported in v1 (startup error). No expert parallelism in llama.cpp. GPU count of the GH200 system: PENDING (Phase 1).

### 2.10 Conventions
- src: `LLAMA_LOG_{INFO,WARN,ERROR,DEBUG}`, `throw std::runtime_error(format(...))` in the loader (code-review skill: throw, do not `GGML_ASSERT`, on file-derived values). ggml-cuda: `CUDA_CHECK`, `CU_CHECK`, `GGML_LOG_*`, `GGML_ABORT`.
- Tests: `tests/CMakeLists.txt` `llama_build_and_test`, `tests/testing.h`; internal-source tests like `test-llama-mmap.cpp` compile the needed `src/*.cpp` directly (`tests/CMakeLists.txt:380-385`). `test-llama-archs.cpp` has host-expert configs.

## Phase 3: design (DRAFT; backend choice waits for Phase 1)

### User answers (2026-12-07)
- Sync: shared filesystem (GH200 node sees the same path). Use a separate build dir per arch (`build-gh200`).
- Budget: reuse `--moe-cache-mib`. With `--moe-offload-counts`, `--moe-cache-mib N` = MiB of hottest experts kept in HBM, split over GPUs like the layers; the LRU cache is not built for placed layers. Without counts nothing changes.
- Count-file ids: absolute block index (`blk.N`), global expert id 0..n_expert-1. Every MoE layer must be present; a layer without experts or an id >= n_expert is a load error.
- Test model: PENDING (user will name it). GPU count: 1 (multi-GPU code path untested).

### Final design (after Phase 1)
- Backend: `numa` only (mmap + `MADV_NOHUGEPAGE` + `mbind(MPOL_BIND, MPOL_MF_STRICT|MPOL_MF_MOVE)` + `MADV_POPULATE_WRITE`), GPU reads via ATS. No `--moe-offload-backend` option: with one backend it would be surface without meaning. On a system without NUMA mode or ATS, offload fails at load with a message naming the missing requirement (CDMM -> `NVreg_CoherentGPUMemoryMode=numa`). `egm`/`uvm` are follow-ups if a CDMM system must be supported.
- Granularity: per-expert slab vs 64 KiB page; boundary pages rounded with `GGML_CUDA_PLACED_ROUNDING = DEVICE_UP` (named constant, `ggml/src/ggml-cuda/placed.cuh`): every selected expert fully in HBM, HBM may exceed the request by <= 1 page per GPU/CPU boundary. Logged per buffer.
- Each tensor in a placed buffer starts on its own page (`get_alignment` = page, `get_alloc_size` rounded to pages), so tensors never share a page and each tensor is bound in its `init_tensor` before any page of it is touched. One extra never-bound page after each buffer guards against kernel over-reads.
- Mapping layout: option 1 (one `mbind` per run of same-placement experts), no expert permutation, no router changes.
- Budget per device: `--moe-cache-mib` total, split among devices in proportion to the expert bytes of their placed layers (= like the layers). Global policy: greedy by count while the next expert fits, stop at the first that does not (equals `plan_placement.py` for uniform expert sizes). Per-layer: `k = budget / sum(expert bytes of one expert over the device's layers)`.
- Count-file validation at the boundary (common: JSON shape, integer keys, finite counts >= 0, non-empty layers) and against the model (llama: layer is a MoE layer, expert < n_expert, no duplicates, every MoE layer present).

| Feature (default) | With offload |
|---|---|
| `--fit` (on) | Adapted: `memory_breakdown` counts the host experts of placed buffers as host memory, so fit sees only the HBM part. Placement is not an override, so fit keeps running. Fit's own exps overrides (if the model still does not fit) win for their layers, which then become CPU layers (logged as "not placed"). |
| op offload (on) | Compatible: not triggered, the weights are on the CUDA backend. |
| CUDA graphs (on) | Compatible: stable pointers. |
| pipeline parallelism (on, >1 GPU) | Compatible: placement adds no tensor override and no MoE cache. |
| `--moe-cache-mib` / `--moe-cache-cpu-share` | Reused as the budget; with counts the LRU cache is not built (`cparams.moe_cache_size = 0`); `--moe-cache-cpu-share` warns that it has no effect. |
| `--cpu-moe`, `--n-cpu-moe`, `-ot` | Compatible: overrides win for their layers (CPU compute), those layers are validated but not placed. |
| `--load-mode` mmap/none/dio | Compatible: placed tensors are filled with synchronous `ggml_backend_tensor_set` (memcpy). |
| `--load-mode mlock`, `mmap+mlock` | Reused: placed buffers are mlocked like host buffers. |
| `--lazy-mode` | Compatible (different tensors). |
| `--numa` | Compatible (CPU threads only). |
| speculative draft model | The draft does not inherit `--moe-offload-counts` (counts are for the target model). MTP shares the target weights. |
| `--split-mode row` / `tensor` | Incompatible: load error "MoE offload: --split-mode row and tensor are not supported". |
| HIP / MUSA / non-Linux builds | Load error "device ... does not support it (needs a CUDA build on Linux)". |
| Quantization | All GGUF types: CUDA has no repacking buffer types; same `mul_mat_id` kernels on the original layout. |

Changes to default behavior: none (all code paths are gated on `moe_offload_counts != NULL`).

### Draft decisions (superseded by the final design above)
- Mechanism: new buft `CUDA<n>_Placed` inside `ggml-cuda.cu`, accepted by `ggml_backend_cuda_device_supports_buft`; one VA range per buffer, page-aligned tensors, slabs bound in `init_tensor` before any touch; `is_host = false`.
- Policy: new `src/llama-moe-placement.{h,cpp}`: count-file parser (fail loudly), pure selection (port of `plan_placement.py`), pure `mbind` page rounding (`gpu-up` named constant).
- Hook: loader `buft_for_tensor`, after user overrides, before `select_weight_buft`, exps tensors of GPU layers only. Not an override, so `--fit` stays on.
- `--fit`: `llama_model::memory_breakdown` attributes placed host bytes to the CPU.
- New options: `--moe-offload-counts PATH`, `--moe-offload-policy global|per-layer`, `--moe-offload-backend auto|numa|egm|uvm`. Budget reuses `--moe-cache-mib`.
- Unsupported (startup error): `--split-mode tensor`, `--split-mode row`.
- Changes to defaults: none.

## Phase 4: implementation (2026-12-07)

### Files
- `ggml/include/ggml-backend.h`: proc-address typedefs `ggml_backend_placement_t`, `ggml_backend_dev_placed_buffer_type_new_t`, `ggml_backend_placed_buffer_type_free_t`, `ggml_backend_placed_buffer_verify_t`, `ggml_backend_placed_live_bytes_t`.
- `ggml/src/ggml-cuda/placed.cuh`: pure `ggml_cuda_placed_ranges` (page rounding, both rules) + declarations of the mapping class.
- `ggml/src/ggml-cuda/placed.cu`: `ggml_cuda_placed_mapping` (sole owner of the mmap; `bind` = mincore check + `mbind` + `MADV_POPULATE_WRITE`; `verify` = `move_pages` over every bound page; destructor verifies again, then `munmap`), byte counters, `ggml_cuda_placed_get_nodes` (ATS, NUMA config, node memory, host node).
- `ggml/src/ggml-cuda/ggml-cuda.cu`: placed buffer type `CUDA<n>_Placed` (buffer/buft interfaces, CPU memcpy for set/get), accepted by `supports_buft`/`supports_op`/debug asserts; exported via `get_proc_address`.
- `include/llama.h`: `llama_moe_offload_policy`, `llama_moe_expert_count`, `llama_model_params::{moe_offload_counts, n_moe_offload_counts, moe_offload_size, moe_offload_policy}`.
- `src/llama-moe-placement.{h,cpp}`: pure selection (port of `plan_placement.py`) + validation + log.
- `src/llama-model-loader.{h,cpp}`: `moe_placed_bufts`; hook in `buft_for_tensor` after overrides.
- `src/llama-model.cpp`: create placed bufts per GPU, select before allocation, verify after load, `memory_breakdown` split, mlock reuse, split-mode checks; owned state in `impl` declared before `ctxs_bufs`.
- `common/{arg.cpp,common.h,common.cpp,speculative.cpp}`: `--moe-offload-counts`, `--moe-offload-policy`, count-file parser, `--moe-cache-mib` reuse, draft exclusion.
- `tests/test-moe-placement.cpp` (+ CMake): oracle comparison, devices split, validation errors, page ranges (4 KiB / 64 KiB, both rules, short runs), count file parser, and on GH200: `mul_mat_id` on a placed buffer vs CPU for F32/Q4_0/Q8_0, page check, live bytes back to 0.
- `moe_offload/moe_offload_tool.py`: `synth` (SYNTHETIC counts from a GGUF header, no numpy) and `check` (logged placement vs port vs `plan_placement.py`).
- `moe_offload/gh200/step2.sh` (build + unit test + compute-sanitizer + regression), `step3.sh` (end to end).

### Local results (x86, CPU-only build `build-x86`, no CUDA)
- Build of `llama`, `llama-common`, `llama-completion`, tests: clean, no warnings.
- `test-moe-placement`: 6 tests, 80 assertions, 0 failures, GPU part skipped (no CUDA).
- `test-arg-parser`: pass. `test-llama-archs -a '^(qwen3moe|deepseek2|gpt-oss|llama)$'` on CPU: all 5 pass (default path unchanged).
- CLI on a tiny generated qwen3moe GGUF: with counts, all layers on CPU -> "no layer is on a GPU" warning, layers logged "not placed", generation OK; bad layer id / expert id -> load error naming it, exit 1; counts without `--moe-cache-mib` -> argument error.
- `moe_offload_tool.py check` vs `plan_placement.py` on the small synthetic counts: same; a one-expert mismatch is detected (exit 1).
- NOT compiled here: `placed.cu` and the `ggml-cuda.cu` changes (no nvcc on this machine) -> round trip 2.

## Phase 5: verification [GH200]

### Round trip 2 (2026-12-07 12:41, `results/step2.txt`, commit 90a6562 + working tree)
- The GH200 container sees `/home/c64088` as `/workspace`.
- CUDA build (`build-gh200`, sm_90, CUDA 13.4): OK in 1m48s, no errors or warnings in the grep.
- `test-moe-placement`: 6 tests, 118 assertions, 0 failures, nothing skipped. `placed_mul_mat_id` passed for F32/Q4_0/Q8_0 x n_tokens 1/7/64. This covers MMVQ, MMQ and MMF paths reading a placed buffer in place: 13 experts, with experts 0,3,6,9,12 in HBM.
  - `CUDA0_Placed`: HBM = NUMA node 1, host = node 0, 64 KiB page.
  - Every buffer reports "0 misplaced pages", both after load and before unmap (after compute).
  - 8 unaligned boundaries rounded up per tensor: +0.26 to +0.29 MiB of HBM over the request.
  - The live-bytes counter returns to 0 after every free ("0.00 MiB still mapped"), and the test asserts it.
- `compute-sanitizer`: not in PATH; retried from `/usr/local/cuda/bin` in step3.
- Regression on CUDA (default path):
  - `test-backend-ops -o MUL_MAT_ID -b CUDA0`: OK.
  - `test-llama-archs` (llama, qwen3moe, deepseek2, gpt-oss, including the Host experts and MoE cache configs): 16/16 passed.

### Round trip 3: planned
- Model: `gpt-oss-120b-MXFP4.gguf` (59 GiB, 36 MoE layers x 128 experts, fits in HBM so a baseline exists).
- Counts: SYNTHETIC (Zipf-like, `moe_offload_tool.py synth`). No real routing counts were found on the filesystem.

### Round trip 3, attempt 1 (2026-12-07 12:46, `results/step3.txt`): script failure, no offload data
- `step3.sh` called `build-gh200/bin/llama-completion`, which `step2.sh` had not built. The probe produced no placement log, so the budget became 0, and both offload runs stopped at the argument check (`--moe-offload-counts needs --moe-cache-mib`). This is the intended error behaviour.
- The script did not stop. `cmp` on empty generation files then printed "equal", which is meaningless.
- Fixed: step3 now builds its binaries, exits if the probe yields no placement summary, and reports empty generations. The numastat peak parser now prints 0 instead of empty.
- Valid data from this attempt (baseline, default launch, `--fit` on):
  - gpt-oss-120b MXFP4 fully on CUDA0 (59851.68 MiB model buffer, `CPU_Mapped` 586.82 MiB).
  - PPL = 6.6767 +/- 0.27868 on the docs text, `-c 512 --chunks 16`.
  - Peak `nvidia-smi` 61020 MiB.

### Round trip 3, attempt 2 (2026-12-07 12:48, `results/step3.txt`): PASS
Model gpt-oss-120b MXFP4: 36 MoE layers x 128 experts, 58092 MiB of experts, slab not a 64 KiB multiple. Counts SYNTHETIC. Default settings plus the offload options only; `--fit` ran and fit with no changes.

| | baseline (no offload) | offload 14523 MiB (25%) | offload 34855 MiB (60%) |
|---|---|---|---|
| experts in HBM (requested) | all | 1151 (14510.44 MiB) | 2764 (34845.23 MiB) |
| HBM effective (placed buffer) | - | 14674.50 MiB (+164.06 MiB, 5145 boundaries rounded up) | 35055.38 MiB (+210.15 MiB, 6552 boundaries) |
| host experts (node 0) | - | 43422.75 MiB | 23041.88 MiB |
| process pages on node 1 (numastat peak) | 0 | 14674.6 MiB | 35055.4 MiB |
| peak nvidia-smi memory.used | 61022 MiB | 17595 MiB | 37983 MiB |
| misplaced pages after load / after run | - | 0 / 0 of 929556 | 0 / 0 of 929556 |
| placement vs plan_placement.py | - | 0 mismatches (36 layers) | 0 mismatches |
| PPL (docs text, c=512, 16 chunks) | 6.6767 +/- 0.27868 | 6.6767 +/- 0.27868 | 6.6767 +/- 0.27868 |
| greedy 64 tokens | reference | identical | identical |
| decode, 1 sequence (llama-completion) | 229.9 t/s | 143.8 t/s | 168.5 t/s |

- Rounding overshoot is within the bound (boundaries x 64 KiB = 321.6 / 409.5 MiB).
- numastat node-1 bytes equal the effective HBM bytes of the placed buffer (to the 0.1 MiB numastat resolution). `nvidia-smi` counts node-1 pages: 17595 = 14674 placed + 1759 dense CUDA0 + KV/compute.
- Load-time peak HBM equals the steady state: the placed pages are bound before they are written, with no full-size GPU staging.
- The synthetic hit rates (0.7952 / 0.9276) are predictions from random counts. They do not describe the real routing, so the decode numbers above are not representative: round trip 4 uses real counts.
- Load takes longer with offload (~9.8 s vs ~1.3 s with a warm page cache): memcpy from the mmap into the placed pages plus populate. With `-lm mmap` (default) the file pages also stay in the page cache (node0 peak 104 GB = 59 GB file + 43 GB host experts); `-lm none` avoids keeping the file mapped.
- `compute-sanitizer` is not installed on gh1 (not in PATH or /usr/local/cuda/bin).
- Cosmetic: the debug line "tensor ... cannot be used with preferred buffer type CUDA0, using CUDA0_Placed instead" is the loader's generic "tensor moved" message.

### Round trip 4: planned (`step4.sh`)
- Real counts: reuse the existing MoE cache trace (`LLAMA_MOE_CACHE_TRACE`, `--cpu-moe --moe-cache-mib 4096 -ub 32`) on calibration text (tools/examples READMEs); `moe_offload_tool.py trace2counts`.
- Held-out hit rate: trace the evaluation text (docs) the same way; `hitrate` scores the placement from calibration counts on it.
- Correctness and placement again with real counts; benchmark (`llama-batched-bench`, pp512/tg128, 1/8/32 sequences): baseline, offload 25%/60% real, offload 25% synthetic, existing `--cpu-moe`, `--n-cpu-moe 27`, `--cpu-moe --moe-cache-mib 14523`.

### Round trip 4 (2026-12-07 12:52, `results/step4.txt`): PASS
Real counts from the existing MoE cache trace (`--cpu-moe --moe-cache-mib 4096 -ub 32`, 32 x 512 tokens):
- Calibration text: tools/examples READMEs. Held-out text: docs.
- 2.33 M expert selections per text. The two count files differ; mean top-32 overlap per layer is 0.766.
- Routing is skewed: in layer 10, the top 32 of 128 experts carry 78.4% of selections.

| placement | predicted hit rate (calib) | held-out hit rate (eval) | PPL | misplaced pages | vs plan_placement.py |
|---|---|---|---|---|---|
| real counts, 14523 MiB (25%) | 0.7769 | 0.6719 | 6.6767 | 0 (load and after run) | 0 mismatches |
| real counts, 34855 MiB (60%) | 0.9682 | 0.9209 | 6.6767 | 0 | 0 mismatches |
| synthetic counts, 14523 MiB | (0.7952, meaningless) | 0.2470 | - | - | - |

Benchmark, `llama-batched-bench -npp 512 -ntg 128 -npl 1,8,32 -c 20480`, default settings plus the listed options:

| config | peak HBM (MiB) | PP t/s B=1 / 8 / 32 | TG t/s B=1 / 8 / 32 |
|---|---|---|---|
| a. baseline, all on GPU | 62753 | 3344 / 4389 / 4422 | 229.2 / 623.1 / 1162.1 |
| b. offload 25%, real counts | 19292 | 2507 / 3064 / 3083 | **165.6** / 403.1 / **842.6** |
| c. offload 60%, real counts | 39658 | 3183 / 4075 / 4129 | 196.3 / 525.3 / 1071.8 |
| d. offload 25%, synthetic counts | 19293 | 2015 / 2361 / 2374 | 142.4 / 322.1 / 670.8 |
| e. existing `--cpu-moe` | 4711 | 1871 / 2236 / 2230 | 77.3 / 196.4 / 393.1 |
| f. existing `--n-cpu-moe 27` | 19258 | 2163 / 2517 / 2535 | 93.2 / 237.6 / 463.9 |
| g. existing `--cpu-moe --moe-cache-mib 14523` | 19236 | 1907 / 2226 / 2273 | 80.3 / 404.0 / 468.6 |

- At the same ~19.3 GB HBM, offload with real counts (b) decodes faster than the best existing mode at the same budget: 1.78x `--n-cpu-moe 27` at 1 sequence, and 1.80x the MoE cache at 32 sequences. At 8 sequences it ties the MoE cache (403 vs 404 t/s). Prefill is 1.16-1.22x the best existing mode.
- Counts matter: real (b) vs synthetic (d) is +16% at 1 sequence and +26% at 32 sequences decode, for the same memory.
- 60% budget (c) reaches 86% of the all-GPU decode speed at 1 sequence with 23 GB less HBM.
