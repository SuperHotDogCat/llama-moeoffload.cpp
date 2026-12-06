# MoE offload on GH200 for llama.cpp: plan and log

## Arguments

- target: `llama.cpp` (software name, cloned from https://github.com/ggml-org/llama.cpp)
- `--interactive`: on. The agent cannot reach the GH200; the user runs `moe_offload/gh200/*.sh` there and pastes `moe_offload/gh200/results/*.txt`.
- No unrecognized flags.

## Phase 0: target

- Path: `/home/c64088/moeoffloadexperimenttest/llamacpp4/llama.cpp` (shallow clone)
- Base commit: `c8abb2d842ab729f9a5fb819f6348fd0d62518ef` (2026-12-06, "metal : fix FA kv_rows extra buffer sizing for quantized KV (#33887)")
- Working branch: `moe-offload-gh200` (nothing committed)
- Repo rules (AGENTS.md): ask before commit/push; commit trailer `Assisted-by:` (no `Co-authored-by:`); ASCII only in code; short comments; large changes need user confirmation (and an upstream issue before any PR).
- Sync to GH200: **shared filesystem** (answered 2026-12-06); the GH200 sees this working tree directly, nothing needs pushing.
- Agent machine: x86_64, gcc 11.3, cmake 4.5, no CUDA. CPU-only tests run here; everything CUDA runs on the GH200.

## Phase 1: environment [GH200]

Script: `moe_offload/gh200/step1_env_check.sh` (wraps the bundled `gh200_env_check.sh` and adds `placement_probe.cu`: numa mbind mixed range read in place by a GPU kernel + `move_pages` migration check, egm DEVICE+HOST_NUMA mapping, HBM vs C2C read bandwidth).

Results: **pending** (round trip 1).

## Phase 2: recon (paths relative to the base commit)

### Expert tensors and layout
- Names: `blk.N.ffn_{gate,up,down}_exps.weight` or fused `blk.N.ffn_gate_up_exps.weight` (`src/llama-model.cpp:4222-4240`, `src/llama-arch.cpp`). ggml shape `{n_embd, n_ff, n_expert}` (down: `{n_ff, n_embd, n_expert}`): `ne[2] = n_expert` is the slowest dim, so each expert is one contiguous slab of `nb[2]` bytes.
- Companions: optional `*.scale` / `*.input_scale` (per tensor, per expert or per expert x channel; tiny) follow the weight's buft (`src/llama-model-loader.cpp:1295-1305`); `ffn_*_exps.bias` (ADD_ID), `ffn_exp_probs_b`: tiny, stay in HBM.
- `ffn_*_chexps` (grovemoe chunk experts, `src/models/grovemoe.cpp:57`) are not routed experts: excluded.
- Quantized types are stored as is; the CUDA buffer type pads the tail of quantized tensors whose `ne0 % 512 != 0` (`ggml-cuda.cu` `get_alloc_size`, TAG_ALLOC_SIZE_EXPAND); the pad belongs to the last expert.

### Layer and expert ids
- Layers: absolute transformer block index `N` in `blk.N` (dense first layers keep their index, e.g. DeepSeek `first_k_dense`). Experts: global `0..n_expert-1` (llama.cpp has no expert parallelism, so no local renumbering).
- Count-file convention: `blk.N` index, global expert id. **Confirmed by the user** (2026-12-06).

### Allocation and load path
- Per-tensor buft choice: `llama_model_loader::create_tensor` -> `buft_for_tensor` (`src/llama-model-loader.cpp:1260-1450`): user overrides (`-ot`, `-cmoe`, `-ncmoe`, `--fit`) first (`:1389`), then `select_weight_buft` over the layer's buft list (`:1164`, `:1417`). Layer device lists: `make_gpu_buft_list` / `make_cpu_buft_list` (`src/llama-model.cpp:1356-1464`), layer->device in `load_tensors` (`:1951-1974`).
- Tensors are grouped into one ggml context per buft (`ctx_map`, `src/llama-model-loader.h:150-164`); one buffer per context is allocated by `ggml_backend_alloc_ctx_tensors_from_buft` (`src/llama-model.cpp:2096`); this calls the buffer's `init_tensor` once per tensor, before any data is loaded.
- Data load: `load_all_data` (`src/llama-model-loader.cpp:1740-2030`). Async pinned-staging uploads only for the device's default buft (`:1785`); any other buft gets synchronous `ggml_backend_tensor_set` -> buffer `set_tensor` (`:1918`, `:2008`). So a new buft controls its own upload and adds no staging HBM.
- Weights not on the default buft never use `buffer_from_host_ptr` (`src/llama-model.cpp:2067`).

### Kernel path
- `ggml_mul_mat_id` (`src/llama-graph.cpp:~1992`, `build_moe_ffn` `:2590-2760`) -> CUDA MMQ / MMVQ / cuBLAS paths take `src0->data` + `nb` strides. No pointer-attribute queries in ggml-cuda (`grep cudaPointerGetAttributes`: none).
- The CUDA backend accepts only its own bufts: `ggml_backend_cuda_device_supports_buft` (`ggml/src/ggml-cuda/ggml-cuda.cu:4694`) uses `ggml_backend_buft_is_cuda` (compares `get_name`, `:1280`). A C2C-backed buft must therefore live in ggml-cuda and be accepted there.
- `libllama` reaches backend-specific functions through `ggml_backend_reg_get_proc_address` (e.g. `src/llama-model.cpp:1425`, `ggml-cuda.cu:4858`), not by linking ggml-cuda.

### Things that move weights after load
- No GPU-side repack: CUDA exposes no `ggml_backend_dev_get_extra_bufts` (`ggml-cuda.cu:4858-4885`). CPU repack bufts (AMX, KleidiAI, CPU_REPACK) apply only to CPU buffers. `cpy_tensor` / `cpy_tensor_async` on non-CUDA buffers fall back to host copies (`:1171`, `:3027`). CUDA graphs capture pointers, which stay stable.

### Quantization methods that reallocate (Ground rule 3)
- None on the GPU path: every GGUF type is uploaded as is into the buffer the loader chose. Nothing to ask; all types supported.

### Existing offload features, archetype
- `-ot`/`--override-tensor`, `-cmoe`, `-ncmoe` (`common/arg.cpp:2741-2762`): expert tensors to a CPU buft; decode computes on the CPU; op offload (default on, `GGML_OP_OFFLOAD_MIN_BATCH=32`) uploads them for large batches.
- `--moe-cache-mib`, `--moe-cache-cpu-share` (`src/llama-moe-cache.{h,cpp}`, `common/arg.cpp:2764-2782`): device cache for experts of host-resident layers.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY` (`ggml-cuda.cu:163`): all CUDA buffers managed.
- **Archetype B** (offload exists, CPU computes). Execution device follows the buft (scheduler prefers the backend that holds the weight), so changing the buft is the one decision point. But `-ot`/`-cmoe` mean "CPU buffer, CPU computes", and any user override disables `--fit` (`common/fit.cpp:571`). Decision: new GPU-computed path selected by its own options, routed in `create_tensor` without tensor overrides; the existing CPU offload is untouched.

### Features that interact with memory (Ground rule 4)
| Feature | Default | Interaction |
|---|---|---|
| `--fit` (`common/fit.cpp`) | on | measures memory per buft via `llama_get_memory_breakdown` and maps buft -> device (`:88-110`); would count all placed bytes as HBM |
| `-ot`/`-cmoe`/`-ncmoe` | off | override wins over any default buft choice |
| `--moe-cache-mib` | off (0) | acts only on host-buffer expert layers |
| op offload | on | only for weights in host buffers |
| load mode mmap / none / direct-io, `--mlock` | auto (mmap) | synchronous upload into a non-default buft |
| lazy read | auto | only arch-marked PLE/engram tensors |
| KV cache / context fit | via `--fit` | see `--fit` |
| CUDA graphs | on | pointers stable |
| split mode | layer (multi-GPU) | `row` uses split bufts, `tensor` uses the meta backend |
| draft model / MTP | off | draft has its own params; MTP shares the model |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | off | affects default CUDA buffers only |

### Parallelism (Ground rule 7)
- Multi-GPU in one process: split mode `layer` (each layer on one device), `row`, `tensor`. No EP; no multi-process ranks except RPC devices.

### Conventions (Ground rules 5, 6)
- Errors: `CUDA_CHECK`, `CU_CHECK` (`ggml/src/ggml-cuda/common.cuh:221,257`), `GGML_ASSERT`/`GGML_ABORT`; libllama throws `std::runtime_error` during load. Logging: `GGML_LOG_*` in ggml, `LLAMA_LOG_*` in libllama.
- Tests: `tests/` with `llama_build_and_test`; internal src units are compiled into the test directly (`tests/CMakeLists.txt:381`, `test-llama-mmap`).
- ggml-cuda sources are globbed (`ggml/src/ggml-cuda/CMakeLists.txt:118`); driver API already linked for VMM (`:180`).

## Phase 3: design (confirmed 2026-12-06)

### Integration path
A new **placed buffer type** in ggml-cuda, one per CUDA device, that the CUDA backend accepts like its own. Its buffers are one VA range; each tensor's byte ranges are backed by HBM or by the device's nearest CPU NUMA node, as libllama registers them before allocation. libllama routes routed-expert weights of GPU-assigned layers to it in `create_tensor` and computes the placement from the counts. Kernels, graph code and the scheduler are unchanged; the experts are computed on the GPU in place.

Layers (functional core in libllama, mechanism in ggml-cuda):
1. `common/` parses the JSON count file (nlohmann json already there) into `{layer, expert, count}` entries and the options into `llama_model_params`.
2. `src/llama-moe-offload.{h,cpp}` (new, pure, CPU-testable): validate counts against the model, select the GPU experts (port of `plan_placement.py`), turn a per-expert mask into granularity-aligned byte ranges with the rounding rule, compute the summary (GiB, weighted hit rate, rounding deviation).
3. `src/llama-model.cpp` (shell): create the placed buft per device, route expert tensors, after tensor creation compute and register placement, log it, report memory split for `--fit`.
4. `ggml/src/ggml-cuda/placed-buffer.{cu,cuh}` (new): buft/buffer implementation for `numa` and `egm`; validates and applies ranges in `init_tensor`; owns all mappings; byte counters. `ggml-cuda.cu`: accept the buft in `supports_buft`, export it in `get_proc_address`.

### Options (new; reuse not possible because `-ot`/`-cmoe` mean CPU compute and disable `--fit`)
| CLI (env `LLAMA_ARG_...`) | Type / default | Meaning |
|---|---|---|
| `--moe-offload-counts PATH` | path, unset | JSON `{layer: {expert: count}}`; layer = `blk.N` index, expert = global id. Presence enables offload |
| `--moe-offload-gpu-experts N` | int | (layer, expert) pairs kept in HBM, per GPU |
| `--moe-offload-gpu-experts-per-layer K` | int | K per layer (implies per-layer policy) |
| `--moe-offload-gpu-budget-gib X` | float | HBM bytes for experts per GPU, from the real per-expert size of each layer |
| `--moe-offload-policy global\|per-layer` | global | as `plan_placement.py` |
| `--moe-offload-backend auto\|numa\|egm` | auto | auto: numa if the device memory is a NUMA node and ATS is on, else egm |
| `--moe-offload-rounding gpu-up\|gpu-down` | gpu-up | owner of a granularity unit that straddles a GPU/CPU boundary (page for numa, 2 MiB for egm) |

Exactly one budget option is required with `--moe-offload-counts`; a budget option without counts is an error.
Public API: `struct llama_moe_offload_params` (entries, budget kind + value, policy, backend, rounding) in `include/llama.h`, referenced by a new `llama_model_params::moe_offload` pointer (NULL = off, default) [EXPERIMENTAL].

### Placement selection
- Per GPU device, over the MoE layers assigned to it (single GPU: identical to `plan_placement.py`). Missing experts count 0; tie-break count desc, layer asc, expert asc.
- Byte budget: per-expert size of a layer = sum over its expert weight tensors of `nb[2]` (stored type). If all layers have the same size this equals `N = budget // expert_bytes`; with mixed per-layer quant types the pairs are taken in rank order while they fit, stopping at the first that does not (keeps the top-N prefix semantics).
- Layers not on a GPU (`-ngl`, `--fit`) or whose experts a user/fit override moved: placement ignored for them, logged.
- Validation (load fails, message names the offender): layer id that is not a MoE layer of this model, expert id >= n_expert, negative/non-numeric count, duplicate key, empty file.

### Backend choice and granularity
- `numa`: needs `CU_DEVICE_ATTRIBUTE_NUMA_CONFIG == NUMA_NODE` (driver NUMA mode, HBM node with memory) and ATS (`pageableMemoryAccess=1`, `usesHostPageTables=1`). Buffer = `mmap` anonymous; whole range first `mbind` to the host node; `init_tensor` `mbind`s each tensor's GPU ranges to the GPU node. Granularity = buft alignment = `sysconf(_SC_PAGESIZE)`; `set_tensor`/`get_tensor` are CPU `memcpy` (first touch under the policy).
- `egm`: `cuMemAddressReserve`; `init_tensor` maps each range with `cuMemCreate` DEVICE or HOST_NUMA; `cuMemSetAccess` for the device. Granularity = max MINIMUM granularity of both props (2 MiB expected) = buft alignment; uploads via `cudaMemcpy`.
- Expert placement is per granularity unit: boundaries not on a unit edge are rounded by `--moe-offload-rounding` in one pure function (`references/backends.md` section 3 algorithm), asserts aligned, contiguous, full cover. For egm with slabs not multiple of 2 MiB this is grouping; the effective placement and the GPU-byte deviation are logged per tensor. No stride padding (would change `nb[2]` the kernels and loader rely on).
- `uvm`: not built in v1 unless the user wants it (Phase 1 decides if any is needed).
- Backend is chosen per device (all tensors of a device share one buft); the per-tensor log gives slab size vs granularity and the deviation.

### Mapping layout
Option 1 (runs of same-placement experts, no expert permutation, router untouched).

### Memory accounting and `--fit`
`llama_model::memory_breakdown` reports the placed buft's HBM bytes under the placed buft (device) and its host bytes under the CPU buft (host row). `--fit` then counts only HBM bytes against the GPU and keeps working without any extra flag. If even then the model does not fit, `--fit` adds its usual CPU overrides for some layers' experts; those layers fall back to CPU-computed experts and the placement log says so.

### Feature compatibility
| Feature | Status |
|---|---|
| `--fit` | adapted (memory split above) |
| `-ot`/`-cmoe`/`-ncmoe` | compatible: an override wins for the tensors it matches, logged per layer |
| `--moe-cache-mib` | compatible: caches only host-buffer layers |
| op offload | compatible (placed buft is not host) |
| mmap / none / direct-io, `--mlock` | compatible (placed pages are not mlocked) |
| `--check-tensors` | compatible (`get_tensor` works) |
| CUDA graphs, flash attention | compatible |
| split mode `layer`, multi-GPU | supported: each device its own buft, own host NUMA node, own budget |
| split mode `row`, `tensor` | startup error: "--moe-offload-* supports --split-mode none/layer" |
| MoE layer on a non-CUDA device (RPC, Vulkan, ...) | startup error naming the device |
| draft model | not offloaded (main model only); MTP shares the main model |
| non-Linux, HIP, MUSA, CUDA < 12.2 | startup error: placed buffer type unavailable |

No change to default behavior: with `moe_offload == NULL` no code path changes.

### Errors and leak accounting
- ggml-cuda: `CUDA_CHECK`/`CU_CHECK` for CUDA calls; `mmap`/`mbind`/`munmap` checked with messages naming call, addr, len, node, errno text (EINVAL alignment / ENOMEM / EPERM / EIO reported distinctly). `GGML_ASSERT` for range invariants.
- One owner: the buffer context owns its mapping (RAII), freed only in `free_buffer`; bufts are owned by `llama_model` and destroyed after its buffers. Global per-backend counters (mapped / released bytes, live) logged at buffer free; a debug assert checks live == 0 when the last placed buffer is freed.

### Non-goals (v1)
Runtime re-placement, prefetching to HBM, online profiling, `uvm`, expert-stride padding, offload of the draft model.

### Questions for the user
1. Count-file numbering: **`blk.N` index + global expert id, confirmed**. Model / real count file for step3: pending.
2. Sync to GH200: **shared filesystem**.
3. Backends: **numa + egm** (answered 2026-12-06). No uvm.
4. Budget per GPU, greedy-by-bytes for mixed per-layer sizes: **OK** (answered).
5. Upstream or fork: **fork experiment** (answered). No upstream issue/PR planned; AGENTS.md commit rules still followed if asked to commit.

### Deviations from the skill defaults (and why)
- Backend is chosen per device, not per tensor (one placed buft per device). The per-tensor log reports slab size vs granularity and the rounding deviation. Per-tensor egm/numa mixing would need several bufts per device for no gain on GH200.
- egm misaligned slabs: rounding (= grouping at 2 MiB) with the same `--moe-offload-rounding` rule, no stride padding (ggml kernels and the loader assume `nb[2] = ne0*ne1*type size`).
- The option is `--moe-offload-rounding` (applies to numa pages and egm chunks), not `--moe-offload-numa-rounding`.
- Layers absent from the count file are treated as all-zero layers (the oracle only knows the layers in the file); identical when the file lists every MoE layer.

## Phase 4: implementation (2026-12-06)

| File | Change |
|---|---|
| `ggml/include/ggml-backend.h` | `enum ggml_backend_placed_kind`, `struct ggml_backend_placed_range`, proc typedefs `ggml_backend_placed_buffer_type_{new,free,set_ranges}_t` |
| `ggml/src/ggml-cuda/placed-buffer.{cu,cuh}` (new) | placed buft/buffer: `numa_region` (mmap + mbind, CPU memcpy) and `egm_region` (cuMem VMM per range); kind choice + reasons; range validation in `init_tensor`; quantized tail padding zeroed like CUDA; global byte counters, assert 0 live at the last free, "all placed buffers released" log |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `supports_buft` accepts the placed buft of the device; `supports_op` device check; debug asserts in graph compute; 3 proc addresses |
| `include/llama.h` | `llama_moe_offload_{budget,policy,rounding}`, `llama_moe_offload_count`, `llama_moe_offload_params`, `llama_model_params::moe_offload` (NULL default) |
| `src/llama-moe-offload.{h,cpp}` (new) | pure core: `parse_counts`, `select` (oracle port, per device), `ranges` (rounding), `device_bytes` |
| `src/llama-model.{h,cpp}` | `load_moe_offload_bufts` (per GPU device), routing in `create_tensor`, `load_moe_offload_placement` (select, set ranges, per-tensor DEBUG + per-buft/per-layer INFO log, host bytes), `memory_breakdown` moves host bytes to the CPU buft |
| `common/{arg,common,common.h,speculative}.cpp` | 7 options + env vars, JSON parser, combination checks, `mparams.moe_offload`, draft model cleared |
| `tests/test-moe-offload.cpp` + `tests/test-moe-offload-cases.inc` | CPU test: 10 oracle cases (generated by `moe_offload/gen_test_cases.py` from `plan_placement.py`), per-device independence, parse errors, 8192 range configs vs a granule reference (any/all rule), page 4 KiB and 64 KiB |
| `tests/test-placed-buffer.cpp` | GPU test (skips without placed bufts): numa/egm, CPU write/read, `mul_mat_id` GPU vs CPU, page nodes via move_pages, reported free memory, 20x alloc/free leak loop |
| `moe_offload/` | `plan_placement.py` (oracle copy), `gen_test_cases.py`, `make_synthetic_counts.py` (numpy-free GGUF reader), `compare_placement.py`, `gh200/step{1..4}*.sh`, `gh200/placement_probe.cu` |

Default behavior: `moe_offload == NULL` -> no code path changes (all new code is behind `params.moe_offload`, the new proc addresses and the placed buft checks only match placed bufts).

## Phase 5: verification

### Agent machine (x86_64, CPU build, GGML_NATIVE=OFF: the local assembler lacks AVX-VNNI)
- `test-moe-offload`: 13 tests, 108 assertions, 0 failures. Mutation check (rounding direction swapped) -> range test fails, as it must.
- Full build (llama, common, tools, tests): no warnings in changed files. Existing tests: all pass except `test-tokenizers-ggml-vocabs` (vocab files absent in the shallow clone) and the two python tests (numpy broken on this host): environmental, unrelated.
- CPU smoke test with `tests/test-models-fp8/llama-moe.gguf`: valid counts -> placement skipped with a warning per CPU layer, output byte-identical to the baseline; bad layer / expert / key / negative count, missing budget, two budgets, budget without counts -> clear errors.
- `step3_e2e.sh` and `step4_bench.sh` dry-run on CPU: oracle, generation, comparison, server start/serve/numa_maps/shutdown work (nvidia-smi parts need the GH200). curl uses `--noproxy '*'` (proxy on this host intercepted 127.0.0.1).
- Not verifiable here: everything CUDA (placed-buffer.cu has not been compiled yet).

### GH200
Round trip 1 (step1, 2026-12-06, host gh1, `results/step1.txt`):
- 1x GH200 480GB, driver 620.70.10, CUDA toolkit 13.4, kernel 5.14 aarch64 with 64 KiB pages, THP=always, numa_balancing=0.
- Driver mode **NUMA** (`CoherentGPUMemoryMode: "numa"`), so HBM is NUMA node 1 (97280 MB, no CPUs). Grace LPDDR5X is node 0. ATS=1, pageableMemoryAccess=1, hostNumaId=0, hostNumaVmmSupported=1.
- Probe, numa backend: GPU in-place read PASS. Page nodes unchanged after 50 GPU reads, so **no migration**. GPU read bandwidth: 2196 GB/s from node 1 (mbind), 2194 GB/s from cudaMalloc, **385 GB/s from node 0** (over C2C, about 5.7x slower than HBM).
- Probe, egm backend: granularity 2 MiB for both device and host_numa. Mixed DEVICE + HOST_NUMA read PASS. Chunk location types are as requested.
- Verdict: both backends are viable. `auto` picks numa, at 64 KiB granularity.

Round trip 2 (step2, `results/step2*.txt|log`):
- CUDA build: rc 0, 3m42s, **0 warnings** (sm arch default, CUDA 13.4, GCC 13.3).
- `test-moe-offload`: 13 tests, 108 assertions, 0 failures.
- `test-placed-buffer -v`: numa PASS (7 assertions), egm PASS (5 assertions).
  - mul_mat_id GPU vs CPU max rel error 2e-6 for both kinds.
  - numa: device ranges are all on node 1 and host ranges on node 0 (checked with move_pages).
  - Reported device free memory drops by 0.75 MiB for a 0.69 MiB device part (numa, which rounds up to 64 KiB pages) and by 2.00 MiB for egm. So **`cudaMemGetInfo` counts numa HBM pages**, and `--fit` and KV sizing see the real HBM use.
  - 20x alloc/free: device free memory and RSS are unchanged. Every free logs "all placed buffers released, 0 bytes live".
- compute-sanitizer: not installed on the node, so it was skipped. The byte counters plus the alloc/free loop cover leak detection.
- `test-backend-ops -o MUL_MAT_ID -b CUDA0`: OK (the existing path is unchanged).
- Open: the end-to-end run with a real model (step3) and the benchmark (step4).

Round trip 3 (step3, `results/step3.txt`; gpt-oss-120b MXFP4 with SYNTHETIC counts, `--moe-offload-gpu-experts 1152` = 25%, default backend auto):
- Model: 36 MoE layers x 128 experts, 13219200 bytes per expert (gate + up + down), 108 expert tensors. **No** expert slab is a multiple of the 64 KiB page. Rounding gpu-up rounded all 5289 boundaries, adding +0.162 GiB on the device.
- Backend auto chose `CUDA0_numa`.
- Placement: `compare_placement.py` reports 36/36 layers equal to `plan_placement.py`. Weighted hit rate 0.7954, equal to the oracle.
- Greedy output with offload is **byte-identical** to the baseline (everything on the GPU). Both runs exit with rc 0.
- Decode with 25% of the experts in HBM: 142 t/s, versus 226 t/s for the baseline. Prompt (10 tokens): 192 t/s, versus 264 t/s. This is a single short run, not a benchmark.
- llama-server with only the offload options and otherwise default settings (`--fit` on, n_ctx 131072, 4 slots): starts, `/health` ok, three identical completions, exit rc 0, "all placed buffers released, 0 bytes live".
- `--fit` sees the split. It projected 21314 MiB of device memory (model 16448 = CUDA0 1759 + the device part of the experts; context 4644; compute 221), versus 65030 MiB without offload. Without the memory_breakdown change it would have counted all 58 GiB of placed buffers as device memory.
- HBM: nvidia-smi read 22457 MiB used **before** the server loaded anything, and 44222 MiB at the peak, so the server itself used 21765 MiB, consistent with the projection. The free memory at fit time (74823 MiB) was the same in the baseline run (74970 MiB), so something outside llama.cpp held about 22 GB of HBM during step3. In step2 the GPU was nearly empty (96751 MiB free). The cause is unknown: another process, or page cache / anonymous memory on NUMA node 1. Step3b records it.
- NUMA residency after load: node 1 has 14.22 GiB (numastat 14558 MiB) and node 0 has 43.80 GiB. It was unchanged after warm-up (node 1 14559 MiB, the +1.3 MiB is heap), so **placement holds** and nothing migrates.
- Gap: the placement log puts the device ranges at 14.343 GiB (14687 MiB), but node 1 holds 14558 MiB of the process: about 129 MiB (0.9%) less. The cause is unknown. Pages that were never touched would explain it; pages on the wrong node would not, since step2 checked the bound nodes page by page. Step3b runs `move_pages` over every placed range at exit (new env `GGML_CUDA_PLACED_VERIFY=1`, numa kind, log line `verify:`).
- egm was not exercised with a real model. Step3b covers it.

Round trip 3b (step3b, `results/step3b.txt`):
- The 22 GB of HBM in use before startup was a **leftover llama-server** (PID 307879, probably from an interrupted earlier step3 run). It held 7216 MiB of cudaMalloc plus 14558 MiB of anonymous pages on node 1 (its placed experts). Node 1 FilePages = 0, so it was not page cache. Fixes:
  - `gpu_idle_guard.sh`: step3, step3c and step4 stop when any process holds GPU memory (`FORCE=1` overrides);
  - step3 kills its server and HBM sampler on EXIT.
- numa residency (`GGML_CUDA_PLACED_VERIFY=1`, verified at exit after 128 generated tokens): device ranges have 14558.06 MiB on node 1, **131.44 MiB on another node**, 0 not present. Host ranges have 43407.75 MiB on node 0, 0 elsewhere. So 0.9% of the device bytes are on the host node: they were placed and later moved, not left untouched.
  - Hypothesis: when cudaMalloc later needs HBM (KV cache 4.6 GB and compute buffers are allocated after the weights; the leftover server also held HBM), the driver compacts or reclaims node 1 and migrates movable pages to node 0, ignoring the mbind policy. The step1 probe only showed that GPU *reads* don't migrate pages.
  - Step3c tests this: a probe that fills HBM with cudaMalloc after binding pages to node 1, and llama-completion with `-c 512` vs the default context.
- numa output identical to the baseline again, 141.5 t/s decode (same as step3).
- **egm end to end**: placement 36/36 equal to the oracle, output **identical**, exit rc 0, all buffers released.
  - 2 MiB granularity adds **+5.239 GiB** of device bytes vs requested (+37%; per-tensor slabs of about 4.4 MB, every boundary rounded up to 2 MiB).
  - `--fit` projected 26828 MiB.
  - Decode **54 t/s** (numa: 141, baseline: 226) and prompt 85 t/s, despite more experts' bytes in HBM. Load is faster (2.1 s vs 4.8 s for the tensors; cudaMemcpy vs CPU page faults).
  - The cause of the slowness is unknown. Step3c measures the GPU read bandwidth of HOST_NUMA VMM memory, as one 1 GiB handle and as 2 MiB handles.

Round trip 3c (step3c, `results/step3c.txt`; GPU idle: 67 MiB used, the guard passed):
- **Reclaim hypothesis refuted.** Probe: 8 GiB bound to node 1 (fragmented in 1 MiB holes), then 74 GiB of cudaMalloc until 4.4 GiB is free. All 8192 MiB stay on node 1.
- numa residency at release: `-c 512` (KV 36 MiB) and the default context (KV 4.6 GB) both give **exactly 131.44 MiB** of device-range pages on node 0, the same as step3b. Misplacement is deterministic, independent of later cudaMalloc and of the leftover server.
- Offline simulation of the ranges (`replay_ranges.py`, same algorithm as `llama_moe_offload_ranges`) gives a device total of 14689.50 MiB, matching verify's total exactly. The 2103 misplaced 64 KiB pages do **not** match:
  - device-range start straddles: 2643;
  - device-range end straddles: 2646;
  - padding / tail pages: 18.
- A local replay (x86, 4 KiB pages, THP always, first 6 tensors, mbind + memcpy) puts every page on the bound node. So the cause is either GH200-specific (64 KiB pages, large folios, HBM node zones) or in the llama.cpp load path.
- **egm bandwidth (the reason egm is slow):** GPU read of HOST_NUMA VMM memory is **90.5 GB/s**, the same with 1 GiB or 2 MiB handles. numa host pages read via ATS reach 385 GB/s, and DEVICE VMM memory 2200 GB/s. So on this system egm's host part is about 4x slower than numa's, which explains 54 vs 141 t/s. egm stays a fallback for CDMM systems only; `auto` already prefers numa.
- Next, step3d:
  - kernel THP / mTHP settings and node 1 zones;
  - `placement_replay` (the same layout without llama.cpp or CUDA, with and without MADV_NOHUGEPAGE);
  - llama-completion with `GGML_CUDA_PLACED_VERIFY=2`: verify per tensor right after its data is written, plus samples of misplaced pages (offset, range, page index).

Round trip 3d (step3d, `results/step3d.txt`) - **root cause found: transparent huge pages**:
- Kernel 5.14.0-741 aarch64+64k, THP enabled=always, defrag=madvise, PMD THP size **512 MiB**, no mTHP sizes. Node 1 has a Movable zone.
- `placement_replay` (same 5397 ranges, mbind + memcpy, no llama.cpp): 0 misplaced, with and without MADV_NOHUGEPAGE.
- llama.cpp with verify per tensor at load: **all 131.44 MiB are in one tensor, `blk.3.ffn_down_exps.weight`**, already right after its data is written. Its device ranges have 4.31 MiB on node 1 and 131.44 MiB on node 0: 23 complete ranges misplaced, the last range (69 pages) correct.
- Mechanism:
  1. `numa_region::create` binds the whole region to the host node.
  2. `init_tensor` binds each tensor's ranges in order, then zeroes the quantized padding (MXFP4 rows of 2880 are not a multiple of 512).
  3. That padding store is the first touch in a 512 MiB-aligned block that begins in the previous tensor's last host range and extends into blk.3.ffn_down, which is still unbound and so in the same host VMA. With THP=always the kernel faults one 512 MiB huge page on node 0.
  4. The later mbind(MPOL_BIND, MOVE) of blk.3.ffn_down's device ranges returns 0 but does not migrate the huge page's subpages.
- Offline check: blk.3.ffn_down has 24 device ranges (2172 pages). The 23rd ends 474.9 MiB into the tensor and the 24th (69 pages = 4.31 MiB) starts at 512.6 MiB. A 512 MiB block that starts just before the tensor (the padding page of the previous tensor) ends in that gap and misplaces exactly 2172 - 69 = **2103 pages = 131.44 MiB**.
- The replay did not hit it: different tensor order and mmap base alignment. The local x86 kernel (2 MiB THP) migrates in the same situation.
- Fix (`placed-buffer.cu`):
  - `madvise(MADV_NOHUGEPAGE)` on the whole numa region before any bind or touch (cost: none in practice; 512 MiB huge pages rarely fit inside a host run);
  - `place()` warns if pages of a range are already resident before it is bound (mincore), so this class of bug is visible without the env var;
  - `GGML_CUDA_PLACED_ALLOW_THP=1` (diagnostics only) skips the madvise, to show that the test catches the bug.
- Regression test `test-placed-buffer` `CUDA0.numa_thp`: two Q8_0 tensors (rows of 1056, so padding is filled) of 2.5x the PMD size. A ends in a host range longer than 2 PMD; B starts with one PMD on the device. Asserts all of B's device pages are on the node of A's device granule.
- Next: step3e (unit tests with the fix and with it disabled, then gpt-oss verify must show 0 MiB on other nodes).

Round trip 3e, run 1 (`results/step3e_run1.txt`):
- Build clean. test-moe-offload 13/13. test-placed-buffer numa, egm and numa_thp PASS.
- **gpt-oss with the fix: device ranges 14689.50 MiB on node 1, 0.00 MiB elsewhere**, host 43407.75 MiB on node 0. No "resident before placement" warning. Output identical to the baseline. Decode 142.2 t/s (unchanged: the misplaced 0.9% was too small to show).
  - Load time 9.9 s vs 11.5 s before (baseline without offload: 1.0 s; the numa load is CPU page faults plus memcpy of 57 GiB).
- **The regression test did not catch the bug**: numa_thp also PASSES with the fix disabled. It only checked B's single device range. My reading is that mbind(MOVE) migrates a whole huge page with every range that overlaps it, so the page ends on the node of the *last* overlapping bind. In gpt-oss that was a host range, pulling 23 device ranges to node 0. In the test it was B's device range, which would have moved A's tail host pages to node 1, unchecked.
- Test reworked:
  - B alternates device and host pieces of PMD/8 (like experts);
  - every page of A and B is checked against the node of its range;
  - the process's AnonHugePages is printed, to show whether a huge page formed at all.
  - Re-run step3e.

Round trip 3e, run 2 (`results/step3e.txt`, 22:44):
- Fix on: numa_thp PASS. 23 ranges, 40962 pages, 0 on the wrong node, process AnonHugePages 0 kB.
- **Fix disabled (`GGML_CUDA_PLACED_ALLOW_THP=1`): numa_thp FAILS**, with 6143 pages on the wrong node and AnonHugePages 1048576 kB (two 512 MiB huge pages). The regression test now catches the bug.
- gpt-oss: device ranges 14689.50 MiB on node 1, 0 elsewhere. Output identical to the baseline. Decode 142.2 t/s. Load 6.9 s (run-to-run variation: 9.9 s in run 1, depending on page cache).
- numa placement is now exact. Phase 5 correctness checks are complete: placement = oracle, output identical (numa and egm), server with default settings, release, no migration, no leaks. Next: step4 benchmark.

Round trip 4 (step4, `results/step4.txt`, `results/bench_*`): llama-batched-bench, gpt-oss-120b MXFP4, pp 512 / tg 128, B = 1, 4, 16 parallel sequences, `-c 16384`, otherwise default settings (`--fit` on), GPU idle. Offload uses the SYNTHETIC counts with `--moe-offload-gpu-budget-gib` 10 / 20 / 40, backend auto (numa).

| config | experts in HBM | peak HBM MiB | PP t/s B=1 / 4 / 16 | TG t/s B=1 / 4 / 16 |
|---|---|---|---|---|
| baseline (everything on the GPU) | 4608 / 4608 | 62186 | 3373 / 4391 / 4420 | 224.5 / 503.9 / 797.1 |
| offload 40 GiB | 3249 (70.5%) | 45099 | 3161 / 4008 / 4047 | 182.6 / 399.6 / 748.7 |
| offload 20 GiB | 1624 (35.2%) | 24620 | 2324 / 2778 / 2792 | 152.0 / 285.0 / 580.6 |
| offload 10 GiB | 812 (17.6%) | 14318 | 1896 / 2187 / 2201 | 139.5 / 242.7 / 478.8 |
| `--cpu-moe` (existing) | 0 | 4098 | 1892 / 2233 / 2255 | 77.5 / 161.6 / 240.2 |

- Relative to the baseline, TG at B=1 / B=16:
  - 40 GiB: 81% / 94%;
  - 20 GiB: 68% / 73%;
  - 10 GiB: 62% / 60%;
  - `--cpu-moe`: 35% / 30%.
- Offload with 10 GiB of experts in HBM decodes **1.8x (B=1) to 2.0x (B=16) faster than `--cpu-moe`**, for 10 GiB more HBM. Even its CPU-resident experts are faster: the GPU reads them in place over C2C (385 GB/s), while `--cpu-moe` computes them on the Grace cores.
- PP at 10 GiB equals `--cpu-moe` (about 2200 t/s). A 512-token batch touches nearly every expert, so both are bound by moving the CPU-resident bytes over C2C (`--cpu-moe` offloads large-batch matmuls to the GPU by copying the weights). PP recovers with the budget: 92% of the baseline at 40 GiB.
- Peak HBM follows the budget: 14.3 / 24.6 / 45.1 GiB, against 62.2 GiB for the baseline (expert part plus 1.8 GiB of non-expert weights, KV and compute). `--fit` sized everything without user changes, and every run exited rc 0.
- **Caveat: SYNTHETIC counts.** The benchmark's real routing is unrelated to the synthetic counts, so the effective HBM hit rate here is about the HBM fraction of the expert bytes (17.6 / 35 / 70%), not the logged synthetic "hit rate" (0.74 / 0.85 / 0.95). With real routing statistics the same budgets should score closer to the 40 GiB row; how much closer depends on how skewed real routing is. This needs a real count file.

## Phase 6: report (2026-12-06)

**What was built (fork experiment, branch `moe-offload-gh200`, base c8abb2d, nothing committed).**
- A count-driven MoE expert offload for llama.cpp on GH200. At load time, `--moe-offload-counts FILE.json` (`{layer: {expert: count}}`, layer = `blk.N` index, global expert ids) plus one budget option (`--moe-offload-gpu-experts N`, `--moe-offload-gpu-experts-per-layer K` or `--moe-offload-gpu-budget-gib X`, per GPU) selects the hottest experts.
- Each `ffn_{gate,up,down,gate_up}_exps` tensor stays a single contiguous tensor, with its expert slabs backed by HBM or Grace memory. The unchanged CUDA MUL_MAT_ID kernel reads CPU-resident experts in place over NVLink-C2C. No copies, no kernel changes.
- Other options:
  - `--moe-offload-policy global|per-layer`;
  - `--moe-offload-backend auto|numa|egm` (auto = numa when the driver is in NUMA mode with ATS, else egm);
  - `--moe-offload-rounding gpu-up|gpu-down`.
- Without the options, behavior is unchanged.

**Files:**
- `ggml/src/ggml-cuda/placed-buffer.{cu,cuh}`: placed buffer type, numa (mmap + mbind, 64 KiB) and egm (cuMem VMM HOST_NUMA, 2 MiB) kinds;
- `ggml/include/ggml-backend.h`: proc-address typedefs; `ggml-cuda.cu`: wiring;
- `src/llama-moe-offload.{h,cpp}`: pure count parsing, selection (port of `plan_placement.py`) and range rounding;
- `src/llama-model.{h,cpp}`: buffer types per GPU, tensor routing, placement and logging, `--fit` memory breakdown;
- `include/llama.h`, `common/{arg,common,speculative}.cpp|h`: options;
- `tests/test-moe-offload.cpp` (+ cases generated from the oracle), `tests/test-placed-buffer.cpp`;
- `moe_offload/`: oracle, synthetic counts, comparison and GH200 scripts.

**Verified on the GH200** (1x GH200 480GB, driver 620.70.10 in NUMA mode, CUDA 13.4, 64 KiB pages):
- placement equal to the oracle on all 36 layers of gpt-oss-120b;
- greedy output byte-identical to the baseline with numa and with egm;
- llama-server starts and serves with only the offload options;
- every page on its bound node after load and after serving (verified with move_pages), no migration under GPU reads or cudaMalloc pressure;
- no leaks (byte counters, 20x alloc/free, release at exit);
- `--fit` sees the HBM/host split;
- the existing MUL_MAT_ID backend test passes.

**Bugs found and fixed during verification:**
- 512 MiB transparent huge pages faulted by the padding fill before the next tensor was bound kept 131 MiB of device ranges on the host node. Fixed with MADV_NOHUGEPAGE, a warning for pages resident before placement, and the `numa_thp` regression test, which fails with the fix disabled.
- Scripts: proxy bypass; a guard against leftover GPU processes; step3 kills its server on exit.

**Findings:**
- numa is the right backend on this system: page-granular, so it adds only +0.16 GiB of rounding for gpt-oss, and its host pages read at 385 GB/s.
- egm works but is a fallback only:
  - 2 MiB granularity costs +5.2 GiB (+37%) for gpt-oss;
  - the GPU reads HOST_NUMA VMM memory at 90 GB/s;
  - 54 t/s vs 141 t/s decode.

**Limits / not done:**
- benchmarks used synthetic counts (no real routing statistics were available);
- 1 GPU only on this system: multi-GPU layer split is implemented but untested; split modes row and tensor fail at startup;
- numa load is slower (7-11 s vs 1 s: CPU page faults plus memcpy of 57 GiB);
- egm on a CDMM-mode driver is untested;
- compute-sanitizer was not available on the node.

**Next steps if continued:**
- benchmark with real routing counts;
- a multi-GPU GH200 node;
- a faster numa load (parallel memcpy).

## Log
- 2026-12-06: Phase 0 clone + branch; Phase 2 recon; Phase 3 draft; step1 script written.
- 2026-12-06: user answers (numa+egm, budget per GPU, fork experiment); Phase 4 implemented; local CPU verification; step2-4 scripts written.
- 2026-12-06: user answers (shared filesystem, blk.N numbering confirmed); waiting for step1 + step2 results.
- 2026-12-06: step1 + step2 results recorded. NUMA mode, numa + egm both work, all tests pass. Next: step3 (needs the model path, and real counts if available).
- 2026-12-06: all step scripts export no_proxy/NO_PROXY=127.0.0.1,localhost,::1 (the user's request; the curl calls already had --noproxy '*').
- 2026-12-06: step3 results recorded (placement = oracle, output identical, server ok, release ok). Added GGML_CUDA_PLACED_VERIFY residency check + step3b_verify.sh (pre-existing 22 GB HBM use, 129 MiB residency gap, egm e2e).
- 2026-12-06: step3b recorded (leftover server explained the 22 GB; 131 MiB of device pages on node 0; egm correct but 54 t/s). Added gpu_idle_guard.sh, EXIT trap in step3, probe reclaim + egm bandwidth tests, step3c_reclaim.sh.
- 2026-12-06: step3c recorded (no reclaim migration; 131.44 MiB misplacement deterministic; egm host read 90 GB/s vs numa 385 GB/s). Added verify samples + GGML_CUDA_PLACED_VERIFY=2, placement_replay.cpp, replay_ranges.py, step3d_misplaced.sh.
- 2026-12-06: step3d recorded: root cause = 512 MiB THP faulted by the padding fill before the next tensor was bound. Fix: MADV_NOHUGEPAGE on numa regions + resident-before-placement warning + numa_thp regression test; step3e_thp_fix.sh.
- 2026-12-06: step3e run 1: fix confirmed on gpt-oss (0 misplaced, output identical); regression test too weak (passed with fix off), reworked to check all pages of A and B with alternating ranges.
- 2026-12-06: step3e run 2: regression test fails with the fix off (6143 pages) and passes with it; gpt-oss placement exact. Correctness phase done; next step4.
- 2026-12-06: step4 recorded (offload 10/20/40 GiB vs baseline and --cpu-moe); Phase 6 report written.
