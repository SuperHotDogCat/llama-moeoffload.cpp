# MoE expert offload on GH200: llama.cpp

## Arguments
- target: `llama.cpp` (software name, resolved to https://github.com/ggml-org/llama.cpp)
- `--interactive`: ON. The agent cannot reach the GH200, so the user runs the scripts in `moe_offload/gh200/` and pastes back the results.

## Phase 0: target
- Shallow clone of `https://github.com/ggml-org/llama.cpp`, commit `72a780e6a6b5e64aee96379f67765760003d7948` (2026-12-03, "hexagon: CONV_2D/3D Cin chunking ...").
- Local path: `/home/c64088/moeoffloadexperimenttest/llamacpp/llama.cpp`, branch `moe-offload-gh200`, no commits yet.
- Agent machine: x86_64 with no CUDA toolkit and no cmake, so every CUDA build and run happens on the GH200.
- How the code reaches the GH200: **shared filesystem**. Node `gh1` sees the same path, and result files can be read directly.
- AGENTS.md rules that apply: ASCII-only code and comments, concise comments, ask before any commit, use the `Assisted-by:` trailer.

## Phase 1: environment [GH200]
- Script: `moe_offload/gh200/step1_env_check.sh`. It runs the bundled `gh200_env_check.sh` plus `backend_probe.cu`, which tries EGM HOST_NUMA mapping, mbind to the HBM node with GPU reads and a migration check, and UVM.
- Results: `moe_offload/gh200/results/step1.txt`, from host `gh1` on 2026-12-04:
  - 1x NVIDIA GH200 480GB (97871 MiB HBM, cc 9.0). Driver 620.70.10, CUDA toolkit 13.5 (`CUDA_VERSION 13050`). Rocky 9.9, kernel `5.14.0-741...aarch64+64k`.
  - **Page size 65536 (64 KiB).** THP `always`. `numa_balancing=0`.
  - `Addressing Mode: ATS`, `pageableMemoryAccess=1`, `usesHostPageTables=1`, `concurrentManaged=1`, VMM supported.
  - NUMA: node 0 = Grace LPDDR5X (72 CPUs, ~478 GiB). **node 1 = HBM, CPU-less, 97280 MB.** Nodes 2-8 are empty (MIG/GI placeholders). `NVreg_CoherentGPUMemoryMode=numa`, so this is not CDMM.
  - numa probe: mbind to node 0 and node 1 both work. An unaligned `addr` gives EINVAL as expected. Pages land on the requested nodes after CPU first-touch (`0 0 0 0 1 1 1 1`), GPU reads through ATS are correct, and **no migration after 200 GPU read passes**. `cudaMemcpy` H2D into the mbind range works, and `cudaPointerGetAttributes` reports type 0 (unregistered).
  - uvm: `cudaMallocManaged` OK.
  - **egm: not tested yet.** The probe guarded on `#ifdef CU_MEM_LOCATION_TYPE_HOST_NUMA`, which is an enum value, not a macro. Both symbols are present in `cuda.h`. `hostNumaId=-1` is the same bug: the attribute was never queried. Fixed to `#if CUDA_VERSION >= 12020`, to be re-run in step 2.
- Conclusion: the `numa` backend is fully viable, with HBM on node 1, CPU on node 0, 64 KiB rounding unit, and placement held under a small GPU read load. EGM viability is pending the re-probe.

## Phase 2: recon (commit 72a780e6, verified by grep and reading)
1. **Expert tensors.** Names: `blk.N.ffn_{gate,up,down,gate_up}_exps.weight` (`src/llama-arch.cpp:571-574`). The ggml shape is `[ne0=n_embd|n_ff, ne1=n_ff|n_embd, ne2=n_expert]`, so **E is the slowest dimension**: expert `e` occupies `[data + e*nb[2], data + (e+1)*nb[2])`. Companions:
   - `.bias`: `[n, E]`, small.
   - `.scale` / `.input_scale`: they follow the weight's buffer type through `matmul_weight_bufts` (`src/llama-model-loader.cpp:1296-1306`).
   - `ffn_*_chexps` (grovemoe chunk experts) has a different expert count and is out of scope for v1.
   - The CUDA `get_alloc_size` adds row padding once, at the end of the whole tensor, not per expert (`ggml/src/ggml-cuda/ggml-cuda.cu:1309`).
2. **Layer and expert ids.** Expert tensors are created only for MoE blocks, but they are named by the **absolute block index** `blk.N` (e.g. deepseek2 with `n_layer_dense_lead`, `src/models/deepseek2.cpp:100-150`). Expert ids are `0..n_expert-1` per layer (`hparams.n_expert`, `src/llama-hparams.h:80`). llama.cpp has no EP, so there are no rank-local ids.
3. **Allocation point.**
   - `llama_model_loader::create_tensor` -> `buft_for_tensor` (`src/llama-model-loader.cpp:1251-1448`) picks one buffer type per tensor. `tensor_buft_overrides` (`-ot`, `--cpu-moe`, `--n-cpu-moe`) is matched at 1388-1414, and the CUDA default buffer type is chosen by `select_weight_buft` at 1416.
   - Then `src/llama-model.cpp:2018-2112` makes one buffer per buffer type through `ggml_backend_alloc_ctx_tensors_from_buft` -> `ggml_backend_buft_alloc_buffer_n`. A buffer type can provide `alloc_buffer_n`, which sees the full tensor list and may return a multi-buffer (`ggml/src/ggml-backend.cpp:94-176`, `ggml-backend-impl.h:22`).
   - Data is loaded after allocation through `load_all_data` (`src/llama-model-loader.cpp:1733`), using `ggml_backend_tensor_set` -> CUDA `set_tensor` = `cudaMemcpyAsync` H2D. The async pinned path is used only for the device's default buffer type (1785), so a new buffer type uses the sync path.
4. **Kernel path.** `ggml_cuda_mul_mat_id` (`ggml-cuda.cu:2332`), MMVQ, MMVF, MMQ, MMF and the fallback loop all address experts as `src0->data + i02*nb[2]` (`mmvq.cu:834,1656`, `mmq.cu:218`, `mmvf.cu:61`). A plain pointer with normal strides works, and the kernels need no changes.
5. **Things that move weights after load.** None for CUDA: no repack, no extra buffer types, no CUDA split buffer at this commit. CUDA graphs only record pointers. Identity checks to adapt:
   - `ggml_backend_buffer_is_cuda` compares the `free_buffer` function pointer (1045).
   - `ggml_backend_buft_is_cuda` compares the `get_name` function pointer (1280).
   - Async set/get assert `buf->buft == ggml_backend_cuda_buffer_type(dev)` (2982-3012), and debug asserts do the same (3455-3461).
   - `supports_buft` (4693) and `supports_op` cast `buft->context` to `ggml_backend_cuda_buffer_type_context`.
6. **Existing offload features.**
   - `-ot`, `--cpu-moe` and `--n-cpu-moe` (`common/arg.cpp:2740-2762`) move experts to a CPU buffer, so the **CPU computes them**.
   - `--moe-cache-mib` is experimental. It handles host-buffer experts only (`src/llama-moe-cache.cpp:319`).
   - `GGML_CUDA_ENABLE_UNIFIED_MEMORY` switches all CUDA allocations to `cudaMallocManaged` (`ggml-cuda.cu:164,198`).
   - **`--fit` is on by default** (`common/common.h:505`). It sizes layers from `get_alloc_size_n` in a `no_alloc` load pass (`src/llama-model.cpp:2069-2073,2622`).

## Phase 3: design (APPROVED by user 2026-12-04: implement as written, all of egm/numa/uvm)

User decisions:
- Target model: **gpt-oss-120b MXFP4**.
- Count file layer ids: **absolute `blk.N`**.
- Experts: 0..E-1.

### Mechanism
A new **CUDA buffer type `CUDA<n>_MoE`**, one per CUDA device. Its `alloc_buffer_n` gives **each placed expert tensor its own range**, backed per expert slab by HBM or CPU memory, and combines the per-tensor buffers into a ggml multi-buffer. The kernels see an ordinary device pointer and `nb[2]` stride, and need no changes.
- The context derives from `ggml_backend_cuda_buffer_type_context` and reuses `get_name`, so `ggml_backend_buft_is_cuda`, `supports_buft` and `supports_op` accept it unchanged.
- Each sub-buffer reuses the normal CUDA buffer interface, so `ggml_backend_buffer_is_cuda` stays true and `cpy_tensor`, `set_tensor` and the rest work. `ggml_backend_cuda_buffer_context` gains an optional `release` callback that replaces `cudaFree` (`munmap`, `cuMemUnmap` + `cuMemAddressFree`, or `cudaFree` for UVM).
- The async set/get asserts and the debug graph asserts are relaxed from "is the default CUDA buffer type" to "is a CUDA buffer type of this device".
- `get_alloc_size_n` returns **only the HBM bytes** of the placement, so `--fit` and the memory breakdown count HBM correctly.
- Exposure: through `ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_new")` (and `..._free`), with the typedef and params struct in `ggml/include/ggml-cuda.h`. This keeps working with `GGML_BACKEND_DL`. On HIP, MUSA and non-Linux it is not built: the function returns NULL and llama fails with a clear error.

### How expert tensors reach the new buffer type
`buft_for_tensor` (`src/llama-model-loader.cpp`) gets a small hook at the end. When moe-offload is enabled, the tensor name matches `^blk\.(\d+)\.ffn_(up|down|gate|gate_up)_exps\.weight$`, and the chosen buffer type is a CUDA device's **default** buffer type, it is swapped for that device's `CUDA<n>_MoE` buffer type. As a result:
- `-ot`, `--cpu-moe` and `--n-cpu-moe` still win: experts they send to the CPU stay CPU-computed, and those layers are logged as "not placed".
- `.scale` / `.input_scale` follow the weight into the MoE buffer type, but have no expert dimension placed by us, so they get plain `cudaMalloc`. `.bias` stays on the default CUDA buffer type.
- Placement is computed **after all tensors are created and before any buffer is allocated**: the hook collects layers and slab bytes, and `load_tensors` computes the placement just before the allocation loop (`src/llama-model.cpp` ~2018). The same placement is used in the `--fit` `no_alloc` pass.

### CLI options (`common/arg.cpp`; examples using common args: `llama-cli`, `llama-server`, `llama-batched-bench`, ...)
| option | type, default | meaning |
|---|---|---|
| `--moe-offload-counts PATH` | path, unset | JSON `{layer_id: {expert_id: count}}`. **layer_id is the absolute block index N in `blk.N`** (dense lead layers count). expert_id is 0..n_expert-1. Its presence enables offload; when absent, behavior is unchanged. Parsed and format-checked in common (nlohmann json): non-integer keys, non-number values or negative counts produce an error. |
| `--moe-offload-gpu-experts N` | int | total (layer, expert) pairs in HBM |
| `--moe-offload-gpu-experts-per-layer K` | int | K per layer (implies policy per-layer) |
| `--moe-offload-gpu-budget-gib X` | float | HBM budget, converted to N with `expert_bytes` = the integer mean over MoE layers of the per-expert bytes summed over that layer's placed tensors (gate+up+down or gate_up+down) at their stored types |
| `--moe-offload-policy global\|per-layer` | `global` | as in `plan_placement.py` |
| `--moe-offload-backend auto\|egm\|numa\|uvm` | `auto` | see below |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` | `gpu-up` | numa (and uvm) boundary-page rule |
| `--moe-offload-placement-out PATH` | unset | writes the effective placement in `plan_placement.py`'s JSON format, for diffing |

Exactly one of the three budget options is required with `--moe-offload-counts`, and a budget option without counts is an error. Environment variables `LLAMA_ARG_MOE_OFFLOAD_*` are also accepted. Plumbing: `common_params.moe_offload` -> `common_model_params_to_llama` -> new `llama_model_params.moe_offload` (a pointer to `struct llama_moe_offload_params`, default NULL, so the ABI default is unchanged) -> `llama_model::load_tensors`.

### Placement selection (`src/llama-moe-offload.{h,cpp}`, a port of `plan_placement.py`)
- Universe: MoE layers = blocks whose `ffn_*_exps.weight` tensors are created. Count rows are doubles.
- `global`: sort (layer, expert) by (-count, layer, expert) and take the top N. `per-layer`: the top `k = N / L` in each layer, ties by expert id. Missing experts count as 0.
- Validation fails loudly when the file has a layer id that is not a MoE layer of this model, when an expert id is `>= n_expert`, or when a MoE layer of the model is missing from the file. This catches the off-by-dense-lead numbering mistake. Exception: MTP/nextn blocks missing from the file get a warning and go entirely to the CPU.
- Startup log: per layer, GPU/CPU experts, GiB and hit rate; total weighted GPU hit rate; per tensor, the backend and the reason; for numa, the page size, rule, boundaries rounded and GPU-byte deviation.

### Backends (per tensor, inside the CUDA buffer type)
- `numa`: `mmap(MAP_PRIVATE|ANON|NORESERVE)`, then `mbind(MPOL_BIND, STRICT|MOVE)` per snapped run, to the CPU node (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`, falling back to the node of the GPU's CPU affinity) or the HBM node (`CU_DEVICE_ATTRIBUTE_NUMA_ID`). It uses raw `syscall(SYS_mbind)`, so it needs no libnuma. Pages are prefaulted with `MADV_POPULATE_WRITE` (falling back to touching each page) so they are allocated under the policy before `cudaMemcpy` loads the data. Viable only if `pageableMemoryAccess && usesHostPageTables` and the HBM node id is >= 0.
- `egm`: one `cuMemAddressReserve` per tensor; each run is `cuMemCreate`d with DEVICE or HOST_NUMA, then mapped, then device access is set. It requires `slab % gran == 0` for every expert of that tensor; the tensor tail is padded up to `gran`. Forcing `egm` on a misaligned tensor is an error. Grouping is not implemented in v1.
- `uvm`: `cudaMallocManaged` plus `SetPreferredLocation` (device or host NUMA) and `SetAccessedBy(dev)` per snapped run. Advisory.
- `auto` per tensor: `egm` if EGM is available (the step-2 probe decides) and `slab % gran == 0`; else `numa` if viable; else an error suggesting `--moe-offload-backend uvm`.
- **Expected for this machine:** the quantized slab sizes are not 2 MiB multiples (e.g. Qwen3-30B-A3B Q4_K `ffn_up_exps` slab = 864 KiB, gpt-oss MXFP4 slab = 4,406,400 B), so `auto` -> `numa` for nearly every tensor. The real table goes here after the model is chosen.
- Boundary rounding: one pure, header-only function `(runs, total, page, rule) -> page-aligned runs` (`ggml/src/ggml-cuda/moe-offload-layout.h`), following `references/backends.md` section 3. `gpu-up` (default): straddling pages go to HBM. Every boundary is asserted aligned, and the runs are asserted contiguous and covering the range.
- Mapping layout: option 1 from the skill (one run per maximal same-placement span). No permutation, no router changes.

### Tests
- `tests/test-moe-offload.cpp` (CPU-only, ctest label `behavior`):
  - selection versus golden outputs produced by `plan_placement.py`, for global, per-layer and budget;
  - validation errors;
  - the alignment function with 4 KiB and 64 KiB pages, both rules, non-multiple slabs, and a run shorter than a page.
- `moe_offload/gh200/{build,unit_test,e2e_check,bench}.sh`. `unit_test` includes a standalone CUDA helper test: allocate a mixed range, write from the CPU, read in a kernel, check `move_pages`.

### Multi-GPU and non-goals
- Each CUDA device gets its own buffer type, and placement uses that device's NUMA ids. Only 1 GPU is available here, so multi-GPU is untested.
- Not in v1: runtime re-placement, prefetch, online profiling, `chexps`, EGM grouping or padding, and the draft model.

## Phase 4: implementation (done 2026-12-04, not committed)

### Code changes (core diff: about 750 lines in 13 files, plus tests and scripts)
| file | change |
|---|---|
| `ggml/include/ggml-cuda.h` | enums `ggml_cuda_moe_offload_{backend,rounding}`, `struct ggml_cuda_moe_offload_params` (backend, rounding, placement callback, user_data), typedefs for `ggml_backend_cuda_moe_offload_buft_{new,free}` (obtained through proc address) |
| `ggml/src/ggml-cuda/moe-offload-layout.h` (new) | pure, header-only `ggml_cuda_moe_expert_runs()` + `ggml_cuda_moe_snap_runs()` (backends.md section 3). It throws if runs are unaligned, overlapping or not covering the range |
| `ggml/src/ggml-cuda/moe-offload.{cuh,cu}` (new) | per-device info (ATS, `cudaDevAttrNumaId` -> HBM node, `cudaDevAttrHostNumaId` falling back to the first node in `has_cpu`, page size, an EGM probe that `cuMemCreate`s one HOST_NUMA chunk). Backends: `numa` (mmap NORESERVE, `SYS_mbind` BIND per snapped run with `addr % page` asserted, then `MADV_POPULATE_WRITE` or a touch loop), `uvm` (`cudaMallocManaged` + advise + prefetch, `_v2` APIs on CUDA 12.x), `egm` (reserve, then create/map per run, then SetAccess(device); requires `slab % gran == 0`), and `auto` dispatch. Linux and CUDA only; HIP/MUSA get stubs |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_buffer_context::release` replaces `cudaFree` for these buffers. New buffer type `CUDA<n>_MoE`: `alloc_buffer_n` gives one buffer per tensor (mixed range for placed expert tensors, `cudaMalloc` otherwise) combined into a multi-buffer; `get_alloc_size_n` counts HBM bytes only. `ggml_backend_buft_is_cuda_device()` relaxes the 4 async asserts and 2 debug asserts. `ggml_backend_cuda_moe_offload_buft_{new,free}` are exposed in `reg_get_proc_address` |
| `include/llama.h` | enums `llama_moe_offload_{policy,backend,rounding}`, `struct llama_moe_offload_params`, `llama_model_params.moe_offload` (default NULL) |
| `src/llama-moe-offload.{h,cpp}` (new) | `llama_moe_offload_select()` (port of plan_placement.py), `llama_moe_offload_n_gpu()` (budget conversion), class `llama_moe_offload`: the loader hook (`on_tensor`), `plan()` (validation, logging, placement JSON), and the placement callback |
| `src/llama-model-loader.{h,cpp}` | `moe_offload_hook`, called at the end of `buft_for_tensor` for MUL_MAT_ID weights |
| `src/llama-model.cpp` | `impl::moe_offload` is declared before `ctxs_bufs` so it outlives the buffers. The hook is installed before tensor creation, and `plan()` runs before buffer allocation |
| `common/common.{h,cpp}`, `common/arg.cpp`, `common/speculative.cpp` | `common_params_moe_offload`, `common_moe_offload_load()` (JSON parse and validation at the end of argument parsing), the 8 options, the conversion into `llama_model_params`, and disabling offload for a separate draft model |
| `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/test-moe-offload.cpp` | build and unit test |

Default behavior: without `--moe-offload-counts`, `llama_model_params.moe_offload == NULL`. The hook is not installed and no new code runs. The only always-active changes are the relaxed asserts, which compare the same buffer type identity for the default buffer type, and `release`, which is unset, so `cudaFree` runs as before.

### Effective-placement logging
- `plan()`: per layer, GPU/CPU experts, GiB and hit rate. Then the totals, the weighted GPU hit rate, and the mean expert bytes (to pass to `plan_placement.py --expert-bytes`).
- `alloc_buffer_n`: per tensor, the backend and the reason, plus for `numa` the nodes, page size, rule, runs, boundaries moved and GPU-byte deviation. Then the totals per buffer type.

### Verified locally (agent machine, x86_64)
- CPU build of `llama`, `llama-common`, `llama-cli` and `llama-server`: no warnings.
- `tests/test-moe-offload`: **all checks pass**. It covers:
  - selection versus `plan_placement.py` golden outputs (global N=0,5,6,7,100; per-layer N=7,9; budget conversion; tie cut points), with the hit rate 0.8427 matching 0.842748;
  - validation: MoE-index numbering, a missing layer, an MTP layer, expert id >= E, negative counts, and JSON format errors;
  - layout with 4 KiB/64 KiB pages, both rules, the real gpt-oss slab (4,406,400 B), a sub-page run, an aligned slab with padding, and 4000 random property cases.
- `nvcc` compile check (module `cuda/13.3` and `cuda/12.6`, sm_90) of `ggml-cuda.cu` and `moe-offload.cu`: **no errors or warnings**. Not linked or run: there is no GPU here.
- CLI: help text, plus "budget without counts" and "counts without budget" errors.

### GH200 scripts (`moe_offload/gh200/`)
- `step2.sh` = `build.sh` + `unit_test.sh`. The unit test runs `test-moe-offload`, the fixed `backend_probe`, and `moe_buft_test` for numa up/down, auto, uvm, forced-egm-misaligned (must fail) and egm/auto aligned.
- `e2e_check.sh` (step 3): llama-server with baseline, half/auto, per-layer/gpu-down, 20 GiB budget and uvm; outputs compared to baseline; placement compared to the oracle; `numa_maps` before and after warm-up; the wrong-numbering negative test; perplexity baseline vs offload.
- `bench.sh` (step 4): llama-batched-bench, pp512/tg128 at npl 1,4,16 for baseline, budgets 40/20/5 GiB, `-ncmoe 18` and `--cpu-moe`, with peak memory sampled.
- Helpers: `moe_offload/{plan_placement.py (oracle copy), compare_placement.py, check_numa_maps.py, gen_synthetic_counts.py}`.
- **`moe_offload/SYNTHETIC_counts_gpt-oss-120b.json`**: Zipf, seed 0, layers 0-35 x 128 experts. **SYNTHETIC, for functional tests only.**

### Known limitations
- `llama_memory_breakdown_print` counts the whole `CUDA0_MoE` buffer size (including the CPU part) as device memory. This is cosmetic; the MoE-offload log lines give the real split. `--fit` uses `get_alloc_size_n`, which is correct.
- Weights in the MoE buffer type load with the synchronous `tensor_set` path (no pinned async upload), so loading may be slower.
- EGM grouping and padding, `chexps`, the draft model and multi-GPU are untested or not implemented.

## Phase 5: verification
- Round trip 2, attempt 1 (`results/step2_attempt1.txt`, gh1, 2026-12-04 16:12):
  - **Build FAILED before configure.** `~/.local/bin/cmake` is a pip `cmake` 4.5.1 wheel for x86_64, installed 15:47 (after step 1) for the agent-side CPU build. The home directory is shared, so on aarch64 it shadows the system cmake 3.31.8 and fails with `Exec format error`. Consequently `test-moe-offload` and `moe_buft_test` did not run.
  - Fix: `env.sh` now sets `CMAKE` to the first `cmake` from `which -a` whose `--version` succeeds (overridable with `CMAKE=...`), and `build.sh` uses `"$CMAKE"`. The pip cmake is left in place because the agent machine uses it.
  - **EGM probe (fixed): OK.** Granularity is 2 MiB (device and HOST_NUMA, recommended = minimum). Mixed DEVICE/HOST_NUMA chunks map, the GPU sum is correct, and an H2D memcpy across a DEVICE/HOST_NUMA boundary works. `cuMemSetAccess` with a host location returns 801 (NOT_SUPPORTED), so the CPU cannot touch EGM mappings directly. That is fine, because loading uses `cudaMemcpy` and the backend sets only device access. `hostNumaId=0` now reads correctly.
  - numa and uvm probes: same as step 1 (OK, no migration).
  - Implication: `auto` will choose `egm` only for tensors whose slab is a multiple of 2 MiB; gpt-oss MXFP4 slabs (4,406,400 B) go to `numa`.
- Round trip 2, attempt 2 (`results/step2.txt`, gh1, 2026-12-04 16:13-16:16): **all PASS.**
  - Build: `/usr/bin/cmake` 3.31.8 selected, CUDA build of all targets OK, no compiler errors or warnings shown by the filter.
  - `test-moe-offload` on aarch64: all checks passed.
  - Probes: EGM OK (gran 2 MiB), numa OK, uvm OK (as in attempt 1).
  - `moe_buft_test` (16 experts x 200,000 B misaligned slab, 6 on GPU; 8 x 2 MiB aligned slab, 4 on GPU). Each config checks `mul_mat_id` at T=1, 8 and 128 (x200) against a plain `cudaMalloc` reference, and checks for leaks over 20 alloc/free cycles:

    | config | backend chosen | placement check | mul_mat_id vs ref | leak (20x) | result |
    |---|---|---|---|---|---|
    | numa gpu-up misaligned | numa (forced) | pages G->node1, C->node0, unchanged after 200 GPU passes; GPU +230,528 B vs requested (6 boundaries moved) | identical | 1.5 MiB drift (noise level) | PASS |
    | numa gpu-down misaligned | numa (forced) | same; GPU -162,688 B vs requested | identical | 0 | PASS |
    | auto misaligned | numa ("slab 200000 is not a multiple of EGM granularity 2097152") | same as numa gpu-up | identical | 0 | PASS |
    | uvm misaligned | uvm (advisory) | info only: `move_pages` -2 (ENOENT) for most pages, as expected for UVM | identical | 0 | PASS |
    | egm misaligned (forced) | allocation refused | - | - | - | PASS (expected failure) |
    | egm aligned | egm (forced), 4 runs | HBM delta 24.0 MiB = 16 MiB ref + 8 MiB GPU experts, so CPU chunks use no HBM; `move_pages` -14 (EFAULT), as expected for EGM mappings | identical | 0 | PASS |
    | auto aligned | egm ("slab 2097152 is a multiple of EGM granularity") | same as egm | identical | 0 | PASS |

  - The per-tensor `alloc_buffer_n` log lines appear once per allocation (21x per config, from the 20 alloc/free loop). In a real model load they appear once per tensor.
- Step 3 inputs (2026-12-04):
  - No GGUF of gpt-oss-120b was found on the shared FS. `~/master-research/moe_measurement/gpt-oss-120b` holds only the HF config and tokenizer, no weights.
  - The user's existing count tooling (`~/master-research/moe_measurement/make_expert_dist_json.py`, `random_counts.json`) writes `{"<layer>": {"<expert>": count}}` with 0-based layer ids from `layer_N.txt` router logs, which matches `--moe-offload-counts`. Missing experts count as 0. For gpt-oss every block is MoE, so 0-based ids equal the `blk.N` ids.
  - Waiting for the GGUF path and, if available, a real gpt-oss-120b count file.
- Session resumed 2026-12-04 16:51 (skill re-invoked without arguments; continuing the existing plan, target `llama.cpp`, interactive mode):
  - `../gptoss-120b/` (download of `ggml-org/gpt-oss-120b-GGUF`, PRIMARY sha `b5c939de`) holds only the EAGLE3 draft heads (`eagle3-gpt-oss-120b-{BF16,Q8_0}.gguf`, a single dense block with no `ffn_*_exps`), so they are not usable for step 3.
  - The main `gpt-oss-120b-MXFP4.gguf` download is **incomplete**: `.cache/huggingface/download/*.incomplete` = 32,448,476,662 B (about 63 GB expected), last written 16:48, not growing at 16:51, and no downloader running on the agent machine.
  - Step 3 is blocked until that file is complete. Then run: `MODEL=<abs path>/gptoss-120b/gpt-oss-120b-MXFP4.gguf bash moe_offload/gh200/e2e_check.sh` on gh1, with `COUNTS=` set to a real count file if one exists (otherwise the SYNTHETIC one is used).
  - Download finished: `gptoss-120b/gpt-oss-120b-MXFP4.gguf`, 63,387,346,208 B, GGUF magic OK.
- Round trip 3, attempt 1 (`results/step3_attempt1.txt`, gh1, 18:32): **nothing ran.** Every binary failed with `error while loading shared libraries: libllama-*-impl.so`.
  - Cause: step 2 built under `/home/c64088/moeoffloadexperimenttest/...`, so the RPATH is that absolute path. Step 3 ran from `/workspace/moeoffloadexperimenttest/...`, the same tree under a different mount point, where `/home/c64088/...` is not visible.
  - Fix: `env.sh` exports `LD_LIBRARY_PATH=$BIN`. `e2e_check.sh` now resolves `MODEL` to an absolute path and runs a preflight (the model file exists and each binary runs `--version`), aborting early on failure. No rebuild needed.
- Round trip 3, attempt 2 (`results/step3_attempt2.txt`, 18:33): the preflight aborted with `libcrypto.so.3: version OPENSSL_3.3.0 not found` (and `libssl` `OPENSSL_3.4.0`), looking in `/usr/lib/aarch64-linux-gnu`.
  - Cause: step 2 built on the gh1 **host** (Rocky 9.9, `/usr/lib64`, OpenSSL 3.5.9, `/home/c64088/...`). Step 3 ran in a different **Debian/Ubuntu userspace, most likely a container**, at `/workspace/...`.
  - Decision: run steps 3 and 4 in the same environment as the build, i.e. on the host. A container is also risky for the `numa` backend: Docker's default seccomp profile blocks `mbind`/`move_pages` without CAP_SYS_NICE.
  - Scripts now print the OS and container status, and record the build's OS in `$BUILD/.build_os`.
- User asked to restart from the build (2026-12-04). Script changes:
  - `env.sh` picks one build directory per userspace: the Rocky host -> `build-gh200` (the existing host build, kept), anything else -> `build-gh200-<os-id><version>`.
  - `build.sh` checks for nvcc, writes the full log to `$BUILD/build.log`, fails on a real build error (the old grep pipeline masked it), and smoke-runs `llama-server --version`.
  - New `step23.sh` runs build + unit tests (step 2) and then, if the build succeeded, the e2e check (step 3).
  - The previous host step-2 result was renamed to `results/step2_host_rocky.txt`.
- Rebuild + round trip 3, attempt 3 (gh1, 18:35-, `results/step2.txt` + `results/step3.txt`):
  - Environment: **Ubuntu 24.04.5 userspace** (no container marker found), `/workspace/...`, CUDA 13.4, g++ 13.3, cmake 3.31.6, OpenSSL not found (HTTPS disabled, irrelevant). Build dir `build-gh200-ubuntu24.04`.
  - Step 2: **BUILD OK, all PASS** (test-moe-offload; EGM, numa (mbind allowed here, no migration after 200 GPU reads) and uvm probes; all 7 moe_buft_test configs), same numbers as on the Rocky host.
  - Step 3, real gpt-oss-120b load with SYNTHETIC counts:
    - Model load with offload works: the server is listening after 7 s (baseline) and 17 s (half_auto).
    - **Placement matches the oracle**: half_auto 2304 experts, hit rate 0.873134; perlayer_down 576, 0.622231; budget20 1624, 0.80934 (checked by the agent with `--expert-bytes 13219200` = 3 x 4,406,400).
    - **Output, numa_maps and memory checks did not run**: every case reported "SERVER FAILED TO START" after the 900 s health timeout, although each server was listening on 127.0.0.1:8471. The likely cause is `curl localhost` going through a site `http_proxy`.
    - The `MoE offload` log lines are missing from the server logs: this llama.cpp maps library INFO to LOG_LEVEL_TRACE (4) (`common/log.cpp:551`), and the default `-lv` is 3. So `mean expert size` was empty for budget20.
  - Fixes (scripts only): `e2e_check.sh` exports `no_proxy`/`NO_PROXY` for 127.0.0.1 and localhost just before the first server starts (not in `env.sh`, per the user); e2e uses `127.0.0.1`, `curl --noproxy "*"`, and a proxy-less urllib opener; `-lv 4` on server, completion, perplexity and batched-bench; health timeout 600 s. Files were replaced (new inode), so the run still in progress was not disturbed.
  - Note for users: to see the placement summary in the log, add `-lv 4`. The `--moe-offload-placement-out` JSON is written regardless.
- Round trip 3, attempt 4 (`results/step3.txt`, gh1 Ubuntu 24.04 userspace, 19:46-19:59, gpt-oss-120b MXFP4, SYNTHETIC counts): **all functional checks PASS except the negative test.**

  | case | backend | GPU experts | hit rate (synthetic) | placement vs oracle | nvidia-smi after load | numa_maps (node0 / node1), before = after warm-up | decode tok/s (single stream, 4 prompts) | outputs vs baseline |
  |---|---|---|---|---|---|---|---|---|
  | baseline | - | all | 1.0 | - | 60,725 MiB | - | ~213 | - |
  | half_auto (global 2304) | numa (auto: slab 4,406,400 % 2 MiB != 0), gpu-up | 2304/4608 | 0.8731 | MATCH | 31,896 MiB | 28.155 / 28.581 GiB, OK | ~155 | IDENTICAL |
  | budget20 (20 GiB) | numa, gpu-up | 1624 | 0.8093 | MATCH | 23,311 MiB | 36.550 / 20.186 GiB, OK | ~144 | IDENTICAL |
  | perlayer_down (16/layer) | numa, gpu-down | 576 | 0.6222 | MATCH | 9,801 MiB | 49.737 / 6.998 GiB, OK | ~131 | IDENTICAL |
  | half_uvm (2304) | uvm (advisory) | 2304 | 0.8731 | - | 38,229 -> **57,449 MiB after warm-up** | - | 110 -> 212 (warming up) | IDENTICAL |

  - Perplexity (8 chunks, c=512): baseline 4.8610 +/- 0.26631, offload (half) 4.8610 +/- 0.26631, **identical**.
  - numa backend: pages stayed on their nodes after warm-up, and the HBM saving matches the plan (baseline 60.7 GB -> 31.9 / 23.3 / 9.8 GB).
  - uvm backend: the driver migrated the CPU-preferred ranges into HBM under GPU access (+19 GB in nvidia-smi, decode back to baseline speed). As expected for an advisory backend, it does not hold the placement. Not recommended; `auto` never picks it.
  - The decode numbers come from the step-3 functional runs (4 prompts, batch 1) and are indicative only; step 4 is the real benchmark.
  - **Negative test (counts numbered from 1): exit 124, i.e. killed by `timeout 600`, log empty after `ggml_cuda_init`** (block-buffered stdout lost on kill).
    - Agent repro on a local x86 CPU build (`-DGGML_NATIVE=OFF`) with the real GGUF: **exit 1 in 0.96 s** with "layer 36 is not a MoE layer of this model (MoE layers: 0..35); layer ids must be absolute block indices". So validation is correct, and the hang is GPU-side or environment-side (exit/teardown, stdin, or the fit pass with CUDA); not reproducible here.
    - Next: `moe_offload/gh200/neg_check.sh` (line-buffered output, stdin closed, `-no-cnv`; if still alive after 60 s it records `/proc/PID/stack` and a gdb backtrace; variants: completion, completion `-fit off`, server). `e2e_check.sh`'s negative case now also uses stdbuf, `-no-cnv`, `< /dev/null` and a 120 s limit.
- Negative test (`results/neg.txt`, gh1, 20:09): **PASS** for all three variants. `llama-completion` exits 1 after 2 s, `llama-completion -fit off` exits 1 after 1 s, and `llama-server` exits 1 after 1 s. Each prints "MoE offload: ...: layer 36 is not a MoE layer of this model (MoE layers: 0,...,35); layer ids must be absolute block indices". The 600 s hang from attempt 4 did not reproduce. What changed: stdin closed, `-no-cnv`, and line-buffered output. The root cause was not pinned down; the old invocation inherited the terminal's stdin, so treat it as a test-harness artifact. gdb is not installed on gh1.

## Phase 5, step 4: benchmark (`results/step4.txt`, gh1 Ubuntu 24.04 userspace, 20:10)
llama-batched-bench, pp512 / tg128, `-c 16384 -b 2048 -ub 512`, gpt-oss-120b MXFP4, **SYNTHETIC counts**. Notes:
- The bench prompts do not follow the synthetic routing, so the real HBM hit rate is unknown and closer to a random placement. Real counts should only do better.
- "node0" includes the mmap page cache of the GGUF (54 GB in the baseline), so the HBM column is the meaningful one.

| config | HBM peak (nvidia-smi) | hit rate (synthetic) | PP t/s B=1 / 4 / 16 | TG t/s B=1 / 4 / 16 |
|---|---|---|---|---|
| baseline (all GPU) | 61,989 MiB | 1.0 | 2939 / 4385 / 4416 | 223.8 / 502.4 / 795.8 |
| offload 40 GiB (3249 experts) | 45,043 MiB | 0.936 | 3153 / 4004 / 4039 | 181.3 / 392.7 / 744.5 |
| offload 20 GiB (1624) | 24,567 MiB | 0.809 | 2320 / 2772 / 2787 | 150.5 / 281.4 / 576.6 |
| offload 5 GiB (406) | 9,108 MiB | 0.560 | 1726 / 1973 / 1982 | 132.6 / 221.8 / 432.7 |
| `-ncmoe 18` (CPU computes 18 layers' experts) | 33,110 MiB | - | 2443 / 2790 / 2920 | 116.3 / 253.6 / 368.7 |
| `--cpu-moe` (CPU computes all experts) | 4,005 MiB | - | 1888 / 2233 / 2243 | 75.2 / 154.7 / 228.0 |

- Compared with `-ncmoe 18`, offload 20 GiB uses **8.5 GB less HBM** and decodes **+29% (B=1) / +11% (B=4) / +56% (B=16)** faster. Prefill is 5% lower at B=1 and about equal at B=4/16.
- Compared with `--cpu-moe`, offload 5 GiB uses 5 GB more HBM and decodes **+76% / +43% / +90%** faster, with prefill -9% / -12% / -12%.
- Offload 40 GiB keeps 81% of baseline decode at B=1 (94% at B=16) with 17 GB less HBM.
- Decode at B=1 falls slowly with the budget: 224 -> 181 -> 151 -> 133. Even with 90% of expert bytes in LPDDR5X, C2C reads give 59% of baseline.
- `moe_offload/README.md` added (2026-12-04): usage, options, count format, backends, results, scripts.
