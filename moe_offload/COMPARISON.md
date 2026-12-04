# Comparison with `moe-offload-gh200`

Two agent sessions implemented the same task, GH200 MoE expert offload in llama.cpp, from the same
`implement-moe-offload` skill and in parallel checkouts.

- `moe-offload-gh200` (6a88904, from `../llamacpp`): the session had no software-design skill.
- `moe-offload-gh200-llamacpp2` (this branch): the session had the software-design skill. **It was
  not used while implementing.** It was loaded only when the commits were split, so this is not a
  clean comparison of "with skill" against "without skill". Its rules are used below as the review
  criteria for both branches.

Each session worked without reading the other's code. This comparison was written afterwards.

## Results

The two branches use the same mechanism: numa for gpt-oss-120b MXFP4, since a 4,406,400 B slab is not
a 2 MiB multiple. They also use the same unchanged `mul_mat_id` kernels, and the measurements agree.

| | moe-offload-gh200 | this branch |
|---|---|---|
| placement vs `plan_placement.py` | match | match |
| output vs baseline | identical (server, 4 prompts) | identical generation, identical PPL 5.1653 per chunk |
| numa pages held after warm-up | yes | yes |
| TG t/s, B=1: base / off 20 GiB / `-ncmoe 18` | 223.8 / 150.5 / 116.3 | 224.3 / 147.6 / 121.1 |
| peak HBM, off 20 GiB | 24,567 MiB | 25,287 MiB |
| extra checks | negative test (wrong layer ids), uvm e2e | bit-identical `mul_mat_id` for every backend and rounding rule |

The two branches used different synthetic count files, so their hit rates differ (0.809 vs 0.766)
for the same 1624 experts. The bench settings also differ (`-c`, `-npl`). Read the speed columns
as "equivalent", not as a ranking.

## Design

| Point | moe-offload-gh200 | this branch | Better |
|---|---|---|---|
| Where it hooks in | A new buffer type `CUDA<n>_MoE`, chosen per tensor by a hook in `create_tensor`. Allocation goes through the normal path (`alloc_buffer_n`). | `llama_moe_offload_apply` allocates the expert tensors before the normal path, and llama-model skips contexts that are fully placed. | theirs |
| `--fit` | Works: `get_alloc_size_n` reports only the HBM bytes. | Turned off when offload is on. | theirs |
| `-ot` / `--cpu-moe` / MTP | Composes: offload applies to what is still on CUDA. MTP layers missing from the counts go to the CPU with a warning. | Composes: non-CUDA expert tensors are skipped and logged. But the selection still spends budget on those layers, and none of this is tested. | theirs |
| Policy vs mechanism (rule 6) | ggml-cuda decides the backend (`auto`) and the rounding rule, and computes the run layout. | ggml-cuda only allocates the aligned runs it is given (`placed_alloc`) and reports what is supported (`placed_info`). llama owns selection, layout, rounding and the backend choice. | this branch |
| Lifecycle (rule 16) | A stateful `llama_moe_offload` object: `on_tensor` → `plan` → `placement` callback, with a `planned` flag. A member-order comment ("must outlive ctxs_bufs") keeps the buffer types alive. | One function from params and contexts to owned buffers. There is no lifecycle to get wrong. | this branch |
| Public API (rules 2, 16) | One nullable `const llama_moe_offload_params *` in `llama_model_params`; NULL means off. | Eight flat fields in `llama_model_params`, so "budget set, no counts" can be represented. | theirs |
| Hidden interfaces | The library writes a file (`placement_out`) and takes a display name for messages (`counts_source`). | The env var `LLAMA_MOE_OFFLOAD_DUMP` writes a file and is not in the API. | neither |
| Internal surface (rule 2) | Internal headers, included directly by the test. | Every helper in `llama-moe-offload.h` is `LLAMA_API`, exported only so the test can call it. | theirs |
| Kind checks (rule 3) | Six asserts relaxed to "a CUDA buffer type of this device". Host access goes through `cudaMemcpy` (works with ATS). Memory breakdown counts the CPU part as device memory. | `host_access` flag checked in about 15 places in the buffer and backend functions; `cpy_tensor*` returns false for these buffers. | theirs (fewer branches) |
| Backend default | egm when the slab is aligned, else numa (as the skill says). | numa when available, measured 350 vs 90 GB/s read over C2C. | this branch (measured) |
| Commit messages | Subject only. Split by internal layer (layout, allocators, buffer type). | Subject plus why, guarantees and failure modes. Split by interface. | this branch |

## Reflection

- The branch without the skill fits llama.cpp's architecture better on the point that matters most.
  It extends the existing buffer-type mechanism, so `--fit`, `-ot` and `--cpu-moe` keep working.
  This branch bypasses that mechanism and has to turn `--fit` off. Rule 11 ("make the change as if
  the design had anticipated it") would have flagged that, but only if the checkpoint had been
  done before coding.
- This branch is better where the work was small and local: a stateless entry point, policy kept
  out of ggml, and a backend default based on measurement.
- The skill was available here and unused during implementation, so the gap cannot be credited to
  it, or blamed on it. A fair rerun would load it at the design phase and answer the checkpoint
  before the design is approved.
- A merged design would take theirs as the base and move two things from this branch: put the
  layout and backend policy in llama and pass only aligned runs to ggml, and replace the stateful
  hook object with a placement computed before tensor creation and owned by the model.
