# Comparison of three MoE offload implementations

Three agent sessions implemented the same task from the same `implement-moe-offload` skill, in
separate checkouts of llama.cpp, without reading each other's code during implementation:
GH200 MoE expert offload, with gpt-oss-120b MXFP4 as the test model.

| name | checkout | branch on the fork | software-design skill |
|---|---|---|---|
| A | `../llamacpp` | `moe-offload-gh200` (6a88904) | not available |
| B | `../llamacpp2` | `moe-offload-gh200-llamacpp2` (c01d05f) | available, loaded only when the commits were split |
| C (this branch) | `../llamacpp3` | `main` | loaded before any code change; design checkpoint answered and approved before coding |

The three sessions are one sample each. Read the differences as observations, not as a
measurement of the skill.

## Results

All three use the same mechanism for gpt-oss-120b: one virtual range per expert tensor, numa
pages (mmap + mbind) because a 4,406,400 B slab is not a multiple of 2 MiB, and the unchanged
`mul_mat_id` kernels. Their measurements agree.

| | A | B | C |
|---|---|---|---|
| placement vs `plan_placement.py` | match | match | match (2 configs on the GH200, 300 random cases in the unit test) |
| greedy output vs baseline | identical | identical | identical (4 configs, including 0 and all experts on the GPU) |
| perplexity vs baseline | identical | identical | identical |
| numa pages after warm-up | on their node | on their node | on their node, 0 foreign pages in 5677 mappings |
| TG t/s B=1, base | 224 | 224.3 | 224.2 |
| TG t/s B=1, about 40 GiB on the GPU | 181 | 177.6 | 179.6 |
| TG t/s B=1, `-ncmoe 18` | 116 | 121.1 | 117.8 |
| TG t/s B=1, `--cpu-moe` / `-ncmoe 36` | 75 | 77.7 | 77.5 |

The synthetic count files differ, so the hit rates differ for the same budget. Read the speed
columns as "equivalent", not as a ranking.

## Size

Production code, without tests, scripts and docs (`git diff --shortstat`):

| | A | B | C |
|---|---|---|---|
| lines added | 1486 | 1357 | 1202 |
| of them in `ggml-cuda.cu` | 182 | 140 | 33 |

## Design, unit by unit

### ggml-cuda: the allocator

| | A | B | C |
|---|---|---|---|
| ggml interface | new buffer type `CUDA<n>_MoE` with a placement callback; CUDA-specific types in `ggml-cuda.h` | two procs in `ggml-cuda.h`: `placed_info` and `placed_alloc_buffer(runs)` | two procs, typed in `ggml-backend.h` so that another backend can offer them: `placed_granularity(dev, kind)` and `placed_buffer_alloc(dev, kind, runs)` |
| who decides backend, layout, rounding | ggml-cuda | llama | llama |
| buffer that ggml sees | new buft; 6 buft asserts relaxed to "a CUDA buft of this device" | normal CUDA buft plus a `host_access` flag, checked in about 15 places | normal CUDA buft and normal CUDA buffer interface; only the buffer context owns a different memory object. No asserts or kind checks changed |
| backends | egm, numa, uvm | egm, numa, uvm | egm, numa (uvm not built: advisory placement, migrates under load in A) |
| input checks | returns false with an error string | NULL on bad runs | NULL with a log on bad runs (not aligned, not contiguous, empty) |
| numa placement check | populate | populate | populate, then `move_pages` reads back the node of every page and fails if one is wrong |

C keeps ggml as mechanism only, like B, but changes much less of `ggml-cuda.cu`, because a placed
buffer is a normal CUDA buffer whose memory has a different owner.

### llama: selection, layout, backend choice

| | A | B | C |
|---|---|---|---|
| shape | stateful object: `on_tensor` -> `plan` -> `placement` callback, with a `planned` flag | one function `apply(params, contexts) -> buffers` | pure functions (`validate_counts`, `resolve_budget`, `select`, `align_runs`, `choose_backend`) under one shell `alloc(params, placed tensors) -> buffers` |
| budget in the API | three fields, two of them -1 | three fields, two of them -1 | one `budget_type` enum and one value, so "two budgets set" cannot be represented |
| count-file check | wrong layer: error | wrong layer: error | error lists the ranges: model MoE layers, layers that are not MoE layers, MoE layers without counts |
| `auto` backend | egm if aligned, else numa | numa if available, else egm | numa if available, else egm if aligned (changed after the step 2 measurement: host egm 86 GB/s vs host numa 280-330 GB/s) |
| internal surface | internal header | helpers exported with `LLAMA_API` for the test | internal header, not exported |

### llama: the hook into model loading

| | A | B | C |
|---|---|---|---|
| where | `create_tensor` swaps the buft of expert weights for the MoE buft | before the buffer loop, allocate expert tensors and skip contexts that are fully placed | `create_tensor` marks expert weights on a GPU default buft as placed and puts them in their own context (`ctx_key.placed`); the buffer loop takes the placed buffers for that context |
| `--fit` | works (`get_alloc_size_n` reports only HBM bytes) | turned off | turned off |
| `-ot`, `--cpu-moe`, `-ncmoe` | compose: offload applies to experts still on CUDA | compose, but the budget is still spent on non-CUDA layers | fail loudly: an expert weight that is not on a GPU default buft is an error, with a message that names the option |
| draft model | offload off | offload off | offload off |

A fits llama.cpp best here. It extends the buffer-type mechanism, so `--fit` and the CPU
offload options keep working. B and C both work around the mechanism and turn `--fit` off. C
chose "fail loudly" over "compose silently" for the CPU offload options. This is safe, but it
is less useful than A.

### common: options

All three have the same option names and `LLAMA_ARG_MOE_OFFLOAD_*` env vars. A also has
`--moe-offload-placement-out` and `uvm`. B and C reject a missing or second budget option at parse time. C also
checks the count file (integer keys, objects, finite non-negative counts) when it is read.

### Tests

| | A | B | C |
|---|---|---|---|
| selection vs oracle | yes | yes | yes, plus `--oracle` mode: 300 random cases compared with `plan_placement.py` |
| run alignment | fixed cases | fixed cases | fixed cases plus an invariant checker on 300 random patterns, page 4 KiB and 64 KiB, both rounding rules |
| GH200 helper test | buffer test | bit-identical `mul_mat_id` for every backend and rounding | bitwise round trip, misplaced pages before and after warm-up, leak check, read bandwidth per backend |

## Summary

- C has the smallest diff and the smallest change in ggml, and it is the only one that verifies
  page placement at load time.
- A integrates best with llama.cpp (buffer type, `--fit`, CPU offload options). Neither B nor C
  matches that.
- A merged design would take A's buffer-type hook and use C's allocator interface and pure core
  for selection, layout and backend choice. Then `--fit` could ask the core for the HBM bytes.
