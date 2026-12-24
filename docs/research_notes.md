# GitHub Research and Best Practices Applied to `strixWin`

`strixWin` was written from scratch in C++20 and GLSL -> SPIR-V targeting native Windows Vulkan compute.
No external inference engine, ROCm/HIP runtime, PyTorch, or GGML code is linked, imported, or copied.
The repositories and articles below were studied for design choices, pitfalls, and reference points.

## 1. `ggml-org/llama.cpp`

- Repository: https://github.com/ggml-org/llama.cpp
- Relevant Qwen4 / n-gram / MTP work:
  - PR #33626 (`model: qwen4`): https://github.com/ggml-org/llama.cpp/pull/33626
  - PR #31185 (`--ple` / Engram n-gram table on CPU): https://github.com/ggml-org/llama.cpp/pull/31185
  - Speculative decoding with MTP (`--spec-type draft-mtp`), native Vulkan backend on Windows.
- Best practices taken from it:
  1. **Native Windows Vulkan compute**, not WSL2 or a ROCm translation layer: fewer driver layers and no `amdkmdag` page-fault reset path from mismatched HIP kernel ABIs.
  2. **PLE / Engram is a sparse row lookup, not a matmul.** The n-gram table is tens of gigabytes; treating it as a 1-row-per-hash-head gather (`ple_gather.comp`, 128 BF16 values per head per token) avoids multi-teraflop waste.
  3. **Prefill chunking** so long prompts do not exceed TDR limits or single-buffer descriptor limits. On this Windows machine TDR settings are left untouched; every command submission stays well under the timeout.
  4. **MTP speculative drafting with target verification** and single-model built-in MTP head rather than loading a second full draft model.

## 2. `Mikehutu/Qwen4-35B-A3B-Vulkan-Ryzen-AI-HX370-890M`

- Repository: https://github.com/Mikehutu/Qwen4-35B-A3B-Vulkan-Ryzen-AI-HX370-890M
- What it demonstrates:
  - Runs Qwen4 35B-A3B with pinned `llama.cpp` (`b12977`) Vulkan builds on Windows 11 Ryzen AI iGPUs.
  - Pins the Engram/PLE n-gram table in CPU RAM (`-ot per_layer_token_embd=CPU`) on machines with constrained VRAM.
  - Reports roughly +39% median decode uplift from MTP (`17.17 -> 23.81 tok/s`, peak ~26.9 tok/s at ~66% acceptance) on a 16-CU Radeon 890M.
- What we adapted differently for Strix Halo (8060S) on this machine:
  - Here OS RAM is only **~31.8 GB** because ~96 GiB is carved out to the iGPU; Vulkan device-local heap is **~103 GB** (budget ~91 GiB).
  - Keeping the 41 GB BF16 PLE table in system RAM would exceed or thrash OS RAM (we hit swap thrashing during an early Python reference attempt). Keeping PLE shards in GPU device-local memory (split into 14 ~3.2 GB buffers to stay below the 4 GiB `maxStorageBufferRange` limit) is both faster and stable.

## 3. `ahtx/kindi`

- Repository: https://github.com/ahtx/kindi (AGPL-3.0 — studied for engineering ideas only; no code copied, strixWin is clean-room MIT code).
- Ideas adopted:
  1. **Exact greedy token-for-token equivalence** against non-speculative target decoding as the primary acceptance test for speculative decoding.
  2. **Recurrent state checkpoints** for GDN models (needed for both speculative rollback and future prefix caching).
  3. **Shortlist output head** for large vocabularies (248,320 tokens here). Our MTP draft head slices `lm_head` to `[0, N)` (`N` default 98,304, multiple of 128) plus the special/control tail from `eos` rounded down to 128 (`247,936`); the target model always verifies full-vocab logits, so accepted output is target-exact.

## 4. AMD Developer Article: Day-0 Qwen4 35B-A3B on Ryzen AI Max (Strix Halo)

- URL: https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html
- Published Strix Halo reference numbers (different quantization/runtime, useful as order-of-magnitude context):
  - `llama.cpp` Vulkan: ~42.22 tok/s plain decode, ~57.04 tok/s with MTP.
  - `llama.cpp` ROCm: ~37.15 tok/s plain, ~48.56 tok/s MTP.
  - HIP execution provider: higher still (63.8 plain, 95.91 MTP).
- Context for our results: `strixWin` serves native 3.5 bpw EXL3 trellis weights and currently pre-decodes non-expert linears to FP16 `W_eff` (~230 GB/s GEMV kernel throughput), keeping routed experts in EXL3 trellis decoded by an LDS-staged kernel.

## 5. `hogeheer499-commits/strix-halo-guide` and Vulkan Qwen4 issues

- Guide: https://github.com/hogeheer499-commits/strix-halo-guide
- llama.cpp Strix Halo Windows Vulkan / Qwen4 discussions (e.g. issues/discussions around #31839 and #33862).
- Practical takeaways: native Vulkan avoids Windows ROCm instability, shared unified-memory bandwidth is contended easily by concurrent CPU BLAS jobs, and benchmark working sets must exceed on-chip caches and stay strictly within buffer bounds.

## 6. Reference architecture math (read-only inspection)

- Local checkout of `sdougbrown/exllamav3` (`qwen4_exp.py`, `qwen4_exp_mtp.py`, `modules/arch_specific/qwen4_exp_mtp.py`, `modules/hyperconnections.py`) and EXL3 trellis/codebook math were inspected read-only to verify exact formulas.
- Critical MTP details confirmed from those sources:
  - Trunk tap is the **pre-collapse hyper-connection stream stack** (`target_hidden` exported at the trunk's final mixer, flattened `[H*D]`).
  - Input combine: `streams[h] = fc_hidden(grouped_norm(target_hidden)_h) + fc_embedding(rms_norm(embed(tok)))` (`stream_tap = True`), where `grouped_norm` normalizes each 2048-wide stream with `w + 1` (`pre_fc_norm_hidden.weight` length 8192 viewed as `[4][2048]`).
  - Draft recurrence uses the **MTP block's own pre-mixer stream stack** for subsequent draft steps, and `mtp.hyper_connection_mixer` (`use_combine = False`) + shared `lm_head` for draft logits.
  - Reference MTP config defaults: `default_draft_size = 4`, `EXL3_MTP_DRAFT_VOCAB` default `98304` (we expose `STRIXWIN_DRAFT_VOCAB`).

## Key empirical lessons specific to this Strix Halo Windows setup

1. **APU CPU/GPU bandwidth contention is severe.** Running a 16-thread PyTorch CPU reference concurrently with GPU microbenchmarks cut measured GPU throughput 2-3x and produced erratic numbers. All reported speeds in README are measured on a quiet machine after background CPU jobs finish.
2. **Uninitialized or out-of-bounds GPU reads give fake >500 GB/s speeds.** Earlier benchmarks rotated offsets past 1 GB buffers (reading unmapped pages or repeating 3 copies in cache). Valid benchmarks now fill buffers with random nonzero data, rotate non-overlapping copies spanning multiple GB, and verify buffer bounds.
3. **Small workgroup grids stall batch-1 kernels.** `gr_tail` originally ran `gx = M = 1` workgroup doing ~768 scalar global loads per thread. Parallelizing across output columns and vectorizing the `post` dot (`gr_post.comp`, `vec4` loads) cut HC mix GPU time from ~19.5 ms to ~6.6 ms per token.
4. **LDS bank conflicts and inner loop structure matter more than raw FLOPs.** Removing per-weight position recomputation (loop-invariant packed `pk[16]` indices), staging trellis tiles coalesced into LDS, and native `float16_t` MCG decode (with `#extension GL_EXT_shader_explicit_arithmetic_types_float16`) made MoE expert GEMV ~8x faster than the first global-scatter version. For non-expert weights, pre-decoded FP16 `W_eff` with 4 consecutive `uvec4` (64 B) per lane reached **220-237 GB/s** on Strix Halo.
5. **Lifetime & TDR safety on Windows.** Keeping `VkContext` destroyed after all `GpuBuffer` members avoids `vkDestroyBuffer` on a dead device; Windows TDR registry keys were never modified. The engine caused **zero new bugchecks (`0x119`, Event 41/1001) or GPU resets (`4101`)** across all runs.
