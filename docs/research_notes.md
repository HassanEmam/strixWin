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

## Additional empirical lessons from the decode/prefill optimization pass

6. **Windows `glslc` ignores `#pragma unroll`** on this toolchain (SPIR-V `OpLoopMerge ... None`). Loops indexing `coopmat` arrays or local
   `acc[i]` arrays stay dynamic and cause stack/local spills or broken LDS `coopMatLoad` fragment reads (PHI merges of `coopmat` values also miscompile).
   Shaders that must stay in registers use explicit named scalar variables and straight-line macro/Python-expanded code — never `coopmat` arrays or
   loop-indexed `acc` arrays. Verify with `VK_KHR_pipeline_executable_properties` (`scratchMemUsageInBytes`) and disassembled ISA dumps.
7. **`VK_KHR_cooperative_matrix` on AMD Windows driver (Vulkan 1.4.367, driver 8389032)**: device exposes `16x16x16` FP16×FP16→FP32 matrices and
   `coopMatMulAdd` peak measured in a register-only loop is **~44 TFLOP/s**, and conflict-free LDS unit-stride bandwidth is **~20.3 TB/s**, but real GEMM
   loops were far slower:
   - LDS `coopMatLoad` from shared arrays was intermittently corrupted/NaN when matrices were in arrays/PHIs; with explicit named variables it was exact.
   - LDS `coopMatLoad` RowMajor strides 16, 20, 32, 40, 64, 68 all produced exact results, but bank conflicts depend on stride modulo 32 words; stride 32
     halfs (64 B) caused severe bank conflicts.
   - Global `coopMatLoad` (`ColumnMajor` B or `RowMajor` from `[K][N]` `W_t`) worked exactly (`relL2 ~8e-7`) but was latency/traffic bound (~5–15 TFLOP/s);
     source-level register prefetch (load k+1 before MMA of k) did not overlap — LLVM kept serial load→MMA dependencies.
   - Net: real tile GEMMs (both WMMA and SIMT FMA) plateaued around **~5–6 TFLOP/s** (best ~11 TFLOP/s on larger shapes with direct global loads), below the
     ~11 TFLOP/s sustained needed for 2000 tok/s prefill.
8. **Branch-free global loads are critical on AMD Vulkan**: `(gm < M) ? buf[i] : 0` inside staging loops compiled to `s_and_saveexec` +
   `s_cbranch_execz` + **`s_waitcnt vmcnt(0)` after every single global load**, serializing DRAM latency per load. Fix is to issue unconditional loads
   (clamp row index to `min(row, M-1)` so loads stay in allocation bounds, ignore extra rows on store) batched before LDS stores, with guards only on
   final stores.
9. **LDS bank conflicts dominate microbenchmarks**: unit-stride `t + j*256` LDS reads reached ~20.3 TB/s, while `t*16` indexing dropped to ~0.84 TB/s
   (~24×). Similarly `sh_x[m][rr]` with row stride 16 floats caused 16-way conflicts when unrolled over `m`; odd/nearby strides (17 floats) avoid it.
10. **Grouped MoE works when tile reuse is 2D (`vec4` X and `vec4` W)**:
    - Grouping by expert alone (`moe_group_gemv_fast` with 16 scalar accumulators loading 16 LDS `sh_x` values per decoded weight) was slower than
      ungrouped GEMV despite fewer weight reads — it traded trellis decode for LDS-load instruction pressure.
    - `moe_group_gemm16` (16 rows × 64 N cols × 16 k tile, 2 `vec4` LDS loads per 16 FMAs per thread, partials scattered back to original assignment
      rows) is **bit-exact** (`max_abs_diff = 0` vs ungrouped) and cut prefill at L=512 from **117.5 to 182.2 tok/s** (+55%) and L=1024 from **114.0 to 176.1 tok/s**.
11. **MTP round host/snapshot overhead was a major tax**:
    - Removing per-round 60 MB `snapshot_trunk_state()` copies (full accept needs no restore; rejection restores from existing verify history slabs via
      batched `vkCmdCopyBuffer`), running all D draft steps in one command buffer with GPU-side token/stack copies, and doing GPU `argmax` for target
      verify (downloading `D*4` bytes instead of `D*1 MB` logits + CPU argmax) lifted D=2 6-prompt mean from **25.39 to ~31.4–32.2 tok/s** (+24–27%).
    - Plain greedy via GPU `argmax` avoids a ~1 MB mapped-memory download per token (CPU reads from mapped device memory cost ~2.2–2.4 ms per MB).
    - Draft chain for D=2 is now ~8–10 ms; target verify pass is the dominant round cost (~45–50 ms wall for M=2, including `moe_routed_gu` scaling with
      assignment rows R and GDN history-slab writes). Draft shortlist `V=32768/65536/98304` sweep showed <1% mean difference (~30.5–30.9 tok/s under background load).
12. **Hadamard via subgroup shuffles**: `HAD128_SHUF` (5 `subgroupShuffleXor` stages with exact `(lane&s) ? partner - mine : mine + partner` pairing + one LDS
    cross-subgroup H4 stage) preserves the exact butterfly FP order and cuts barriers from 14 to 1. Passed `test_gpu` Hadamard-based GEMM checks.
13. **Benchmark integrity on this machine**: background processes (`chrome`, Tern `omp` daemons, desktop UI) and `HP Optimized (Modern Standby)` power
    management cause large intermittent swings (5–28 tok/s under contention, 24.0 tok/s steady on quiet intervals). Always run benchmarks with
    `tools/bench_wrap.ps1` to report concurrent background CPU load, and check `Get-Process strixwin` before/after so only one model instance is resident.

14. **Sibling `exllamav3-amd` techniques ported (2026-12-24)** (read-only inspection of `serve_model.py`, `README.strix-halo.md`,
    `exllamav3_ext/gdn.cu`, `hc_mix.cu` — sibling repo left untouched and its `.pyd` never loaded):
    - **Per-row int8 HC mix (`gr_mix_q8`)**: sibling measured ~22% of decode weight bytes in HC mixers and +4 tok/s on Qwen3.8.
      strixWin did NOT copy sibling's `w_h` folding or `inv_h` rescale; it quantizes `W_eff` down rows (256×8192) and raw `inject` rows
      (4×8192) for `gr_fn_q8` and `W_eff` up rows (8192×256) for `gr_up_q8_gate` (symmetric `absmax/127`, scale once per dot). Preserves
      strixWin's `silu(dm/4)`, `2*sigmoid(dot/H)` post, and half-rounded `gr_tail` output. Only 3 dispatches (`gr_norm` + 2 kernels)
      instead of 5. Enabled for `M <= 4` only — above `M=4` `gy = M` would re-read q8 weights per row (worse than FP16 `W_eff` GEMV).
      Measured `-31.4%` (`M=1`) and `-31.8%` (`M=3`) on batched GPU timings. Fixed-prompt logits cosine vs old paths = **0.9973**, top-1
      and top-5 unchanged.
    - **Register-resident GDN state (`gdn.cu`)**: 512 threads per v-head (`v = tid & 127`, `bt = tid >> 7`, 32 rows each), named scalar
      `st0..st31` (never an array — glslc ignores `#pragma unroll`). Global `S` read once before token loop and written once after.
      Gotcha: `sh_rq[512]`/`sh_rk[512]` holds **4 identical copies** of the 128-vector sum, so `sh_rq[0]` must be scaled by `0.25f` before
      `inversesqrt(... + 1e-6f)` (missing this halved `iq`/`ik` and caused relL2 ~0.5 in unit test). After fix: `relL2 ~2.3e-7` vs
      `gdn_recur` for `M=1..64` with/without hist; GPU time `-46.2%` at `M=1` and `-75.3%` at `M=4` (state traffic eliminated across chunk).
    - **Process priority**: sibling `serve_model.py` calls `SetPriorityClass(GetCurrentProcess(), 0x8000)` (`ABOVE_NORMAL_PRIORITY_CLASS`)
      noting ~12% MTP decode loss at normal priority. Adopted in `Model::load` (`STRIXWIN_PRIORITY_NORMAL=1` opt-out).
15. **Sibling `EXL3_MTP_DRAFT_VOCAB=65536` did NOT transfer to Cyber-Frost**: tested default `draft_v_cols_ = 65536` with new kernels;
    Cyber-Frost's frequent draft tokens extend above row 65536 (special/control tail from `draft_tail_start_` was still included), and
    D=2 draft acceptance fell (~0.59 vs ~0.64 avg on the 6 prompts), offsetting the smaller draft-head GEMV. Default kept at `98304`
    (`STRIXWIN_DRAFT_VOCAB=65536` available as opt-in). Sibling `serve_model.py` also defaults `num_draft_tokens=3, dynamic_draft=True`;
    strixWin `D=2` remains better than `D=3` on Cyber-Frost.
16. **Sibling measured nulls intentionally NOT ported**: `gr_mix_rows` (sibling default off, 42.0 vs 44.0 tok/s), CPU expert offload,
    CUDA/HIP block graphs, 2.05 bpw pack (PPL loss).
17. **GPU-side clock/contention drift during sustained runs**: `STRIXWIN_MTP_PROF` buckets showed identical MTP draft GPU work rising from
    ~6.5 ms to ~12.8 ms late in a ~100 s run while host `rest_ms` stayed ~1 ms (and throughput recovered to 36 tok/s in other processes).
    Host RAM for Windows is ~31.8 GB (GPU carveout ~103 GB); 67 GB `MappedFile` pack reads cause working-set trims and 60–110 s load times.
    For trustworthy A/Bs, prefer (a) batched kernel microbenchmarks with interleaved A/B reps (`bench_ported_kernels`), (b) cooled runs
    checked with `bench_wrap.ps1` `avg_bg_cores`, and discard runs where Chrome/Taskmgr/AMDRSServ consume >1 core of background CPU/GPU.
