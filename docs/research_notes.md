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

18. **Cross-repo EXL3 / Strix Halo research (2026-12-24, read-only clones under `../research_repos/`, sparse source checkouts)**:
    - **[Yamz-Labs/kyojin](https://github.com/Yamz-Labs/kyojin/tree/main/exllamav3)**: ExLlamaV3 fork starting from `vcruz305/exllamav3-amd`
      (its `doc/strix-halo.md` carries the same Strix Halo kernel notes: STG pad `gcd(S,32)=1` +10% decode, int8 HC mixers to 40 tok/s,
      verify width fit `ms/fwd ≈ 32.4 + 9.04*rows` driven by marginal unique expert bytes per extra row) plus later host/graph/depth-gate
      work. Notably its own `strix-halo.md` reports `D=2` (`ndt=2`) static beating dynamic on favourable prompts (47.3 tok/s) and dynamic
      `ndt=3 dc=0.6` default ~42.5 six-prompt mean; extra verify rows are not free because unique expert count scales with rows. `hipsp/`
      contains sparse/MLA probes (`occ.cu`, `sp_mla.cu`, `wpeak.cu`).
    - **[jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo)**: native C++/HIP + Rust engine supporting Qwen4-35B-A3B
      EXL3 (`5.05 bpw`, `4.08 bpw HQ`, Turboderp `3.17`/`2.17 bpw`) and FP8. Headline Qwen4 EXL3: cold prefill ~3,358–4,615 tok/s (4K–32K),
      C=1 greedy MTP-7 + prompt lookup decode ~69 prose / ~108 code / ~178 copy tok/s (MTP-7 without lookup beats DFlash2 on all tested
      greedy tiers). Measured conditions differ from this Windows box: Linux, ROCm 10.2 (and 7.2.4 for some sweeps), `performance` power
      profile with 110–140 W sustained package power (2.67–2.69 GHz during 4-minute prefill soak), and `--prefill 4096` (4096-token chunks).
      Also uses `CRUCIBLE_PLE_HOST=1` (PLE table in host memory instead of VRAM), `CRUCIBLE_COMPACT_STATE=1`, conversation prefix cache,
      and adaptive wide copy spans (grow 7→11→15 tokens on full accepts; +19–25% on code copy/edit, neutral on prose).
    - **Crucible EXL3 GEMV design** (`engine/exl3/exl3.h` `LinGemvBody`, `kernels/exl3_gemv.h`, `lane_window.h`, `codebook.h`): weights are
      repacked column-block-major ("crucible order", tile `(a,b)` at `(b*A+a)*T` dwords so one wave walks contiguous memory over K); one
      wave32 per 16-column block, lane `L` owns positions `8L..8L+7` (tensor-core fragment order `row = 2(L%4)+(e&1)+8((e>>1)&1)`,
      `col = L/4+8(e>>2)`), whose 8 trellis states span one contiguous `(7K+16)`-bit window -> **3 dword loads + 2 alignbit ops per tile**
      with a register prefetch ring (`kPrefetch = 8`); `Dot2` (`__builtin_amdgcn_fdot2` on fp16 `x` and fp16 codebook pairs) with fixed
      per-lane chains and **2 `shfl_xor` reductions (masks 1, 2)** at the end; **only 2 workgroup barriers per kernel** (staging `xs`),
      not 2 per k-tile. Input transform rounds `RoundH(RoundH(x)*suh)` and output `fp16(v*kHadNorm)` (`kHadNorm = 1/sqrt(128)`).
    - **Crucible coarse low-bit draft head** (`engine/runtime/draft_quant.h`, `CRUCIBLE_DRAFT_HEAD=q4|q2`): scores draft candidates from a
      coarse 4- or 2-bit copy of head rows (one WG per 128-token block, max per block), then recomputes the best blocks from original EXL3
      tiles (`DraftQRescoreKernel`) and argmaxes only rescored logits. Their design rule is explicit: "this head changes the drafts and the
      speed, never the output" — the trunk verifies every token with the full EXL3 head. (Our strixWin earlier draft-tail `weff` bug
      violated proposal correctness on the tail rows only — fixed; it never affected target tokens.)
    - **Crucible lever-ledger nulls worth noting** (`engine/exl3/README.md`, `engine/layers/README.md`, `engine/gfx1151/README.md`):
      GDN state in bf16 = not exact; GDN VGPR fix and row-parallel GDN at R=8 = no gain; QSA key union in decode = saves only 0.02–0.15 ms;
      larger GPU pages for expert gather = no change; persistent MALL weight residency = 4.62 GB/token streams once, 32 MB cache only helps
      as staging; int8/int4 WMMA for prefill = iu8 same rate as f16, iu4 lossy for mul1; `v_sad_hi_u8` pair decode no gain in full MoE body;
      separate mul1 LUT (128 KiB) exceeds 64 KB LDS. `engine/layers/README.md` lists `int8 HC mixers` as "Not exact" (while `QWEN4.md`
      documents `LaunchHcQ8Rows` batch-row-invariant for R<=16 in specific EXL3 paths — different exactness contracts).
    - **Other repos found**: `CarouselAether/rocm_exl3` (`RDNA_NOTES.md` documents fdot2 multi-row GEMV m=2..8 cutting m=3 GEMV from 284→71 µs,
      `moe_decode` 4 launches per layer with gate+up as 2S-slot GEMV and `silu*up` folded into down's rotation, router+top-k fusion with last-
      arriving block, GEMV tiles core `v_pk_mul_lo_u16`/`v_mad_u32_u16`/`v_sad_u8` to cut VALU from 97 to 39 cycles per tile, and `rocm_wmma_gemm`
      MIT library with tuned `wmma_gemm_tuned_gfx1151.json`); `hyukudan/strix-trellis` (independent EXL3/QTIP HIP GEMV/GEMM with `SADDR` M-1
      lane plans and bit-exact multi-rank gates); `shawnshekari/strixite` (Qwen4-35B-A3B in 8-bit `strixw` ~35 GiB -> ~70 tok/s decode and
      ~3,190 tok/s prefill via WMMA + 2k–8k chunks + confidence-gated MTP; prompt-lookup on top of draft head, HIP graphs, adaptive draft
      count without confidence gate, and zero-copy logits are documented nulls there).

19. **Crucible-style wave GEMV ported to Vulkan GLSL (`exl3_gemv_wave`, `moe_expert_gemv_wave`)**:
    - Kept strixWin's existing tile order `(kt*nt_stride + b)*W` and FP32 `had_in`/`moe_had_in` and `sum_had_out`, so **no pack rebuild** and
      unchanged partial `[ks][R][N]` layout. Used `mcg_fast` for `cb==1` (Cyber-Frost is 100% `.mcg` from safetensors headers) and
      `decode_cb(code, cb)` otherwise (unlike old `exl3_linear` trellis branch which mapped non-`mcg` to `b_lut` cb1). No FP16 `Dot2`
      intrinsic in GLSL — used FP32 FMAs on `mcg` weights with FP32 `xh` (keeps strixWin FP32 input precision, avoiding half rounding of `xh`).
    - In a barrier-free kernel (`#pragma unroll` avoided via Python-emitted named scalars `a0..a11`, `n0..n11`, `wv_s_j`), we saw no
      `OpVariable` Function arrays. Partial outputs match `exl3_gemv_fast` to `relL2 ~4.4e-7` for `bits = 1..8`, `M = 1..4`.
    - Measured DRAM-scale wins: MoE GEMV `-28%` to `-34.5%`; non-expert K6 wave GEMV ~2× faster than old trellis `exl3_gemv_fast` and ~44%
      faster than FP16 `weff_gemv_b4` (`0.083` vs `0.147` ms at `K=2048,N=8192` M=1; Cyber-Frost non-expert/lm_head is K6 = 12.6 MB vs 33.6 MB FP16).
      Whole-model calibrated GPU-time A/B (`ref_gemv_ms` 0.0361 vs 0.0373 ms, ~3% clock difference): plain decode GPU time **53.12 vs 81.64 ms**
      (−35%) and M=2/M=3 pass GPU time **60.1/64.3 vs 87.5/93.3 ms** (−31%). Default domains: non-expert `M <= 4` (`STRIXWIN_NE_FP16=1` opt out)
      and MoE `M < 16` (`STRIXWIN_OLD_MOE_GEMV=1` opt out). Must NOT be used as the `M >= 16` ungrouped reference in `test_grouped` because its
      per-lane fragment sum order differs from `moe_group_gemm16` (~1e-6 partial diffs amplify to ~0.9 logit diffs; we gated it to `M < 16`
      to preserve `test_grouped`'s `max_abs_diff = 0` check).
    - Natural next step from Crucible: repack trellis tiles to column-block-major (`(b*A+a)*T`) and/or use K8/NT streaming cache behavior so
      the 3 lane dword loads stream contiguous DRAM without strided tile-to-tile steps (`b` fixed across K split currently steps
      `nt_stride*W` per tile). Our non-expert K6 wave already runs at ~150 GB/s without repacking, and sibling DRAM roofline is ~206–226 GB/s.

20. **Prefill `weff_gemm_t64` and rejected MoE micro-variants**:
    - Root cause of slow prefill (`M > 4`): `exl3_linear` looped `weff_gemv_b4` in 4-row slices -> `M/4` full weight reads per chunk (128× at
      `chunk_size=512`, ~400 GB of DRAM reads per chunk just for dense FP16 weights). `weff_gemm_t64` (64×64×32 LDS tiles, 4×4 `vec4` micro-tile,
      16 named scalar FP32 accumulators, `sh_xv`/`sh_wv` stride 17 `vec4`) runs at ~4.8 TF/s best burst (near practical gfx1151 FP32 SIMT FMA
      ceiling; sibling notes measured SIMT FMA prototypes at 4–6 TF/s and WMMA GEMMs at 5–13 TF/s on Windows Vulkan). Still 2.7–6.3× faster
      than the 4-row GEMV loop at `M=512` and passes accuracy to `relL2 ~7.9e-7` (opt out `STRIXWIN_OLD_PREFILL_GEMV=1`). Real 2,000–4,600 tok/s
      EXL3 prefill (Crucible) needs fast WMMA EXL3 GEMM + MoE WMMA tiles (`rocm_wmma_gemm` / Crucible `exl3_gemm.h`) plus 4096-row prefill
      chunks to reduce MoE group padding waste (`R + ~8*E_active` row slots per chunk; at `chunk_size=512`, `R=4096` has ~50% tail-row waste
      in 16-row expert tiles vs ~6% at `chunk_size=4096`).
    - Measured nulls in GLSL on this driver (not adopted): (a) unique-expert multi-row MoE GEMV sharing trellis across group rows (`cnt` in
      1..8, specialized loop bodies): partials were **bit-exact (`max_abs_diff = 0`)** vs `moe_expert_gemv_fast`, but ran **1.8–2.4× slower**
      (extra LDS broadcasts/accumulators per weight decode and small cross-token expert overlap at M=2–4; matches sibling's earlier
      `moe_group_gemv_fast` null); (b) fused MoE gate+up Hadamard + fused gate+up GEMV (`gy=2R`) + fused sum_had/silu: only −1.7 to −3.1% at
      M=2–4 and +7.6% slower at M=1, so rejected.

21. **Draft head int8 (`lmhead_q8_gemv`) + draft tail fix + thermal diagnosis**:
    - Per-row symmetric int8 draft head on `0..draft_v_cols_` (98304 rows, K=2048): 8 wave32 rows per 256-thread WG, 4 batched `uvec4` loads
      per K128 block, bank-free swizzled LDS `x` (`k = s*1024 + l*16 + j` -> `phys = s*1024 + j*64 + l`, bank = `lid % 32`), 5 shuffle steps,
      no inner barriers. Runs at **0.928 ms vs 1.670 ms FP16** (−44.5%, ~216 GB/s effective). Default on (`STRIXWIN_OLD_DRAFT_HEAD=1` opt out).
      Also fixed `tail.weff_u32_off` on `weff` draft path (was reading rows `0..tw` instead of tail rows). Note: `lmhead_q8_gemv` loads `x`
      from `b_x.data[xoff + ...]` (float offset `p.u5` passed as `last_off`).
    - `gr_up_q8_gate` `sh_t` 16×16 transpose (`sh_t[(tid&15)*16 + (tid>>4)]` stored, read `sh_t[j*16 + l16]`) removed 8-way LDS bank conflicts
      with bit-identical math; `gr_fn_q8` was reverted to `7cbafad` version to keep target trunk FP32 math bit-identical to `7cbafad` (HC q8
      mix remains bit-identical math to FP16 within ~1 ulp contraction differences). Target greedy outputs can still shift slightly vs
      `7cbafad` on near-tie prompts due to wave GEMV summation partition, and were coherent (`Paris...` etc.) with D=2 and D=3 both **6/6 exact**.
    - **Windows thermal/background load interference quantified**: mid-session CPU thermal zone read **85–92 °C** (`\_tz.cpuz`) and non-idle
      CPU load reached **~14 cores** (`\Process(*)\% Processor Time` sum excluding idle ≈ 13.8 cores, incl. `python`, `backgrounddownload`,
      Chrome, `omp`, DWM, Taskmgr); `bench_wrap` measured `avg_bg_cores` 1.4–4.0. Under `HP Optimized (Modern Standby)`, CPU-heavy background
      jobs consume APU package power budget and trigger GPU clock throttling: identical old code's single-command-buffer GPU timestamp span
      varied **35.6 ms (cool)** to **82.7 ms (hot/contended)** — a 2.3× difference on GPU timestamps alone. Only reference-GEMV calibration or
      tight interleaved microbenchmarks are trustworthy until the machine is cool and idle (or power plan set to performance/unconstrained
      by user choice — never modify TDR registry).

22. **Decode kernel fusion, fast QSA, and SSD-streamed PLE (2026-12-24, applied to Vulkan `strixWin`)**:
    - **Column-block-major trellis repack (`(b*kt+t)*W`, Crucible CBM order) tested and rejected**: bit-identical partials (`relL2 = 0`),
      but **slower** than row-major tiles on this AMD Windows Vulkan driver (`cbm_l` 105–159 GB/s vs row-major LDS-`xh` 178–226 GB/s on
      GDN and `lm_head` shapes; CBM also slower for MoE `down`). Row-major tiles with 8 waves per WG reading adjacent `b` blocks at the
      same `t` give better memory behavior here than per-wave contiguous CBM streams. Therefore **no trellis repack / pack rebuild**.
    - **Wave GEMV v2 (`row_l`)**: row-major tiles + LDS-staged `xh` 32-tile chunks (2 barriers per chunk, unconditional clamped staging
      loads to avoid lesson-8 `s_cbranch_execz`+`s_waitcnt` trap) + compile-time bit-width specialized shaders (`_b3`, `_b4`, `_b6`, generic
      runtime-bits LDS versions for other bits / mixed expert bits). Verified `relL2 = 0.0` partials vs original wave kernel; isolated
      `lm_head` K6 wave GEMV **1.69 ms (226 GB/s)** vs 2.09 ms before (−19%), `gdn_qkv/z/out` GEMVs ~0.065/0.035/0.035 ms (~180–193 GB/s),
      N=512/640 non-expert with `ks=16` ~0.0053 ms vs 0.0109 ms (~2x). MoE wave `_b3/_b4` with `ks=8` (gate/up `K=2048`) and `ks=2`
      (down `K<=512`) cut isolated GEMV 17–30%.
    - **Gate+up+silu pair fusion (Crucible multi-matrix `Lin` / `rocm_exl3` 2S-slot concept)**: 7 serial dispatches -> 3 per pair.
      Partials and `moe_xh` bit-exact; final `silu(g)*u` matches two `sum_had_out` + `silu_mul` to `relL2 ≈ 8e-8` (~1 fp32 ULP) in
      `test_pair_fusion` (two separate LDS arrays `sh_a`/`sh_b` for the two `HAD128_SHUF` calls avoid WAR hazards without extra barriers).
    - **Small dense lesson (`dense_small` vs `dense_wg`)**: `dense_small` (LDS x chunks, serial K loop per thread, `gx=ceil(N/128)`) was
      good for `M>16` prefill router (`0.25 ms` vs old loop `1.36 ms` at M=512) but **bad for small N at decode M** (1 WG doing a serial
      2048-K loop: N=32 measured **43 µs**, N=1 **22.6 µs**; N=256 44 µs vs old `dense_gemv_reg`+reduce 23.8 µs). Fixed with `dense_wg`
      (one 128-thread WG per output column, K-parallel lanes + shuffle/LDS sum, grid `(N, M)`): N=32 **3.6 µs**, N=1 **2.9 µs**. Kept old
      `dense_gemv_reg`+reduce for `M<=16` and N in `(64,2048]` (router 24–28 µs). Measured end-to-end via `test_model` section profile:
      `gdn_proj_qkv_z_ab` dropped **8.32 -> 4.04 ms**, `moe_router` **3.63 -> 1.84 ms**, `moe_shared` **3.07 -> 2.09 ms**, summed M=1 GPU
      section time **29.46 -> 22.77 ms** (non-profiled single-submit GPU span for M=1 via `STRIXWIN_TRACE` now **~21.3–22.0 ms**).
    - **QSA decode**: old `qsa_select` slow path (`nb_q > block_topk`, i.e. context > ~2K) ran `sel_k=512` serial argmax iterations with
      ~9 barriers each (~4,600 barriers per layer: **0.58 ms per layer at P=4096**). `qsa_select_fast` computes scores via wave-per-block
      `uvec4` loads (bitcast `uvec4` components with `uintBitsToFloat` — raw `uint*float` multiplies uint integer values, a bug caught
      during bring-up) and exact binary search on `sort_u` keys with smallest-`j` tie fill: **bit-identical mask words** vs old
      `qsa_select` on integer inputs and exact-tie inputs. `attn_qsa_fast` (256 threads, 4 KV splits per `(m,h)`, wave32 coalesced K dot
      products, 2 barriers per 32-key tile, skips `pj==0` V loads) + `attn_qsa_merge` in fixed `s` order: verified relL2 < 1e-4 vs old
      `attn_qsa` and **bit-identical output for query row `m` between plain `M=1` and verify `M=4`**.
    - **PLE streamed from SSD instead of VRAM (user requirement)**: `weights.pack` (unchanged tag/layout) keeps PLE on SSD and is
      read-only memory-mapped via existing `MappedFile` RAII (`MapViewOfFile` demand paging); `Model::forward_ple` gathers 16 rows/token
      from `last_ngram_rows_` on CPU (`bf16<<16` conversion) into mapped `ple_emb_buf_` via `memcpy`. Skips allocating/uploading 45 GB
      `ple_table_bufs_` and skips reading PLE blobs in pack cache load. Verified `ple_emb` (32,768 floats) and full logits (248,320)
      **bit-identical (`0` bit diffs)** vs `STRIXWIN_PLE_VRAM=1` (`test_ple_stream`). Peak GPU dedicated during load **67.67 -> 25.51 GB**,
      cached `Model::load` time **68.74 -> 33.74 s**, HTTP `/health` ready in **24.3 s**.
    - **Verified end-to-end results (clean GPU, no external model server)**:
      - Interleaved A/B (`ab_decode 64 2000`, 2 reps × 6 prompts alternating plain/D2/D3 with 2 s cooldowns, `avg_bg_cores=0.64`):
        plain mean **37.56 tok/s**, **D=2 mean 47.43 tok/s (12/12 exact vs plain)**, **D=3 mean 47.81 tok/s (12/12 exact vs plain)**.
        (A sequential-block `test_mtp 96` run also measured plain mean **37.77 tok/s**, all prompts 37.3–38.5, 6/6 exact D2 and D3; its
        later MTP prompts were confounded by CPU thermal soak / Chrome+kimi load.)
      - `test_grouped` with SSD PLE: `max_abs_diff_vs_ungrouped = 0` on all 4 checks, grouped prefill **397.7 tok/s (L=512)** and
        **371.6 tok/s (L=1024)** (also 419.4/392.8 tok/s measured in same pass before SSD PLE). ≥40 tok/s decode target met;
        ≥2000 tok/s prefill target still unmet (needs WMMA EXL3 GEMM and larger prefill chunks).
      - `tools/test_http.py` passed all checks against `strixwin.exe serve --mtp --max_ctx 8192 --chunk_size 512` on SSD PLE; server
        stopped cleanly (`0` `strixwin` processes). `dumpbin /dependents` clean (Vulkan + WS2_32 + CRT only).
    - **WDDM `0x141` TDR note**: recoverable LiveKernelEvent `0x141` (`amdkmdag.sys`) TDR resets (no Event 41 bugchecks / reboots;
      `exllamav3-amd` `.pyd` never loaded) occurred only when running two GPU jobs concurrently or chaining many short-lived Vulkan
      test processes back-to-back rapidly. Running one GPU process at a time (with pauses between short unit exes) ran all full-model
      gates (`test_mtp`, `ab_decode`, `test_grouped`, `test_model`, HTTP server) cleanly to completion.

23. **Long-context QSA selector and compact-index expansion (2026-12-25)**:
    - `qsa_select_long` replaces 32 full binary-search counting passes with four byte-histogram passes over the full sortable FP32 key. The resulting threshold and smallest-index tie fill are exact. `test_fast_decode` matches legacy masks for random and heavy-tie inputs and uses a CPU-sorted reference above 8,192 blocks. The same histogram in `qsa_select_fast` was **17.3% slower at 3K**, so the short-context binary selector has been restored; only the long path retains the histogram.
    - At L=35,706, histogram selection reduced prefill from **39.807 to 34.810 s** (897.0 to **1,025.8 tok/s**, +12.6%) with the same top-1 token. The MTP prefill path improved from **48.815 to 41.403 s** (+15.2%), also with the same top-1 token.
    - `qsa_pf_expand2` now processes one four-token QSA block per lane and uses an ordered subgroup/workgroup prefix scan. It preserves sorted union indices and both validity bits exactly. Isolated M=2987 expansion improved **0.102 to 0.072 ms**; the full long-prefill wall difference was within run-to-run noise.
    - Measured nulls rejected: four-wave split-K QK in `attn_qsa_gqa2_pf` was **21.685 vs 21.353 ms**; shuffle-reduced `gr_norm` was **10.1 vs 5.2 us** at decode M=1. The previous kernels remain in use.

24. **Adaptive narrow HC-down WMMA split-K (2026-12-25)**:
    - The `WMMA_SK_BENCH=1` mode in `test_wmma` interleaves regular, split-K 1/2/4/8/16, rotates 16 non-overlapping weight copies, and cross-checks outputs. At M=512, split-K 4 remained best (**0.103 ms**). At M=2987, split-K 2 won (**0.986 ms vs 1.029 ms** for split-K 4). At M=4096, regular WMMA won (**1.251 ms vs 1.336 ms**); regular also won at M=2048.
    - The default now uses split-K 4 below M=2048, split-K 2 for partial tiles at M>=2048, and regular WMMA for full 128-row tiles at M>=2048. `STRIXWIN_OLD_WMMA_SK=1` restores fixed split-K 4.
    - After restoring the faster short-context binary QSA selector, two-warm-prompt wall means were **1188.3 adaptive vs 1189.7 fixed tok/s** (neutral), with a small adaptive GPU-time edge. Retain the adaptive schedule for its isolated wins; long wall-clock runs during this phase were excluded because sustained thermal throttling dominated both paths.

25. **RDNA4 recipe-inspired GDN and HC boundary fusion (2026-12-25)**:
    - Source reviewed read-only: [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes), especially direct GDN convolution reads, fused residual-site normalization, and launch-count reductions. Implementations are native strixWin GLSL/Vulkan.
    - `gdn_recur_reg_conv` fuses causal convolution into the register-resident recurrence for non-history decode at M<=4. Only one value head in each K/Q sharing group writes final Q/K convolution state. Output, recurrent state, and convolution state are **bit-exact** against `gdn_conv + gdn_recur_reg` at M=1/3/4. Interleaved kernel timings improved **3.7–7.1%** in the retained run. Default on; `STRIXWIN_OLD_GDN_CONV=1` opts out.
    - `gr_apply_norm` defers an HC residual apply into the next HC input norm. Eight named register values per lane preserve the original partial-sum order; streams and normalized output are bit-exact at M=1/3/4. It removes one launch and one full streams read, reducing the boundary from **4.3–4.8 us to 1.7–2.1 us**. Pending applies flush before every non-HC consumer. Default on; `STRIXWIN_OLD_HC_APPLY_NORM=1` opts out.
    - Full-model `test_mtp 16` passed 6/6 exact for D=2 and D=3. `ab_decode 64 2000` passed **12/12 exact** at both depths with mean **38.752 plain / 46.996 D=2 / 44.593 D=3 tok/s** and `avg_bg_cores=0.32`. Plain improved over the earlier 37.56 mean; MTP differences were neutral to thermally lower, so no MTP speedup is claimed.

26. **Inline-Hadamard K6 wave GEMV tested and reverted (2026-12-25)**:
    - A shape-gated M=1 prototype combined `had_in` with `exl3_gemv_wave_b6`, using FP32 LDS and eliminating chunk-staging barriers. After correcting full-K LDS indexing, partials were bit-exact at K=256/N=640, K=2048/N=512, and K=2048/N=8192.
    - K=256/N=640 improved **4.7 to 3.5 us**, but production K=2048 regressed: N=512 **7.6 to 11.2 us (+46.4%)** and N=8192 **39.3 to 50.6 us (+28.7%)**. Each output/K-split workgroup recomputes the full transform. The K=256 win has no relevant non-expert decode consumer because HC uses Q8 kernels, so the shader, host dispatch, and benchmark changes were removed.

27. **MoE inline Hadamard and paired prefill conversion nulls (2026-12-25)**:
    - A K=512 MoE down prototype fused per-expert `moe_had_in` into `moe_expert_gemv_wave_b4`. Partials were bit-exact at production R=8/KSPLIT=2, but interleaved timing regressed **19.8 to 20.7 us (+4.9%)**. The shader and opt-in host dispatch were removed.
    - A prefill `exl3_linear_pair` extension reused one FP32-to-FP16 conversion for the second projection. Logits and top-1 tokens were unchanged, but two-warm-prompt throughput was **1211.45 with reuse vs 1211.81 tok/s without** (neutral, no GPU-time edge). This change was also removed rather than retained without a measured win.

28. **One-entry exact prompt-prefix cache (2026-12-25)**:
    - Inspired by the cached-prefix TTFT results in `exl3-rdna4-recipes`, implemented independently in strixWin. The HTTP prefill path saves one post-prefill state and restores it when its prompt is an exact prefix of the next prompt and MTP mode matches. Only the suffix is processed; exact repeats process no transformer chunks.
    - State includes all GDN convolution/recurrent buffers, PLE convolution state, used K/V/indexer/pooled-key ranges, GPU logits, host logits/history, MTP KV position, and retained trunk stacks. Cache buffers are separate from live generation state. Save and restore use batched device-to-device copies, and save cost is included in cold prefill timing. Attention buffers grow with used length rather than duplicating full max-context allocations; caching is skipped above 16 GiB of attention state.
    - MTP, 3,746-token exact repeat: TTFT **4.148 to 0.0231 s**. A 3,759-token prefix+suffix request ran in **0.169 s**, versus **4.097 s** uncached. Outputs matched exactly for cold/repeat/prefix+suffix sequences. Plain greedy, 3,506-token exact repeat: **3.927 to 0.00559 s**; prefix+suffix **2.749 to 0.115 s**, also output-exact.
    - Default on with `STRIXWIN_NO_PREFIX_CACHE=1` opt out. `/metrics` and request logs expose cache hits and reused tokens. The full HTTP suite passed in cached MTP and default modes, including determinism, streaming, stop strings, concurrency, and cache metrics.


29. **Shape-selective small-M non-expert projections (2026-12-26)**:
    - `wgemm_wmma_m16` uses one 16x128 FP16 cooperative-matrix tile with four waves and optional split-K, replacing up to four four-row GEMV weight passes. At M=8, retained split-K timings are K=8192/N=256 **0.019 ms** (0.040 ms previous GEMV), K=2048/N=512 **0.010 ms** (0.026 ms), K=512/N=2048 **0.009 ms** (0.036 ms), and K=256/N=8192 **0.015 ms** (0.090 ms). Large-K wide projections remain on four-row GEMV because their 16-row WMMA versions were slower.
    - `weff_gemv_b8` reads each vocabulary-head weight once for eight rows using named accumulators and one shared reduction sweep. The full-vocabulary K=2048/N=248320 head improved at M=8 from **29.48 to 14.20 ms**. Applying the same kernel broadly was slower, so it is restricted to the full-vocabulary head at M=5..15.
    - Five matched warm 13-token HTTP requests averaged **0.201 s TTFT with the new paths versus 0.226 s with `STRIXWIN_OLD_SMALL_M=1`** (+11%). Generated tokens matched exactly. Partial-row WMMA tests passed at M=5/8/15/16 and split-K tests at M=8; eight-row GEMV passed at M=5/8/12/15 with maximum absolute error below **4e-7**. A one-block split-K LDS parity bug was fixed by making buffer parity relative to `k_begin`.
    - Rejected and removed: direct global cooperative-matrix B loads were slower than LDS weight staging; split-K on large-K wide 16-row WMMA also regressed. `STRIXWIN_OLD_SMALL_M=1` provides an end-to-end A/B opt out.


30. **16/32-row WMMA coverage through M=32 (2026-12-26)**:
    - `wgemm_wmma_m32` computes one 32x128 tile with four waves, named cooperative matrices, double-buffered LDS, and optional split-K. CPU-relative tests passed at M=17/24/31/32 and all production projection shapes. At M=24, shared gate improved **0.076 to 0.033 ms**, narrow HC-down **0.303 to 0.022 ms** with split-K 16, and K=4096/N=2048 **0.396 to 0.292 ms** with regular WMMA.
    - The M=16 path now uses the existing 16-row tile for short-K, narrow, and K>=4096/N<=2048 shapes. M=17..32 uses the 32-row tile for the same regions. Wide K=2048 projections and the full-vocabulary head retain the 128-row tile at M>=16; at M=24 the vocabulary head measured **20.497 ms on the 128-row tile versus 26.109 ms on m32**.
    - An M=16 wide-K=2048 four-row GEMV experiment was rejected despite isolated kernel timings: warm 16-token TTFT regressed to **0.598 s versus 0.269 s baseline**. The rule was removed and the final server was rebuilt and retested.
    - Final matched warm-request TTFT means (optimized versus `STRIXWIN_OLD_SMALL_M=1`): M=16 **0.2139 vs 0.2695 s**, M=24 **0.2592 vs 0.2961 s**, and M=31 **0.2265 vs 0.3251 s**. Generated tokens matched exactly in all cases. The full HTTP suite passed on the retained build.


31. **64-row WMMA coverage through M=64 (2026-12-26)**:
    - `wgemm_wmma_m64` uses eight waves to compute a 64x128 tile, halving per-wave row work versus the 128-row kernel. CPU-relative tests passed at M=33/48/63/64 and all production shapes. At M=48, regular shared gate improved **0.077 to 0.041 ms**, split-K shared gate reached **0.017 ms**, narrow HC-down reached **0.031 ms versus 0.319 ms**, and K=4096/N=2048 improved **0.511 to 0.463 ms**.
    - Host dispatch retains the 128-row tile for wide K=2048 and full-vocabulary projections; the isolated wide-K m64 margin was too small to adopt without end-to-end evidence. Short/narrow and K>=4096/N<=2048 shapes use m64 at M=33..64.
    - Two optimized TTFT runs gave warm M=35/M=48/M=63 means of **0.2743/0.2798/0.2921 s** and **0.2488/0.2267/0.2694 s**. Their two-run averages were **6.3%/6.9%/9.6% faster** than the respective 0.2790/0.2721/0.3105 s baseline means. Generated tokens matched exactly in every request. The full HTTP suite passed on the repeated optimized run.

32. **MoE inner-loop and QSA exponential-reuse probes (2026-12-26, all rejected)**:
    - A fresh three-prompt profile was contaminated by WSL using roughly **3–4.5 CPU cores** on the shared APU. Traced throughput was only **484.9/631.2/418.6 tok/s**, and an untraced repeat was **482.9/622.7/285.9 tok/s**. These wall results are excluded from performance claims. The least-contended trace still identified `hc_down` (**959.8 ms**), GDN recurrence (**599.7 ms**), MoE gate/up (**588.5 ms**), and QSA preparation/attention (**338.9 ms**) as major sections.
    - `test_moe2` now supports `MOE_BENCH_ONLY=1` and optional `MOE_BENCH_M=2987` to skip its expensive CPU-reference cases. At M=2987, the initial six-kernel layer timing was **25.968 ms**, including **12.720 ms** gate/up and **4.821 ms** down.
    - Wave-private MoE epilogue drains replaced workgroup barriers with subgroup barriers, but separate-process gate/up timings were **12.756/13.701 ms versus 12.720 ms** baseline and were not consistently faster. Reverted.
    - Double-buffering the shared MoE A tile removed one workgroup barrier per K step. It was bit-exact (**0** differences), but same-process interleaved gate/up timing regressed from **12.135 to 15.868 ms average**. Reverted.
    - Padding each MoE B matrix from 16 to 20 halfs was bit-exact but regressed interleaved gate/up from **13.289 to 13.601 ms average**. Native-FP16 A staging was also bit-exact but neutral in a heavily throttled run (**33.756 versus 33.779 ms average**), with no evidence of a win. Both variants were removed.
    - Reusing each QSA softmax exponential for `sh_p` instead of evaluating it twice regressed interleaved attention from **27.575 to 28.283 ms average** and did not preserve every output bit on this driver. Reverted; the original `attn_qsa_gqa2_pf` and all production MoE shaders remain unchanged.

33. **Long-QSA first-histogram fusion probe (2026-12-26, rejected)**:
    - At 90K tokens, the one-entry cache is approximately **4.7 GB** including trunk and MTP attention state, so the 16 GiB cache-size guard does not explain a miss. A miss requires an exact-prefix mismatch, MTP-mode mismatch, or replacement by the sole newer entry; partial shared prefixes are not searched.
    - An interleaved 256-row/90K-context selector benchmark first compared two copies of `qsa_select_long`: **7.831 versus 8.170 ms average** established roughly 4% run noise. Fusing the high-byte histogram into score generation removed one full score-scratch read pass and preserved **all score and mask bits**, but regressed to **12.493 ms versus 11.511 ms average** under heavier load. Shared-memory atomic latency on the score critical path outweighed the saved pass. The experimental shader and benchmark changes were removed; production selection remains unchanged.

34. **Two-entry LRU prompt-prefix cache (2026-12-26, retained)**:
    - The single cache entry became two independent state entries by default. Restore chooses the longest exact saved prefix with matching MTP mode, breaking equal-length ties by recency. Save updates an identical existing entry, uses an invalid entry, or evicts the least-recently-used entry. `STRIXWIN_PREFIX_CACHE_ENTRIES` selects 1–4 entries (default **2**); the 16 GiB attention-state guard remains per entry.
    - `tools/test_http.py` adds an output-exact `A → B → A` regression. The full HTTP suite passed with the third request reusing all **9** tokens; this sequence necessarily misses with one entry.
    - A 3,098-token MTP `A → B → A` run reused all **3,098** tokens on the third request, returned the same token as cold A, and measured **0.0235 s TTFT / 0.0289 s end-to-end**. Cold A/B requests took **20.57/6.10 s** under varying background load, so only the cache-hit TTFT and behavioral improvement are claimed. Both servers were stopped after testing; no GPU processes remained.

35. **FP16 K/V mirrors for compact-index prefill attention (2026-12-26, retained)**:
    - Investigation of the reported 428 tok/s OMP serving rate found that the earlier 1,189 tok/s figure was single-request plain prefill near 3K tokens, while OMP issued concurrent long-context MTP requests. Under WSL/Docker background load of roughly four CPU cores, isolated 37K plain-prefill runs measured **308.1/390.6 tok/s**. This established that the lower serving rate was reproducible without OMP.
    - Nested GPU trace labels split `attn_prep_qsa` into selector, expansion, and attention. At later 4,096-token chunks, compact-index attention dominated at up to **6.23 s**, versus **1.53 s** for selection. Expansion remained below 23 ms.
    - `attn_qsa_gqa2_h16_pf` reads FP16 mirrors of K/V directly instead of gathering FP32 values and converting them on every reuse. The rounding is identical, and the prototype was **bit-exact** at both short history and 28K history. Kernel time at M=2987 improved **37.985 → 28.420 ms** without history and **148.333 → 75.919 ms** with 28K history (**48.8% faster**).
    - The model converts each new K/V chunk once with `f32_to_f16`; decode retains the FP32 `attn_qsa_fast` path. Prompt-prefix entries save and restore both mirrors, and the 16 GiB guard accounts for them. `STRIXWIN_OLD_QSA_H16=1` disables mirrors and restores FP32 prefill gathers.
    - Across a traced 37K prompt, QSA attention time fell from approximately **24.9 to 12.9 s**. Full wall throughput stayed neutral in matched-length runs (**390.6 versus 383.1 tok/s**) because other sections slowed under changing background load, so no end-to-end wall improvement is claimed. The long-prefill top-1 token remained 23, and the full HTTP/MTP suite plus the A-B-A prefix-cache regression passed.

36. **Prompt-prefix capacity, deferred TTFT snapshot, and overlapped SSD PLE gather (2026-12-26, retained)**:
    - Serving measurements on the previous two-entry cache showed the usability failure directly: three unique ~3K prompts filled the LRU, and replaying the first prompt missed and re-prefilled in **2.845 s**. Continuation of the live session still reused **2,976** tokens in **0.139 s**. OMP traffic during the same session also issued cold **16K–84K** prompts, including an **84,057**-token prefill at **151.3 s TTFT / 556 tok/s**.
    - Default cache capacity is now four entries, with the existing short-prompt rule that prompts below 2,048 tokens do not evict longer sessions. Saved entries are also kept under an **8 GiB** total attention-state budget, in addition to the per-entry 16 GiB guard. Greedy serving records GPU argmax in the last prefill chunk, emits the first token, then copies the prompt snapshot, so streaming TTFT no longer waits on the cache transfer.
    - SSD PLE gather for `M >= 256` prefetches touched pages, unpacks on four CPU threads, and overlaps that host work with the first transformer block. `STRIXWIN_OLD_PLE_OVERLAP=1` restores the serial path. `test_ple_stream` SSD vs VRAM dumps remained bit-exact.
    - Exclusive unprofiled `bench_prefill` on a quiet machine measured plain 3K throughput **1,218.0 / 1,244.6 / 1,232.2 tok/s** with top-1 **22/23/24**. The serial-PLE A/B measured **1,203.8 / 1,233.5 / 1,233.8 tok/s**, so the overlap is retained as correctness-preserving host work rather than a claimed kernel win. MTP `bench_prefill` measured **972.2 / 1,047.9 / 1,054.4 tok/s**.
    - Rebuilt HTTP serving, temperature 0, max_tokens 1: three cold ~3K prompts took **3.038 / 2.902 / 2.923 s** (**979.6 / 1,025.8 / 1,018.4 tok/s**). Replaying those three prompts reused every token in **0.017 / 0.031 / 0.033 s**. A 2,976-token prefix plus suffix reused the prefix in **0.189 s**. A 17,709-token prompt took **18.313 s / 967.0 tok/s**, exact repeat **0.059 s**, and prefix continuation **0.279 s**. `test_mtp.exe 96` remained **6/6** exact. The full HTTP suite passed on a fresh cache, including A-B-A reuse of 9 tokens.


37. **Long-context QSA experiment matrix (2026-12-26)**:
    - Quiet baselines before this matrix: 36,570-token plain prefill **32.197 s / 1,135.8 tok/s**; FP16 compact-index attention at M=2,987 with 28K history **59.808 ms**. `test_fast_decode` now supports `QSA_BENCH=1`, `QSA_BENCH_M`, `QSA_BENCH_INNER`, and `QSA_CORRELATED` for interleaved selector comparisons with mask checks.
    - **Retained exact crossover:** at M=256, histogram versus binary selection measured **0.229 vs 0.459 ms at 4K**, **0.413 vs 0.907 at 8K**, **0.736 vs 1.793 at 16K**, and **1.552 vs 3.616 at 32K**, with zero mask differences. Small-M behavior differs: at M=1/16, binary remains better or neutral below 8K–16K. Production therefore uses histogram above 512 blocks only for M>=64; smaller batches retain the old threshold. `STRIXWIN_OLD_QSA_EARLY_HIST=1` opts out. Matched 36,570-token A/B improved **32.166 to 30.740 s (1,136.9 to 1,189.7 tok/s, +4.7%)**, with identical top-1 logit.
    - **Rejected exact multi-query scoring:** two- and four-query workgroups shared pooled-key loads and preserved masks at valid production sizes, but register pressure and grouped selection outweighed reuse. At M=4,096/32K, q2/q4 measured **18.994/22.422 ms versus 18.010 ms** for the original histogram kernel. Both shaders were removed.
    - **Rejected four-token compact-index attention:** four-token expansion improved **0.546 to 0.419 ms**, but shared-list attention regressed **57.824 to 103.224 ms** at 28K history because larger unions increased tile work. Outputs were close (`relL2=2.521e-05`) but not bit-exact. With shared masks the combined path was neutral (**28.335 vs 28.258 s**), so all four-token attention changes were removed.
    - **Opt-in approximate shared masks:** `qsa_select_long_share4` scores only each group's last query and copies its mask. It roughly halves selector time. Independent random queries have poor recall, while correlated queries measured **98.34–99.44%** recall above 3K. Real 36,570-token prefill improved **30.740 to 28.258 s (1,189.7 to 1,294.1 tok/s, +8.8%)**. Three real seeds retained top-1 **22/23/24**, but logits changed, so `STRIXWIN_QSA_SHARE4=1` remains opt-in and off by default.
    - **Rejected deferred final-chunk MTP:** normal 36,570-token MTP prefill took **35.038 s**. Deferring the final MTP pass plus its required first speculative round took **37.044 s**, with **0.600 s** in that round; effective deferred TTFT **36.444 s** was worse because final-chunk trunk-stack download/upload cost exceeded the saved pass. The variant was removed after confirming the same top-1 logit.


38. **Sustained 32K throttling and prefill attention-budget probe (2026-12-26)**:
    - Repeated identical 35,034-token MTP prefills measured **103.648 then 69.359 s**, showing that run order alone did not explain the serving slowdown. A traced repeat took **59.851 s** with **1.11 average background CPU cores**. Across its chunks, `hc_down` grew **555 to 2,459 ms** despite similar shapes, while QSA attention grew **340 to 1,979 ms** and selection **45 to 590 ms**. The whole-model `hc_down` growth establishes sustained throttling/contention rather than only QSA scaling.
    - After a 90-second GPU cooldown, the same untraced MTP prompt recovered to **39.104 s / 895.9 tok/s** with **0.70 background cores**. The hot traced result was **585.4 tok/s**. These conditions must accompany long-prefill comparisons.
    - `STRIXWIN_QSA_PREFILL_BUDGET=N` now provides an opt-in prefill-only attention-budget override; decode retains the checkpoint path. At 35K MTP, budget 1,024 measured **32.366 s / 1,082.4 tok/s**, budget 512 **30.501 s / 1,148.6 tok/s**, and budget 256 **29.575 s / 1,184.6 tok/s**, versus the cooled default **39.104 s / 895.9 tok/s**. All retained top-1 token 22, with different logits. Budget 1,024 also preserved all three known 36.5K top-1 tokens **22/23/24**.
    - Budget 1,024 combined with `STRIXWIN_QSA_SHARE4=1` measured **31.054 s / 1,128.2 tok/s** under lower background load; this is not claimed as an additional isolated win. The override remains off by default because reduced attention is approximate and quality has only been checked with long-prefill top-1 probes.


39. **Chunk-size and active-mask-clearing probes (2026-12-26)**:
    - A cooled 35,034-token MTP run with `chunk_size=2048` measured **55.083 s / 636.0 tok/s**, versus the 4,096-chunk cooled baseline **39.104 s / 895.9 tok/s**. Top-1 remained 22. The 2K configuration is rejected; 4,096 remains the default.
    - Production selector rows are sized for the full configured context (4,098 mask words at 131K), although only eligible history words are read. `QSA_MASK_WORDS` benchmark support simulates this layout. Separate full-row versus active-range probes suggested up to 19% selector overhead at short history, but interleaved old/new timing is the retained evidence.
    - Sparse `qsa_select_fast`, `qsa_select_long`, and optional `qsa_select_long_share4` now support active-range clearing through push field `u9`. Used mask bits remain exact and the full selector suite passes. At M=256, active clearing was neutral to 5% slower; production therefore retains full clearing below M=1,024.
    - At M=4,096/32K with 4,098-word rows, active versus full clearing measured **22.220 vs 24.884 ms average** and **19.549 vs 20.034 ms best** (about 12% average or 2.5% best-time improvement). It was neutral at 16K and within a few percent at shorter lengths. Active clearing is enabled only at M>=1,024; `STRIXWIN_OLD_QSA_MASK_CLEAR=1` opts out. A cooled end-to-end 35K run measured **35.219 s / 994.8 tok/s** with identical logits, but had lower background load than the earlier 39.104 s baseline, so only the interleaved kernel win is claimed.


40. **Dense active-mask initialization (2026-12-26, retained)**:
    - Extended item 39 so large-batch dense selectors also fill only active history words. Small-M direct selector tests retain full-row behavior, and benchmark mask comparison now checks every readable word rather than unused configured-context tail words.
    - Interleaved old/new M=4,096 timing with 4,098-word rows measured **1.110 vs 0.950 ms at 2K**, **1.108 vs 0.905 at 3K**, **1.171 vs 0.996 at 4K**, and **3.939 vs 3.722 at 8K** (16.9%, 22.5%, 17.5%, and 5.8% old/new ratios respectively). SixteenK/32K were neutral. Readable mask differences were zero.
    - A cooled 35,034-token MTP run improved from the sparse-only mask version **35.219 s / 994.8 tok/s** to **33.581 s / 1,043.3 tok/s** (+4.9%), despite **0.61 versus 0.49** average background cores. Top-1 logit remained **18.4748** exactly. This complements the exact early-histogram and reduced-work sustained-prefill changes.


41. **Shared-memory histogram score probe (2026-12-26, rejected)**:
    - `qsa_select_hist_shared` kept the exact FP32 score arithmetic and four-pass histogram but replaced global score scratch with a 32 KiB workgroup array. Readable masks matched exactly. At M=256 it was **2.1–2.4x slower** than global scores across 3K–32K.
    - At M=4,096, shared/global score time ratios were **3.95x at 2K**, **3.37x at 3K**, **2.69x at 4K**, **3.12x at 8K**, **2.49x at 16K**, and **2.41x at 32K**. Occupancy loss outweighed saved global traffic. The shader and benchmark variant were removed; production remains unchanged.


42. **Parallel attention row-max probe (2026-12-26, rejected end to end)**:
    - An eight-lane-per-row maximum reduction preserved every output bit. Isolated interleaved FP16 attention measured **64.096 vs 61.275 ms average** at 28K history (4.6% faster) and **22.807 vs 22.191 ms** without history (2.8% faster); best-time gains were smaller.
    - The isolated win did not transfer to production. On the same 35,034-token MTP prompt, pmax measured **34.376 s**, while its matched opt-out measured **33.743 s** with nearly identical background cores (**0.44/0.42**). The serial-max version was also 1.9% faster end to end. The pmax branch, production knob, and benchmark variant were removed.


43. **Ordered histogram tie scan (2026-12-26, retained exact kernel win)**:
    - The serial 256-entry tie loop was replaced by a workgroup-ordered subgroup prefix scan. An initial subgroup-ballot rank implementation missed ties deterministically and was corrected using the same `subgroupShuffleUp` prefix primitive as compact-index expansion. Final random and heavy-integer cases match all readable mask words.
    - At M=256, prefix tie selection was **12–31% faster** on random scores and **9.6–36% faster** on heavy ties. At M=4,096 it was **5–7% faster at 16K–32K**, but **5% slower at 8K**; smaller batches won throughout. Production enables it for M=64..1023 and for larger batches only at 4,096+ blocks. `STRIXWIN_OLD_QSA_TIE_SCAN=1` opts out.
    - Matched 35K MTP A/B measured **33.480 s with scan versus 33.539 s without**, with identical logit **18.4748**. This 0.2% difference is noise, so only the exact isolated selector win is claimed, not an end-to-end improvement. `QSA_TIES=1` retains the heavy-tie benchmark mode.


44. **Shared-mask ordered tie scan (2026-12-27, retained kernel win)**:
    - Extended item 43's validated prefix scan to `qsa_select_long_share4`. Old/new shared masks match exactly in every readable word, so the approximation itself is unchanged.
    - At M=256, shared-mask selector time improved **28–42%** across 3K–32K. At M=4,096 it improved **12.8% at 2K**, **11% at 3K**, **8.4% at 8K**, and **8% at 32K**; 4K was neutral and 16K was mixed. Shared-mask production scanning starts at 2,048 blocks, versus 4,096 for the exact selector.
    - Combined share4/budget-1024 MTP output retained top-1 logit **18.013**. Timing runs were **34.528 s at 0.54 background cores** and **58.541 s at 1.35 cores** with the scan disabled; the second run's contamination makes the end-to-end comparison inconclusive. Only the interleaved kernel win is claimed.


45. **Binary-selector and small-M tie scan (2026-12-27, retained exact kernel win)**:
    - Extended the ordered prefix scan to `qsa_select_fast`. Old/new binary and histogram masks match exactly in random and heavy-tie benchmarks.
    - Binary-selector timing improved **15–40% at M=1**, **35–44% at M=16**, and **27–42% at M=64**. Small-M long-histogram cases also improved throughout, so binary selection now enables the scan at every eligible M, and long selection enables it for all M<1,024. Existing large-M context thresholds remain unchanged.
    - The production opt-out is still `STRIXWIN_OLD_QSA_TIE_SCAN=1`. This is claimed as an isolated exact selector improvement; no long-decode throughput gain is quoted without a separate sustained long-context decode A/B.


46. **Long-context decode A/B attempt (2026-12-27, inconclusive)**:
    - A 13,301-token prompt was generated once and replayed three times from the exact prefix cache with 64 completion tokens. Every response hash matched. Cached TTFT was **0.034–0.138 s**, confirming cache restoration worked.
    - Cached decode rates were **2.53 / 4.25 / 1.64 tok/s**, with request times **25.67 / 15.22 / 39.31 s**. The extreme non-monotonic throttling makes a tie-scan decode A/B invalid. The server was stopped and the comparison was not attempted. Small-M tie scan retains only its exact isolated selector claim; no long-decode throughput gain is quoted.


47. **Cooled long-context decode A/B (2026-12-27, successful retry)**:
    - Replaced item 46's hot 13K/64-token test with a 7,601-token prompt, 32 completion tokens, 180-second cooldowns, and four cached repetitions. Every response SHA-256 prefix was **8dcc0d84552bfbc9** in both modes.
    - `STRIXWIN_OLD_QSA_TIE_SCAN=1` cached decode rates were **26.962 / 27.013 / 27.589 / 27.285 tok/s**, mean **27.212**. Enabled scan rates were **28.013 / 28.068 / 26.670 / 27.442 tok/s**, mean **27.548**, a **1.2% improvement**.
    - Mean cached client time improved **1.2231 to 1.2062 s** (1.4%). Cached TTFT was approximately 7 ms in both modes. This supports a small real long-context decode benefit in addition to the isolated exact selector win.


48. **Parallel histogram-bin scan (2026-12-27, rejected)**:
    - A workgroup prefix scan replaced the single-thread descending 256-bin cumulative scan. The first implementation failed exact threshold/mask checks and was also **2–16% slower** across M=256 cases. With no performance upside to justify further debugging, the branch and benchmark variant were removed. The serial bin scan remains unchanged.


49. **Compact long-context prompt snapshots (2026-12-27, retained)**:
    - Baseline `c1c98fe` duplicated FP16 K/V mirrors in every prompt-cache entry and enforced an 8 GiB total attention-state budget. With MTP, a 90K entry required about 6.25 GiB, so saving the generation frontier evicted the original prompt; near 115K, no entry could be retained.
    - Prompt entries now store only FP32 K/V, raw indexer keys, and pooled keys. FP16 mirrors are regenerated by the existing `f32_to_f16` path when a subsequent prefill needs them. The total budget defaults to 16 GiB and is configurable with `STRIXWIN_PREFIX_CACHE_GIB=4..32`; the per-entry 16 GiB guard remains.
    - A 19,381-token MTP cold/repeat pair returned `" Section"` in both runs. Cold TTFT was **20.306 s** at baseline and **18.925 s** after the change; repeat client time improved **0.1166 to 0.0620 s** (repeat TTFT **0.00068 to 0.00064 s**). A structural five-token suffix reused all **19,381** tokens and reached TTFT in **0.08799 s**. An earlier raw-text suffix missed because BPE changed the boundary token, so it was not a valid prefix-continuation measurement.
    - The decisive 95,281-token MTP test generated one token, then repeated the original prompt. The repeat reused all **95,281** tokens, returned the same token `3`, and measured **0.2140 s client / 0.0007902 s TTFT**, versus **104.415 s cold TTFT**. This verifies prompt and generation snapshots coexist where the old budget evicted one.
    - `test_core`, solo `test_fast_decode`, the complete HTTP suite, and `test_mtp 96` passed. MTP was **6/6 exact** for D=2 and D=3; this cooled run measured **34.48 plain / 43.06 D2 / 40.12 D3 tok/s** at **0.36** average background cores. One initial `test_fast_decode` launch returned the known device-churn `VkResult=-4` and passed solo after a 10-second pause. Dependencies remain Vulkan/Win32/CRT only.


50. **Semantic chat-prefix checkpoints (2026-12-27, retained)**:
    - `Tokenizer::encode_chat` can now emit exact token checkpoints derived from template byte boundaries. Checkpoints cover the leading system/tool prompt when it is at least 256 tokens and the start of the last user message in a multi-message conversation. Ordinary short single-message chats have no additional split. `test_core` verifies unchanged IDs and that both checkpoint prefixes equal independently rendered system/history tokens.
    - `Model::prepare_prompt_prefill` prefills to each semantic boundary, saves that exact prefix, and continues with the suffix. The HTTP server carries the checkpoints through non-streaming and SSE requests. The existing complete-prompt and generation-frontier saves remain in place.
    - In a 7,017-token MTP chat request with a stable 300-rule system message, changing only the final question reused **7,000 tokens** and reduced TTFT from **6.5576 s** cold to **0.1794 s**. Repeating the changed request reused all **7,017 tokens**, returned the same content `"**"`, and measured **0.0006605 s TTFT**. Cold wall time was **6.647 s**, changed-question wall time **0.2557 s**, and exact-repeat wall time **0.0158 s**.
    - `tools/test_http.py` now includes this changed-question regression. The complete HTTP suite passed with **7,000/7,017** semantic reuse; `test_core` and solo `test_fast_decode` passed. `test_mtp 96` remained **6/6 exact** for D=2 and D=3 and measured **35.72 plain / 44.85 D2 / 42.07 D3 tok/s** in this run.
    - An initial full-suite invocation after the semantic benchmark failed its short A-B-A assertion because all four entries held protected long sessions. This is the documented short-prompt eviction policy, not a restore failure. A fresh-cache suite passed, and the final combined suite including semantic reuse passed.


51. **Cost/acceptance-adaptive MTP depth (2026-12-27, rejected)**:
    - A separate `mtp_adaptive_round()` prototype learned depth-conditioned acceptance and per-width round cost, considered widths 1–7, used widths 2/3/1 as initial probes, and probed the least-sampled width among 1–4 every 16 rounds. Fixed production D=2/D=3 remained the control.
    - The cooled interleaved `ab_decode 64 2000` run reported **12/12 exact** adaptive outputs. However, mean adaptive decode was **42.735 tok/s**, versus **47.698 tok/s fixed D=2** and **39.983 plain**. Adaptive was **10.4% slower than D2**. Average background cores were **0.36**, and both fixed and adaptive arms ran in the same interleaved process.
    - Probe overhead and changing verify widths outweighed the small increase in tokens per round. The adaptive implementation and benchmark switch were removed. Fixed D=2 remains the production control.


52. **Exact suffix/prompt lookup speculation (2026-12-27, retained opt-in)**:
    - Added a lookup drafter that finds the most recent earlier occurrence of the last two committed tokens plus the pending token, proposes up to three following tokens, and verifies them through the existing all-logits target path with rollback. It runs without MTP prefill and falls back to plain AR when no match exists. `--prompt_lookup` enables it in CLI/server greedy mode and takes precedence over MTP.
    - The first seven-draft prototype was only **10/12 exact** on general prompts. The two repetitive capital-city mismatches coincided with M=5..8 verification, whose projection kernels use different numerics from serial decode. Restricting lookup to three drafts (verify M<=3) produced **12/12 exact** outputs on both general and copy suites.
    - General interleaved results: **39.948 plain / 47.407 D2 / 42.585 lookup tok/s**. Lookup was 6.6% faster than plain but slower than MTP, confirming that it should be workload-selective rather than a replacement for MTP.
    - Six-prompt copy/code/tool results, two interleaved repetitions, 64 tokens each: **40.345 plain / 38.942 D2 / 59.220 lookup tok/s**, with **12/12 exact** lookup outputs. Lookup was **52.1% faster than D2** and **46.8% faster than plain** on this intended workload. High-copy prompts reached **70.9–80.2 tok/s** with 95–100% proposal acceptance; unmatched prompts behaved like plain decode. Average background cores were **0.38**.
    - The opt-in server passed the full HTTP suite, including streaming, sampled determinism, A-B-A cache, and semantic-prefix reuse. `tests/ab_decode.cpp` retains `LOOKUP=1` and `LOOKUP_COPY=1` benchmark modes and reports proposal acceptance.


53. **Two-stage Vulkan top-k sampled decoding (2026-12-27, retained)**:
    - Sampled top-k 1–64 now runs 40 workgroups that each select their local candidates, followed by a one-workgroup merge. Only candidate IDs/logits are downloaded; the existing seeded CPU top-p/min-p sampler consumes them. `STRIXWIN_OLD_SAMPLING=1` restores full-vocabulary download plus host `partial_sort`.
    - Six seeded 64-token HTTP prompts produced exactly the same content SHA-256 values as the original sampler in every variant tested. The initial single-workgroup selector was correct but regressed mean decode from the original **35.400 to 32.757 tok/s**, so it was replaced.
    - Two-stage selection measured **36.140 tok/s**, versus **35.287 tok/s** for the same-build old-sampler control (+2.4%). Per-prompt results varied; the net claim is based on the six-prompt means and exact outputs, not any single request.
    - `bench_sampling` interleaved 50 measured repetitions after five warmups. All top-20 IDs and sampled tokens matched the host reference. Selection itself measured **0.2813 ms GPU versus 0.1500 ms CPU**; the retained end-to-end benefit comes from avoiding the full-vocabulary transfer and associated host work, not from claiming the isolated selector is faster.
    - The final default server passed the complete HTTP suite, including sampled seed determinism, streaming, greedy MTP, and cache regressions.


54. **8,192-token prefill chunks (2026-12-27, not retained)**:
    - Tested the existing server/benchmark path with `BENCH_CHUNK=8192`, 37,146–37,147-token MTP prompts, and the unchanged four-block submission boundary. Top-1 tokens remained 22/23/24, but chunk-dependent FP32 accumulation changed top-1 logits, as expected.
    - Three sequential seeds measured **1049.25 / 861.74 / 613.45 tok/s** at 8,192 and **1033.90 / 709.99 / 648.90 tok/s** at 4,096 after cooldowns. Both runs showed severe thermal drift; average background cores were **0.58/0.59**. The first-prompt difference was only 1.5%, later differences were inconsistent, and the 8,192 run slowed to 613 tok/s on its final seed.
    - These measurements do not establish an improvement beyond the noise/thermal floor. The default remains `chunk_size=4096`; no production code changed.


55. **Large-M HC activation/conversion fusion (2026-12-27, rejected)**:
    - Prototyped `f32_to_f16_silu4` to remove the standalone `act_vec` pass before HC-up WMMA. It used the same FP32 SiLU followed by one FP16 rounding, gated to eligible M>=16 WMMA paths with legacy fallbacks.
    - The multiplication-by-0.25 and original division-by-4 shader forms both retained top token 22 but changed its logit from the control **19.9316 to 19.7787** on the 2,976-token MTP prompt. Thus the fused shader did not meet the exactness gate despite the algebraically equivalent expression.
    - It also failed the performance gate: control wall time **2.8050 s / 1060.95 tok/s**, fused division form **2.8860 s / 1031.17 tok/s**. HC-up section time moved only **54.63 to 53.67 ms** in this pair. The implementation and shader were removed.


56. **Sampled MTP rejection/residual speculation (2026-12-27, retained)**:
    - Sampled requests previously bypassed MTP. The first correctness prototype sampled filtered draft distributions, verified each proposal with `min(1, p/q)`, and sampled the normalized positive `p-q` residual after rejection. `test_core` checks the residual directly and a 300,000-draw toy-distribution reference. The complete speculative path rolls back trunk/MTP state exactly as greedy MTP does.
    - Full-vocabulary draft/target downloads plus host filtering were slower: six prompts, two interleaved repetitions, 64 tokens each measured **36.250 plain / 33.051 D2 / 27.747 D3 tok/s**. That variant was removed.
    - Generalized the validated two-stage top-k shaders with input/work/output offsets and enlarged their scratch for 16 rows. Sampled MTP now downloads only top-k candidates for every draft and target row. Two interleaved 12-run repetitions measured **36.134 plain / 42.893 D2 / 37.992 D3 tok/s** and **36.658 / 43.105 / 38.133 tok/s**. D2 improved **18.7% and 17.6%** respectively; D3 improved **5.1% and 4.0%**.
    - Sampled MTP is default for `--mtp` sampled requests with top-k 1–64; `STRIXWIN_NO_SAMPLED_MTP=1` selects ordinary sampled AR. Seeded speculative output need not match AR's random sequence. The complete HTTP suite passed, including seed determinism, streaming, greedy MTP, A-B-A cache, and semantic prefix reuse. `bench_sampling` remained exact, solo `test_fast_decode` passed, and greedy `test_mtp 96` remained **6/6 exact** for both D2 and D3.


57. **Asynchronous SSD prompt-cache spill (2026-12-27, retained opt-in)**:
    - `STRIXWIN_PREFIX_CACHE_DISK=1` adds atomic, model-keyed prompt snapshots on SSD. LRU eviction hands the retired coherent-host buffers to one asynchronous writer, so no request-thread GPU readback or full-snapshot host copy is needed. A miss scans completed files, verifies the complete token prefix and model key, then restores through 64 MiB chunks. `STRIXWIN_PREFIX_CACHE_DISK_DIR` and `STRIXWIN_PREFIX_CACHE_DISK_GIB` configure location and capacity.
    - The first implementation synchronously downloaded GPU snapshots into a large host vector. A 3,561-token eviction incurred about 1.2 seconds of post-token work. Transferring ownership of mapped buffers to the writer reduced the corresponding evicting-request work to approximately 75 ms, within normal short-request noise; this asynchronous version is retained. The default disk-off snapshot allocation is unchanged.
    - Fresh 3,561-token MTP test with one GPU entry: cold client time **3.163 s**, exact disk restore **0.267 s**, and full **3,561-token** reuse. After a complete server restart, exact restore took **0.301 s** with the same full reuse. The spill file was **252,725,736 bytes**. The initial short-prompt eviction attempt correctly did not evict a protected long entry; the test now uses a second long prompt.
    - A 108,181-token session produced a **5,947,243,928-byte** spill. Two disk restores reused all **108,181 tokens**, returned the exact original token, and measured **3.825/3.881 s TTFT**. Client times were **5.009/7.077 s**, including the subsequent prompt/generation snapshot work. The cold request was heavily throttled at **232.875 s**, so this is a usability comparison rather than a fixed speedup ratio. The large temporary files were removed after testing.
    - `tools/test_disk_cache.py` covers eviction, atomic-write waiting, exact output, full prefix reuse, and restart restore. `tools/test_http.py` also gained a generation-frontier continuation regression, which passed before any verifier change. The complete default-path HTTP suite, `test_core`, solo `test_fast_decode`, and `test_mtp 96` passed. Greedy MTP remained **6/6 exact** for D2 and D3; the last MTP run was thermally throttled and is used only for correctness.


58. **Cross-mode MTP trunk-cache reuse (2026-12-27, retained)**:
    - Cache lookup previously required exact MTP-mode equality even though an MTP snapshot contains a complete valid trunk. Live lookup, GPU-entry restore, and disk restore now allow MTP-to-plain reuse. Plain-to-MTP restore remains disallowed because arbitrary older draft KV and trunk stacks cannot be reconstructed from the plain final row.
    - `tools/test_trunk_cache.py` uses `--prompt_lookup` for plain greedy requests and sampled MTP for the middle request. On a 3,741-token prompt, plain-to-MTP reused **0 tokens** as required; the following MTP-to-plain request reused all **3,741 tokens** and returned the same greedy token. Initial greedy time was **2.925 s**, sampled MTP prefill **3.340 s**, and trunk restore **0.0124 s**.
    - The complete HTTP suite passed on a fresh `--prompt_lookup --mtp` server, including sampled determinism, generation-frontier continuation, A-B-A cache, and semantic prefix reuse. `test_core`, solo `test_fast_decode`, and `test_mtp 96` passed with **6/6 exact** D2/D3 outputs; the thermally throttled MTP timings are not performance evidence. One initial `test_fast_decode` launch returned the known device-churn `VkResult=-4` and passed after a 15-second pause. No projection or draft kernel changed.


59. **Direct-global FP16 MoE down sidecar (2026-12-27, rejected)**:
    - Prototyped a one-layer E=256 FP16 `W_code` sidecar for routed down projections. `moe_wmma5_fp16` retained the production A staging, 16 accumulators, grouping, and reduction, but loaded row-major FP16 B matrices directly from global memory instead of fetching and decoding 4-bit trellis tiles. This avoided materializing an approximately 20 GB full-model sidecar unless the kernel won.
    - Outputs were **bit-exact** against `moe_wmma5_b4` at M=16, 128, 257, 512, and 1,024. Interleaved same-process down-kernel timing at M=128 measured **3.058 ms trellis versus 4.459 ms FP16**; M=512 measured **3.154 versus 4.574 ms**; M=1,024 measured **3.207 versus 5.399 ms**. FP16 was **1.46x, 1.45x, and 1.68x slower**, respectively.
    - Extra FP16 global traffic outweighed the removed trellis ALU at every relevant batch. The experimental shader and test harness changes were removed. No model-weight expansion, production dispatch, or pack-layout change was retained.


60. **Reference-counted paged prompt KV (2026-12-27, retained default)**:
    - Prompt attention snapshots now use immutable 2,048-token pages shared through `shared_ptr`. Each page slabs K, V, raw indexer keys, and pooled keys for all attention states. Save reuses a page only when token IDs and compatible trunk mode match; restore gathers pages into the unchanged contiguous live KV buffers. Cache-budget accounting unions physical page pointers instead of summing logical entry sizes. `STRIXWIN_PREFIX_CACHE_PAGED=0` selects legacy contiguous entries.
    - SSD spill writes page segments with source offsets in the original contiguous file format, preserving restart compatibility. Paged 3,561-token eviction restore reused all tokens in **0.404 s**; full process-restart restore took **0.401 s**, with exact output in both cases.
    - The capacity test uses three completion tokens: one token remains pending and does not create a distinct trunk frontier, so a one-token test could not exercise prompt/generation coexistence. With a 4 GiB budget and a 48,381-token prompt, the legacy cache saved the generation frontier, evicted the original prompt, and the repeat reused **0 tokens**, taking **54.349 s**. Paged KV retained both frontiers, reused all **48,381 tokens**, returned the same `"220"` output, and completed the repeat in **0.212 s**. Paged cold time was **50.493 s** under different thermal conditions and is not used as an A/B performance claim.
    - `tools/test_paged_cache.py` retains this regression. Full HTTP suites passed with opt-in paging and again with default paging, including generation continuation, A-B-A eviction, sampled determinism, and 7,000-token semantic reuse. `test_core`, solo `test_fast_decode`, and `test_mtp 96` passed; greedy D2/D3 remained **6/6 exact**.


61. **Native Vulkan DFlash2 for Cyber-Frost (2026-12-27, retained opt-in)**:
    - Added a direct Safetensors loader for the 81-tensor `Blackfrost-AI/Cyber-Frost-35B-DFlash2` checkpoint. Five native draft layers use grouped dynamic convolution, causal sliding-window GQA, RoPE, a 2,048-position projected-context ring, the target EXL3 head, and a GPU top-16 predecessor/successor selector. Each round proposes seven tokens and commits through target rollback. `--dflash2` enables greedy serving; `--dflash2_dir` overrides the default `pack_cache/cyber_dflash2`. Sampled requests retain sampled MTP.
    - Target taps required the converter's +1 convention: checkpoint layers 19/23/27/31/35 correspond to mixed reads entering trunk blocks **20/24/28/32/36**. Capturing blocks 19/23/27/31/35 produced very low acceptance. Independent NumPy diagnostics (removed after use) subsequently matched every draft stage, all five layer outputs, every projected context K/V row, and all 112 exact head candidate sets to roughly `2e-6` relative error.
    - FP32 draft projections cost about **25 ms** per proposal. Per-row INT8 draft matrices reduced this to about **11 ms**. `STRIXWIN_DFLASH_FP32=1` retains the A/B fallback. A Q4 full-head top-64 shortlist with exact row rescoring was exact but slower (**40.420 versus 45.626 tok/s** for the full head on the same three prompts), so it was removed.
    - Seven-row target verification was not serial-greedy exact. A per-row-projection one-pass prototype also failed exactness (**0/3**) and regressed to **20.099 tok/s**. The retained verifier processes at most three rows per submission, stopping at the first rejection, and passes all exactness tests.
    - Six prompts, two interleaved repetitions, 64 tokens each: **37.914 plain / 45.305 D2 / 42.109 DFlash tok/s**, with **12/12 exact** D2 and DFlash outputs. DFlash was **11.1% faster than plain** but remained behind D2 overall. On the high-acceptance capital prompt, two DFlash runs reached **51.156/50.878 tok/s**, versus **47.140/48.379** for D2, so the feature is retained as workload-selective opt-in rather than a default replacement.
    - `test_dflash2` retains the interleaved benchmark and exactness gate; `tools/test_dflash2_http.py` passed greedy determinism, SSE streaming, and sampled-MTP fallback. The default full HTTP suite, `test_core`, solo `test_fast_decode`, and `test_mtp 96` passed with **6/6 exact** D2/D3 outputs. Prefix snapshots are currently disabled while DFlash is active because the draft ring is not yet included in cache entries.


62. **Isolated multi-session greedy decode prototype (2026-12-27, rejected)**:
    - Prototyped independent GDN, attention, PLE, logits, positions, history, and pending tokens per session. Shared HC/MoE/head work was batched while stateful branches ran per row with explicit offsets. PLE required a per-row gather-state reset and a submission before host staging reuse.
    - One direct 64-token run reached size 2 **52.325 versus 40.981 tok/s** sequential aggregate (**1.277×**) with 2/2 exact outputs, and size 4 **61.968 versus 37.097** (**1.670×**) with 4/4 exact. A capped repeat instead produced only **1/2 and 2/4 exact** at 64 tokens. Sixteen-token runs passed repeatedly, but the longer exactness gate was not stable across repetitions. Size 8 was also 0/8 exact.
    - Because output exactness was flaky despite reproducible aggregate gains, the session API, row offsets, and benchmark were removed. No multi-session production code is retained.


63. **Dynamic HTTP multi-session scheduling (2026-12-27, rejected)**:
    - Prototyped a worker-thread queue with at most four greedy sessions, GPU exclusion against prefill, per-request streaming/cancellation, fixed-width groups, finished-row padding, and a group barrier preventing unconsumed-token overwrite. Cold-prefill isolation was used after warm-prefix interactions proved unsafe.
    - One fresh concurrent run produced exact outputs and **49.116 tok/s** end-to-end aggregate including prefill, but repeated runs still returned coherent alternative greedy sequences. Fixed grouping removed skipped-token corruption but did not restore repeatable serial-greedy equivalence.
    - The scheduler, CLI flag, HTTP tests, and request metrics changes were reverted. Existing single-session HTTP behavior and the accepted cache/MTP/DFlash paths remain unchanged.


64. **OpenAI structured tool-call responses (2026-12-27, retained)**:
    - SparkDash `tool-eval-bench` reported raw `<function=...>` content and zero-point initial scenarios. The native prompt renderer supported tool schemas, but HTTP responses never converted generated markup into OpenAI tool calls.
    - Added a reusable parser for wrapped `<tool_call>...` and bare `<function=...>` blocks, multiple calls, surrounding prose, and typed JSON parameter values. Valid calls return unique IDs, stringified JSON arguments, and `finish_reason="tool_calls"`; pure calls use `content: null`. Malformed markup remains ordinary content. `tool_choice="none"` removes schemas and disables parsing.
    - Tool-enabled SSE buffers generated content and emits structured `delta.tool_calls` instead of leaking raw markup. Non-tool requests retain incremental streaming.
    - `test_core` covers wrapped, bare, multiple, typed, schema, and malformed cases. A real `tool_choice="required"` Paris weather request returned `get_weather({"city":"Paris"})` with `content: null` and `finish_reason="tool_calls"` in both non-streaming and SSE forms. `tools/test_tool_calls.py` and the complete HTTP suite passed. The SparkDash executable/package was not available in this shell, so its full 69-scenario suite was not rerun here.

65. **Online-softmax no-op rescale elision (2026-12-27, retained exact)**:
    - FP16 compact-index prefill previously multiplied every `sh_o` element by its row scale on every 32-token tile, including scales exactly equal to 1. Production now reduces the 16 stored scales between barriers and skips the whole output-rescaling pass when every scale is 1. `STRIXWIN_OLD_QSA_RESCALE=1` restores unconditional scaling.
    - The experimental flag must use bit 1 of attention push field `u12`; field `u10` is already the expansion mask-row offset. An initial `u10` experiment corrupted real-model masks even though the isolated attention-only test passed; after moving the flag, complete 3K and 37K logit files matched the control byte for byte.
    - At M=2,987 with 28K history, interleaved old/new attention measured **61.078/52.831 ms**, a **15.6%** improvement, with bit-exact output. The full suite of attention index, QK, softmax, and output checks passed.
    - A cooled 37,002-token MTP A/B measured **35.9125 s / 1,030.34 tok/s** for the control and **35.1183 s / 1,053.64 tok/s** with elision, a **2.26%** throughput gain. Average background cores were **0.63/0.67**, top-1 logit stayed **19.2196**, and full logits were byte-identical.
    - A changed-row-only variant was exact but slower (**63.225 versus 61.306 ms** baseline) and was removed. Ballot and shared-atomic prototypes were also removed; the retained barrier-only reduction avoids subgroup-vote and reset-race complexity.

66. **Current exact and reduced-budget 37K comparison (2026-12-27)**:
    - With rescale elision retained, a cooled 37,002-token MTP run using `STRIXWIN_QSA_PREFILL_BUDGET=1024` measured **32.6847 s / 1,132.09 tok/s** at **0.69** average background cores. The matched exact default measured **35.1183 s / 1,053.64 tok/s**, so the optional budget added **7.45%** throughput; versus the old exact control it was **9.85%** faster.
    - Top-1 token remained **22**, while its logit changed from **19.2196** to **18.4048** because reduced attention is approximate. The setting remains opt-in, and decode is unchanged.
