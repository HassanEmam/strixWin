# AGENTS.md (strixWin)

`strixWin` is an independent C++20 + native Vulkan compute server for EXL3 models on AMD Strix Halo (`gfx1151`,
Radeon 8060S), currently serving Cyber-Frost (Qwen4 35B-A3B MoE, `qwen4_exp`).

Hard rules:
- **Zero ROCm/HIP, zero PyTorch/exllamav3 runtime dependencies.** Do not link `amdhip64`, `hip`, `torch`, `python`,
  or call external inference binaries. `scripts/build.bat` deliberately clears HIP/ROCm environment paths.
  Verify with `dumpbin /dependents build/win-release/strixwin.exe`: only `vulkan-1.dll`, `WS2_32.dll`, Win32/CRT DLLs.
- **Do not run or fix the broken `exllamav3_ext.cp312-win_amd64.pyd` from `../exllamav3-amd`** on the GPU. Its mixed-ABI
  structs cause GPU page faults and `0x119` bugchecks that reboot Windows.
- **Windows TDR registry keys must never be modified.** Keep command submissions well under TDR limits.
- **Never run two 65-GB model instances concurrently.** Only one loaded `Model` on the GPU at a time. Before starting a
  server or model benchmark, confirm no previous `strixwin.exe` / test process is still alive (`Get-Process strixwin`).

Build (MSVC + Ninja + Vulkan SDK `C:\VulkanSDK\1.4.357.0`):
- Run via PowerShell so Git Bash does not mangle `cmd /c`, and pass **no target arguments** to `build.bat`:
  `powershell.exe -NoProfile -Command "& 'C:\Users\hassa\inference\strixWin\scripts\build.bat'; exit \$LASTEXITCODE"`
- Always run the build in its own tool call after edits land — never combine `Edit`/`Write` and the dependent `Bash`
  build in the same tool block (parallel execution compiles pre-edit files).
- Fresh setup/lifecycle scripts: `install.ps1` installs missing tools and builds; `download_models.py` downloads pinned,
  resumable model/tokenizer/drafter artifacts into ignored `pack_cache/`; `start-server.ps1` starts a health-checked
  background process; `stop-server.ps1` stops only the PID and executable recorded for that port.

Benchmarks & weights discipline:
- Microbenchmark weight buffers with **nonzero random data** and rotate non-overlapping offsets within allocation bounds;
  never read past buffer sizes or repeat only 3 small copies (cache artifacts give fake >500 GB/s numbers).
- Benchmark only on a **quiet machine**: this is an APU with shared LPDDR5X bandwidth, so 16-thread CPU BLAS jobs starve
  the GPU and create 2-3x variance. Quote multi-prompt means, not one prompt.
- Storage buffer binding ranges must stay `< 4 GiB` (`maxStorageBufferRange` = 4,294,967,295 B). Keep `W_eff` in its two `<4GB` buffers.
- **Never load PLE n-gram tables into VRAM by default**: PLE streams from SSD via `MappedFile` read-only mmap of `weights.pack` +
  CPU gather into `ple_emb_buf_->mapped` (verified bit-exact vs GPU `ple_gather`). Only load PLE to VRAM when `STRIXWIN_PLE_VRAM=1`
  is explicitly set for A/B. `weights.pack` keeps PLE on SSD for that mmap (pack tag `strixwin-v3-weff-...` unchanged — do NOT strip
  PLE blobs from the existing pack file or mmap offsets in `manifest.json` break).
- `Model` member lifetime: `VkContext ctx_` must be declared FIRST in `Model`'s private section so it is destroyed last.

Layout & pack cache:
- Pack v3 tag `strixwin-v3-weff-...` in `pack_cache/weights.pack` + `manifest.json` (git-ignored). Bump the tag if packed
  layout changes (packed weight layout unchanged by the optimization pass — existing cache stays valid). Non-expert linears run
  from CPU-predecoded FP16 `W_eff` (`weff_gemv_b4` for M=1/M>2, `weff_gemv_b2` for M=2); `STRIXWIN_EXL3_TRELLIS=1` switches non-expert
  linears back to trellis GEMV. Grouped MoE tile prefill (`moe_group_gemm16`) is default on for `M >= 16` (`STRIXWIN_MOE_GROUPED=0` A/B off);
  it is bit-exact vs ungrouped MoE (`max_abs_diff = 0`). Do NOT re-enable per-load `(cond) ? load : 0` patterns inside GEMV staging loops
  or `coopmat` arrays — see `docs/research_notes.md` items 6-12 for measured driver traps.
- Defaults from the Crucible research pass: non-expert EXL3 `exl3_linear` uses wave trellis GEMV (`exl3_gemv_wave` + `had_in` +
  `exl3_sum_had_out`) for `M <= 4` (`STRIXWIN_NE_FP16=1` forces FP16 `W_eff`) and tiled FP16 `weff_gemm_t64` for `M >= 64`
  (`STRIXWIN_OLD_PREFILL_GEMV=1` opt out); MoE non-grouped GEMV uses `moe_expert_gemv_wave` for `M < 16` (`STRIXWIN_OLD_MOE_GEMV=1` opt out;
  MUST stay `M < 16` so `test_grouped`'s `grouped=0` reference stays bit-exact with `moe_group_gemm16`); draft head uses per-row int8
  `lmhead_q8_gemv` for the 98,304 slice (`STRIXWIN_OLD_DRAFT_HEAD=1` opt out). Draft tail on `weff` path offsets `tail.weff_u32_off` by
  `draft_tail_start_*(K/2)` (bugfix — do not revert). Do not use multi-row grouped MoE GEMV — measured 1.8–2.4x slower in GLSL (null).
- Defaults ported from sibling `exllamav3-amd`: register-resident GDN (`gdn_recur_reg`, opt out `STRIXWIN_OLD_GDN=1`), per-row int8 HC mix
  (`gr_fn_q8` + `gr_up_q8_gate` for `M <= 4` on the 82 EXL3 combine sites, opt out `STRIXWIN_OLD_HC_MIX=1` which also skips the ~5.4 s int8
  weight build at load), and `ABOVE_NORMAL_PRIORITY_CLASS` (`STRIXWIN_PRIORITY_NORMAL=1` opt-out). Draft vocab stays `98304` (sibling `65536`
  reduced Cyber-Frost draft acceptance). Do NOT use `float st[32]` arrays or unrolled array accumulators in GLSL — named scalars only.
  Host CPU-visible RAM is ~31.8 GB (rest is GPU carveout); with SSD PLE streaming cached loads take **~25–34 s** and peak GPU
  dedicated memory is **~25.5 GB** (vs ~67.7 GB and ~69 s with VRAM PLE).
- Current prefill defaults: `chunk_size=4096`; `wgemm_wmma` for eligible non-expert GEMMs at `M>=16` with N-group swizzle 8
  (`STRIXWIN_OLD_WMMA=1` opt out). Narrow projections (`N<=256, K>=2048`) use split-K 4 below M=2048,
  split-K 2 for partial tiles at M>=2048, and regular WMMA for full 128-row tiles at M>=2048;
  `STRIXWIN_OLD_WMMA_SK=1` restores fixed split-K 4. Grouped MoE uses the six-kernel
  `moe_wmma5` pipeline for uniform 3/4/6-bit experts (`STRIXWIN_OLD_MOE_WMMA=1` opt out). Prefill QSA defaults to
  `qsa_pf_expand2` + `attn_qsa_gqa2_pf`: sorted two-token union indices, per-token validity bits, and eight query heads
  per KV group. Expansion compacts four-token QSA blocks with an ordered workgroup prefix scan instead of scanning one
  token per lane (`STRIXWIN_OLD_QSA_GQA=1` selects the non-overlapping-load `attn_qsa_pf` path; `STRIXWIN_OLD_PF_ATTN=1`
  opts out of both). GQA2 prefill uses FP16 mirrors of the FP32 K/V caches (`attn_qsa_gqa2_h16_pf`) to halve gathered
  cache traffic with bit-exact output; `STRIXWIN_OLD_QSA_H16=1` restores FP32 gathers and skips the mirrors. The mirrors
  are included in prompt-prefix save/restore. Online-softmax output rescaling is skipped when all 16 row scales are
  exactly 1; one thread reduces the stored scales between barriers. `STRIXWIN_OLD_QSA_RESCALE=1` restores unconditional
  rescaling. The opt-in flag is bit 1 of attention push field `u12`; `u10` is the expansion mask-row offset and must
  remain zero. All chunks with `M>=9` use this flash/online-softmax path; smaller decode
  chunks use `attn_qsa_fast` and the FP32 caches.
  `qsa_select_fast` retains exact binary-search top-k selection for small batches through 8,192 blocks. For `M>=64`,
  exact four-pass byte-histogram selection starts above 512 blocks (`STRIXWIN_OLD_QSA_EARLY_HIST=1` opts out); smaller
  batches retain the binary path until 8,192 blocks. `qsa_select_long` uses global score scratch and smallest-index ties.
  `STRIXWIN_QSA_SHARE4=1` is an opt-in approximate prefill mode that selects on the last query of each four-token group
  and reuses its mask for the group; it is not output-equivalent and remains off by default.
  `STRIXWIN_QSA_PREFILL_BUDGET=N` optionally lowers the attention token budget for prefill chunks (`M>=9`) from the
  checkpoint default of 2,048; decode is unchanged. This is approximate and off unless explicitly set.
  Sparse selectors at `M>=1024` clear only active history mask words rather than the full configured-context row;
  dense selectors at the same batch threshold likewise fill only active words. Smaller batches retain full-row writes
  and `STRIXWIN_OLD_QSA_MASK_CLEAR=1` restores the old behavior everywhere. Binary and histogram tie selection use an
  ordered subgroup/workgroup prefix scan. Binary selection enables it at every eligible batch size; histogram selection
  uses it for `M<1024`, or `M>=1024` at 4,096+ blocks (2,048+ for the optional shared-mask selector).
  `STRIXWIN_OLD_QSA_TIE_SCAN=1` restores serial tie loops. Smallest-index tie order and masks are exact.
  MTP prefill keeps every chunk's trunk states on GPU through `record_mtp_pass`; only the final chunk is downloaded for
  speculative state retention. `/metrics` exposes live active-request and aggregate prefill/decode time, token counts, rates,
  TTFT, and whether flash attention is enabled. The HTTP server uses a
  four-entry LRU prefix cache by default (`STRIXWIN_PREFIX_CACHE_ENTRIES=1..4`, default 4;
  `STRIXWIN_NO_PREFIX_CACHE=1` opt out): live KV is reused when the new prompt extends the current processed token
  sequence; otherwise the longest exact saved-prefix match restores GDN/PLE state, used attention ranges, logits, and
  MTP stacks, then prefill only the suffix. After generation the processed token sequence is saved as an additional
  cache entry so later turns can skip re-prefilling the previous completion. Short prompts below 2,048 tokens do not
  evict longer cached sessions. Plain requests may restore MTP snapshots because their complete trunk state is valid;
  MTP requests require MTP snapshots because plain entries lack draft history. FP16 K/V mirrors are filled for any decode-written
  range before compact-index prefill attention. Serving TTFT records the first token before the
  prompt-prefix snapshot is copied, and greedy serving uses GPU argmax without downloading the full vocabulary first.
  Attention cache buffers grow with used length. Cached entries store FP32 K/V and indexer state; FP16 mirrors are
  regenerated on demand after restore instead of duplicated. Paging is default: immutable reference-counted 2,048-token
  slabs hold all attention states, related entries share matching token pages, and the budget counts physical pages once.
  Restore gathers pages into the contiguous live buffers expected by kernels; SSD spill retains the existing contiguous
  file format through offset segments. `STRIXWIN_PREFIX_CACHE_PAGED=0` restores legacy contiguous snapshots.
  Caching is skipped above 16 GiB of attention state in
  one entry and saved entries use a configurable 16 GiB total attention-state budget by default
  (`STRIXWIN_PREFIX_CACHE_GIB=4..32`). Optional `STRIXWIN_PREFIX_CACHE_DISK=1` spills evicted entries to SSD and restores
  exact prefixes after eviction/restart. Disk snapshots use coherent host RAM, transfer ownership of retired mapped buffers
  to one asynchronous writer, validate model and full token IDs, atomically rename completed files, and restore in 64 MiB
  chunks. `STRIXWIN_PREFIX_CACHE_DISK_DIR` overrides `pack_cache/prompt_cache`; `STRIXWIN_PREFIX_CACHE_DISK_GIB=4..512`
  sets the default 64 GiB disk budget. Spill is best-effort when a write is already active. Chat prefill also saves exact semantic prefixes at the end of a long system/tool
  prompt (at least 256 tokens) and before the last user message of a multi-message conversation. These checkpoints are
  token boundaries produced during template rendering; ordinary short single-message chats do not incur extra splits.
  Request logs and `/metrics` report prefix hits and reused token counts.
  SSD PLE gather for `M >= 256` prefetches touched pages, unpacks rows on four CPU threads, and overlaps that gather
  with the first prefill block (`STRIXWIN_OLD_PLE_OVERLAP=1` restores serial gather during command recording).
  Small-M non-expert projections use `wgemm_wmma_m16` at `M=5..16`, `wgemm_wmma_m32` at `M=17..32`, and
  `wgemm_wmma_m64` at `M=33..64` for `K<=512`, narrow `N<=640, K>=2048`, or medium `M>=16, K>=4096, N<=2048` shapes. Short/narrow split-K uses 1/2 for K=256/512,
  16 for N<=256, and 8 for other narrow shapes; medium shapes use regular WMMA. The full-vocabulary head at `M=5..15`
  uses `weff_gemv_b8`; wide K=2048 and full-vocabulary shapes at M>=16 retain the 128-row WMMA tile. Other M=5..15
  projections retain four-row GEMV. `STRIXWIN_OLD_SMALL_M=1` restores the previous small-M paths.
  `gdn_chunk` processes 16-token WY chunks at `M>=16` when history
  checkpoints are disabled (`STRIXWIN_OLD_GDN_CHUNK=1` opt out); it clamps `log(exp(g))` input to `1e-30` and requires
  workgroup-wide cooperative-matrix handoffs. All cooperative-matrix pipelines require Vulkan subgroup size 32.
  `moe_part_buf_` must be `max(80 MiB, R*max(D,inter)*4)` bytes: the old fixed 80 MiB allocation overflowed above ~1250
  tokens and caused incorrect legacy-reference logits plus GPU memory faults. Large chunks submit every four blocks for TDR safety.
  Latest measured nulls: paired MoE WMMA epilogue staging and conditional partial-row WMMA skipping were slower; direct
  trellis/WMMA narrow HC-down was neutral versus FP16 `W_eff`. Four-wave split-K QK in `attn_qsa_gqa2_pf` was slower
  (21.685 vs 21.353 ms at M=2987), and shuffle-based `gr_norm` reduction was slower at decode sizes (10.1 vs 5.2 us).
  Byte-histogram selection in short-context `qsa_select_fast` was slower at small M (0.121 vs 0.103 ms at past=3000),
  so small-M selection retains binary search. Two/four-query histogram scoring, four-token union attention, and deferred
  final-chunk MTP prefill were also slower and were removed after exactness/performance probes. Shared-memory histogram
  scores were exact but 2.4–4.0x slower at large batches because the 32 KiB score array reduced occupancy. Parallel
  attention row-max was bit-exact and won isolated timings but regressed 35K MTP end to end and was removed. Parallel
  histogram-bin scanning was slower and failed exact threshold checks, so it was also removed.
  Inline-Hadamard K6 wave GEMV was bit-exact but slower at production K=2048 shapes (+46.4% at N=512, +28.7% at N=8192)
  because every output/K-split workgroup recomputes the transform; its K=256 win has no relevant non-expert consumer.
  The same inline-transform approach at MoE down K=512 was bit-exact but 4.9% slower. Sharing one FP16 conversion across
  paired prefill projections was neutral (1211.45 vs 1211.81 tok/s) and was removed rather than retained as complexity.
  Direct-global-B 16-row WMMA and broad eight-row GEMV were also slower; eight-row GEMV is retained only for the full-vocabulary head.
  A bit-exact direct-global FP16 `W_code` down-projection sidecar was 1.46–1.68x slower than `moe_wmma5_b4` at M=128..1024
  and was removed; the ~20 GB full-model memory expansion has no performance justification.
  M=16 wide K=2048 four-row GEMV was slower end to end despite isolated timings and remains on the 128-row WMMA tile.
  Wave-local MoE epilogue drains, double-buffered MoE A tiles, padded 20-half MoE B tiles, native-FP16 MoE A staging,
  and QSA exponential reuse were also slower or neutral; none are retained. Fusing the first long-QSA histogram into
  score generation was bit-exact but slower. Do not reintroduce these without new evidence.
  Independent GDN and attention projections coalesce barriers only at linear boundaries (`STRIXWIN_OLD_BATCH=1` restores
  per-dispatch barriers); internal Hadamard/GEMM/reduction dependencies always retain their barriers. Decode GDN QKV+Z uses
  `had_in_pair` + `exl3_gemv_wave_pair_b{3,4,6}` + `sum_had_pair` (independent outputs, second tile stride in `u12`), and
  dense A/B uses `dense_wg_pair` at `M<=16` or `dense_small_pair` at `M>16` (`STRIXWIN_OLD_PAIR=1` opts out).
  Attention K/V and Q/indexer use the same `exl3_linear_pair` helper at `M<=4`, sharing input Hadamards, pair wave GEMVs, and output reductions.
  Non-history GDN decode at `M<=4` fuses causal convolution into `gdn_recur_reg_conv` (`STRIXWIN_OLD_GDN_CONV=1` opt out),
  preserving bit-exact output, recurrent state, and convolution state. HC residual apply is deferred into the following
  `gr_apply_norm` at `M<=4, D=2048` (`STRIXWIN_OLD_HC_APPLY_NORM=1` opt out); pending applies flush before PLE, debug
  stream reads, non-logits chunk completion, and non-draft MTP prefill completion.
- Latest decode defaults (all bit-exact or within ~1 ULP of previous path, tested):
  - Wave GEMVs (`exl3_gemv_wave`, `moe_expert_gemv_wave`) are now LDS-`xh`-staged (32-tile chunks, uniform workgroup barriers) with
    specialized `exl3_gemv_wave_b3/b4/b6` and `moe_expert_gemv_wave_b3/b4/b6` used when bits/uniformity match (`MoELayerTables::*_bits_u`
    is 0 for mixed per-expert bits -> generic runtime-bits kernel). Row-major tile order is kept — column-block-major CBM repack was
    measured SLOWER (105–159 GB/s vs 178–226 GB/s `row_l`), do not reintroduce CBM without new evidence. Wave `ks`: non-expert `N<=1024`
    -> `min(16, max(4, kt/8))`, `N>=8192` -> 4, else 8; MoE wave `ks` (stored in `ks_out` for `moe_sum_had_out`) = 2 for `K<=512` else 8.
  - Gate+up+silu pair fusion (`STRIXWIN_OLD_PAIR=1` opt out): shared `had_in_pair` + `exl3_gemv_wave_pair_b{3,4,6}` +
    `sum_had_pair_silu` for `M<=4`; routed `moe_had_in_gu` + `moe_expert_gemv_wave_gu_b{3,4,6}` + `moe_sum_had_gu_silu` for `M<16` uniform
    gate/up bits. `moe_xh_buf_` is sized `2*R*D` floats (double) and `xh_pair_buf_` is allocated; `moe_expert_gemv_wave_gu` binds gate
    `off_tab` at binding 1 and up `off_tab` at binding 8.
  - Prompt lookup (`--prompt_lookup`, off by default): greedy-only three-token suffix matching with at most three exact target-verified drafts and plain-decode fallback. It takes precedence over MTP and is intended for copy/tool workloads. Keep verification at M<=3: wider prototypes used different M=5..8 projection numerics and were not serial-greedy exact.
  - Native DFlash2 (`--dflash2`, off by default): greedy-only five-layer Cyber-Frost drafter loaded directly from BF16 Safetensors (`--dflash2_dir`, default `pack_cache/cyber_dflash2`). Captures mixed reads at trunk blocks 20/24/28/32/36 (the +1 capture convention for checkpoint taps 19/23/27/31/35), maintains five projected K/V rings over 2,048 positions, runs an eight-row block with INT8 projections and top-16 selector, then target-verifies seven proposals in exact M<=3 chunks. Sampled requests retain sampled MTP. Prefix snapshots are disabled while DFlash is active. `STRIXWIN_DFLASH_FP32=1` selects FP32 draft projections.
  - QSA (`STRIXWIN_OLD_QSA=1` opt out): `qsa_select_fast` (`cr==4, n_heads==4, idx_hd==128, nb_complete<=8192`) and `attn_qsa_fast` +
    `attn_qsa_merge` (`head_dim==256, M<=8, nq<=32`, using `qsa_part_buf_`, push `u13=272, u14=4`, grid `(M, nq, 4)` for partials).
    `attn_qsa_fast` stays decode-only; prefill uses `attn_qsa_pf` as described above.
  - Dense (`STRIXWIN_OLD_DENSE=1` opt out): `dense_wg` for `M<=16, N<=64` (3.6 us at N=32) and `M<=4, N<=256` (18.7 us at
    N=256 vs 24.5 us `dense_gemv_reg`+reduce and 44.4 us `dense_small`); `dense_small` ONLY for `M>16, N<=2048` (prefill router
    0.25 ms); old `dense_gemv_reg`+reduce for other small-M cases. Never use `dense_small` for N<=64 at small M (43 us null).
  - `moe_reduce` grid `(16, M, 1)` and `gr_apply` grid `((H*D+127)/128, M, 1)` — both shaders read row `m` from `gl_WorkGroupID.y`
    (do not pass `(M,1,1)` to them).
- Rule for running GPU tests on this machine: run ONE GPU process at a time (never parallel GPU test calls, never two model loads).
  Avoid chaining 6+ short-lived Vulkan test exes back-to-back with no pauses — rapid device create/destroy churn triggered recoverable
  WDDM `0x141` TDR resets (`amdkmdag.sys`, no reboots). Long-lived single processes (`serve`, `test_mtp`, `test_grouped`, `ab_decode`)
  complete cleanly. Space short unit exes with sleeps and re-run any `-4` failure solo before diagnosing it as a kernel bug.
- `--tokenizer_dir` defaults to `model_dir` if `tokenizer.json` exists there, else `.cyber-frost-stage` (HF snapshot of
  Cyber-Frost-EXL3 omits tokenizer files).
- HTTP capabilities: native Qwen4 text templates support thinking options, tool schemas/calls, and resolved tool-result
  ordering. Tool-enabled responses parse wrapped `<tool_call>` and bare `<function=...>` markup into OpenAI
  `message.tool_calls`/`delta.tool_calls` with `finish_reason="tool_calls"`; `tool_choice="none"` removes schemas and disables
  parsing. `tools/test_tool_calls.py` covers real required calls, SSE, and none mode. `/v1/models` reports serving/model context lengths and distinguishes model vision capability from served
  modalities. `/metrics` exposes Prometheus request/token/time counters and aggregate/last-request throughput. The
  checkpoint has a vision config, but strixWin has no vision encoder or media-token pipeline; served modalities are text
  only and image/video/audio content parts are rejected with HTTP 400. Sampled requests with top-k 1–64 use two-stage
  Vulkan top-k and candidate-only downloads (`STRIXWIN_OLD_SAMPLING=1` restores full-vocabulary host sorting). With MTP enabled,
  sampled requests use target-verified rejection/residual sampling and per-row candidate-only draft/target distributions;
  `STRIXWIN_NO_SAMPLED_MTP=1` restores ordinary sampled AR decoding.

Verification gates after changes:
1. `test_core.exe` (JSON, half roundtrip, EXL3 trellis/codebook/Hadamard, `W_eff` half2, tokenizer 17/17, chat 6/6).
2. `test_gpu.exe` (codebooks cb 0/1/2 bit-exact, EXL3 GEMM/GEMV & MoE fast kernel vs CPU).
3. `test_decode_kernels.exe` (`weff_gemv_b4` K=256..2048 vs CPU, `gr_tail_post` bit-exact vs `gr_tail`+`gr_post`).
4. `test_grouped.exe` (legacy grouped MoE bit-exact vs ungrouped at L=512/1024/2048/4096, including the repaired
   large-partial-buffer boundary, plus throughput), `test_ported_kernels.exe`
   (`gdn_recur_reg` vs `gdn_recur` at M=1..64 ± hist, int8 HC kernels vs CPU quantized-weight reference, `lmhead_q8_gemv`, `exl3_gemv_wave`
   `bits=1..8`), and `test_gemm_t64.exe` (`weff_gemm_t64` vs `weff_gemv_b4` accuracy and speed).
   Also `test_fast_decode.exe` (wave LDS/generic/specialized partials, MoE wave incl mixed bits, `dense_small`/`dense_wg`,
   `attn_qsa_fast` accuracy & bit-exact row consistency, `qsa_select_fast` exact mask match, `moe_reduce`/`gr_apply`) and
   `test_pair_fusion.exe` (pair partials bit-exact, final silu relL2 < 1e-5). `test_ple_stream.exe` A/B (`STRIXWIN_PLE_VRAM=1` vs default)
   verifies PLE SSD vs VRAM bit-exact `ple_emb` and logits. Also run `test_wmma.exe`, `test_moe_e256.exe 5 3`,
   `test_attn_pf.exe`, and `test_gdn_chunk.exe` when changing their respective prefill kernels. Run `test_gdn_pair.exe`
   after changing the fused GDN projection or dense-pair kernels.
5. `test_mtp.exe 96` or `ab_decode.exe 64 2000` via `tools/bench_wrap.ps1` (plain vs MTP greedy equivalence & throughput on 6 prompts
   + background CPU report; `ab_decode` interleaves P/D2/D3 per prompt to avoid thermal-order bias).
6. `tools/test_http.py <port>` against a running `strixwin.exe serve` instance (always stop server afterwards and verify no `strixwin.exe` process remains).
7. Check System event log for no new IDs 41/1001 or 4101 after tests.
