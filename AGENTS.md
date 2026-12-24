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

Benchmarks & weights discipline:
- Microbenchmark weight buffers with **nonzero random data** and rotate non-overlapping offsets within allocation bounds;
  never read past buffer sizes or repeat only 3 small copies (cache artifacts give fake >500 GB/s numbers).
- Benchmark only on a **quiet machine**: this is an APU with shared LPDDR5X bandwidth, so 16-thread CPU BLAS jobs starve
  the GPU and create 2-3x variance. Quote multi-prompt means, not one prompt.
- Storage buffer binding ranges must stay `< 4 GiB` (`maxStorageBufferRange` = 4,294,967,295 B). Keep `W_eff` in its two
  `<4GB` buffers and PLE in its 14 chunk buffers.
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
  Host CPU-visible RAM is ~31.8 GB (rest is GPU carveout); cold pack loads can take 60–110 s and working-set trims.
- `--tokenizer_dir` defaults to `model_dir` if `tokenizer.json` exists there, else `.cyber-frost-stage` (HF snapshot of
  Cyber-Frost-EXL3 omits tokenizer files).

Verification gates after changes:
1. `test_core.exe` (JSON, half roundtrip, EXL3 trellis/codebook/Hadamard, `W_eff` half2, tokenizer 17/17, chat 6/6).
2. `test_gpu.exe` (codebooks cb 0/1/2 bit-exact, EXL3 GEMM/GEMV & MoE fast kernel vs CPU).
3. `test_decode_kernels.exe` (`weff_gemv_b4` K=256..2048 vs CPU, `gr_tail_post` bit-exact vs `gr_tail`+`gr_post`).
4. `test_grouped.exe` (grouped MoE prefill bit-exact vs ungrouped + prefill throughput at L=512/1024), `test_ported_kernels.exe`
   (`gdn_recur_reg` vs `gdn_recur` at M=1..64 ± hist, int8 HC kernels vs CPU quantized-weight reference, `lmhead_q8_gemv`, `exl3_gemv_wave`
   `bits=1..8`), and `test_gemm_t64.exe` (`weff_gemm_t64` vs `weff_gemv_b4` accuracy and speed).
5. `test_mtp.exe 96` via `tools/bench_wrap.ps1` (plain vs MTP greedy equivalence & throughput on 6 prompts + background CPU report; small-margin ties can flip by summation order).
6. `tools/test_http.py <port>` against a running `strixwin.exe serve` instance (always stop server afterwards and verify no `strixwin.exe` process remains).
7. Check System event log for no new IDs 41/1001 or 4101 after tests.
