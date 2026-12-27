# strixWin

Independent C++20 + native **Vulkan compute** inference server for **EXL3** models on **AMD Strix Halo**
(`gfx1151`, Radeon 8060S), built from scratch and tuned for **Cyber-Frost (Qwen4 35B-A3B MoE)**.

**No ROCm, no HIP, no PyTorch, no llama.cpp / exllamav3 runtime libraries.** All kernels, safetensors loader, JSON parser,
EXL3 trellis/codebook decoder, byte-level BPE tokenizer, chat template renderer, and HTTP server are written from scratch
in this repository. Only `vulkan-1.dll`, `WS2_32.dll`, and Windows/MSVC C runtime DLLs are linked (verified with `dumpbin /dependents`).

## Hardware & Requirements

- **OS**: Windows 11 x64. Tested on AMD Radeon 8060S (Strix Halo `gfx1151`), driver 26.12.1 (Vulkan 1.4.367).
- **Build tools**:
  - Visual Studio 2022 Build Tools / Community with MSVC C++ workload (`vcvars64.bat`)
  - CMake (>= 3.25) and Ninja
  - Vulkan SDK (`C:\VulkanSDK\1.4.357.0` by default; provides `glslc.exe` and `vulkan-1.lib`/`Include`)
- **GPU memory**: By default the ~45 GB PLE n-gram tables are **not** loaded into VRAM — they stream from SSD on demand
  (read-only memory-mapped `weights.pack`, gathered per token on CPU into a small GPU staging buffer). Peak GPU dedicated memory
  during load is **~25.5 GB** (down from ~67.7 GB when PLE was VRAM-resident). Setting `STRIXWIN_PLE_VRAM=1` restores the old
  VRAM-resident PLE mode (~67.7 GB peak GPU). PLE is never resident in OS RAM either; Windows demand-pages rows from SSD.

## Build

Use `scripts/build.bat` (clears ROCm/HIP environment variables and sets MSVC + Vulkan SDK paths). Run via PowerShell with **no arguments**:

```powershell
powershell.exe -NoProfile -Command "& 'C:\Users\hassa\inference\strixWin\scripts\build.bat'; exit $LASTEXITCODE"
```

Outputs land in `build/win-release/` (`strixwin.exe`, `test_core.exe`, `test_gpu.exe`, `test_mtp.exe`, etc.).

## Run (Cyber-Frost)

Model weights snapshot used in testing:
`C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6`

Note: that Hugging Face snapshot contains weights/config but **no `tokenizer.json`**. Pass `--tokenizer_dir` (a directory containing
`tokenizer.json`, `vocab.json`, `merges.txt`, `chat_template.jinja`) or let the built-in default fall back to
`C:\Users\hassa\inference\.cyber-frost-stage`.

### OpenAI-compatible server

```powershell
# Plain greedy / sampling server (defaults shown)
.\build\win-release\strixwin.exe serve `
  --model_dir "C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6" `
  --tokenizer_dir "C:\Users\hassa\inference\.cyber-frost-stage" `
  --host 127.0.0.1 --port 8000 --max_ctx 8192 --chunk_size 4096

# Enable built-in MTP speculative decoding (default draft length 2 on greedy requests; override with --num_draft_tokens N)
.\build\win-release\strixwin.exe serve --port 8000 --mtp
```

For long-context Cyber-Frost serving with all retained prefill optimizations, run from the repository root:

```powershell
# Optional approximate four-token shared-mask selection (faster; logits can differ)
$env:STRIXWIN_QSA_SHARE4 = "1"

# Optional lower prefill attention budget (decode remains unchanged)
$env:STRIXWIN_QSA_PREFILL_BUDGET = "1024"

# Keep the exact early-histogram optimization enabled
Remove-Item Env:STRIXWIN_OLD_QSA_EARLY_HIST -ErrorAction SilentlyContinue

.\build\win-release\strixwin.exe serve `
  --model_dir "C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6" `
  --tokenizer_dir "C:\Users\hassa\inference\.cyber-frost-stage" `
  --host 127.0.0.1 `
  --port 8090 `
  --max_ctx 131072 `
  --chunk_size 4096 `
  --mtp `
  --num_draft_tokens 2
```

Exact early-histogram selection, FP16 prefill K/V mirrors, flash attention, the four-entry prefix cache, and SSD-streamed
PLE are enabled by default. Omit `$env:STRIXWIN_QSA_SHARE4` and `$env:STRIXWIN_QSA_PREFILL_BUDGET` for output-exact
prefill without the shared-mask or reduced-budget approximations.

- `--mtp` uses the built-in MTP draft head with exact greedy target verification for `temperature == 0` requests. Sampled requests
  with top-k 1–64 use target-verified rejection/residual sampling, which preserves the requested sampling distribution. Draft and
  target rows use candidate-only Vulkan top-k; `STRIXWIN_NO_SAMPLED_MTP=1` restores ordinary autoregressive sampled decoding.
  Optional env knobs:
  - `STRIXWIN_DRAFT_TOKENS`: default draft count for `--mtp` (default `2`).
  - `STRIXWIN_DRAFT_VOCAB`: draft head vocabulary slice size in columns, multiple of 128 (default `98304`; `0` = full vocab).
  - `--prompt_lookup` / `--prompt-lookup`: opt in to exact greedy suffix lookup for copy-heavy workloads. It searches the last three committed tokens, verifies at most three proposals with the target model, and falls back to plain decode when no match exists. This takes precedence over `--mtp`; general prose is usually faster with MTP, while repeated code/tool output benefits from lookup.
  - `--dflash2`: opt in to the native Vulkan Cyber-Frost DFlash2 drafter for greedy requests. It uses the BF16 Safetensors checkpoint in `pack_cache/cyber_dflash2` (override with `--dflash2_dir`), INT8 draft projections, a 2,048-token context ring, seven proposals, and exact target verification in chunks of at most three rows. Sampled requests retain sampled MTP. DFlash currently disables prompt-prefix snapshots while active. `STRIXWIN_DFLASH_FP32=1` bypasses INT8 draft projections for A/B.
  - `STRIXWIN_NE_FP16=1`: force non-expert linears on pre-decoded FP16 `W_eff` (`weff_gemv_b4` / `weff_gemm_t64`) instead of the default
    wave trellis GEMV for `M <= 4` (`exl3_gemv_wave`).
  - `STRIXWIN_EXL3_TRELLIS=1`: run non-expert linears from trellis GEMV for all `M` (default uses wave trellis GEMV for `M <= 4` and FP16 tiled GEMM for `M >= 64`).
  - `STRIXWIN_OLD_MOE_GEMV=1`: use legacy `moe_expert_gemv_fast` for small-M (`M < 16`) MoE GEMV instead of default `moe_expert_gemv_wave` (A/B knob).
  - `STRIXWIN_OLD_PREFILL_GEMV=1`: disable `weff_gemm_t64` tiled FP16 GEMM for `M >= 64` (restores 4-row `weff_gemv_b4` loop; A/B knob).
  - `STRIXWIN_OLD_DRAFT_HEAD=1`: use FP16 `W_eff` draft head projection instead of default per-row int8 `lmhead_q8_gemv` (also skips its
    ~201 MB int8 build at load). Target greedy tokens are unchanged either way — MTP target verifies every proposal.
  - `STRIXWIN_MOE_GROUPED=0`: disable grouped expert-tile MoE prefill (`M >= 16`), reverting to per-assignment MoE GEMV (A/B knob; default grouped on).
  - `STRIXWIN_OLD_HC_MIX=1`: disable per-row int8 HC mix (`gr_fn_q8` + `gr_up_q8_gate`, default on for `M <= 4` on the 82 EXL3 combine
    sites) and skip building its ~340 MB int8 weights at load (A/B knob).
  - `STRIXWIN_OLD_GDN=1`: use legacy `gdn_recur` instead of register-resident `gdn_recur_reg` (A/B knob; default `gdn_recur_reg`).
  - `STRIXWIN_OLD_GDN_CONV=1`: use separate `gdn_conv` + `gdn_recur_reg` instead of the default fused non-history decode path at `M <= 4`.
  - `STRIXWIN_OLD_HC_APPLY_NORM=1`: disable deferred `gr_apply` + next `gr_norm` fusion at `M <= 4`.
  - `STRIXWIN_NO_PREFIX_CACHE=1`: disable the default four-entry LRU post-prefill prompt-prefix cache.
  - `STRIXWIN_PREFIX_CACHE_ENTRIES`: number of LRU prompt-prefix entries, clamped to 1–4 (default `4`). Each request restores the longest exact saved prefix. Plain requests can reuse an MTP snapshot's complete trunk state; MTP requests require an MTP snapshot because plain entries do not contain draft history.
  - `STRIXWIN_PREFIX_CACHE_GIB`: total saved attention-state budget, clamped to 4–32 GiB (default `16`). Attention KV is stored in reference-counted 2,048-token pages by default, so semantic checkpoints and generation-frontier entries share unchanged pages and the budget counts each physical page once. Set `STRIXWIN_PREFIX_CACHE_PAGED=0` for the legacy contiguous snapshots. Entries store FP32 K/V and indexer state; FP16 prefill mirrors are regenerated on demand rather than duplicated in each snapshot. Chat requests additionally checkpoint long system/tool prefixes (256 tokens or more) and the start of the last user message in multi-message conversations, so changing only the final question can reuse the stable document/history prefix.
  - `STRIXWIN_PREFIX_CACHE_DISK=1`: asynchronously spill evicted prompt snapshots to SSD and restore exact matching prefixes after eviction or a server restart. Disk-enabled snapshots use coherent host RAM rather than the GPU snapshot heap. `STRIXWIN_PREFIX_CACHE_DISK_DIR` overrides the default `pack_cache/prompt_cache` directory; `STRIXWIN_PREFIX_CACHE_DISK_GIB` sets the disk budget (4–512 GiB, default `64`). Spill is best-effort with one write in flight, atomic rename, model/prompt validation, and 64 MiB chunked restore.
  - `STRIXWIN_OLD_PLE_OVERLAP=1`: gather SSD PLE rows serially while recording the first prefill blocks, instead of overlapping that gather with the first block.
  - `STRIXWIN_OLD_GDN_CHUNK=1`: use `gdn_recur_reg` for large prefill chunks instead of the default 16-token WY `gdn_chunk` path.
  - `STRIXWIN_OLD_WMMA=1`: disable non-expert WMMA prefill GEMMs (including narrow split-K).
  - `STRIXWIN_OLD_SMALL_M=1`: disable the `M=5–64` shape-selective 16/32/64-row WMMA paths and the `M=5–15` eight-row vocabulary-head GEMV.
  - `STRIXWIN_OLD_WMMA_SK=1`: restore fixed split-K 4 for narrow prefill GEMMs instead of the default M-adaptive schedule.
  - `STRIXWIN_OLD_MOE_WMMA=1`: disable the six-kernel grouped MoE WMMA prefill pipeline.
  - `STRIXWIN_OLD_PF_ATTN=1`: use legacy `attn_qsa` for prefill instead of `attn_qsa_pf`.
  - `STRIXWIN_OLD_QSA_H16=1`: disable FP16 K/V mirrors for compact-index prefill attention and restore FP32 gathers. Decode always uses the FP32 cache path.
  - `STRIXWIN_OLD_QSA_EARLY_HIST=1`: keep binary-search QSA selection below 8,192 blocks for all batches instead of the default exact histogram path at `M>=64` above 512 blocks.
  - `STRIXWIN_QSA_SHARE4=1`: opt-in approximate long-prefill selection that shares one four-token group's mask; faster but not output-equivalent, off by default.
  - `STRIXWIN_QSA_PREFILL_BUDGET=N`: opt-in lower token budget for prefill attention at `M>=9` (checkpoint default 2,048); approximate, decode unchanged, off when unset.
  - `STRIXWIN_OLD_QSA_MASK_CLEAR=1`: restore full-context mask-row writes instead of the default active-range dense/sparse mask initialization for selectors at `M>=1024`.
  - `STRIXWIN_OLD_QSA_TIE_SCAN=1`: restore serial smallest-index tie selection instead of the exact ordered prefix scan used by binary selectors and by histogram selectors at `M<1024`, or larger batches at 4,096+ blocks (2,048+ for shared-mask selection).
  - `STRIXWIN_OLD_BATCH=1`: restore barriers after every dispatch instead of coalescing independent GDN/attention projection boundaries.
  - `STRIXWIN_PRIORITY_NORMAL=1`: keep normal process priority. By default `Model::load` sets `ABOVE_NORMAL_PRIORITY_CLASS` on Windows
    (ported from sibling `serve_model.py`, which measured ~12% MTP decode loss at normal priority).
  - `STRIXWIN_DRAFT_VOCAB` note: sibling default `65536` (`EXL3_MTP_DRAFT_VOCAB`) was A/B tested on Cyber-Frost and lowered D=2 draft
    acceptance (~0.59 vs ~0.64), so `98304` remains the default here.
  - `STRIXWIN_PLE_VRAM=1`: load the ~45 GB PLE n-gram tables into VRAM and run GPU `ple_gather` (opt-in for A/B; default is SSD mmap streaming).
  - `STRIXWIN_OLD_QSA=1`: use legacy `qsa_select` and `attn_qsa` for decode/verify (default uses `qsa_select_fast` and `attn_qsa_fast`+merge for `M <= 8`).
  - `STRIXWIN_OLD_SAMPLING=1`: restore full-vocabulary logit downloads and host `partial_sort` for sampled requests. By default, top-k 1–64 uses two-stage Vulkan top-k (40 workgroups plus merge), downloads only the candidates, and preserves the existing seeded sampler output.
  - `STRIXWIN_OLD_DENSE=1`: use legacy dense paths for all dense linear ops (default `dense_wg` for `M<=16, N<=64` and `dense_small` for `M>16, N<=2048`).
  - `STRIXWIN_OLD_PAIR=1`: disable gate+up+silu pair fusion (default on for shared expert at `M<=4` and routed MoE at `M<16` with uniform bits).
  - `STRIXWIN_TRACE=1`: record per-section GPU timestamps inside one command buffer and print aggregated section times for the chunk.
- First run builds a cached pack (`pack_cache\weights.pack` ~67 GB on SSD, `manifest.json` tag `strixwin-v3-weff-...`); PLE remains in
  that SSD file for demand-paged mmap. Subsequent starts load/upload only non-PLE weights (~22 GB) and start in **~25–34 s**
  (measured server `/health` ready in **24.3 s**; full model load 33.7 s).

### Endpoints

- `GET /health` and `GET /v1/health`
- `GET /v1/models`
- `POST /v1/chat/completions` — non-stream JSON and `stream: true` SSE (`chat.completion.chunk`, `data: [DONE]`),
  separates `reasoning_content` (thinking) and `content`, supports `reasoning_content`/`reasoning` history fields,
  `enable_thinking` and `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`), `stop`, `seed`, `max_tokens`/`max_completion_tokens`,
  `temperature` (default 1.0), `top_p` (0.95), `top_k` (20), `min_p` (0.0). Content can be string or `[{"type":"text","text":"..."}]` parts.
- `POST /v1/completions` — non-stream and SSE for string prompts.
- `GET /metrics` — Prometheus metrics with live active-request prefill/decode elapsed time, token counts, rates, prefix reuse,
  and TTFT via `strixwin_active_request_*`; aggregate counters and rates include in-flight work.
- Optional `--api_key` (Bearer token check on `/v1/*` paths).

CLI one-shot generation:
```powershell
.\build\win-release\strixwin.exe generate --temperature 0 --max_tokens 128 --prompt "Explain gradient descent briefly."
```

## Measured Performance (Windows 11, Strix Halo 8060S)

### Latest pass: decode kernel fusion, fast QSA, and SSD-streamed PLE

Applied concepts from Crucible (multi-matrix / fused `Lin` GEMV, eliminating separate epilogue passes, parallel top-k instead of
serial selection loops) and sibling `exllamav3-amd` (skinny dense projections, avoiding tiny-matrix split-K overhead):

- **Wave trellis GEMV v2**: original row-major tile order (column-block-major CBM repack was A/B tested and **slower** on this driver,
  so no pack rebuild) with LDS-staged `xh` 32-tile chunks and compile-time bit-width specialization (`exl3_gemv_wave_b3/b4/b6`,
  `moe_expert_gemv_wave_b3/b4/b6` for uniform-bit MoE projections, plus generic runtime-bit LDS versions). Measured isolated GEMV
  throughput ~180–226 GB/s (`lm_head` K6 1.69 ms at ~226 GB/s). Tuned K-splits: non-expert `N<=1024` uses `ks=min(16,max(4,kt/8))`,
  `N>=8192` uses 4, else 8; MoE wave uses `ks=8` for `K=2048` and `ks=2` for `K<=512`.
- **Gate+up+silu pair fusion**: `had_in_pair` + `exl3_gemv_wave_pair_b*` + `sum_had_pair_silu` (shared expert, `M<=4`) and
  `moe_had_in_gu` + `moe_expert_gemv_wave_gu_b*` + `moe_sum_had_gu_silu` (routed MoE, `M<16`, uniform expert bits). Cuts 7 serial
  dispatches to 3 per pair. Verified partials/`moe_xh` bit-identical and final output `relL2 ≈ 8e-8` (1 fp32 ULP) in `test_pair_fusion`.
- **Fast QSA decode/verify**: `qsa_select_fast` (coalesced `uvec4` pooled-key loads, wave-per-block dot products, exact 32-step binary-search
  top-k with smallest-index tie-break — replaces old 512-iteration ~4,600-barrier loop past 2K context) and `attn_qsa_fast` +
  `attn_qsa_merge` (256 threads, 4 KV splits per query head, coalesced K loads, skips unselected blocks and zero-weight V loads).
  Output is **bit-identical across plain vs verify rows** at the same query position; `qsa_select_fast` bitmask words match `qsa_select`
  bit-exactly in `test_fast_decode`. Prefill (`M > 8`) still uses legacy `attn_qsa`.
- **Small dense projections and parallel grids**: `dense_wg` (one 128-thread WG per output column) for `M<=16, N<=64` — measured
  **3.6 µs vs 43 µs** for N=32 (`dense_small`) and 22.7 µs for old split-K; N=1 in 2.9 µs. `dense_small` kept for `M>16, N<=2048`
  (prefill router 0.25 ms vs 1.36 ms old loop). `moe_reduce` and `gr_apply` parallelized over column blocks (math per element unchanged).
- **PLE n-gram tables streamed from SSD instead of VRAM** (default): 45 GB PLE tables are read via read-only memory mapping of
  `weights.pack` (OS demand paging from SSD) and gathered per token on CPU into `ple_emb_buf_`. Bit-exact `ple_emb` and full
  248,320 logits vs VRAM PLE (`test_ple_stream`).

Verified results on the GPU free of external model servers:

| Metric | Baseline (`7cbafad` / earlier pass) | Current verified | Conditions |
|---|---|---|---|
| Plain greedy decode (6-prompt mean, 64 tok, interleaved A/B) | 25.01 tok/s | **37.56 tok/s** | Interleaved P/D2/D3 per prompt, `avg_bg_cores=0.64` |
| **MTP greedy decode `D=2` (6-prompt mean, 2 reps)** | 31.60 tok/s | **47.43 tok/s** (**12/12 exact vs plain**) | Same interleaved A/B run (`ab_decode 64 2000`) |
| **MTP greedy decode `D=3` (6-prompt mean, 2 reps)** | 24.51 tok/s | **47.81 tok/s** (**12/12 exact vs plain**) | Same interleaved A/B run |
| GDN pair-fusion decode, plain / `D=2` / `D=3` (`test_mtp 16`) | 39.25 / 50.12 / 47.74 tok/s (separate projections) | **39.80 / 50.47 / 50.05 tok/s** | **6/6 exact** on D=2 and D=3; dense `test_gdn_pair` and HTTP pass |
| FP32 dense-workgroup router, plain / `D=2` / `D=3` (`test_mtp 16`) | 33.35 / 44.83 / 44.47 tok/s (`dense_gemv_reg`+reduce) | **37.64 / 48.30 / 46.68 tok/s** | `dense_wg` at N=256: 18.7 µs vs 24.5 µs; 6/6 exact |
| Attention K/V pair fusion, plain / `D=2` / `D=3` (`test_mtp 16`) | 37.64 / 48.30 / 46.68 tok/s | **40.70 / 51.26 / 48.61 tok/s** | **6/6 exact**; prefill stable at 1172–1186 tok/s |
| Q/indexer pair fusion, plain / `D=2` / `D=3` (`test_mtp 16`) | 40.70 / 51.26 / 48.61 tok/s | 39.71 / 51.33 / 48.61 tok/s (neutral within noise) | **6/6 exact** |
| Prefill `L=512` / `L=1024` (`test_grouped`, SSD PLE default) | 195.2 / 187.9 tok/s | **397.7 / 371.6 tok/s** (grouped; `max_abs_diff = 0` on all 4 checks) | Also 419.4 / 392.8 tok/s measured with VRAM PLE earlier in pass |
| Prefill `L=2976–2977` (`bench_prefill`, `chunk_size=4096`) | 406.9 tok/s legacy reference | **802.2 / 1189.0 / 1190.1 tok/s** on seeds 707/808/909 | Expected top-1 tokens 22/23/24; GPU mean on the two longer runs is **1189.5 tok/s** |
| Long prefill `L=35,706`, four-pass QSA histogram | 39.807 s | **34.810 s / 1025.8 tok/s** (**12.6% faster**) | Same top-1 token 22; beyond the old 32K selector limit |
| Long MTP prefill `L=35,706`, four-pass QSA histogram | 48.815 s | **41.403 s / 862.4 tok/s** (**15.2% faster**) | Same top-1 token 22 |
| Compact-index `qsa_pf_expand2`, `M=2987` | 0.102 ms | **0.072 ms** (**29.4% faster**) | Exact sorted indices/validity bits; full long-prefill wall time neutral within noise |
| FP16 K/V compact-index attention, `M=2987`, 28K history | 148.333 ms | **75.919 ms** (**48.8% faster**) | Bit-exact output; short-history kernel **37.985 → 28.420 ms** |
| Narrow HC-down WMMA, `M=2987` / `M=4096` | 1.029 / 1.336 ms (fixed split-K 4) | **0.986 ms split-K 2 / 1.251 ms regular** | Interleaved rotating-weight benchmark; adaptive schedule |
| HTTP prefix cache, exact 3,746-token repeat (MTP) | 4.148 s TTFT | **0.0231 s TTFT** | Identical output; 3,759-token prefix+suffix: **4.097 → 0.169 s** |
| HTTP prefix cache, exact 3,506-token repeat (plain) | 3.927 s TTFT | **0.00559 s TTFT** | Identical output; 3,515-token prefix+suffix: **2.749 → 0.115 s** |
| Two-entry LRU, 3,098-token `A → B → A` (MTP) | Third request misses with one entry | **0.0235 s TTFT**, all **3,098 tokens reused** | Output identical to cold A; cold requests were 6.10–20.57 s under background load |
| Peak GPU dedicated memory during load (`PLE` SSD vs VRAM) | 67.67 GB | **25.51 GB** | Measured via GPU Adapter Dedicated Usage counters |
| Pack load time (`Model::load` from cache) | 68.74 s | **33.74 s** (HTTP `/health` ready in **24.3 s**) | SSD PLE skips reading/uploading 45 GB PLE |
| PLE SSD gather vs VRAM GPU `ple_gather` | — | **bit-exact** (`ple_emb` 32,768 values and 248,320 logits: `0` bit diffs) | `test_ple_stream` A/B in separate processes |

- The **≥40 tok/s decode target is met** (MTP `D=2` 47.43 tok/s and `D=3` 47.81 tok/s multi-prompt means; plain decode 37.56 tok/s).
  The **≥1900 tok/s prefill target is still unmet**: the cleaned WMMA + chunked-GDN build measures **1189.5 tok/s** on the two longer
  prompts, with an 802.2 tok/s outlier on the first prompt. Non-expert WMMA, the six-kernel MoE WMMA pipeline, prefill QSA attention,
  and 16-token WY GDN chunks are enabled by default. The legacy MoE partial-buffer overflow above ~1250 tokens is fixed.
- Passed on this code: `test_core`, `test_decode_kernels`, `test_gemm_t64`, `test_ported_kernels`, `test_pair_fusion`,
  `test_fast_decode`, `test_gpu`, `test_grouped`, `test_wmma`, `test_moe_e256 5 3`, `test_attn_pf`, `test_gdn_chunk`,
  `test_mtp 96` (6/6 exact on D=2 and D=3), and `tools/test_http.py` against `strixwin.exe serve --mtp --max_ctx 8192 --chunk_size 4096`
  (all HTTP checks passed; server stopped cleanly with 0 remaining processes). `dumpbin /dependents` lists only `vulkan-1.dll`,
  `WS2_32.dll`, `KERNEL32.dll`, MSVC/UCRT. Note on running tests: run GPU test processes **one at a time** (avoid parallel GPU jobs
  or launching 6+ short-lived Vulkan test processes back-to-back without pauses — that triggered recoverable WDDM `0x141` TDR resets
  on this machine's `amdkmdag` driver, without reboots; long-lived single processes all completed cleanly).

### Previous pass: Crucible / other Strix Halo EXL3 engine research ports (`2f5eafd`)

Researched [Yamz-Labs/kyojin](https://github.com/Yamz-Labs/kyojin/tree/main/exllamav3),
[jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo) (native C++/HIP Qwen4 EXL3 engine),
[CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (`RDNA_NOTES.md` and gfx1151 WMMA/MoE kernels),
[hyukudan/strix-trellis](https://github.com/hyukudan/strix-trellis), and
[shawnshekari/strixite](https://github.com/shawnshekari/strixite) (from-scratch Qwen4-35B-A3B engine; ~70 tok/s decode and ~3,190 tok/s
prefill on **8-bit `strixw` weights**, not EXL3 — its throughput mostly comes from simpler 8-bit kernels plus big prefill chunks and wide MTP).
Crucible's Qwen4 EXL3 4.08/5.05 bpw numbers (~3,360–4,615 tok/s cold prefill, C=1 greedy MTP-7 decode ~69 prose / ~108–129 code tok/s, and
plain AR ~65–70 tok/s) were measured on Linux ROCm 10.2 with `performance` power profile (~110–140 W package power, 2.67–2.69 GHz clocks).
See `docs/research_notes.md` items 18–21 for full sources and details.

Ports implemented in this pass (details and A/B opt-out knobs in the list above):
- **Crucible-style wave trellis GEMV** (`exl3_gemv_wave`, `moe_expert_gemv_wave`) adapted from Crucible's `LinGemvBody` (`exl3.h`,
  `exl3_gemv.h`, `lane_window.h`): one wave32 per 16-column tile block, 3-dword lane window loads (4-tile register prefetch), contiguous
  `7K+16`-bit extraction into 8 fragment states, 2 `subgroupShuffleXor` reduction steps, and **zero workgroup barriers and zero LDS** in the
  kernel (replacing 2 barriers + 32 LDS weight reads per 16-k tile in the old LDS GEMV). Non-expert Cyber-Frost EXL3 weights are **K6**
  (3.5 bpw avg pack, `mcg` codebook); wave trellis GEMV replaces FP16 `W_eff` GEMV for `M <= 4`, cutting dense weight bytes **2.67x**
  (e.g. `lm_head` 381 MB trellis vs 1017 MB FP16; GDN qkv 12.6 MB vs 33.6 MB). Routed MoE uses it for `M < 16` (opt out `STRIXWIN_OLD_MOE_GEMV=1`).
- **Tiled prefill FP16 GEMM `weff_gemm_t64`** (64×64×32 LDS tiles, 4×4 `vec4` micro-tile, 16 named scalar FP32 accumulators): fixes a major
  prefill bug where `M >= 5` looped `weff_gemv_b4` in 4-row GEMV slices, re-reading all non-expert FP16 weights `M/4` times per chunk
  (~128× at `chunk_size=512`). Default for `M >= 64` (opt out `STRIXWIN_OLD_PREFILL_GEMV=1`).
- **Per-row int8 draft head `lmhead_q8_gemv`** (simpler alternative to Crucible's q4/q2 coarse draft-head + EXL3 block-rescore in `draft_quant.h`):
  symmetric per-row int8 on the 98,304-row draft slice (~201 MB vs ~402 MB FP16), wave32-shuffle reduction, reads at **~216 GB/s**.
  Also fixed a bug in the draft tail on the `weff` path where `tail.weff_u32_off` was not offset by `draft_tail_start_`.
- **Bank-free `gr_up_q8_gate` LDS transpose**: eliminates 8-way LDS bank conflicts on `sh_t` reads; bit-identical output.

Measured kernel-level and GPU-timestamp results (reliable under desktop CPU noise; wall-clock tok/s caveat below):

| Measurement | Old path | New path | Delta |
|---|---|---|---|
| MoE wave GEMV partial time, gate `K=2048, N=512` M=1 / M=2 / M=4 | 46.2 / 91.8 / 176.2 µs | 33.3 / 60.1 / 116.9 µs | **−28% / −34.5% / −34%** |
| MoE wave GEMV partial time, down `K=512, N=2048` M=1 / M=2 | 51.2 / 92.7 µs | 34.8 / 60.7 µs | **−32% / −34%** |
| Non-expert wave K6 GEMV (`K=2048, N=8192`, M=1 / M=2) vs FP16 `weff_gemv_b4` | 0.147 / 0.151 ms | 0.083 / 0.085 ms (ks4) | **−44% kernel time** (bytes 12.6 MB vs 33.6 MB) |
| Non-expert wave vs previous trellis `exl3_gemv_fast` | 33–71 GB/s | 108–151 GB/s (shapes tested) | **~2–2.7× throughput** |
| `weff_gemm_t64` prefill GEMM vs 4-row `weff_gemv_b4` loop (`M=512`) | 9.70 ms (`K=2048,N=8192`), 1.52 ms (`K=512,N=2048`) | 3.60 ms / 0.24 ms (best burst, 4.8 TF/s) | **2.7–6.3× faster** |
| Draft head GEMV `N=98304, K=2048` (`weff_gemv_b4` vs `lmhead_q8_gemv`) | 1.670 ms (402 MB FP16) | 0.928 ms (201 MB int8) | **−44.5%** |
| Whole-model GPU time per plain token (calibrated: ref GEMV 0.0361 vs 0.0373 ms, ~3% clock diff) | 81.64 ms (FP16 `W_eff` + old MoE) | **53.12 ms** (wave trellis + wave MoE) | **−35% GPU time** |
| Whole-model GPU time for M=2 / M=3 verify-shaped pass (same calibration) | 87.45 / 93.31 ms | **60.13 / 64.26 ms** | **−31% GPU time** |

Accuracy & exactness for the new wave build: partials match `exl3_gemv_fast` to `relL2 ≈ 4.2–4.5e-7` for every `bits = 1..8` and `M = 1..4`;
`t64` matches `weff_gemv_b4` to `relL2 ≈ 7.9e-7`; `test_grouped` grouped vs ungrouped MoE prefill is **bit-exact (`max_abs_diff = 0`)**;
`test_mtp 96` gave **6/6 exact vs plain on both D=2 and D=3**; fixed-prompt logits vs `7cbafad` default have **cosine 0.9973** with top-1
`11751` (`' Paris'`) and **top-5 5/5** overlap. Plain greedy token IDs can differ from `7cbafad` on a few prompts because wave GEMV uses a
different (fixed per-row) FP32 summation partition over trellis weights rather than FP16-rounded `W_eff` (greedy outputs remain coherent).
`test_core`, `test_gpu`, `test_decode_kernels`, `test_ported_kernels`, and `test_gemm_t64` all passed on that commit, and `dumpbin /dependents`
lists only `vulkan-1.dll`, `WS2_32.dll`, Win32/CRT. HTTP suite was deferred on `2f5eafd` due to an external server on the GPU and has since
been run and passed on the latest pass above.

**Wall-clock throughput caveat (machine heavily contended this session)**: clean wall-clock throughput could not be re-measured after
~10:30 local because external background jobs (Chrome, Python, `omp`, `backgrounddownload`, Taskmgr) were consuming **~4 to ~14 non-idle CPU
cores** (`bench_wrap` `avg_bg_cores` 1.4–4.0, spikes to 3.1–4.0) and CPU thermal zone sat at **85–92 °C** on `HP Optimized (Modern Standby)`
power plan. Under that thermal/power pressure APU package throttling cut both plain and MTP wall rates 2–5× (4–25 tok/s spikes on identical
code). The calibrated GPU-timestamp deltas (−35% decode GPU time, −31% verify GPU time) and isolated kernel microbenchmarks above are the
trustworthy measurements for this pass; wall-clock multi-prompt means should be re-run on a cool, idle machine. Earlier sibling ports
(`7cbafad`) still measured 25.0 plain / 31.6 MTP D=2 tok/s on a cool window; this pass reduces GPU work well below that baseline.
The ≥40 tok/s decode / ≥2000 tok/s prefill targets are still not demonstrated as clean wall-clock numbers.

### Previous pass: sibling `exllamav3-amd` optimization ports (`7cbafad`)

Applied techniques from `../exllamav3-amd` (see `docs/research_notes.md` items 14–17 for exact sources and skipped nulls):
per-row int8 HC mix weights (from `gr_mix_q8`, applied to strixWin's exact `W_eff` down + `inject` and `up` formulas without folding
`w_h`), register-resident GDN delta-rule state (from `gdn.cu`), and `ABOVE_NORMAL_PRIORITY_CLASS` process priority (from `serve_model.py`).
All comparisons below were separate external processes (no in-process env mutation).

Isolated GPU microbenchmarks (`bench_ported_kernels.exe`, batched dispatches, best of 7 interleaved A/B reps — low sensitivity to desktop noise):

| Kernel stage | Old | New | Delta |
|---|---|---|---|
| GDN recurrence `M = 1` (32 heads) | 20.9 µs | 11.2 µs | **−46.2%** |
| GDN recurrence `M = 4` (verify chunk) | 66.0 µs | 16.3 µs | **−75.3%** |
| HC mix `M = 1` (norm + down + act + up + tail) | 29.4 µs | 20.2 µs | **−31.4%** |
| HC mix `M = 3` | 54.1 µs | 36.9 µs | **−31.8%** |

Across 30 GDN layers + 80 combine HC sites, this cuts ~1.0 ms per plain token and ~2.9 ms per `M=4` verify pass of kernel work.

Full-model / prefill measurements (`bench_wrap.ps1`, power scheme `HP Optimized (Modern Standby)`):

| Metric | Pre-port (`ead7ee9` / same-session old paths) | With ports (default build) | Conditions |
|---|---|---|---|
| Plain greedy decode, 6-prompt mean (`test_mtp 96`) | 23.99 tok/s (`ead7ee9`); 23.58 same-session | **25.01 tok/s** (per prompt 24.79–25.23) | 45 s pre-run cooldown, `avg_bg_cores=0.83` |
| **MTP greedy decode (`D = 2`), 6-prompt mean** | 31.42 tok/s (`ead7ee9`); 30.41 same-session | **31.60 tok/s** (**6/6 exact** vs plain) | Same run above; `test_mtp 64` also gave **31.29 tok/s** (6/6 exact) |
| MTP greedy decode (`D = 3`), 6-prompt mean | 31.02 tok/s (`ead7ee9`); 18.78 same-session old paths | 24.51 tok/s (p0/p1 30.3/31.4 before late-run GPU drift; 4/6 exact at margins 0.020 and 0.047) | `STRIXWIN_MTP_PROF` showed GPU draft time doubling mid-run (6.5→12.8 ms) while host `rest_ms` stayed ~1 ms |
| Prefill L=512 / L=1024 (`test_grouped.exe`, `chunk_size=512`) | 182.21 / 176.09 tok/s | **195.23 / 187.89 tok/s** | Bit-exact (`max_abs_diff = 0`) vs ungrouped, `avg_bg_cores=0.81` |
| Logits vs old paths (fixed prompt `"The capital of France is"`) | — | cosine **0.9973**, top-1 `11751` (`' Paris'`) identical, top-5 **5/5** overlap | `dump_logits.exe` separate processes |

Environment caveat on this machine: host CPU-visible RAM is **31.8 GB** (the rest of the 128 GB is GPU carveout), so loading the 67 GB pack
through CPU staging causes working-set trims (~24 GB → 0.84 GB) and load times of 60–110 s. Sustained runs also show GPU-side clock/contention
drift after ~60–100 s (`draftGPU` doubling for identical draft work) plus heavy desktop bursts (one baseline run with Chrome burning 155 CPU-s
and `avg_bg_cores=1.41` dropped plain decode to 16.3 tok/s — excluded as contaminated). `tools/test_http.py` passed in full on the `--mtp` server
from this build. **The earlier targets (≥40 tok/s decode, ≥2000 tok/s prefill) remain unmet**: new defaults deliver ~25.0 tok/s plain and ~31.6 tok/s MTP D=2 decode and ~188–195 tok/s prefill.

### Previous optimization pass (MTP draft chain, GPU argmax, HC tail fusion, grouped MoE)

Measured with
`test_mtp.exe 96` (`temperature = 0`, 96 generated tokens per prompt over **6 prompts**, prompt lengths 5–17 tokens) wrapped in
`tools/bench_wrap.ps1` to record concurrent background CPU usage:

| Metric | Previous baseline (`f26f5fb`) | Current measured |
|--------|-------------------------------|------------------|
| Plain greedy decode, 6-prompt mean | 23.24 tok/s | **23.99 tok/s** (per prompt 23.75–24.20) |
| **MTP greedy decode (`D = 2`), 6-prompt mean** | 25.39 tok/s | **31.42 tok/s** (**+23.8%** vs 25.39; per prompt 30.28–32.34) |
| MTP greedy decode (`D = 3`), 6-prompt mean | ~24.00 tok/s | **31.02 tok/s** (6/6 exact vs plain) |
| Prefill, 512-token prompt (`chunk_size=512`, best of 2) | 117.50 tok/s ungrouped | **182.21 tok/s** grouped (**bit-exact** `max_abs_diff = 0`) |
| Prefill, 1024-token prompt (`chunk_size=512`, best of 2) | 114.05 tok/s ungrouped | **176.09 tok/s** grouped (**bit-exact** `max_abs_diff = 0`) |
| Prefill via HTTP `/v1/completions` (705-token prompt, `--chunk_size 512 --mtp`) | ~98 tok/s (682-token, old build) | **157.64 tok/s** server-reported |
| Server greedy decode via `/v1` (`--mtp`, short prompts) | ~25.9 tok/s server-reported | **30.8–33.4 tok/s** server-reported |
| `weff_gemv_b4` non-expert FP16 GEMV bandwidth (`K=2048, N=8192`) | ~230 GB/s | ~230–235 GB/s (near measured 235–238 GB/s DRAM read peak) |
| Draft acceptance rate (`D = 2` shortlist head `V=98304`) | ~0.60–0.73 | ~0.59–0.73 (avg ~1.86 new tokens per target round) |

Measurement conditions & target gap: during the quoted runs `bench_wrap.ps1` measured **~0.61–0.65 average background CPU cores** in use by
other processes on the machine (Chrome, Tern `omp` daemon, desktop UI), and the active Windows power scheme is `HP Optimized (Modern Standby)`;
contended runs vary noticeably (5–28 tok/s spikes observed under heavy background bursts), while clean intervals give tight 24.0 tok/s plain
and 30.5–32.4 tok/s MTP means. An earlier run of the same code reached 32.18 tok/s D=2 / 32.44 tok/s D=3 (24 tokens, 6/6 exact for both D).

**Earlier pass target gap** (targets ≥40 tok/s decode and ≥2000 tok/s prefill, still unmet): that pass delivered +24% MTP decode
and +54–61% prefill, reaching ~31.4 tok/s MTP decode and ~157–182 tok/s prefill — below those targets. Root causes measured during that pass:
- Non-expert FP16 `W_eff` GEMV already runs at ~230 GB/s against a measured ~235–238 GB/s DRAM read ceiling, and M=1 trunk GPU sections sum to ~35 ms
  (~35.5 ms section sum; ~40 ms wall per plain token). Remaining non-weight time is small-N kernel latency in HC norm/mix, routed MoE trellis decode
  (which scales with assignment count `R`), and the 1 GB FP16 `lm_head` pass (~4.2 ms).
- On this AMD Windows Vulkan driver, hand-written `VK_KHR_cooperative_matrix` GEMMs capped at **~5–13 TFLOP/s** on real tiles despite a measured
  **~44 TFLOP/s** register-only `coopMatMulAdd` peak and **~20 TB/s** conflict-free LDS bandwidth; global `coopMatLoad` emits uncoalesced/strided loads,
  and LDS `coopMatLoad` has strict layout/spill hazards. SIMT FMA GEMM prototypes similarly capped around **~4–6 TFLOP/s** due to LDS instruction/bank
  bottlenecks. Sustaining 2000 tok/s prefill would require roughly **~11 TFLOP/s** of effective GEMM throughput plus single-pass expert reads, which
  was not achieved. See `docs/research_notes.md` for the detailed null results.

Comparison context: AMD's published Strix Halo `llama.cpp` Vulkan numbers for Qwen4 35B-A3B (different weight quantization) are
~42 tok/s plain and ~57 tok/s MTP (see `docs/research_notes.md`).

## Verification Summary

- **Unit & kernel tests** (`test_core.exe`, `test_gpu.exe`, `test_decode_kernels.exe`, `test_ported_kernels.exe`): all pass.
  - `test_ported_kernels.exe`: `gdn_recur_reg` vs `gdn_recur` at `M = 1, 3, 16, 64` with/without `save_hist` matches to `relL2 ~ 2.3e-7`;
    `gr_fn_q8` + `gr_up_q8_gate` match a CPU reference on the quantized weights to `relL2 ~ 1.5e-6` (`dm`) and `~1e-5` (`mixed`).
  - Tokenizer **17/17 exact** vs Hugging Face `tokenizers`; chat-template rendered IDs **6/6 exact** vs Jinja+`tokenizers` fixtures.
  - IEEE half roundtrip bit-exact; trellis packing roundtrip K=1..8; EXL3 Hadamard + `W_code` identity; `W_eff` half2 vs reference `W_eff` relL2 ~2e-4.
  - GPU codebook decode vs CPU: **0/65536 diffs** for codebooks `cb = 0, 1, 2`. EXL3 GEMM/GEMV and MoE LDS fast GEMV match CPU to L2 relative error ~`1e-7..1e-6`.
- **Full-model vs PyTorch CPU reference** (independent NumPy mmap + PyTorch CPU implementation of EXL3 Hadamard, GDN, QSA, MoE, PLE):
  - PLE stage intermediates match with relL2 `0.0` (`emb`, `key_n`, `val`) and post-PLE streams cosine `0.999999`.
  - 40-layer residual stream cosines between `0.999999` (layer 0) and `0.9991` (layer 39).
  - Final logits on `"The capital of France is"`: **cosine = 0.9964**, argmax matches (`11751` `' Paris'`, logit 17.08 GPU / 17.26 reference),
    **top-5 overlap 5/5**. (Residual ~0.36% logit difference comes from bf16/half intermediate rounding differences and a layer-2 MoE top-k boundary perturbation; continuation decodes cleanly as `" Paris. The capital of Spain is Madrid..."`.)
- **MTP greedy equivalence**: on the latest ports build `test_mtp 96` matched **6/6** for `D=2` and **4/6** for `D=3` (two late divergences
  at small top-2 margins `0.047` and `0.020` after int8 HC / register-GDN FP32 summation-order changes; greedy text remains coherent).
  On the previous pass's 96-token run `D=3` matched **6/6** and `D=2` **5/6**. The single
  differing `D=2` prompt diverges late (index 81) at a position where target top-2 logits are `25.0002` vs `24.6879` (**margin 0.312**) after
  80 tokens of multi-row vs single-row FP32 summation-order drift (target top-1 token `5774`). At 24-token runs both D=2 and D=3 matched **6/6**.
  Verify argmax is computed on GPU over full logits, with target token-for-target verification unchanged. Grouped MoE prefill is separately
  verified **bit-exact** against ungrouped MoE (`max_abs_diff = 0` on final logits at L=512 and L=1024 by `test_grouped.exe`), and
  `gr_tail_post` and small-K `weff_gemv_b4` are verified in `test_decode_kernels.exe`.
- **HTTP server**: `tools/test_http.py` passes on the `--mtp` server (non-stream chat/completions, SSE JSON framing and `[DONE]`, reasoning split,
  content-parts arrays, stop-string trimming, seed determinism, and concurrent clients), and non-MTP greedy requests use the GPU argmax path.
- **Windows stability & independence**: zero new bugchecks (`0x119`, Event ID 41/1001) or GPU engine resets (`4101`) during all `strixWin`
  runs (last entries in System log are from Dec 23 23:07 prior exllamav3 ROCm runs). Windows TDR registry was never changed.
  `dumpbin /dependents` on `strixwin.exe` lists only `vulkan-1.dll`, `WS2_32.dll`, `KERNEL32.dll`, MSVC/UCRT DLLs.

## Docs

- `docs/research_notes.md` — GitHub repositories and articles researched, best practices adopted, and empirical Strix Halo lessons.
- `docs/architecture.md` — source layout, Vulkan runtime, memory layout (4 GiB limit handling), pack format, forward math, kernels, and MTP design.
- `docs/model_extension_plan.md` — staged plan to generalize to other model families (Qwen3/Llama, Qwen3-Next/GLM, DeepSeek MLA/DSA, GGUF, vision tower), with concrete verification gates.
- `AGENTS.md` — repository invariants and safe build/test workflow for future contributors/agents.

## Project Layout & Tests

- `scripts/build.bat` — supported build script.
- `tests/`:
  - `test_core.cpp`: CPU unit tests (JSON, half, trellis, EXL3, `W_eff`, tokenizer/chat golden fixtures).
  - `test_gpu.cpp`: Vulkan codebook and EXL3 GEMM/GEMV/MoE correctness vs CPU.
  - `test_mtp.cpp`: plain vs MTP greedy equivalence and throughput over 6 prompts (args: `[max_new_tokens]`).
  - `bench_weff.cpp`, `bench_kernels.cpp`: kernel benchmarks (run alone, on quiet machine).
  - `test_decode_kernels.cpp`: `weff_gemv_b4` K=256..2048 vs CPU and `gr_tail_post` vs `gr_tail`+`gr_post` unit checks.
  - `test_grouped.cpp`: grouped MoE prefill bit-exactness check vs ungrouped (`STRIXWIN_MOE_GROUPED=0/1`) and throughput benchmark at L=512/1024.
  - `test_ported_kernels.cpp`, `bench_ported_kernels.cpp`: correctness and batched GPU timing for `gdn_recur_reg`, int8 HC kernels,
    `lmhead_q8_gemv`, and `exl3_gemv_wave` across `bits = 1..8`.
  - `test_gemm_t64.cpp`: `weff_gemm_t64` prefill tiled GEMM accuracy vs `weff_gemv_b4` and throughput comparison.
  - `bench_stages.cpp`: prefill lengths (128/512/1024) plus plain and MTP D=2/D=3 decode throughput benchmark.
  - `test_layers.cpp`, `test_model.cpp`, `test_ref.cpp` (+ `cpu_ref.cpp`): early-layer and debug harnesses.
  - `dump_logits.cpp`: fixed-prompt logits/stream dump helper.
- `tools/`:
  - `test_http.py`: HTTP server end-to-end functional test suite (`python tools/test_http.py <port>`).
  - `bench_wrap.ps1`: benchmark wrapper that reports concurrent background CPU cores consumed during a run.
  - `torch_full_ref.py`, `torch_final_head.py`, `compare_logits.py`, `compare_ple.py`: PyTorch CPU reference and comparison scripts
    (development verification tools only — never part of `strixwin.exe`).
