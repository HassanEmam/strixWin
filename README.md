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
- **GPU memory**: Cyber-Frost with the BF16 PLE n-gram table resident needs ~70 GB VRAM (PLE is ~41 GB, routed EXL3 experts
  ~20 GB, pre-decoded non-expert FP16 `W_eff` ~4.6 GB, plus KV/state buffers). Designed for Strix Halo unified-memory setups
  where most RAM is carved out to the GPU (~96 GiB carve-out, ~91 GiB Vulkan budget). System RAM ~32 GB is sufficient because
  PLE lives in VRAM, not OS RAM.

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
  --host 127.0.0.1 --port 8000 --max_ctx 8192 --chunk_size 128

# Enable built-in MTP speculative decoding (default draft length 2 on greedy requests; override with --num_draft_tokens N)
.\build\win-release\strixwin.exe serve --port 8000 --mtp
```

- `--mtp` uses built-in MTP draft head with exact greedy target verification for `temperature == 0` requests. Sampling requests
  (`temperature > 0`) use standard top-k/top-p sampling. Optional env knobs:
  - `STRIXWIN_DRAFT_TOKENS`: default draft count for `--mtp` (default `2`).
  - `STRIXWIN_DRAFT_VOCAB`: draft head vocabulary slice size in columns, multiple of 128 (default `98304`; `0` = full vocab).
  - `STRIXWIN_EXL3_TRELLIS=1`: run non-expert linears from trellis GEMV instead of pre-decoded FP16 `W_eff` (A/B knob).
  - `STRIXWIN_MOE_GROUPED=0`: disable grouped expert-tile MoE prefill (`M >= 16`), reverting to per-assignment MoE GEMV (A/B knob; default grouped on).
  - `STRIXWIN_OLD_HC_MIX=1`: disable per-row int8 HC mix (`gr_fn_q8` + `gr_up_q8_gate`, default on for `M <= 4` on the 82 EXL3 combine
    sites) and skip building its ~340 MB int8 weights at load (A/B knob).
  - `STRIXWIN_OLD_GDN=1`: use legacy `gdn_recur` instead of register-resident `gdn_recur_reg` (A/B knob; default `gdn_recur_reg`).
  - `STRIXWIN_PRIORITY_NORMAL=1`: keep normal process priority. By default `Model::load` sets `ABOVE_NORMAL_PRIORITY_CLASS` on Windows
    (ported from sibling `serve_model.py`, which measured ~12% MTP decode loss at normal priority).
  - `STRIXWIN_DRAFT_VOCAB` note: sibling default `65536` (`EXL3_MTP_DRAFT_VOCAB`) was A/B tested on Cyber-Frost and lowered D=2 draft
    acceptance (~0.59 vs ~0.64), so `98304` remains the default here.
  - `STRIXWIN_TRACE=1`: record per-section GPU timestamps inside one command buffer and print aggregated section times for the chunk.
- First run builds a cached pack (`pack_cache\weights.pack` ~67 GB, `manifest.json` tag `strixwin-v3-weff-...`) in ~3 minutes;
  subsequent starts load weights from the pack in ~55-60 seconds.

### Endpoints

- `GET /health` and `GET /v1/health`
- `GET /v1/models`
- `POST /v1/chat/completions` — non-stream JSON and `stream: true` SSE (`chat.completion.chunk`, `data: [DONE]`),
  separates `reasoning_content` (thinking) and `content`, supports `reasoning_content`/`reasoning` history fields,
  `enable_thinking` and `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`), `stop`, `seed`, `max_tokens`/`max_completion_tokens`,
  `temperature` (default 1.0), `top_p` (0.95), `top_k` (20), `min_p` (0.0). Content can be string or `[{"type":"text","text":"..."}]` parts.
- `POST /v1/completions` — non-stream and SSE for string prompts.
- Optional `--api_key` (Bearer token check on `/v1/*` paths).

CLI one-shot generation:
```powershell
.\build\win-release\strixwin.exe generate --temperature 0 --max_tokens 128 --prompt "Explain gradient descent briefly."
```

## Measured Performance (Windows 11, Strix Halo 8060S)

### Latest pass: sibling `exllamav3-amd` optimization ports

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
  - `test_ported_kernels.cpp`, `bench_ported_kernels.cpp`: correctness and batched GPU timing for `gdn_recur_reg` and int8 HC kernels.
  - `bench_stages.cpp`: prefill lengths (128/512/1024) plus plain and MTP D=2/D=3 decode throughput benchmark.
  - `test_layers.cpp`, `test_model.cpp`, `test_ref.cpp` (+ `cpu_ref.cpp`): early-layer and debug harnesses.
  - `dump_logits.cpp`: fixed-prompt logits/stream dump helper.
- `tools/`:
  - `test_http.py`: HTTP server end-to-end functional test suite (`python tools/test_http.py <port>`).
  - `bench_wrap.ps1`: benchmark wrapper that reports concurrent background CPU cores consumed during a run.
  - `torch_full_ref.py`, `torch_final_head.py`, `compare_logits.py`, `compare_ple.py`: PyTorch CPU reference and comparison scripts
    (development verification tools only — never part of `strixwin.exe`).
