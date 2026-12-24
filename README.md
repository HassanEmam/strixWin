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

Current build (after MTP/draft-chain, GPU argmax, Hadamard-shuffle, HC tail fusion, and grouped-MoE prefill optimizations), measured with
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

**Targets not met**: the optimization pass requested **≥40 tok/s decode** and **≥2000 tok/s prefill**. The delivered improvements are +24% MTP decode
and +54–61% prefill, reaching ~31.4 tok/s MTP decode and ~157–182 tok/s prefill — below those targets. Root causes measured during this pass:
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

- **Unit & kernel tests** (`test_core.exe`, `test_gpu.exe`): all pass.
  - Tokenizer **17/17 exact** vs Hugging Face `tokenizers`; chat-template rendered IDs **6/6 exact** vs Jinja+`tokenizers` fixtures.
  - IEEE half roundtrip bit-exact; trellis packing roundtrip K=1..8; EXL3 Hadamard + `W_code` identity; `W_eff` half2 vs reference `W_eff` relL2 ~2e-4.
  - GPU codebook decode vs CPU: **0/65536 diffs** for codebooks `cb = 0, 1, 2`. EXL3 GEMM/GEMV and MoE LDS fast GEMV match CPU to L2 relative error ~`1e-7..1e-6`.
- **Full-model vs PyTorch CPU reference** (independent NumPy mmap + PyTorch CPU implementation of EXL3 Hadamard, GDN, QSA, MoE, PLE):
  - PLE stage intermediates match with relL2 `0.0` (`emb`, `key_n`, `val`) and post-PLE streams cosine `0.999999`.
  - 40-layer residual stream cosines between `0.999999` (layer 0) and `0.9991` (layer 39).
  - Final logits on `"The capital of France is"`: **cosine = 0.9964**, argmax matches (`11751` `' Paris'`, logit 17.08 GPU / 17.26 reference),
    **top-5 overlap 5/5**. (Residual ~0.36% logit difference comes from bf16/half intermediate rounding differences and a layer-2 MoE top-k boundary perturbation; continuation decodes cleanly as `" Paris. The capital of Spain is Madrid..."`.)
- **MTP greedy equivalence**: on the final 96-token run `D=3` matched **6/6 prompts token-for-token** and `D=2` matched **5/6**. The single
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
  - `bench_stages.cpp`: prefill lengths (128/512/1024) plus plain and MTP D=2/D=3 decode throughput benchmark.
  - `test_layers.cpp`, `test_model.cpp`, `test_ref.cpp` (+ `cpu_ref.cpp`): early-layer and debug harnesses.
  - `dump_logits.cpp`: fixed-prompt logits/stream dump helper.
- `tools/`:
  - `test_http.py`: HTTP server end-to-end functional test suite (`python tools/test_http.py <port>`).
  - `bench_wrap.ps1`: benchmark wrapper that reports concurrent background CPU cores consumed during a run.
  - `torch_full_ref.py`, `torch_final_head.py`, `compare_logits.py`, `compare_ple.py`: PyTorch CPU reference and comparison scripts
    (development verification tools only — never part of `strixwin.exe`).
