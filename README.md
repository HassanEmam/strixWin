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

## Measured Performance (quiet machine, Windows 11, Strix Halo 8060S)

Methodology: `test_mtp.exe 96` after a warmup run, `temperature = 0` (greedy), 96 generated tokens per prompt over **6 prompts**
(prompt lengths 5–17 tokens, default chat template not applied — raw prompts tokenized directly), no CPU jobs running.
`weff_gemv_b4` kernel numbers measured on random nonzero FP16 weights rotating over 3 GB of non-overlapping copies.

| Metric | Measured value |
|--------|----------------|
| Baseline first-correct Vulkan engine decode (trellis `exl3_gemv_reg`) | ~6.06 tok/s |
| **Optimized plain greedy decode, 6-prompt mean** | **23.24 tok/s** (per prompt 23.12–23.34) |
| **Optimized MTP greedy decode (`D = 2`), 6-prompt mean** | **25.39 tok/s** (per prompt 24.31–25.97, ~9% mean gain) |
| Prefill throughput, short prompts (5–17 tokens) | ~82 tok/s (includes fixed chunk setup per request) |
| Prefill throughput, 682-token prompt (via HTTP server, `--chunk_size 128`) | ~98 tok/s |
| Server greedy decode via `/v1/completions` (`--mtp`, 128-token generation) | ~25.9 tok/s server-reported |
| `weff_gemv_b4` non-expert FP16 GEMV bandwidth (`K=2048, N=8192`) | ~230 GB/s (`0.15 ms` per matrix; 237 GB/s on `lm_head`) |
| Draft acceptance rate (`D = 2` shortlist head) | ~0.60–0.73 per drafted token (~1.85–1.92 new tokens per target round) |

Comparison context: AMD's published Strix Halo `llama.cpp` Vulkan numbers for Qwen4 35B-A3B (different weight quantization) are
~42 tok/s plain and ~57 tok/s MTP (see `docs/research_notes.md`). Current main bottleneck left on our side is small-kernel
and MoE routed trellis overhead (~50 ms GPU busy per token originally reduced to ~37 ms, and MTP round submits). See
`docs/model_extension_plan.md` Stage 4 for the cooperative-matrix prefill GEMM and batched/ongoing draft optimizations.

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
- **MTP greedy equivalence**: across D=2 and D=3 on 6 prompts, **5/6 prompts match token-for-token** with non-MTP greedy. The single
  differing prompt diverges at a position where target's own top-2 logits are `22.4961` vs `22.4764` (**margin 0.0197** at logit magnitude ~22.5) —
  a coin-flip tie flipped by multi-row vs single-row FP32 summation grouping, not a multi-logit-gap mismatch. In 3-prompt runs at 64 tokens
  all 9/9 runs matched exactly. Prefix state restore itself was separately verified bit-exact (`max_abs diff = 0` on recurrent states and logits).
- **HTTP server**: `tools/test_http.py` passes for both non-MTP and MTP-enabled servers — non-stream chat/completions, SSE JSON framing
  and `[DONE]`, reasoning split, content-parts arrays, stop-string trimming, seed determinism, and concurrent clients.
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
  - `test_layers.cpp`, `test_model.cpp`, `test_ref.cpp` (+ `cpu_ref.cpp`): early-layer and debug harnesses.
  - `dump_logits.cpp`: fixed-prompt logits/stream dump helper.
- `tools/`:
  - `test_http.py`: HTTP server end-to-end functional test suite (`python tools/test_http.py <port>`).
  - `torch_full_ref.py`, `torch_final_head.py`, `compare_logits.py`, `compare_ple.py`: PyTorch CPU reference and comparison scripts
    (development verification tools only — never part of `strixwin.exe`).
