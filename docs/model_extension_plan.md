# Plan to Extend `strixWin` to Other Models

This document lays out a concrete, staged plan to generalize `strixWin` from its current single-model target
(Qwen4 35B-A3B / Cyber-Frost, `Qwen4MoeForConditionalGeneration` / `qwen4_exp`) to a family of models while keeping
the project's core rules: **C++20 + native Vulkan only, zero ROCm/HIP, from-scratch kernels, exact verification gates.**

## Current Coupling Points (what is hardcoded today)

Reading `src/model.hpp`, `src/model.cpp`, and `src/tokenizer.cpp`, the pieces specific to Qwen4 MoE are:

1. **Config parsing** (`ModelConfig::from_dir`): `hidden_size`, `hc_mult`, `hc_rank`, `num_experts`, `num_experts_per_tok`,
   `moe_intermediate_size`, GDN head counts, QSA indexer dims, `rope_theta`/`partial_rotary_factor`, PLE constants, and
   `layer_is_full_attn` derived from `layer_types`.
2. **Block topology** in `build_or_load_weights` and `forward_block`:
   - Fixed `GatedResidual` (`attn_hyper_connection`, `mlp_hyper_connection`, final/mtp `hyper_connection_mixer`).
   - GDN (`linear_attn.*`) vs QSA full attention (`self_attn.*` + `indexer.*`), PLE between block 0 and 1, MoE MLP always on.
3. **Forward math**:
   - HC norm with `(w + 1)`, low-rank `down -> silu(x/H) -> up`, `sigmoid` pre-mix and `2*sigmoid` post-inject.
   - GDN gated delta rule, conv kernel 4 dilation 1, `l2norm` q/k, head-wise `(1+w)` norm and sigmoid gate `z`.
   - QSA: `q_proj` packs `[q | gate]` per head, `q/k` `(1+w)` norm, NEOX partial RoPE, sparse block indexer above threshold.
   - MoE: softmax over top-8 router logits, per-expert `bits` table (3/4 mix) and `suh`/`svh` tables, shared expert + sigmoid gate.
4. **Weight format**: non-expert EXL3 linear matrices pre-decoded on CPU to FP16 `W_eff` (codebook-agnostic at runtime);
   routed experts decoded on GPU from EXL3 trellis (currently MCG `cb=1`, per-expert `bits` already dynamic).
5. **Tokenizer & chat template**: byte-level BPE with Qwen pre-tokenizer and a C++ renderer specialized for the Qwen4 template.

## Stage 0 — Refactor into a Model Architecture Interface (no behavior change)

Goal: support multiple architectures without `if (model_name == ...)` spaghetti in `model.cpp`.

1. Introduce `src/arch/model_spec.hpp` with declarative descriptors:
   - `NormSpec { bool plus_one_bias; float eps; }`
   - `RopeSpec { float theta; float partial_factor; bool interleaved_gptj; std::string scaling; ... }`
   - `MixerSpec { enum Kind { HyperConnection, StandardRMS, GemmaRMS }; int rank, mult; bool use_combine, is_exl3; }`
   - `AttnSpec { enum Kind { GDN, GQAFull, QSAFull, MLA }; int n_q, n_kv, head_dim; bool qk_norm, gated_q; float scale; int sliding_window; ... }`
   - `MLPSpec { enum Kind { SparseMoE, DenseSwiGLU, DenseGeGLU, StandardGDN } ... }`
   - `ModelSpec { vector<LayerSpec> layers; optional<int> ple_after_layer; optional<int> mtp_layer; ... }`
2. Introduce `IModelArch` (or clean functions in `src/arch/<family>.cpp`) with:
   - `ModelSpec build_spec(const Json& config, const SafeTensorsDir& st)`
   - `void plan_weights(WeightPlanner& wp, const ModelSpec& spec)` (replaces `plan_exl3`/`plan_dense_t` closures)
   - `void run_layer(ModelContext& mc, int layer, uint32_t M)` (uses existing shader dispatch helpers)
   - `void prefill_extra_state(...)`, `bool supports_mtp()`, `forward_draft(...)`.
3. Keep `Model` as the runtime executor owning `VkContext`, weight buffers, state slots, and workspaces. Move current Qwen4 MoE
   wiring verbatim into `src/arch/qwen4_exp.cpp` and assert `test_core`, `test_gpu`, and the existing logits match unchanged.

## Stage 1 — Generalize Components Reused Across Qwen/GLM/Llama Families

Each item below is incremental and independently testable against a reference:

1. **Hyperconnections off / standard residual mode**:
   - When `hc_mult == 1` (or `hyper_connection` absent), `attn_hc` becomes an RMSNorm -> identity residual (`x + sublayer_out`)
     and final mixer becomes a single RMSNorm before `lm_head` (`hc_norm` only). Implement `StandardResidual` path in `hc_mix`/`hc_apply`
     or bypass HC buffers directly.
2. **Attention variants**:
   - Full RoPE rotary factor (`partial_rotary_factor = 1.0`), plain `w` RMSNorm (no `+1`), per-head vs single `q_norm`.
   - RoPE scaling (`rope_scaling` types: `linear`, `dynamic`, `yarn`, `llama3`) — implement frequency scaling in `attn_qk_prep.comp` driven by `RopeSpec` push constants/uniform buffer.
   - Sliding-window attention (`sliding_window` mask bound in `attn_qsa`/`attn_gqa`) and attention sinks (sink logit appended in softmax).
   - Full GQA `attn_gqa.comp` without QSA indexer overhead (for models without `index_qk_proj`); keep QSA only when `indexer` weights exist.
3. **MoE router and MLP variants**:
   - Router normalization (`norm_topk_prob`), `routed_scaling_factor`, `sigmoid` vs `softmax` routing (`moe_topk.comp` flag), group-limited routing (`n_group`/`topk_group` for DeepSeek-style).
   - Dense MLP (`gate_proj`, `up_proj`, `down_proj` without router/experts) — reuses `exl3_linear` and `silu_mul` (`geglu` adds one `act_vec` mode).
4. **Embedding and LM head**:
   - Tied embeddings (`lm_head` weight tied to `embed_tokens` when `lm_head` absent) — handle in planner by pointing `lm_head` to a decoded `embed_tokens` FP16 buffer or dedicated BF16 GEMV shader.
   - Logit softcapping / final logit scaling (one multiply in `lm_head` epilogue).
5. **Tokenizer & chat templates**:
   - Generalize `Tokenizer` to load: `tokenizer.json` (fast tokenizers JSON with pre-tokenizer types `ByteLevel`, `Sequence` of `Split`/`ByteLevel`/`Metaspace`), `vocab.json` + `merges.txt` (already supported), and later SentencePiece `tokenizer.model` (protobuf Unigram/BPE).
   - Replace the hardcoded Qwen4 chat renderer with a small Jinja-subset AST interpreter supporting `for`, `if/elif/else`, `set`, `namespace(...)`, macro-free loops over `messages`, filters (`trim`, `strip`, `lower`, `replace`, `tojson`, `join`, `default`), and loop variables (`loop.index`, `loop.last`, `loop.first`) — covers ~95% of HF chat templates including Llama, Qwen, Gemma, Mistral. Keep golden fixture tests comparing against Python `jinja2` + `tokenizers` rendered IDs (like the existing 6/6 chat fixture test).

## Stage 2 — Weight Format Extensions

1. **EXL3 non-MCG (`mul1` `cb=2`, plain `cb=0`) and arbitrary bit widths**:
   - Already handled automatically for non-expert linears by `weff` CPU pre-decode (`exl3_decode_codebook` supports `cb` 0/1/2 and trellis window packing supports K=1..8).
   - For routed experts, `moe_expert_gemv_fast.comp` already supports per-expert `bits` via table and non-MCG fallback through `b_lut`. To support per-expert `cb` mixed with `cb=1` ALU path, upload 3 codebook LUTs (`cb=0,1,2`) into a 196,608-float buffer and offset `b_lut` by `cb * 65536` in shader when `cb != 1` ALU.
2. **Direct HF BF16/FP16 safetensors models (unquantized)**:
   - `plan_linear` checks for `.trellis` first; if absent but `.weight` exists with shape `[N, K]`, upload FP16 weight directly in row-major `[N][K]` half layout into a `weff_w_buf` slice (`DenseLinearFP16` ref) and run `weff_gemv_b4` directly on `x` (no `suh`/`svh`/Hadamard needed).
   - This gives immediate support for official Qwen3/Qwen4 BF16 checkpoints, GLM-4, Llama-3, Mistral, Gemma (with gated activation scaling / embedding scale in forward).
3. **GGUF loader** (to serve community Q4_K_M / Q8_0 / IQ packs):
   - Implement a read-only GGUF v2/v3 parser (little-endian header, metadata KV types, tensor info array, alignment offsets).
   - Map Qwen3.5/Qwen4 GGUF tensor names to `ModelSpec` roles (`blk.N.attn_qkv.weight`, `blk.N.ssm_*` for GDN, `blk.N.ffn_gate_exps.weight` etc.).
   - Add from-scratch Vulkan dequant-GEMV shaders for the top formats (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`/`F16`) using the same 4-consecutive-`uvec4`-per-lane layout that hit ~230 GB/s on `weff_gemv_b4`, with dequant blocks staged into LDS.

## Stage 3 — Model Family Roadmap (ordered by reuse and demand)

| Phase | Target families | What to add | Key reference checks |
|------|-----------------|-------------|----------------------|
| 3A | Other Qwen4 MoE & dense variants (e.g. different bitwidth packs, non-EXL3 BF16) | Minimal: config-driven `LayerSpec`, optional PLE / HC flags (already core of `Model`), dense MLP switch | PPL/logits vs PyTorch reference on same weights |
| 3B | Qwen3 / Qwen2.5 (dense and MoE), Llama 3.x, Mistral / Ministral | `StandardResidual` HC bypass, full GQA without indexer, plain RMSNorm `w` option, full RoPE + Llama3 scaling, SiLU SwiGLU MLP, `model_type` registry (`qwen3`, `qwen3_moe`, `llama`), GGUF or BF16/EXL3 loader | `transformers` CPU logits on short prompts, tokenizer exactness fixtures |
| 3C | Qwen3-Next / Qwen3.5 MoE, GLM-4.5/GLM-5 variants | GDN config variants (different `linear_num_key_heads`/`value_heads`, `conv_kernel`, `key_dim`), MTP heads (`qwen3_5_mtp` similar structure), shared-expert gates, norm styles | Verify against upstream architecture forward (reference code in `exllamav3/architecture/*` read-only) |
| 3D | DeepSeek-V3/V3.2/V4, Kimi K2/K3 (MLA + DSA sparse indexer) | New `attn_mla.comp` (latent KV cache `kv_lora_rank` 512 + RoPE key 64 instead of full K/V cache — huge KV memory saving), MLA absorb weights or per-head up-projection for prefill; DeepSeek V3.2 sparse lightning indexer (similar concept to our QSA `qsa_select`) | Logit cosine > 0.99 vs HF reference on short sequences |
| 3E | Multimodal vision (`Qwen4MoeForConditionalGeneration` `model.visual.*` already in checkpoints) | Preprocess images to patches on CPU (or Vulkan compute resize/normalize), ViT patch embed + attention blocks + merger MLP in new shaders (reuse `weff_gemv_b4` and a prefill GEMM), inject projected vision embeddings into input stream positions replacing image token placeholders | Compare vision tower embeddings against `transformers` ViT output (relL2 < 2e-3) |

## Stage 4 — Cross-Cutting Runtime Improvements Needed at Scale

1. **Prefill GEMM with `VK_KHR_cooperative_matrix`**:
   - Non-expert `weff_gemv_b4` handles up to 4 rows per weight pass; grouped MoE prefill (`moe_group_gemm16`, default for M>=16) improved 512–1024-token prefill to ~176–182 tok/s (705-token HTTP prompt ~158 tok/s), but non-expert GEMM remains ~2 TFLOP/s class on this Windows Vulkan driver.
   - Implement 16x16x16 FP16 cooperative-matrix tiled GEMM (or a standard 64x64 LDS-tiled FP16 GEMM as a fallback) over `W_eff` `[N][K]` reading tiles of `xh` and `W` into LDS. Expected prefill gain: 4-8x on prompts > 64 tokens, raising prefill from ~100 tok/s toward 500-1000+ tok/s.
2. **Prefix / prompt caching with GDN checkpoints**:
   - Reuse the per-row recurrent history slab mechanism already used for MTP rollback (`gdn_conv`/`gdn_recur`/`ple_conv` history slabs and `restore_prefix_state`).
   - Cache KV + GDN + PLE states at prompt-prefix boundaries keyed by a rolling hash of token IDs; on new request, restore matching prefix state (`gpu_copy` dispatch chain) and prefill only the suffix.
3. **Concurrent sequences (continuous batching)**:
   - Parameterize state slots per sequence: `gdn_states_` per sequence slot (30 layers × ~2.1 MB = ~63 MB per sequence — 8 concurrent sequences ≈ 0.5 GB VRAM), KV cache paged by blocks (`max_ctx` currently preallocated per attention state — 10 layers × 2 caches × 8192 × 512 × 4 B ≈ 335 MB per sequence at 8k ctx, so block-paged KV pool avoids preallocating max context per user).
   - Pack multiple active sequences' decode rows into one batched step (`M` rows, row-to-sequence mapping for attention & GDN; `weff_gemv_b4` already computes up to 4 rows per weight read — extend to batched row groups).
4. **Draft head and speculative tuning**:
   - Adaptive draft length: increase `D` after all-accept rounds, decrease after `first_bad == 0` rounds.
   - Grouped-batch MTP draft steps: chain draft tokens on GPU via a small buffer + `gpu_copy` inside a single command buffer so D draft steps use 1 `submit_and_wait` instead of D submits.
   - Rejection-sampling speculative decoding for temperature > 0 (Leviathan et al. acceptance probability `min(1, p_target/p_draft)`), so sampling requests with temperature ~0.6-1.0 also benefit from MTP. Only enable after greedy equivalence is proven, and verify statistical distribution / seeded runs.
5. **Better EXL3 non-expert compression in VRAM**:
   - Currently `W_eff` FP16 uses ~4.6 GB extra VRAM and ~4.6 GB pack disk space (acceptable with ~91 GiB budget). An optional mode keeps `W_eff` as trellis or quantizes non-expert `W_eff` to INT8 with per-channel FP16 scales for bandwidth-limited setups; default FP16 stays the verified baseline.

## Verification Protocol Required Before Claiming Support for Any New Model

No model family is marked supported until all gates pass on a quiet machine:

1. **Tokenizer**: exact token IDs vs Hugging Face `tokenizers` on >= 20 diverse strings (code, Unicode, emoji, whitespace, special tokens, non-English); chat-rendered IDs vs `jinja2` + `tokenizers` on >= 6 conversation cases (with/without thinking, multi-turn tool messages).
2. **Layer/stage exactness**: per-layer stream comparison vs PyTorch CPU (or HF `transformers` CPU) reference; early layers `relL2 < 2e-3` after GDN/PLE/HC norm, and localization test for any layer where `relL2` jumps.
3. **Full logits**: cosine > 0.99 (target > 0.995), argmax match on sanity prompts, coherent continuation. Document any expected summation-order sensitivity (coin-flip margin < 0.05 logit units).
4. **Greedy & MTP**: non-MTP greedy output coherent and stable; MTP greedy compared token-for-token with non-MTP greedy, with any divergence verified to have small top-2 target logit margin (no multi-logit-gap flips).
5. **HTTP server**: run `tools/test_http.py` (non-stream chat/completions, SSE streaming JSON validity, `[DONE]`, content-parts, stop-string trimming, seed determinism, concurrent clients).
6. **DLL independence**: `dumpbin /dependents` on `strixwin.exe` shows only `vulkan-1.dll`, `WS2_32.dll`, Win32/MSVC/UCRT DLLs — zero `amdhip64`, `hip`, `torch`, `python` DLLs.
7. **Windows stability**: no new Event ID 41/1001 (bugchecks), `4101` (`amdkmdag` engine resets), or `0x119` bugchecks in the System event log during and after tests; no TDR registry changes.
