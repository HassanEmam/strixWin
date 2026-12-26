# HY4.1 Flash (`hy_v4_flash`) support plan

Status: planning document, no implementation yet.

Targets:
- Primary: `vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw` (`HYV4FlashForConditionalGeneration`, 42 trunk layers + 5 DFly2.1 draft layers + vision).
- Compatibility: `Honkware/Hy4.1-flash-exl3-4.0bpw` (same architecture, different EXL3 bit widths, legacy Engram names, no DFly layers).

Initial delivery is **text-only generation**. Vision and DFly2.1 speculative decoding are later phases; the loader must still accept checkpoints that contain those tensors without loading them.

## 1. Scope and constraints

In scope for first release:

- HY4.1 text trunk: embedding, 42 transformer layers, hyper-connections (iHC), gated MLA attention, sliding-window and sparse-indexed layers, latent MoE, dense layer 0, Engram layers, final hyper-head, RMSNorm, `lm_head`.
- Both checkpoint layouts, with per-tensor EXL3 bit-width/codebook detection.
- HY tokenizer, HY chat template, OpenAI-compatible HTTP server/SSE and greedy generation.
- Explicit memory budgeting for the ~91 GiB device-local APU budget and the 101.45 GiB / 76.71 GiB weight footprints.

Out of scope initially:

- Vision tower (`vit.*`) inference.
- DFly2.1 draft-model speculative decoding (`model.dfly_layers.*`), loaded only when enabled in a later phase.
- Multi-request batching, continuous batching, or speculative decoding for HY4.1.
- New dependencies on Python, PyTorch, exllamav3, ROCm/HIP, or external inference binaries.

Repo rules that constrain the design:

- C++20 + native Vulkan; only Vulkan and Win32/CRT DLL dependencies.
- Every storage buffer binding range must stay strictly below 4 GiB.
- One loaded model on the GPU at a time; no concurrent test/model processes.
- Do not modify Windows TDR registry keys; submit bounded chunks.
- `Model`-style owner classes declare `VkContext` first so it is destroyed last.
- Subgroup size 32 for cooperative-matrix kernels; no `float st[32]` arrays in GLSL.
- Build-only verification uses `scripts/build.bat` through PowerShell; each build is a separate tool call after edits.

## 2. Checkpoint facts (verified)

### 2.1 File footprints

| Checkpoint | Main shards | Engram sidecar | Total |
|---|---:|---:|---:|
| `vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw` | 101.451 GiB (`model-00001..13-of-00013.safetensors`) | 60.239 GiB (`engram-00001/00002-of-00002.safetensors`, 64.68 GB decimal) | 161.69 GiB |
| `Honkware/Hy4.1-flash-exl3-4.0bpw` | 76.706 GiB (`model-00001..11-of-00011.safetensors`) | 30.734 GiB (`ngram_embedding.safetensors`, 33.0 GB decimal) | 107.44 GiB |

Disk must hold the original checkpoint plus any new pack cache; do not duplicate the 60.2 GiB Engram tables into VRAM or into a host-resident copy.

### 2.2 Configuration and architecture (both checkpoints)

Both configs use root `HYV4FlashForConditionalGeneration` with nested `text_config`; `vcruz` has minimal quantization metadata, so inspect tensor suffixes/shapes instead of trusting `quantization_config.bits`.

| Field | Value |
|---|---|
| `model_type` / `architectures` | `hy_v4_flash` / `HYV4FlashForConditionalGeneration` |
| hidden size | 3072 |
| layers | 42 |
| vocab | 120832 |
| embedding | BF16 `[120832, 3072]` |
| layer types | 12 indexed/sparse layers: `0,1,5,9,13,17,21,25,29,33,37,41`; remaining 30 are sliding-window (SWA); pattern is 3 SWA per sparse after layer 1 |
| MLP types | layer 0 dense; layers 1..41 sparse MoE |
| RMS norm eps | 1e-5 |
| hyper-connection | `hc_mult=4`, `hc_eps=1e-6`, `hc_magnitude=2.0` |
| attention | gated MLA; sparse layers 32 heads, SWA layers 64 heads; `q_lora_rank=1024`, `kv_lora_rank=512`, `qk_nope_head_dim=192`, `qk_rope_head_dim=64`, `v_head_dim=256`; `sliding_window=512`; learned sink; `linear_gate`; `post_proj_norm` |
| RoPE | GPT-J interleaved RoPE on trailing 64 dims; SWA theta 10000, indexed theta 1e7; M-RoPE sections `[12,10,10]`; text positions use identical T/H/W planes |
| indexer | 16 heads × 128 dims; `index_kpool=4`; `index_topk=2048`; compressed token keys over groups of 4; `head_weight_projection` score fusion |
| router | 512 experts, top-16, sigmoid scores, `e_score_correction_bias` for selection only, `norm_topk_prob=true`, `routed_scaling_factor=3.998`, `n_group=1`, `topk_group=1` |
| MoE | latent width 1536; routed in/out projections 3072↔1536; expert intermediate 1536; `swiglu_limit=10.0`; one shared expert |
| dense layer 0 | gate/up/down 3072↔13824, SwiGLU, `post_fc2_norm` |
| Engram | 4 layers at 1-based ids `[2,12,22,32]` → 0-based layers `1,11,21,31`; 16 heads × 96 dims = 1536; max n-gram 3; pad id 120002 |
| DFly | `vcruz`: 5 draft layers + logit correction/confidence/MTP fusion; `Honkware`: `dfly_num_hidden_layers=0` |
| vision | both include `vit.*` tensors (SigLIP2-like, hidden 1152, 27 layers); deferred |

### 2.3 EXL3 quantization layout

Quantized tensors use `.trellis`, `.mul1` (codebook 2) or `.mcg` (codebook 1), plus `.suh`/`.svh`. `bits = trellis.shape[2] / 16`; do not infer from `quantization_config.bits`.

`vcruz` header scan (all 13 shards):

- 46,592 tensors at **5-bit** = 91 expert projection groups × 512 experts.
- 16,384 tensors at **6-bit** = 32 expert projection groups × 512 experts.
- 277 tensors at **8-bit** = non-expert EXL3 tensors (q_b, linear_gate, o_proj, shared experts, lm_head, plus any vision/DFly EXL3).
- All use `mul1` (codebook 2).
- Example mixed pattern: early layers are 5-bit; many later layers use 6-bit `down_proj` and/or all three expert projections 6-bit (e.g. layers 35..39). Exact per-tensor bit map must come from each header.

`Honkware` uses mixed widths too. Layer 1 sample: expert `gate_proj`/`up_proj` `[96,96,64]` = 4-bit, expert `down_proj` `[96,96,80]` = 5-bit, `lm_head` `[192,7552,96]` = 6-bit, `q_a_proj`/`kv_a_proj_with_mqa` 8-bit, `q_b_proj`/`linear_gate`/`o_proj` 6-bit, indexer `query_projection` quantized; `kv_b_proj` is plain F16. Planner must read every tensor.

Plain weights:

- `vcruz`: embedding BF16; `q_a_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, router gate/bias, dense layer 0 MLP, routed in/out projections, all norms/HC/Engram projections/indexer projections are plain BF16/F16/F32; `routed_expert_down_proj`/`up_proj` plain.
- `Honkware`: `kv_b_proj` plain F16; `routed_expert_down_proj`/`up_proj` EXL3; many other non-expert matrices EXL3; planner handles both.

### 2.4 Engram sidecars

Hyperparameters:

- `ngram_size=3` → orders 2 (bigram) and 3 (trigram); `n_head_per_ngram=8` → 16 heads total; head dim 96; concatenated 16×96=1536.
- `lookup_table` int32 maps token id → compressed vocab id; ids outside table size use pad id / zero.
- Per-layer head vocab sizes are in `engram_layer_head_vocab_sizes` (vcruz config) or `multi_head_embedding.embedding.head_vocab_sizes` (Honkware sidecar); offsets are cumulative. Each layer has ~165M rows across 16 heads (~10.3M per head).
- Per-head lookup rows are normalized by `lookup_per_head_norms` (vcruz) or `head_norm.weight [16,96]` (Honkware).

Two row formats must be supported:

1. **vcruz**: sidecar tensors are split arrays, not interleaved rows:
   - `model.layers.{L}.engram_layer.multi_head_embedding.embedding.weight` dtype F8_E4M3, `[rows,96]`.
   - `.scale_bf16` dtype BF16, `[rows,1]`.
   - Row dequantization: decode E4M3 code, multiply by the BF16 row scale. Verify the exact scale convention (stored scale vs `amax/448`) against a reference row in a fixture; README says F32 scales but the actual header is BF16.
   - `engram-00001-of-00002.safetensors` contains layers 1 and 11 (0-based names), `engram-00002-of-00002.safetensors` contains layers 21 and 31.

2. **Honkware**: `ngram_embedding.safetensors` contains per-layer `trellis` `I16 [rows,25]` (~50 bytes/row), `head_bias` F16 `[16,96]`, `head_offsets` I64 `[16]`, `head_vocab_sizes` I64 `[16]`, `layer_multipliers` I64 `[3]`. Decode rows with the EXL3 trellis row codec and add the per-head bias; reuse/port the ExLlama row decoder and add a bit-exact row fixture.

Engram layers:

- vcruz names: `engram_layer.key_projs.{0..3}.{weight,bias}`, `norm_key.{0..3}.weight`, `norm_query.{0..3}.weight`, `value_proj.{weight,bias}`, `lookup_per_head_norms.{0..15}.weight`, `unified_pre_gamma`, `unified_pre_hc_scales.{0..3}`, `lookup_table`.
- Honkware names: `key_proj.{weight,bias}` `[12288,1536]` (split into 4 streams), `branch_scales [4,3072]`, `head_norm.weight`, `norm_key.weight [4,3072]`, `norm_query.weight [4,3072]`, `value_proj.{weight,bias}`, `unified_pre_gamma`, `lookup_table [120832]`.
- Normalize both into the canonical per-stream layout during planning.

### 2.5 Official forward semantics to implement

Normative reference: Hugging Face PR #50903 (`src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py`), cross-checked against ExLlamaV3 `hy_v4_flash.py` and Tandem `engine/models/hy4_flash/ref.py`.

Hyper-connections (iHC):

```
flat = hidden_streams.flatten(2).float()                  # [T, 4*3072]
r = rsqrt(mean(flat^2) + rms_norm_eps)                   # unweighted input norm
mixes = (flat @ hc_fn.T) * r                             # [T, 8]
pre  = sigmoid(mixes[:4] * hc_scale[0] + hc_base[:4]) + hc_eps
post = hc_magnitude * sigmoid(mixes[4:] * hc_scale[1] + hc_base[4:]) + hc_eps
x = sum_s pre_s * h_s
# sublayer output y; residual update:
h'_s = post_s * y + h_s
```

Final hyper-head: unweighted RMS norm with eps 1e-5, `hc_head_fn [4,12288]` + `hc_head_base [4]` + `hc_head_scale [1]`, `sigmoid(mixes*scale+base)+hc_eps`, stream-weighted sum, then `model.norm.weight` RMSNorm with eps 1e-5.

Attention (per layer type):

- `q_resid = q_a_layernorm(q_a_proj(hidden))`
- `q = q_b_proj(q_resid)` → `[heads, 192 nope + 64 rope]`
- `kv_a = kv_a_proj_with_mqa(hidden)` → `[512 latent + 64 k_rope]`; `k_pass = kv_a_layernorm(latent)`; store latent `[512]` + rotated `k_rope [64]` in cache.
- Apply interleaved GPT-J M-RoPE to q rope and k rope (theta 1e7 sparse, 1e4 SWA), FP32.
- `kv_b_proj` maps latent to per-head `k_nope [192]` and `value [256]`; use MLA absorption for decode/prefill:
  - `q_abs[h] = q_nope[h] @ W_kc[h]` (512 dims) where `W_kc[h]` are the 192 `k_nope` rows of `kv_b_proj` for head h.
  - score(query, key_i) = `q_abs[h] · c_i + q_rope[h] · k_rope_i`; scale by `qk_head_dim^-0.5 = 1/16`.
  - softmax FP32 over keys plus per-head `learnable_sink_param`; drop sink probability; sum latent keys `o_lat[h]`; project `value[h] = o_lat[h] @ W_vc[h]^T` (256 dims), multiply by `sigmoid(linear_gate(hidden)[h])`.
  - `o_proj`, then `post_proj_norm` (applied outside attention, after `o_proj`).
- SWA layers: causal window = 512 tokens; ring cache of latent+rope states (30 layers).
- Sparse layers: full latent+rope cache; compressed indexer produces per-query token selection mask.

Compressed indexer (sparse layers):

- `q = query_projection(q_resid)` → `[T, 16, 128]`; trailing 64 dims rotated.
- `token_keys = token_key_norm(token_key_projection(hidden))` → `[T,128]`.
- Group tokens into consecutive groups of `index_kpool=4` (zero-pad incomplete tail); for each group:
  - `values = key_value_projection(grouped.float())`;
  - `gates = key_gate_projection(grouped.float()) + intra_group_ape [4,128]`;
  - pooled = `sum(values * softmax(gates, dim=group), dim=group)` in FP32;
  - `k = key_norm(pooled)` → `[G,128]`; split nope `[64]` + rot `[64]`; apply RoPE to trailing 64 using the first token position of the group.
- Score: `scores = einsum("bqhd,bgd->bqhg", q.float(), k.float())`, `relu`, then `head_weight_projection(hidden.float()) * (1/sqrt(16)) * (1/sqrt(128))` @ scores → `[T,G]`.
- Selection for query at position t:
  - let own group `g = t // 4`, prior complete groups `0..g-1`;
  - choose top `min(511, g)` prior groups by score (deterministic tie-break: lower group index first);
  - always include query's own causal group tokens (`4g..t`), at most 4 tokens;
  - total selected ≤ `index_topk=2048` (511×4 + own group 4).
  - For short contexts where `t < 2048`, all prior groups are selected, so all causal tokens are attended.
- Maintain tail group state for streaming decode; mask token positions before group 0 and any `-1` padded entries.

Router and MoE:

- `router_logits = hidden.float() @ gate.weight.float().T` [T,512]; `scores = sigmoid(logits)`; selection uses `scores + e_score_correction_bias`; top-16; gather `scores` of selected experts (without bias), normalize by sum (`+1e-20`), multiply by 3.998.
- `routed_in = routed_expert_down_proj(hidden)` [T,1536] (plain or EXL3).
- For each selected expert: gate/up projections → clamp gate max 10, up ±10; `down(silu(gate) * up)`; accumulate weight × expert output; `routed_expert_up_proj` maps latent back to 3072.
- Shared expert: full-width SwiGLU (intermediate 1536) on `hidden`; add routed output and shared output; apply `combine_output_norm` RMSNorm eps 1e-5; then iHC inject.
- Dense layer 0: SwiGLU with gate/up/down 3072↔13824, then `post_fc2_norm`, then iHC inject.

Engram forward:

- Build per-token n-gram ids for orders 2 and 3 using token history padded with pad token at document start; hash with layer multipliers and head sizes/offsets; 16 rows per token per layer.
- Row decode + per-head norm; concatenated 16×96=1536.
- For each of 4 streams s:
  - `key = RMSNorm(emb @ key_proj[s].T + key_bias[s]; norm_key[s].weight)` (3072)
  - `query = RMSNorm(hidden_streams[...,s]; norm_query[s].weight)` (3072)
  - `dot = sum(key * query) * hidden_size^-0.5`
  - `gate = sigmoid(sign(dot) * sqrt(max(abs(dot), 1e-6)))`
  - `value = value_proj(emb) + value_bias`; `main = unified_pre_gamma * RMSNorm_no_weight(value; eps=1.19e-7)`
  - `delta_s = gate_s * main + branch_scale_s * main` = `(gate_s + branch_scale_s) * main`, zeroed when Engram mask is false.
- Add delta to all 4 HC streams before the layer's attention at 0-based layers 1, 11, 21, 31.
- Hash multipliers: Honkware sidecar stores them; vcruz must reproduce `np.random.default_rng(seed + 10007*layer_id).integers(0, half_bound, size=3, dtype=int64)` (PCG64). Implement a C++ NumPy-compatible PCG64 bounded-integer generator or a manifest override; validate against known NumPy outputs. Runtime Python is not allowed.

Final head:

- HC head collapse → `model.norm.weight` RMSNorm → `lm_head` EXL3 (mul1, 8-bit vcruz / 6-bit Honkware) GEMV/GEMM → FP32 logits. `lm_head` shape is `[192,7552,bits*16]` (vocab 120832 = 7552×16).

### 2.6 DFly2.1 (optional phase, vcruz only)

Root keys: 5 draft layers, `dfly_block_size=8`, target KV/index layers `[25,29,33,37,41]`, `dfly_target_index_topk=2048`, `dfly_attn_post_proj_norm=true`, confidence head, logit correction (intermediate 3072, 7 slots, rank 128), `dfly_mtp_fusion=fuse012`, `dfly_mask_token_id=120009`, `dfly_use_mtp_fuse012=true`, `dfly_enable_logit_correction=true`, `dfly_enable_hidden_correction=false`, `dfly_enable_ihc=false`, `dfly_has_own_lm_head=false`. Honkware has `dfly_num_hidden_layers=0`.

Draft tensors live under `model.dfly_layers.N.*`: input/post-attention norms, dense gate/up/down, MLA projections, sink, gate/o proj, `post_proj_norm`, confidence head projection, final norm, logit correction projections/norms/slot_scale, and `mtp_fusion.{eh_proj,enorm,hnorm,gate,gate1,gate2}`. Speculative decode must reuse target layers' KV/index state; do not create a separate trunk KV cache.

## 3. Gap analysis against current strixWin

Existing engine is specialized for Qwen4 Cyber-Frost:

- `ModelConfig::from_dir` hardcodes Qwen4 dimensions/layer naming; `Model` owns one monolithic planner and forward path; pack tag `strixwin-v3-weff-40-248320-12500280`.
- Existing attention path is GDN + QSA and does not implement gated MLA, latent KV cache, learned sink, sliding-window rings, or compressed indexer.
- Existing MoE path uses 256 experts/top-8, fixed grouping, and likely codebook-1 assumptions in grouped kernels; HY4.1 needs 32/64-head layer-dependent attention, 512 experts/top-16, latent width 1536, `mul1` codebook 2, mixed 4/5/6/8-bit tensors, clamp/SiLU, and plain/EXL3 in/out projections.
- Existing HC/GDN kernels do not match HY4.1 iHC: dense `[8,12288]` mix matrix, unweighted FP32 input RMS norm, separate scale/base, post-gate residual update, and final `[4,12288]` head.
- Existing PLE path handles Qwen4 conv/PLE; HY4.1 Engram has different hashing, sidecar formats, FP8 row roundtrip, and gating/norms.
- Main server `Engine` stores a concrete `Model`, hardcodes Qwen4 stop/think token IDs, and assumes Qwen chat/tokenizer behavior.
- Memory: existing `build_or_load_weights` allocates full `W_eff` copies and assumes weights fit; HY4.1 vcruz exceeds device-local budget and has a 60 GiB external sidecar.

## 4. Architecture and file-level change plan

Keep the Qwen4 path untouched where possible. Add a separate HY4.1 implementation behind a small shared model interface instead of branching every kernel inside `Model`.

### 4.1 New files

- `src/arch/hy41_config.hpp/.cpp`
  - Parse root `config.json`, nested `text_config`, aliases (`engram_*` → `ple_*`, `n_routed_experts`/`num_local_experts`, `moe_hidden_size`/`routed_expert_hidden_size`, `deepseek_sparse_attention` → `indexed_attention`, `compressed_indexer_compress_ratio` → `index_kpool`, legacy `group_topk`/`candidate_topk` nulls).
  - Validate layer types, per-layer head counts, Engram ids, DFly keys, tokenizer paths, sidecar index paths; expose `QuantInfo` per tensor (`bits`, `codebook`, `suh/svh` presence) derived from headers.
- `src/arch/hy41_tensors.hpp/.cpp`
  - Safetensors header reader/index; canonical name mapping for vcruz and Honkware; handles `.trellis/.mul1/.mcg/.suh/.svh` groups and plain BF16/F16/F32 tensors.
  - Builds `Hy41WeightPlan`: ordered load list, buffer partition (<4 GiB chunks), per-layer expert slab descriptors (512 experts × 3 projections, bits/offset/suh/svh), Engram sidecar descriptors (vcruz split arrays vs Honkware trellis rows), and a pack manifest.
- `src/arch/hy41_engram.hpp/.cpp`
  - Host-side n-gram hash/multiplier logic, NumPy PCG64 compatibility, token history, lookup table, masked-row handling.
  - Read-only mmap row gather from sidecar shards (`MapViewOfFile`/file mapping); vcruz E4M3×BF16 decode; Honkware EXL3 trellis row decode + `head_bias`.
  - Optional bounded prefetch queue; no VRAM allocation for tables.
- `src/arch/hy41_model.hpp/.cpp`
  - Owner class with `VkContext ctx_` declared first; weight arena, KV caches, per-layer descriptors, runtime buffers, forward pass, reset, greedy token API, debug hooks.
  - Methods: `load`, `reset_state`, `forward_chunk(ids, logits_last)`, `forward_chunk_argmax_gpu`, `engram_prepare`, `run_layer`, `run_attention`, `run_indexer`, `run_moe`, `run_hc`, `run_head`; layer-type dispatch based on `Hy41Config`.
- `src/arch/hy41_arena.hpp/.cpp` (or extend `vk_context`)
  - Device-local/shared weight arena with 4 GiB chunking, `VK_EXT_memory_budget`/heap-size query, explicit spill policy, guard thresholds, and per-allocation diagnostics.
- Tests: `tests/test_hy41_core.cpp`, `test_hy41_gpu.cpp`, `test_hy41_decode.cpp`, `test_hy41_engram.cpp`, `test_hy41_moe.cpp`, `test_hy41_indexer.cpp`, `tests/run_hy41_http.py` (or repo harness equivalent).

### 4.2 Modified files

- `src/main.cpp`
  - Detect `model_type == hy_v4_flash` from `config.json` and construct `Hy41Model`; keep existing path for Qwen4.
  - Add CLI flags: `--model-arch`, `--engram-dir`, `--no-dfly`, `--weight-spill-gb`, `--hy41-weff`, `--hy41-debug-layer`, `--reasoning-effort` (HY defaults), `--max-ctx`.
  - Replace hardcoded Qwen stop/think IDs in `Engine` with an arch-provided stop-token set and chat adapter.
- `src/http_server` / `Engine`
  - Introduce a small `LLMBackend` interface (load/reset/forward/argmax/tokenizer/chat/stop ids) with Qwen4 and HY4.1 adapters; avoid rewriting HTTP parsing.
- `src/tokenizer.hpp/.cpp`
  - Support HY `tokenizer.json` (special tokens, byte-level BPE); verify pretokenizer behavior from `tokenizer.json`; add HY chat adapter for the text subset of `chat_template.jinja` (system/user/assistant, reasoning_effort `no_think`/`high`, `add_generation_prompt`, optional tool fields) and explicit errors for unsupported template features.
  - Use tokenizer special-token IDs instead of constants; HY EOS 120025, PAD 120002.
- `src/exl3.hpp/.cpp`
  - Expose trellis shape→bits parsing and generic `cb` selection; ensure `mul1` (cb=2) supported in decode GEMV, tiled prefill GEMM, and MoE grouped kernels; add Honkware Engram row decode helper/test.
  - Add `W_eff` optional policy for HY4.1: trellis-resident by default, on-the-fly FP16 staging only for small matrices/layers and only if arena headroom allows.
- `src/vk_context.hpp/.cpp`
  - Add `query_memory_budget`/heap properties; host-visible/coherent and `DEVICE_LOCAL|HOST_VISIBLE` pool selection; buffer allocation diagnostics.
- `docs/architecture.md` (after implementation): add HY4.1 pack layout, memory spill policy, KV/indexer cache layout, and startup flags.

### 4.3 Core data abstractions

- `Hy41Arch`: layer kind (Dense0, SwA, Indexed), per-layer head counts, rope theta, MLP kind, Engram insertion, DFly enabled.
- `LinearRef`: either dense (dtype, offset/stride) or EXL3 (`trellis`/`mul1`/`mcg`/`suh`/`svh`, bits, cb, rows, cols); shared `run_linear` selects `weff` dense GEMV/GEMM or EXL3 wave/GEMM path.
- `ExpertSlab`: layer-local contiguous prepared slab containing 512×3 expert matrices in canonical order; descriptors `{gate_off, up_off, down_off, bits, cb, suh_off, svh_off}`; each slab or projection sub-slab <4 GiB.
- `KvCache`: per indexed layer full latent cache `[caps, 512]` + `[caps, 64]` rope; per SWA layer ring `[512]`; per indexed layer indexer token-key cache and group-key cache.
- `Hy41State`: KV/indexer state, token history, pos, M-RoPE position arrays, Engram mask/history.

## 5. Memory plan

### 5.1 Budget facts

- Device-local budget on this APU is ~91 GiB; host CPU-visible RAM is ~31.8 GiB. Windows VGM slider caps at 96 GB and Shared GPU Memory is dynamically sized from remaining RAM. Do not silently assume shared memory is available; query at runtime and log chosen pools.
- vcruz main shards 101.451 GiB + 60.239 GiB sidecar; Honkware 76.706 GiB + 30.734 GiB sidecar.
- Estimate from dimensions/bit map: vcruz expert weights are ~98 GB decimal (~91.4 GiB) before non-expert weights and runtime buffers; text-only trunk will exceed 91 GiB device-local. Exact load plan must report the deficit and spill amount.
- Honkware should fit device-local weights with room for runtime buffers (76.7 GiB shards before excluding optional tensors); verify reserve after loading.

### 5.2 Residency policy

1. **Engram sidecars: SSD mmap only (0 VRAM).**
   - Map shard files read-only; gather only 16 rows per token per Engram layer (or unique rows for a chunk); decode on CPU into host staging; upload staging to GPU.
   - Support vcruz split `weight`/`scale_bf16` addresses and Honkware `trellis` rows; never copy full tables into host RAM; optionally prefetch ahead for prefill.
   - Add optional explicit `STRIXWIN_HY41_ENGRAM_VRAM=1` only for A/B tests, never default.

2. **Weights: trellis-resident, no default `W_eff` duplication.**
   - Keep EXL3 tensors in packed trellis/codebook form in Vulkan buffers.
   - Decode directly in GEMV/GEMM/grouped MoE kernels (`mul1`, bits 4/5/6/8, mixed per-expert bits).
   - `W_eff` FP16 predecode only for small/hot plain/EXL3 matrices and only within arena headroom; do not materialize full duplicate weights for vcruz/Honkware by default.

3. **WeightArena.**
   - Device-local chunks strictly <4 GiB per storage binding; suballocate aligned slices; keep a 4–6 GiB unreserved margin for KV/workspace fragmentation and driver overhead.
   - Query `VK_EXT_memory_budget` (if unavailable, heap size minus safety reserve); target weights ≤ device budget − runtime reserve.
   - Load order: embed/head/plain small weights first, then per-layer slabs; if planned resident bytes exceed arena, mark overflow slabs for shared/spill arena instead of failing late.

4. **Spill fallback for vcruz.**
   - Allocate host-visible/coherent shared GPU memory for the lowest-value overflow slabs (prefer cold layers or non-hot expert slabs), capped by `--weight-spill-gb` (default auto = required deficit + 2 GiB, capped by available shared memory).
   - Because this is an APU, shared-memory accesses are memory-bandwidth bound; log expected throughput impact and keep MoE grouped/coalesced.
   - If shared memory cannot satisfy the plan or runtime allocation fails, fail with a clear diagnostic and a minimal emergency path: `--max-ctx` reduction, disable DFly/vision, or optional SSD-backed expert staging into a bounded staging buffer (not default). Never silently swap on the GPU or trigger WDDM eviction/TDR.
   - Acceptance for vcruz is coherent/greedy correct output with logged spill size and no Event 41/1001/4101.

5. **Runtime workspace sizing.**
   - Reserve per-chunk buffers for M×4×3072 FP32 streams (~200 MB at M=4096), norm/attention workspaces, MoE partials, router logits, and staging.
   - KV caches at 32k context estimate: 12 indexed layers ×32k×576×2 B ≈442 MB + indexer token keys/groups ≈0.3 GB; 30 SWA rings ≈18 MB. At 128k context indexed KV ≈1.8 GB + indexer ≈1.1 GB. Default max context should be explicit (start 16k–32k) and memory-plan checked before allocation.
   - MoE partial buffer: size by `max(top16 × M × latent, 80 MiB)` and expert grouping; use per-token compact routing table to avoid 512-wide dense partials.

### 5.3 Pack cache

- Add a new pack tag (e.g. `strixwin-hy41-v1-<quant>-<layers>-<vocab>`) and manifest schema; do not modify or invalidate the existing Qwen4 pack/manifest.
- Pack stores canonical tensor descriptors, bits/codebook, per-expert offsets, per-layer slab boundaries, and sidecar references; raw sidecar files remain external and mmap-read.
- If layout changes, bump the new tag; keep all runtime buffers <4 GiB by splitting at suballocation boundaries.
- Pack creation/load must report bytes per category (embed/head/non-expert/expert/overflow/spill) and per-layer slab sizes.

## 6. Kernel and shader work

All new GLSL must use named scalar/array idioms already used by strixWin; no `float st[32]`; cooperative-matrix kernels require subgroup size 32.

### 6.1 Common primitives

- `hy41_rmsnorm.comp`:
  - configurable epsilon, optional weight gamma, FP32 reduction, supports plain activation and Engram's unweighted norm.
  - test against CPU for lengths 96, 1536, 3072, 12288.
- `hy41_hc.comp`:
  - inputs: 4 streams `[M,4,3072]` FP32 (residual), flat; `hc_fn [8,12288]` FP32, `hc_base[8]`, `hc_scale[2]`.
  - outputs: sublayer input `x [M,3072]` FP32 and `post [M,4]` FP32; residual update kernel `hy41_hc_residual.comp` computes `post_s*y + h_s`.
  - exact formula above, eps 1e-5 input norm, eps 1e-6 gates.
- `hy41_hc_head.comp`:
  - `hc_head_fn [4,12288]`, base/scale; outputs collapsed `[M,3072]` FP32 before final RMSNorm.
- Reuse generic dense/EXL3 linear helpers; add dispatch for `LinearRef` plain BF16/F16/F32 vs EXL3.

### 6.2 Attention

- `hy41_mla_prep.comp` (or fused stages):
  - q_a_proj → q_a_layernorm → q_b_proj; kv_a_proj_with_mqa split; kv_a_layernorm; write latent+rope cache; apply interleaved GPT-J RoPE to q rope and k rope; compute gate projection output and gate logits; store `post_proj_norm` weight reference.
  - For prefill, batch over M tokens; for decode, M=1.
- `hy41_mla_absorb.comp`:
  - compute per-head absorbed query `q_abs = q_nope @ W_kc[h]` [512] using plain `kv_b_proj` slices.
- `hy41_mla_attn_decode.comp`:
  - one workgroup per query/head subset; iterates cached latent keys over SWA window 512 or sparse selected index list (≤2048); score `q_abs·c + q_rope·k_rope`, FP32 online softmax, append learned sink logit, drop sink probability, accumulate weighted latent `o_lat[512]`; then value projection via `W_vc[h]` [256] and gate sigmoid; write `[heads,256]`.
  - For SWA layers, ring index mapping with causal window; for sparse layers, read compact `index_list[q, slot]` computed by indexer (or full causal when short context).
- `hy41_mla_attn_pf.comp`:
  - tiled prefill (query block × KV tile) with causal, sliding-window, and index-mask handling; share latent KV tile across query block; handle sink logit and gate; can start as per-query fallback for correctness and optimize after fixtures pass.
- `hy41_o_proj_norm.comp`:
  - concatenate per-head outputs, `o_proj`, `post_proj_norm` RMSNorm eps 1e-5; add to residual via iHC post update.

### 6.3 Compressed indexer

- `hy41_index_prep.comp`: token key projection + token_key_norm; store token keys in cache; apply q query projection (when quantized/plain) + rope to trailing 64 dims.
- `hy41_index_pool.comp`: for complete groups of 4, compute key/value/gate projections in FP32, add `intra_group_ape [4,128]`, gated softmax pooling, key_norm, split 64+64, RoPE on trailing 64 at group first token, store group keys. Handle incomplete tail for decode.
- `hy41_index_score_select.comp`:
  - compute `[T,16,128]` q · group keys → relu → head weights → `[T,G]` scores (or separate score kernel from selection);
  - selection kernel selects top `min(511, g)` prior groups per query, deterministic tie-break (score descending, group index ascending), emits compact token index list including own group causal tokens; `-1` pads ignored;
  - short-context fast path: if `G <= 511`, mark all causal tokens selected (no top-k needed) and allow causal attention fallback without indexer read.
- Tests: group pooling tail, group RoPE position, short/long boundary at 2048 tokens, repeated-token/tie behavior, indexer disabled shortcut.

### 6.4 MoE and dense MLP

- `hy41_router.comp`: FP32 sigmoid, bias only for selection, top-16 per token, normalize gathered sigmoid scores (`+1e-20`), multiply by `routed_scaling_factor=3.998`, emit top16 indices/weights; deterministic tie behavior matching reference (verify stable/topk order; likely score descending with index tie-break).
- `hy41_moe_pre_in.comp`: `routed_expert_down_proj` (plain BF16 vcruz / EXL3 Honkware) to latent width 1536; optional fused shared-expert input.
- `hy41_moe_expert_wave.comp` / generalized existing MoE wave kernel:
  - runtime per-expert `bits` and `cb` (mul1 cb=2) with specialized constexpr paths for bits 4/5/6/8 and generic fallback;
  - gate/up projections share latent input where profitable; clamp gate max 10, up ±10; SiLU; down; weighted accumulation into `[M,1536]`;
  - 512 experts, top-16 per token; group tokens by expert in a compact routing table; no fixed 256/8 assumptions.
- `hy41_moe_group_gemm.comp` (prefill M≥16):
  - generalized version of grouped/cooperative-matrix kernel for latent width 1536, `mul1` codebook, mixed gate/up/down bits, and per-layer slabs; respect subgroup size 32 and 4 GiB bindings; fall back to wave GEMV when a layer has mixed per-expert bits if a specialized path cannot handle it.
- `hy41_moe_post.comp`: `routed_expert_up_proj` (plain vcruz / EXL3 Honkware) latent→3072; shared expert SwiGLU; add; `combine_output_norm` RMSNorm; write for iHC residual update.
- Dense layer 0 MLP: reuse generic dense linear/GEMV or EXL3 path with intermediate 13824, SwiGLU, `post_fc2_norm`.

### 6.5 Engram kernels

- Host/CPU path (authoritative for rows/hash):
  - token history + pad/EOS masking; lookup table compressed-id normalization; n-gram id computation for bigram/trigram; PCG64 multipliers; row gather from mmap; vcruz E4M3×BF16 decode; Honkware trellis row decode + head bias; per-head normalization weights; stage `[M,16,96]` BF16/FP32 in host-visible staging.
- `hy41_engram_apply.comp`:
  - per-head RMSNorm eps 1.19e-7, flatten 1536, linear projections to 3072 for value/key per stream (EXL3/plain via generic linear helpers), key/query RMSNorm with norm weights, dot * H^-0.5, signed-sqrt sigmoid gate, unweighted value RMSNorm + gamma, branch scales; output delta `[M,4,3072]`; apply only where mask true.
- Validate Engram layer indices (1-based config vs 0-based tensor names), pad masking, and row scale/trellis decode in dedicated tests before wiring into full forward.

### 6.6 Final head and sampling

- `hy41_final_norm.comp` + `lm_head` EXL3 GEMV/GEMM (`mul1`; 8-bit vcruz, 6-bit Honkware): output FP32 logits [M,120832]; for decode use per-row wave GEMV; for prefill use tiled GEMM or chunked GEMV with bounded submissions.
- Greedy argmax GPU path consistent with existing `forward_chunk_argmax_gpu`; sampling uses existing host sampler with HY stop IDs from tokenizer (EOS 120025, PAD 120002) and chat-specific stop/think tokens.

## 7. Tokenizer, chat, server

- Load `tokenizer.json` and `tokenizer_config.json`; HY model has `TokenizersBackend` and added special tokens. Confirm pretokenizer regex/byte-level behavior against `tokenizers` fixtures (20+ strings, Unicode, whitespace, special tokens, long prompts).
- Implement HY chat rendering for the text subset of `chat_template.jinja`:
  - system/user/assistant turns with `<｜hy_start:opensource｜>`, `<｜hy_middle:opensource｜>`, `<｜hy_end:opensource｜>`;
  - reasoning mode token `<｜reasoning_mode:opensource｜>reasoning_effort:no_think|high`;
  - assistant generation prompt: open assistant turn with `<think:opensource></think:opensource>` (no_think) or `<think:opensource>` (high);
  - tool-call/tool-response subset only if HTTP tools are enabled; unsupported Jinja features return a clear 400 error instead of silently mismatching the template.
  - Golden fixture tests generated offline from `jinja2`; check exact token-ID sequences for ≥6 prompts.
- `Engine`/HTTP: add backend-neutral stop IDs and chat adapter; `/v1/models` reports HY model name; `serve` uses existing OpenAI endpoints and SSE; `tools/test_http.py` adapted with HY model/port; stop server and verify no `strixwin.exe` remains.

## 8. Staged milestones and acceptance gates

### Phase 0 — Config, inventory, tokenizer, fixtures (no GPU model)

- Add `Hy41Config` parser + canonical tensor map; load both checkpoints' indexes/headers without loading weights; emit inventory report (tensor counts, bits/codebook, missing/unknown names) for vcruz and Honkware.
- Add tokenizer/chat fixture tests; verify HY special token IDs, stop/think IDs, and chat renderings offline.
- Acceptance: both checkpoints parse with 0 unresolved required tensors; fixture tests pass; no runtime Python.

### Phase 1 — Arena, linear dispatch, HC, dense layer 0, final head

- Implement `Hy41Arena`, device/shared budget query, trellis/plain linear dispatch with `mul1` decoding, `hy41_rmsnorm`, `hy41_hc`, `hy41_hc_residual`, `hy41_hc_head`, final norm, `lm_head` GEMV/GEMM.
- Test: CPU reference for HC (random streams, check pre/post/sigmoid/eps), linear bits 4/5/6/8 `mul1` vs CPU dequant; 4 GiB chunking; `dumpbin /dependents` dependency check.
- Acceptance: head/lm_head logits vs CPU reference relL2 < 2e-3; HC relL2 < 1e-4; memory budget report produced.

### Phase 2 — MLA hybrid attention (SWA + indexed, sink, gate, post_proj_norm)

- Implement latent KV cache, absorbed-query attention, SWA 512 ring, M-RoPE interleaved, learned sink, linear gate, o_proj + post_proj_norm.
- Start with short-context causal path for sparse layers (all causal tokens when `t < 2048`); add sliding-window boundaries and decode/prefill parity.
- Tests: synthetic attention fixtures vs CPU FP32 reference across:
  - SWA window boundary at 511/512/513, sink logit included/dropped, gate sigmoid, 64 heads;
  - sparse layer short context vs full causal reference;
  - interleaved RoPE theta 1e4/1e7, q/k rope tail ordering;
  - prefill M>1 vs token-by-token decode relL2 < 2e-3, greedy token match.
- Acceptance: attention block relL2 < 2e-3; no TDR/Event 4101; one GPU test process at a time.

### Phase 3 — Compressed indexer

- Implement query/token key projections, group pooling (`index_kpool=4`), group RoPE, head-weight score fusion, top-511 prior groups + own group selection, compact index masks; tail state for streaming.
- Tests: group pooling FP32 softmax values vs reference; group position RoPE; 2048 boundary (2047/2048/2049); tie determinism; causal mask/own-group inclusion; indexer disabled shortcut; prefill vs decode index mask equivalence.
- Acceptance: selected token sets match reference exactly for generated test sequences (or document/justify tie handling); attention outputs match reference with index mask.

### Phase 4 — Engram

- Implement vcruz mmap reader (F8_E4M3 + BF16 scale, split arrays), Honkware trellis row reader + `head_bias`, PCG64 multiplier generation, lookup/pad masking, host staging upload, GPU apply kernel.
- Tests:
  - NumPy PCG64 multiplier vectors for seeds/layer ids vs stored fixtures;
  - hash n-gram ids vs reference for bigram/trigram with document-start pads and masked tokens;
  - single-row decode vs reference row values (scale convention verified), per-head RMSNorm, gate sign-sqrt formula, branch/scales;
  - Engram insertion positions 1/11/21/31 and zero mask behavior.
- Acceptance: Engram delta relL2 < 2e-3 vs reference; sidecar mmap uses 0 VRAM (verify arena report); row decode bit-exact against fixture.

### Phase 5 — MoE, full trunk, server, memory spill

- Implement router, latent in/out projections, expert wave/grouped kernels with mixed bits and `mul1`, shared expert, norms, dense layer 0; wire all 42 layers; test full logits vs CPU/reference on short prompts and layer-by-layer debug hooks.
- Add vcruz overflow spilling/shared arena path and Honkware normal device-local path; add CLI/serve integration and HY chat/tokenizer.
- Tests:
  - router top-16 + renormalization fixtures (including bias effect on selection only);
  - expert weights with bits 4/5/6/8 and mixed per-layer/per-expert map; grouped vs ungrouped MoE bit-exact or within tolerance;
  - full layerwise relL2 < 2e-3 and final logits cosine > 0.99, argmax match on reference prompts;
  - greedy generation coherent on 6+ prompts; HTTP `/v1/chat/completions` (stream and non-stream) via `tools/test_http.py`;
  - vcruz spill report, memory stability, no Event 41/1001/4101; Honkware fits with headroom.
- Acceptance: both checkpoints serve text-only; vcruz works under documented spill policy; Honkware resident path has no spill; one model process at a time.

### Phase 6 — Optional DFly2.1 speculative decoding (vcruz)

- Implement 5 draft layers, target KV/index reuse for layers [25,29,33,37,41], MTP fusion (`fuse012`), logit correction, confidence head, final norm; disabled unless `--dfly` and config has layers.
- Tests: draft block equivalence vs reference with block size 8; target/draft logits correction; greedy acceptance/verification; compare against trunk greedy output.
- Acceptance: speculative output matches trunk greedy (except documented numeric tolerance), throughput measured; no new Event 41/1001/4101.

### Phase 7 — Optional vision tower

- Implement SigLIP2-like `vit.*`: patch embed, 27 blocks, merger, image placeholder token expansion, M-RoPE 3-axis positions; only when multimodal requests are enabled.
- Acceptance: image-token IDs and vision embeddings match fixture; text-only regressions unaffected.

## 9. Verification harness and gates

- Build: PowerShell `scripts/build.bat` in a separate call after edits; verify `dumpbin /dependents build/win-release/strixwin.exe` lists only Vulkan, WS2_32, Win32/CRT DLLs.
- Unit/GPU tests (one GPU process at a time; space short-lived exes; check no previous `strixwin.exe`):
  - existing Qwen4 regression gates (`test_core`, `test_gpu`, `test_decode_kernels`, `test_grouped`, `test_ported_kernels`, `test_gemm_t64`, `test_fast_decode`, `test_pair_fusion`, `test_ple_stream`, `test_wmma`, `test_moe_e256`, `test_attn_pf`, `test_gdn_chunk`, `test_gdn_pair`, `test_mtp`, `test_http`) must remain green;
  - new HY4.1 tests listed per phase.
- Reference fixtures are produced offline (development only) as small JSON/binary tensors embedded or read by C++ tests; runtime must not invoke Python/torch.
- Numerical targets: layerwise stream relL2 < 2e-3 vs FP32/BF16 reference; final logits cosine > 0.99 and argmax match; greedy output coherent. Keep tolerances explicit and report per-stage errors.
- System log check after GPU tests: no new Event IDs 41, 1001, or 4101.
- HTTP test: run `tools/test_http.py <port>` against `strixwin.exe serve` with HY model; stop server and verify no `strixwin.exe` remains.

## 10. Risks and open items

1. **vcruz does not fit 91 GiB device-local.** 101.45 GiB main shards plus runtime exceed the budget; shared-memory spill throughput and Windows dynamic allocation are the main performance risk. Must measure actual `VK_EXT_memory_budget`, spill bytes, throughput, and stability before claiming vcruz support.
2. **Windows VGM/Shared GPU memory behavior.** Runtime Shared GPU Memory depends on slider/RAM; never silently rely on it. Fail fast with actionable diagnostics; avoid memory pressure/TDR.
3. **Engram PCG64 compatibility.** vcruz does not store multipliers; exact NumPy `default_rng` PCG64 bounded-int algorithm must be ported and fixture-tested (including seed + 10007*layer_id). Honkware stores `layer_multipliers` and can use them directly.
4. **Engram row scale/trellis decode.** vcruz README says F32 scales but header has BF16 `scale_bf16`; verify row decode convention against reference. Honkware sidecar `trellis [N,25]` + `head_bias` requires exact EXL3 row dequant; add bit-exact fixture.
5. **Indexer semantics/top-k ties.** Implement official `select_compression_indices` (prior top-511 groups + own group, budget 2048); tie-break deterministically and verify against reference. Watch incomplete final group and group RoPE position.
6. **Mixed EXL3 widths and codebook.** vcruz experts are 5/6-bit, non-expert EXL3 8-bit; Honkware mixes 4/5/6/8-bit. Existing grouped/wmma kernels must not assume uniform bits or codebook 1; derive per-tensor and support generic fallback.
7. **Numerical precision.** HC/router/softmax/Engram norms are FP32; weights are BF16/F16/EXL3. Validate FP16 conversion of BF16 plain weights and Engram eps 1.19e-7 against official HF reference; keep per-stage tolerance gates.
8. **Post-norm placement/naming.** `post_proj_norm` is after `o_proj`, `post_fc2_norm`/`combine_output_norm` after MLP; map Honkware/vcruz aliases explicitly and test.
9. **Tokenizer/chat template.** HY chat template is complex; implement text subset with exact fixture tests and explicit rejection of unsupported Jinja constructs. Replace Qwen hardcoded stop/think IDs before serving HY.
10. **DFly/vision deferred.** Do not let optional tensors affect text-only loading or memory plan; ensure no DFly/vision allocation by default for vcruz.
