# `strixWin` Architecture

## Stack Overview

- **Language & build**: C++20, MSVC `cl.exe` (`scripts/build.bat` -> CMake + Ninja), shaders written in GLSL (`shaders/*.comp`),
  compiled with Vulkan SDK `glslc --target-env=vulkan1.3 -O` and embedded as SPIR-V arrays into `shaders_generated.hpp`
  (`cmake/embed_spirv.py`). Zero runtime shader compilation needed.
- **Only linked libraries**: `vulkan-1.lib` (runtime `vulkan-1.dll`), `ws2_32` (Winsock2 sockets), Windows system libraries and MSVC/UCRT.
  No ROCm/HIP, CUDA, Vulkan raytracing extensions, Python, or PyTorch.
- **Hardware target**: AMD Radeon 8060S (`gfx1151`, RDNA 3.5, Strix Halo APU), Vulkan API 1.4 driver.

## Source Layout

| Path | Role |
|------|------|
| `src/json.hpp/.cpp` | Self-contained JSON parser and serializer (objects, arrays, numbers, Unicode surrogate escapes) |
| `src/safetensors.hpp/.cpp` | Memory-mapped safetensors shards + index, `TensorView` conversions (`to_f32`, `to_i64`, raw BF16 bytes) |
| `src/half.hpp` | Bit-exact IEEE-754 FP16 <-> FP32 and BF16 conversions |
| `src/exl3.hpp/.cpp` | EXL3 trellis window indexing, codebook decode (`cb` 0/1/2), parallel `W_code` decode, Hadamard-128, `W_eff` FP16 packing |
| `src/tokenizer.*`, `src/unicode_ranges.hpp` | Byte-level BPE from `tokenizer.json` (and `vocab.json`/`merges.txt`), Qwen pre-tokenizer categories, special tokens, streaming UTF-8 decode, Qwen4 chat template renderer |
| `src/vk_context.hpp/.cpp` | Vulkan instance/device/queue, memory allocation & mapping, staging upload/download, pipeline & descriptor-set cache, persistent command buffer/fence, timestamp queries |
| `src/model.hpp/.cpp` | Weight planner & pack cache, full Qwen4 MoE forward (HC, GDN, QSA, PLE, MoE), MTP draft forward and speculative decoding |
| `src/http_server.*` | Winsock2 HTTP/1.1 server (keep-alive, SSE streaming, per-connection threads) |
| `src/sampling.hpp` | Greedy argmax and top-k / top-p / min-p temperature sampling |
| `src/main.cpp` | CLI (`serve`, `generate`, `bench`) and OpenAI-compatible endpoints |

## Vulkan Runtime Details

- **Descriptor layout**: one shared `VkDescriptorSetLayout` with 16 `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER` bindings
  (`set = 0, binding = 0..15`, compute stage). Pipelines are cached by shader name and bound with the shared pipeline layout
  and 256-byte push constant range (`struct Push { uint u0..u15; }` in `shaders/common.glsl`).
- **Descriptor cache**: descriptor sets cached by `(VkBuffer, byte offset, byte range)` key over all 16 slots, allocated from
  a growing storage descriptor pool.
- **Barriers**: `record_dispatch` inserts a compute-stage memory barrier (`SHADER_WRITE` -> `SHADER_READ | SHADER_WRITE`)
  after dispatches to serialize producer/consumer dependencies safely on all drivers.
- **Command buffers & fences**: one persistent primary command buffer and one persistent fence are reset and reused per
  submission (`begin_commands`/`submit_and_wait`), avoiding per-token `vkCreateFence`/`vkAllocateCommandBuffers` churn.
- **Timestamp queries**: `gpu_timestamps_enabled` writes `TOP_OF_PIPE` and `BOTTOM_OF_PIPE` timestamps around each
  submission so `last_gpu_submit_ms` measures actual GPU execution time independent of CPU fence latency.
- **Buffer memory**: weight buffers default to `DEVICE_LOCAL` (or `DEVICE_LOCAL|HOST_VISIBLE|COHERENT` on unified memory so
  uploads/copies use direct `memcpy`). `upload` uses an 8x64 MB staging ring for non-mapped buffers; `download` uses a
  staging buffer with a transfer barrier. `gpu_copy.comp` performs fast device-side linear copies for state snapshots.

## Memory Layout and the 4 GiB Storage-Buffer Limit

The device reports `maxStorageBufferRange = 4,294,967,295` bytes (~4.0 GiB).
- **PLE n-gram embedding table (streamed from SSD by default, 0 VRAM)**: 128 BF16 shards (`~45 GB` total stored in `weights.pack` as 14
  `ple_chunk_*` blobs of `12,500,280` rows × 256 B). In default SSD mode (`!STRIXWIN_PLE_VRAM`) **no GPU PLE buffers are allocated or
  uploaded**: `weights.pack` is mapped read-only (`MappedFile` -> `MapViewOfFile`) for the model lifetime, each token's 16 global row
  indices are looked up on CPU, and the 16×128 BF16 values are converted to FP32 into a `M×2048` host staging buffer copied straight
  into mapped `ple_emb_buf_`. Windows demand-pages only touched rows from SSD. This is **bit-exact** vs GPU `ple_gather` and cuts peak
  GPU dedicated memory from **67.7 GB to 25.5 GB** and cached load time from **68.7 s to 33.7 s**. Setting `STRIXWIN_PLE_VRAM=1` allocates
  the 14 chunk GPU buffers (~3.2 GB each, < 4 GiB) and runs `ple_gather.comp` as before.
- **Pre-decoded non-expert `W_eff`**: ~4.57 GB of FP16 weights total — split across **two buffers** (`weff_w_buf_[0]`, `weff_w_buf_[1]`,
  pool 0 filled up to ~3.4 GB and remainder in pool 1) so each binding stays `< 4 GiB`. Each `Exl3Ref` records `weff_buf` (pool index)
  and `weff_u32_off` (uint32 word offset). Decode (`M <= 4`) uses trellis wave GEMV rather than `W_eff`.

Device-local budget is ~91 GiB; default resident non-PLE model weights are ~22 GB (routed expert trellises, non-expert trellis + `W_eff`,
and KV/state buffers).

## Pack Cache (`weights.pack` + `manifest.json`)

Manifest tag: `strixwin-v3-weff-<layers>-<vocab>-<ple_chunk_rows>` (currently `strixwin-v3-weff-40-248320-12500280`).
- First run builds from safetensors (~3 minutes total; `W_eff` CPU dequant itself is ~17 s with 16 threads).
- `weff_w_0` / `weff_w_1` blobs store non-expert EXL3 linears pre-decoded on CPU as `W_eff` in FP16:
  - `W1 = (H_128 on K blocks of W_code) * suh` (`suh` per K element applied after K-Hadamard)
  - `W_eff = (W1 @ H_128 on N blocks) * svh` (`svh` per N element applied after N-Hadamard)
  - Stored row-major `[N][K]` halfs, packed 2 halfs per `uint32` (`N/2` uints per row `n`, each matrix offset aligned to 64 uints).
  - Because codebook decoding happens on CPU, `W_eff` works for MCG (`cb=1`), plain (`cb=0`), and `mul1` (`cb=2`) alike.
- Routed experts stay in compact EXL3 trellis form (3-4 bits per weight, ~20 GB total): per-layer contiguous slabs plus
  per-expert uint32 offset tables, per-expert `bits` tables, and `suh`/`svh` slabs in `moe_suh_buf_`/`moe_svh_buf_`.
- Dense BF16/FP32 small weights (routers, `in_proj_a/b`, HC mixers) stored transposed `[K][N]` float32 in `dense_w_buf_`.
- Vector parameters (norms, conv weights, `dt_bias`, `A_log`, `inject`) stored in `vec_buf_`.

## Forward Pass (40 Trunk Layers + PLE + Final Mixer)

1. `embed_expand` looks up BF16 `embed_tokens` and broadcasts each embedding into `H = 4` streams (`[M][4][2048]`).
2. For each block `l` in `0..39`:
   - Before block 1 (`ple_layer_before_block_ = 1`): **PLE** (`forward_ple`) runs:
     - CPU `compute_ngram_rows` computes 16 row indices per token: bigram hashes for heads `0..7`, trigram hashes for heads `8..15`
       using 64-bit wrapped multiplication/XOR with `layer_multipliers`, modulo per-head vocab sizes plus offsets, with EOS-aware
       segment-shifted history (`ple_eos_token_id = 248044`).
     - In default SSD mode CPU gathers 16×128 BF16 values per token from mapped `weights.pack` into `ple_emb_buf_` (VRAM mode uses
       `ple_gather`); `key_proj` and `value_proj` run via EXL3 linear (wave GEMV at decode, `t64` at prefill), `(1+w)` group norms,
       `q·k` gate with `sigmoid(sign(s)*sqrt(max(|s|,1e-6)))`, `norm_conv`, and dilated causal depthwise conv (taps `t-9, t-6, t-3, t`,
       state length 9) + SiLU added into streams.
   - `attn_hyper_connection` mix (`hc_mix`):
     - `gr_norm` computes per-stream RMSNorm with `(w + 1)` weights into `gr_normed`.
     - Default for `M <= 4` on the 82 EXL3 combine sites (per-row int8 HC port from sibling `gr_mix_q8`):
       at load `build_hc_q8_weights` quantizes down `W_eff` rows (256×8192) plus raw `inject` rows (4×8192) and up `W_eff` rows
       (8192×256) to symmetric per-row int8 (`scale = absmax/127`, scale applied once per result). `gr_fn_q8` computes `dm` (256) and
       `post = 2*sigmoid(dm_inject/4)`; `gr_up_q8_gate` computes `silu(dm/4)` in LDS, dots `up` int8 rows, and writes half-rounded
       `mean_h(sigmoid(g_h)*gr_normed[h,d])`. Weights are not folded with `w_h`; `w_h` stays inside `gr_norm` (`w + 1`).
     - Non-expert EXL3 linear dispatch (`exl3_linear`) now defaults by row count (Crucible wave GEMV port):
       - `M <= 4` (decode / verify): `had_in` -> `exl3_gemv_wave` -> `exl3_sum_had_out` on native trellis (`W_code`) weights. `exl3_gemv_wave`
         uses 8 wave32s per 256-thread workgroup, one 16-column tile block per wave over a K-split, 3-dword lane ring loads (4-tile
         double-buffer prefetch in named registers), `7K+16`-bit window extraction, 8 fragment states per lane, and 2 `subgroupShuffleXor`
         reductions — no LDS or workgroup barriers inside the kernel. Opt out `STRIXWIN_NE_FP16=1` to use FP16 `W_eff`.
       - `5 <= M < 64`: legacy 4-row `weff_gemv_b4` / `weff_gemv_b2` loop on FP16 `W_eff` (or `exl3_gemv_fast` trellis if `STRIXWIN_NE_FP16` set).
       - `M >= 64` (prefill): `weff_gemm_t64` tiled 64×64×32 LDS FP16 GEMM on `W_eff` (4×4 `vec4` micro-tile, 16 named scalar accumulators),
         replacing the old 4-row GEMV loop that re-read FP16 weights `M/4` times per chunk. Opt out `STRIXWIN_OLD_PREFILL_GEMV=1`.
     - Routed MoE GEMV (`M < 16`, non-grouped) defaults to `moe_expert_gemv_wave` (same wave32 window-decode design on per-expert trellis with
       `mcg`/`decode_cb` codebook), writing partials to the same `[ks][R][N]` slots so `moe_sum_had_out` is unchanged. Opt out `STRIXWIN_OLD_MOE_GEMV=1`.
     - Fallback (`M > 4`, non-EXL3, or `STRIXWIN_OLD_HC_MIX=1`):
       Down (`W_eff` GEMV to rank 256) -> `act_vec` (`silu(dm/4)`) -> Up (`W_eff` GEMV to 8192) -> `gr_tail_post` / `gr_tail`.
   - Sublayer attention:
     - **GDN** on 30 layers (`layer_types` linear attention): `in_proj_qkv` (`W_eff` GEMV) and `in_proj_z` (`W_eff` GEMV), `in_proj_a/b`
       (`dense_linear`), `gdn_ba` (`beta = sigmoid(b)`, `decay = exp(-softplus(a+dt)*exp(A_log))`), causal conv4 + SiLU (`gdn_conv`),
       gated delta rule recurrent update (`gdn_recur_reg` by default: 512 threads = 4 k-slices × 128 v-columns per v-head, 32 state rows
       per thread held in named scalar registers across the chunk so global state is read once and written once; opt-out `STRIXWIN_OLD_GDN=1`
       runs legacy `gdn_recur`, state `S[k][v]` per v-head, group `h/2` for K heads), per-head norm and
       sigmoid gate `z` (`gdn_norm_gate`), `out_proj` (`W_eff` GEMV).
     - **Full attention** on layers `3,7,...,39` (10 layers): `q_proj` (`[q|gate]` per head), `k_proj`, `v_proj`, `index_qk_proj`
       via `W_eff` GEMV; `attn_qk_prep` (Q/K `(1+w)` RMSNorm, NEOX RoPE first 64 dims with `rope_theta = 10^7`, KV cache write,
       `sigmoid(g)` gate); `qsa_index_prep`, `qsa_pool` (4-token block mean + norm + RoPE keys), `qsa_select` (block top-k masks),
       online-softmax `attn_qsa` (causal GQA 16 q heads / 2 kv heads, head_dim 256, sigmoid output gate), `o_proj` (`W_eff` GEMV).
   - `hc_apply` adds `post[h] * y[d]` into the 4 streams.
   - `mlp_hyper_connection` mix -> `forward_moe` -> `hc_apply`.
3. `hyper_connection_mixer` (`use_combine = false`, BF16 dense down/up via `dense_linear`) produces `mixed` for last row(s).
4. `lm_head` (`W_eff` FP16 GEMV via `weff_gemv_b4`, 1.02 GB FP16 weights at ~237 GB/s -> ~4.2 ms) produces logits `[248320]`.

### Key Kernels

- `weff_gemv_b4.comp`: row-major FP16 `W_t [N][K]` GEMV. Workgroup = 256 threads (4 groups of 64 lanes; group `wid` owns row `n`).
  Each lane loads 4 consecutive `uvec4` (`64 B` per lane, `4 KB` per wave per step) of weights for K≥1024, plus a small-K branch (`K<1024`)
  using coalesced `uvec4` loads with more active lanes. Handles `M = 1` (specialized branch), `weff_gemv_b2.comp` used for `M = 2` (named scalar
  accumulators + single LDS transpose reduction, ~230 GB/s), and `weff_gemv_b4` in chunks of 4 for `M > 2`. Measured **220-237 GB/s** on Strix Halo.
- Hadamard-128 kernels (`had_in`, `moe_had_in`, `exl3_sum_had_out`, `moe_sum_had_out`) use `HAD128_SHUF` (`shaders/hadamard.glsl`): 5 register
  butterfly stages via `subgroupShuffleXor` (identical FP add/sub pairing to the LDS loop) plus one LDS pass for the `s=32,64` cross-subgroup
  stages — **1 workgroup barrier instead of 14**.
- `gr_tail_post.comp`: horizontal fusion of `gr_tail` and `gr_post` into one dispatch (independent branches on workgroup x; bit-exact).
- `moe_expert_gemv_fast.comp`: 64-thread workgroup covers 64 N columns (4 adjacent 16×16 trellis tiles whose `4*W` uint32 words are
  contiguous in memory). Tiles loaded once per `kt` coalesced into `sh_w[256]` LDS, loop-invariant window indices `pk[16]` packed
  (`i0 | i1<<7 | s0<<14`) precomputed once outside the `kt` loop, MCG codebook decoded arithmetically with native `float16_t` add.
  Per-expert `bits` and offsets come from device tables; writes K-split partials reduced and Hadamard-transformed by `moe_sum_had_out`.
- Grouped MoE prefill (`M >= 16`, default on): `moe_group_build.comp` (one 256-thread workgroup) builds expert-grouped assignment lists and
  up to 16-row group descriptors on GPU. `moe_group_gemm16.comp` computes 16 group rows × 64 N columns × BK=16 tiles with `vec4` LDS loads
  for X and decoded weights, so one trellis decode is shared by up to 16 assignments of the same expert and partials are written back at
  **original assignment indices**. Output is bit-identical to ungrouped per-assignment partials (`test_grouped.exe` checks `max_abs_diff = 0`).
- `moe_topk.comp`: parallel 64-lane argmax reduction per top-k slot (replaces single-thread serial scan).
- `dense_linear`: for `N <= 4096` uses K-split `dense_gemv_reg` + `dense_part_reduce` (bounded KSPLIT ≤ 32); larger N uses `dense_gemm`.

## MTP Speculative Decoding (`--mtp` / `--num_draft_tokens N`)

Enabled for **greedy requests** (`temperature == 0`); temperature > 0 requests use standard sampling.

- **Input combine** (`mtp_run`): MTP input layer computes `streams[h] = fc_hidden(grouped_norm(target_hidden)_h) + fc_embedding(norm(embed(tok)))`
  with half-rounded `fc_hidden`/`fc_embedding` outputs and fp32 sum, writing `[M][4][2048]` streams into `streams_buf_`, then runs
  the single MTP full-attention MoE block (`blocks_[40]`, KV attention slot 10 of `11` allocated `AttnState`s).
- **Draft recurrence**: draft step 0 uses input token `pending` and last trunk pre-mixer stack; subsequent draft steps chain the
  MTP block's own post-block stream stack (`target_hidden` for next step). Draft logits come from `mtp.hyper_connection_mixer`
  + shared `lm_head` via a **shortlist draft head**: slices `lm_head` columns `[0, 98304)` and tail `[247936, 248320)` into
  `draft_logits_buf_` (middle pre-filled with `-1e30`), followed by one GPU `argmax`.
- **Exact greedy verification with pending token carry** (zero target replay forwards):
  - Invariant at round start: `mtp_pending_tok_` has **already been emitted to user**, sits at token index `N = pos_`, and has
    **not yet been fed to trunk**.
  - MTP drafts `D` tokens `drafts[0..D-1]` for indices `N+1 .. N+D`.
  - Target verify chunk inputs = `[pending_old, drafts[0..D-2]]` (`D` tokens at indices `N .. N+D-1`), and `lm_head` is computed
    for all `D` rows into `verify_logits_buf_` in one chunk pass.
  - Target prediction at row `k` (`argmax(vlogits[k])`) is target's greedy token for index `N+k+1`, compared with `drafts[k]`.
    - All `D` match: emit `drafts` (`D` new tokens); new `pending = drafts[D-1]` at index `N+D` = trunk's next `pos_`; trunk state
      after verify is already exact. **No restore needed on full acceptance.**
    - First mismatch at `k < D`: emit `drafts[0..k-1]` plus correction token `t_pred` from GPU argmax row `k` (`k+1` new tokens);
      new `pending = t_pred` (at index `N+k+1`). Restore trunk GDN/PLE states to `S_{k+1}` (state after processing the `k+1` verify
      inputs `pending_old` and `drafts[0..k-1]`).
- **Single-submit GPU draft chain**:
  - `record_mtp_pass` records one MTP pass without host uploads/submits; `mtp_speculative_round` records all `D` draft steps into **one
    command buffer**, passing token ids (`argmax_buf_` slot → `tok_ids_buf_[0]`) and the next draft stack (`streams_buf_` row 0 → `mtp_th_buf_`)
    via tiny GPU `gpu_copy` dispatches, with per-step `argmax` written to `argmax_buf_[0..D-1]` and downloaded once as `D*4` bytes.
- **History slabs without snapshot copies**:
  - No full-state snapshot is taken per round (removed ~60 MB of state copies per round). Only CPU scalars (`round_pos_`, `round_pooled_done_`)
    are saved before verify.
  - During verify (`save_hist_states_ = true`), `gdn_conv`, `gdn_recur`, and `ple_conv` write per-row recurrent state snapshots
    into preallocated slab buffers (`gdn_hist_*_slab_`, `ple_hist_slab_`, 16 slots per GDN layer).
  - On rejection only, `restore_prefix_state(rows)` restores row `rows-1` history snapshots back into live GDN/PLE states via batched native
    `vkCmdCopyBuffer` (`VkContext::record_copy_batch`) with a single barrier (~0.2–1 ms wall) and resets `pos_` to `round_pos_ + rows` and
    `pooled_done` to `round_pooled_done_`. KV cache positions `< pos_` are untouched by the verify chunk and need no rollback.
- **GPU argmax everywhere in greedy paths**: target verify writes all D rows of logits into `verify_logits_buf_` and runs `argmax` dispatches
  in the same command buffer (results written to `argmax_buf_[0..D-1]`). Rounds download only `D*4` argmax bytes plus `committed_rows` stream
  stacks — full `D*1 MB` logit downloads and CPU full-vocab argmax loops are eliminated. Plain greedy (`generate_greedy` and HTTP greedy requests)
  uses `forward_chunk_argmax_gpu` (GPU `argmax` + 4-byte download instead of 1 MB logits download per token). `argmax.comp` uses `vec4` loads
  with 512 threads.
  - Verified invariant: every returned token is a target greedy token and `pos_` always equals `prompt_len + out.size() - 1`
    (the index of `pending`).
