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

The device reports `maxStorageBufferRange = 4,294,967,295` bytes (~4.0 GiB). Several tensors exceed or approach this:
- **PLE n-gram embedding table**: 128 BF16 shards of `1,250,028` rows × 128 dims (41 GB total). Repacked into **14 GPU buffers**
  of 10 original shards each (`12,500,280` rows × 256 B ≈ 3.2 GB per buffer; last chunks zero-padded), bound at `b0..b13` in
  `ple_gather.comp`, selected per token-head row with uniform workgroup branch (`local_size_x = 64`).
- **Pre-decoded non-expert `W_eff`**: ~4.57 GB of FP16 weights total — exceeds one 4 GiB binding. Split across **two buffers**
  (`weff_w_buf_[0]`, `weff_w_buf_[1]`, pool 0 filled up to ~3.4 GB and remainder in pool 1). Each `Exl3Ref` records `weff_buf`
  (pool index) and `weff_u32_off` (uint32 word offset).

Device-local budget is ~91 GiB; total resident model weights are ~70 GB including PLE, routed expert trellises, and FP16 `W_eff`.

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
     - `ple_gather` gathers 16×128 BF16 values per token; `key_proj` (EXL3 -> `W_eff` GEMV), `value_proj`, `(1+w)` group norms,
       `q·k` gate with `sigmoid(sign(s)*sqrt(max(|s|,1e-6)))`, `norm_conv`, and dilated causal depthwise conv (taps `t-9, t-6, t-3, t`,
       state length 9) + SiLU added into streams.
   - `attn_hyper_connection` mix (`hc_mix`):
     - `gr_norm` computes per-stream RMSNorm with `(w + 1)` weights.
     - Down (`W_eff` GEMV to rank 256) -> `act_vec` (`silu(dm/4)`) -> Up (`W_eff` GEMV to 8192).
     - `gr_tail` computes parallel `mixed` columns; `gr_post` computes vectorized `post[h] = 2*sigmoid(dot(normed_flat, inject[h])/4)`.
   - Sublayer attention:
     - **GDN** on 30 layers (`layer_types` linear attention): `in_proj_qkv` (`W_eff` GEMV) and `in_proj_z` (`W_eff` GEMV), `in_proj_a/b`
       (`dense_linear`), `gdn_ba` (`beta = sigmoid(b)`, `decay = exp(-softplus(a+dt)*exp(A_log))`), causal conv4 + SiLU (`gdn_conv`),
       gated delta rule recurrent update (`gdn_recur`, state `S[k][v]` per v-head, group `h/2` for K heads), per-head norm and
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
  Each lane loads 4 consecutive `uvec4` (`64 B` per lane, `4 KB` per wave per step) of weights and matching `vec4` values of `x`.
  Handles `M = 1..4` rows in a **single weight pass** (`acc[4]` registers, `M==1` specialized branch), writing output directly
  with 64-lane LDS tree reduction — no Hadamard passes, no partial-sum buffer roundtrip. Measured **220-237 GB/s** on Strix Halo.
- `moe_expert_gemv_fast.comp`: 64-thread workgroup covers 64 N columns (4 adjacent 16×16 trellis tiles whose `4*W` uint32 words are
  contiguous in memory). Tiles loaded once per `kt` coalesced into `sh_w[256]` LDS, loop-invariant window indices `pk[16]` packed
  (`i0 | i1<<7 | s0<<14`) precomputed once outside the `kt` loop, MCG codebook decoded arithmetically with native `float16_t` add.
  Per-expert `bits` and offsets come from device tables; writes K-split partials reduced and Hadamard-transformed by `moe_sum_had_out`.
- `dense_linear`: for `N <= 4096` uses K-split `dense_gemv_reg` + `dense_part_reduce`; larger N uses tiled-loop `dense_gemm`.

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
      after verify is already exact (`last_logits_` = row `D-1` logits). **No snapshot restore needed.**
    - First mismatch at `k < D`: emit `drafts[0..k-1]` plus correction token `t_pred = argmax(vlogits[k])` (`k+1` new tokens);
      new `pending = t_pred` (at index `N+k+1`). Restore trunk GDN/PLE states to `S_{k+1}` (state after processing the `k+1` verify
      inputs `pending_old` and `drafts[0..k-1]`) and set `last_logits_ = vlogits[k]`.
- **State snapshots without extra target passes**:
  - Before verify, `snapshot_trunk_state()` copies GDN conv/recur states and PLE conv state into snapshot buffers via `gpu_copy`
    (and records trunk `pooled_done` counters).
  - During verify (`save_hist_states_ = true`), `gdn_conv`, `gdn_recur`, and `ple_conv` write per-row recurrent state snapshots
    into preallocated slab buffers (`gdn_hist_*_slab_`, `ple_hist_slab_`, 16 slots per GDN layer).
  - `restore_prefix_state(rows)` copies row `rows-1` history snapshots back into live GDN/PLE states on GPU (~2-3 ms) and resets
    trunk `pooled_done` to pre-chunk values so `qsa_pool` recomputes any partial/straddling pooled keys from committed `idx_raw_k`.
    KV cache positions `< pos_` are untouched by the verify chunk and need no rollback.
  - Verified invariant: every returned token is a target greedy token and `pos_` always equals `prompt_len + out.size() - 1`
    (the index of `pending`).
