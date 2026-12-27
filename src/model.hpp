#pragma once
#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "safetensors.hpp"
#include "sampling.hpp"
#include "tokenizer.hpp"
#include "vk_context.hpp"

namespace strixwin {

struct ModelConfig {
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int hc_mult = 4;
    int hc_rank = 256;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    int num_q_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel = 4;
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;
    int vocab_size = 248320;
    int max_position_embeddings = 1048576;
    std::string architecture;
    bool model_vision_capable = false;
    bool model_audio_capable = false;
    int eos_token_id = 248044;
    int ple_eos_token_id = 248044;
    int ple_layer_id_1based = 2;  // ple inserted before layer (ple_layer_id_1based - 1) = 1
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    float ple_conv_dilation = 3.0f;
    std::vector<int> layer_is_full_attn;  // size num_hidden_layers: 1 = full attention, 0 = GDN

    static ModelConfig from_dir(const std::string& dir);
};

struct Exl3Ref {
    uint32_t weff_u32_off = 0, weff_buf = 0;
    uint32_t tr_nt_stride = 0;  // optional trellis tile row stride in nt tiles (0 -> N/16)
    uint32_t tr_u32 = 0;    // uint32 word offset in non-expert trellis buffer
    uint32_t suh_off = 0;   // float offset in exl3_suh buffer
    uint32_t svh_off = 0;   // float offset in exl3_svh buffer
    uint32_t K = 0, N = 0, bits = 0, cb = 1;
};

struct DenseRef {
    uint32_t w_off = 0;     // float offset in dense_w buffer (transposed [K][N])
    uint32_t K = 0, N = 0;
};

struct HCRef {
    uint32_t norm_w_off = 0;    // vec_buf offset (8192 floats)
    uint32_t inject_off = 0;    // vec_buf offset (4*8192 floats; 0 unused for final mixer)
    Exl3Ref down_exl3;          // layer HC down/up are EXL3; is_exl3 false for final/mtp mixers
    Exl3Ref up_exl3;
    DenseRef down_dense;
    DenseRef up_dense;
    bool is_exl3 = true;
    uint32_t has_combine = 1;
    uint32_t fn_q8_uv_off = 0, fn_scale_off = 0, up_q8_uv_off = 0, up_scale_off = 0;
    bool q8_ready = false;
};

struct MoELayerTables {
    std::shared_ptr<GpuBuffer> trellis_slab;  // one per layer combining gate/up/down trellises
    uint32_t cb = 1;
    uint32_t gate_bits_u = 0, up_bits_u = 0, dn_bits_u = 0;  // uniform expert bits for projection (0 = mixed per expert)
    uint32_t gate_off_tab_off = 0;  // uint32 offset in meta_u32_buf (descriptor byte offset = *4, 256-aligned)
    uint32_t gate_bits_tab_off = 0;
    uint32_t up_off_tab_off = 0;
    uint32_t up_bits_tab_off = 0;
    uint32_t dn_off_tab_off = 0;
    uint32_t dn_bits_tab_off = 0;
    uint32_t gate_suh_off = 0;      // float offsets in moe_suh buffer
    uint32_t up_suh_off = 0;
    uint32_t dn_suh_off = 0;
    uint32_t gate_svh_off = 0;      // float offsets in moe_svh buffer
    uint32_t up_svh_off = 0;
    uint32_t dn_svh_off = 0;
};

struct BlockWeights {
    int layer_idx = 0;
    std::string mlp_prefix;
    std::string block_prefix;
    bool is_full_attn = false;
    HCRef attn_hc, mlp_hc;

    // GDN weights (when !is_full_attn)
    Exl3Ref gdn_qkv, gdn_z, gdn_out;
    DenseRef gdn_a, gdn_b;
    uint32_t conv_w_off = 0, dt_bias_off = 0, a_log_off = 0, gdn_norm_w_off = 0;

    // Full attention weights (when is_full_attn)
    Exl3Ref q_proj, k_proj, v_proj, o_proj, idx_qk_proj;
    uint32_t q_norm_w_off = 0, k_norm_w_off = 0, idx_q_ln_w_off = 0, idx_k_ln_w_off = 0;

    // MoE
    DenseRef router_gate;         // transposed [K=2048][E=256]
    DenseRef shared_gate;         // transposed [K=2048][N=1]
    Exl3Ref sh_gate, sh_up, sh_down;
};

struct PleWeights {
    uint32_t mult_off = 0;            // stored in int64 CPU vector ple_mult (not vec_buf)
    std::array<int64_t, 3> multipliers{};
    std::array<int64_t, 16> head_offsets{};
    std::array<int64_t, 16> head_vocab_sizes{};
    Exl3Ref key_proj, value_proj;
    uint32_t norm_key_w_off = 0, norm_query_w_off = 0, norm_conv_w_off = 0, conv_w_off = 0;
};

class AsyncDiskWriter;
class DFlash2;

class Model {
public:
    Model();
    ~Model();

    void load(const std::string& model_dir, const std::string& tokenizer_dir,
              const std::string& pack_cache_dir, int max_ctx = 16384, int chunk_size = 256,
              int device_index = -1);

    ModelConfig cfg;
    VkContext& vk() { return ctx_; }
    Tokenizer& tokenizer() { return *tok_; }
    int max_ctx() const { return max_ctx_; }
    int position() const { return pos_; }

    void reset_state();
    int debug_stop_after_block = -1;
    bool debug_stop_after_ple = false;
    std::vector<uint32_t> debug_ngram_rows(const std::vector<int64_t>& ids_chunk) const;
    std::vector<float> debug_read_vec(int which, uint32_t count) const;
    std::vector<uint32_t> debug_read_ple_u32(int chunk, uint64_t word_off, uint32_t count) const;
    std::vector<float> all_streams_rows(uint32_t rows) const;

    // Forward a chunk of token ids starting at current pos_, updating recurrent/KV states.
    // If compute_logits is true, computes logits for the last token of the chunk into last_logits().
    void forward_chunk(const std::vector<int64_t>& ids, bool compute_logits, bool download_logits = true,
                       bool gpu_argmax = false);
    void forward_chunk_all_logits(const std::vector<int64_t>& ids_chunk, bool download_logits = true);
    int64_t last_argmax_gpu();
    int64_t forward_chunk_argmax_gpu(const std::vector<int64_t>& ids);
    void run_one_chunk(const std::vector<int64_t>& ids_chunk, bool compute_logits, bool all_logits_rows = false,
                       bool download_logits = true, bool gpu_argmax = false);
    const std::vector<float>& last_logits() const { return last_logits_; }
    void last_logits_topk_gpu(std::vector<int>& ids, std::vector<float>& values, int k);
    std::vector<float> last_chunk_all_logits_;

    bool mtp_available() const { return has_mtp_; }
    void enable_dflash2(const std::string& dir);
    bool dflash2_available() const { return dflash2_ != nullptr; }
    void set_dflash2_active(bool active) { dflash2_active_ = active; }
    std::vector<int64_t> dflash2_round();
    void set_draft_vocab_cols(uint32_t v) { uint32_t cols = v / 128u * 128u; uint32_t ds = uint32_t((cfg.eos_token_id / 128) * 128); draft_tail_start_ = ds; draft_v_cols_ = (ds < cols) ? 0u : cols; }
    // Greedy generation; positive draft counts use exact MTP verification, while -2 selects lookup drafting.
    std::vector<int64_t> generate_greedy(const std::vector<int64_t>& prompt_ids, int max_new_tokens,
                                         int num_draft_tokens = 0, int eos_token = -1);
    struct MtpStats {
        long long rounds = 0, draft_proposed = 0, draft_accepted = 0, tokens_emitted = 0;
    } mtp_stats;
    struct LookupStats {
        long long rounds = 0, draft_proposed = 0, draft_accepted = 0, tokens_emitted = 0;
    } lookup_stats;
    std::vector<int64_t> last_mtp_round_emitted;
    void prepare_mtp_prefill(const std::vector<int64_t>& prompt_ids);
    void prepare_prompt_prefill(const std::vector<int64_t>& prompt_ids, bool use_mtp, bool save_cache = true,
                                bool host_logits = true, const std::vector<uint32_t>& checkpoints = {});
    void save_prompt_prefix_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp);
    void ensure_last_logits();
    void save_generation_cache(bool use_mtp);
    uint32_t last_prefix_reuse() const { return last_prefix_reuse_; }
    int64_t mtp_begin_greedy();
    int64_t mtp_begin_sampled(const SamplingConfig& cfg, std::mt19937_64& rng);
    std::vector<int64_t> mtp_speculative_round(int num_draft, int eos_token);
    std::vector<int64_t> mtp_sampled_round(int num_draft, const SamplingConfig& cfg, std::mt19937_64& rng);
    std::vector<int64_t> lookup_speculative_round(int max_draft);
    double last_record_s = 0, last_submit_s = 0, last_download_s = 0, last_upload_s = 0;
    double gpu_ms_accum = 0.0, wall_ms_accum = 0.0, prefill_wall_ms = 0.0;
    bool profile_next_token = false;
    void profile_next_chunk() { prof_active_ = true; prof_ms_.clear(); }
    bool debug_collect_streams = false;

    std::vector<float> debug_collected_streams;
    std::vector<float> last_row_streams() const;  // pre-collapse last row streams [H*D] (for MTP later)

    // GPU greedy argmax over last logits (returns token id, updates last_logits only if requested).
    int64_t forward_argmax_next(const std::vector<int64_t>& ids);

    // CPU reference forward on a small prompt for verification (independent scalar math).

private:
    friend class DFlash2;
    VkContext ctx_;  // declared first so it is destroyed last (all GpuBuffers must die before device)
    std::unique_ptr<DFlash2> dflash2_;
    bool dflash2_active_ = true;
    void prof_section(const char* label, const std::function<void()>& fn);
    bool prof_active_ = false;
    std::unordered_map<std::string, double> prof_ms_;
    struct GpuLinearContext {};

    void build_or_load_weights(const std::string& pack_cache_dir);
    void init_ple_ssd_mmap(const std::string& pack_bin_path, const std::string& manifest_path);
    void allocate_runtime_buffers();
    void build_hc_q8_weights();
    void build_draft_q8_weights();

    void exl3_linear(const Exl3Ref& r, const GpuBuffer* in_buf, uint32_t in_off, uint32_t in_stride,
                     GpuBuffer* out_buf, uint32_t out_off, uint32_t out_stride, uint32_t M,
                     bool barrier_after = true);
    bool exl3_linear_pair(const Exl3Ref& a, const Exl3Ref& b, const GpuBuffer* in_buf, uint32_t in_off,
                          uint32_t in_stride, GpuBuffer* out_a, uint32_t out_a_off, uint32_t out_a_stride,
                          GpuBuffer* out_b, uint32_t out_b_off, uint32_t out_b_stride, uint32_t M,
                          bool barrier_after = true);
    void dense_linear(const DenseRef& r, const GpuBuffer* in_buf, uint32_t in_off, uint32_t in_stride,
                      GpuBuffer* out_buf, uint32_t out_off, uint32_t out_stride, uint32_t M,
                      const GpuBuffer* weights = nullptr);
    void hc_mix(const HCRef& hc, uint32_t M);
    void hc_apply(const HCRef& hc, const GpuBuffer* sub_out, uint32_t sub_off, uint32_t M);
    void flush_hc_pending();
    bool hc_pending_ = false;
    const GpuBuffer* hc_pending_sub_out_ = nullptr;
    uint32_t hc_pending_sub_off_ = 0;
    uint32_t hc_pending_M_ = 0;
    void forward_block(uint32_t block_idx, uint32_t M);
    void forward_gdn(const BlockWeights& w, uint32_t gdn_slot, uint32_t M);
    void forward_attn(const BlockWeights& w, uint32_t attn_slot, uint32_t M);
    void forward_moe(const BlockWeights& w, uint32_t block_idx, uint32_t M);
    void gather_ple_embeddings(uint32_t M);
    void forward_ple(uint32_t M);

    // MTP helpers (has_mtp_)
    void restore_prefix_state(uint32_t i_accepted_rows);
    uint32_t round_pos_ = 0;
    std::vector<uint32_t> round_pooled_done_;
    void record_mtp_pass(uint32_t M, uint32_t mtp_past_len, bool compute_draft, uint32_t argmax_slot,
                         const GpuBuffer* th_buf = nullptr);
    bool save_hist_states_ = false;
    std::shared_ptr<GpuBuffer> gdn_hist_conv_slab_, gdn_hist_recur_slab_, ple_hist_slab_;
    // Runs MTP input combine + MTP block (+ optional mixer/lm_head/argmax on last row).
    // tok_ids size M; th_stack_flat size M*H*D; mtp_past_len is KV cache past length.
    int64_t mtp_run(const std::vector<int64_t>& tok_ids, const std::vector<float>& th_stack_flat,
                    uint32_t mtp_past_len, bool compute_draft, std::vector<float>* out_last_stack);
    int64_t mtp_pending_tok_ = -1;
    uint32_t draft_v_cols_ = 98304, draft_tail_start_ = 247936;
    std::shared_ptr<GpuBuffer> draft_logits_buf_;
    std::shared_ptr<GpuBuffer> draft_q8_buf_, draft_q8_scale_buf_;
    uint32_t draft_q8_cols_ = 0;
    bool draft_q8_ready_ = false;
    uint32_t mtp_kv_synced_pos_ = 0;

    std::vector<float> last_trunk_stacks_;
    uint32_t last_trunk_stack_base_ = 0;
    void compute_ngram_rows(const std::vector<int64_t>& ids_chunk, uint32_t past_len, uint32_t M,
                            std::vector<uint32_t>& rows_out);

    // Trunk block arrays
    struct GdnState {
        std::shared_ptr<GpuBuffer> conv_state;    // [8192*3] float
        std::shared_ptr<GpuBuffer> recur_state;   // [32*128*128] float
    };
    struct AttnState {
        std::shared_ptr<GpuBuffer> k_cache;        // [max_ctx * 2 * 256] float
        std::shared_ptr<GpuBuffer> v_cache;
        std::shared_ptr<GpuBuffer> k_cache_h;      // [max_ctx * 2 * 256] float16 for prefill
        std::shared_ptr<GpuBuffer> v_cache_h;
        std::shared_ptr<GpuBuffer> idx_raw_k;      // [max_ctx * 128] float
        std::shared_ptr<GpuBuffer> pooled_keys;    // [(max_ctx/4) * 128] float
        uint32_t pooled_done = 0;
        uint32_t kv_h16_done = 0;                  // positions [0, kv_h16_done) have valid FP16 K/V mirrors
    };
    struct PromptPage {
        std::shared_ptr<GpuBuffer> k_cache, v_cache, idx_raw_k, pooled_keys;
        uint32_t start = 0, count = 0, pooled_count = 0;
        uint64_t allocation_bytes = 0;
        bool populate = true;
    };
    struct PromptCacheState {
        std::vector<GdnState> gdn_states;
        std::vector<AttnState> attn_states;
        std::vector<std::shared_ptr<PromptPage>> pages;
        std::shared_ptr<GpuBuffer> ple_conv_state, logits;
        std::vector<int64_t> ids;
        std::vector<float> last_logits, last_trunk_stacks;
        uint32_t pos = 0, last_chunk_rows = 0, last_trunk_stack_base = 0, mtp_kv_synced_pos = 0;
        uint64_t last_used = 0;
        uint64_t attention_bytes = 0;
        bool valid = false, use_mtp = false;
    };
    std::vector<PromptCacheState> prompt_caches_;
    uint64_t prompt_cache_clock_ = 0;
    uint32_t last_prefix_reuse_ = 0;
    void save_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp);
    size_t restore_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp);
    bool live_prefix_match(const std::vector<int64_t>& prompt_ids, bool use_mtp) const;
    void transfer_prompt_cache_state(bool save, PromptCacheState& cache);
    void spill_prompt_cache(PromptCacheState& cache);
    size_t restore_disk_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp);
    void retire_prompt_cache(PromptCacheState& cache);
    std::unique_ptr<AsyncDiskWriter> disk_writer_;
    std::string prompt_disk_dir_;
    uint64_t prompt_disk_model_hash_ = 0;
    void convert_kv_h16_range(AttnState& st, uint32_t from_pos, uint32_t to_pos);
    void refresh_kv_h16_mirrors();
    void run_mtp_prefill(const std::vector<int64_t>& prompt_ids, bool host_logits = true);
    void record_logits_topk(const GpuBuffer& source, uint64_t source_byte_offset, uint32_t output_row, int k);
    bool live_session_ = false;
    bool live_use_mtp_ = false;

    std::unique_ptr<Tokenizer> tok_;
    std::string model_dir_;
    int max_ctx_ = 16384;
    int chunk_size_ = 256;
    uint32_t pos_ = 0;
    uint32_t chunk_past_len_ = 0;
    uint32_t last_chunk_rows_ = 0;

    // Weight buffers
    std::shared_ptr<GpuBuffer> exl3_trellis_buf_, exl3_suh_buf_, exl3_svh_buf_;
    std::array<std::shared_ptr<GpuBuffer>, 2> weff_w_buf_;
    std::shared_ptr<GpuBuffer> codebook_lut_buf_;
    std::shared_ptr<GpuBuffer> dense_w_buf_, vec_buf_, embed_bf16_buf_;
    std::shared_ptr<GpuBuffer> meta_u32_buf_, moe_suh_buf_, moe_svh_buf_;

    // PLE 14 buffers (only allocated in VRAM mode; default streams rows from SSD via read-only mmap)
    std::vector<std::shared_ptr<GpuBuffer>> ple_table_bufs_;
    bool ple_ssd_mode_ = false;
    bool ple_ssd_ready_ = false;
    std::unique_ptr<MappedFile> ple_pack_mmap_;
    std::array<uint64_t, 14> ple_chunk_file_off_{};
    std::vector<uint32_t> last_ngram_rows_;
    std::vector<float> ple_host_stage_;
    bool ple_host_gathered_ = false;
    bool last_logits_ready_ = false;
    bool gpu_argmax_ready_ = false;
    uint32_t ple_chunk_rows_ = 12500280;
    uint32_t ple_max_valid_row_ = 0;

    std::vector<Exl3Ref> exl3_refs;  // not used for lookup; stored inside layer structs below
    std::unordered_map<std::string, Exl3Ref> exl3_map_;
    std::unordered_map<std::string, DenseRef> dense_map_;
    std::unordered_map<std::string, uint32_t> vec_map_;

    std::vector<BlockWeights> blocks_;  // 40 trunk blocks (+ 1 at end if MTP present)
    HCRef final_mixer_, mtp_mixer_;
    Exl3Ref lm_head_;
    uint32_t mtp_norm_emb_w_off_ = 0, mtp_norm_hid_w_off_ = 0;
    DenseRef mtp_fc_emb_, mtp_fc_hid_;
    bool has_mtp_ = false;

    std::vector<MoELayerTables> moe_tables_;  // 40 trunk + index 40 for MTP block
    PleWeights ple_w_;
    bool has_ple_ = false;
    std::vector<int64_t> hist_tokens_;  // full processed token ids of current sequence (for PLE EOS logic)
    std::vector<int> gdn_slot_of_block_, attn_slot_of_block_;
    uint32_t ple_layer_before_block_ = 1;  // run PLE before block index 1
    std::shared_ptr<GpuBuffer> ple_conv_state_buf_, ngram_ids_buf_;

    std::vector<GdnState> gdn_states_;      // indexed by GDN sequence (30 entries)
    std::vector<AttnState> attn_states_;    // parallel to gdn/attn slot maps (11 if MTP present: index 10 = MTP)

    // Workspaces (sized for chunk_size_)
    std::shared_ptr<GpuBuffer> streams_buf_, gr_normed_buf_, gr_mixed_buf_, gr_post_buf_;
    std::shared_ptr<GpuBuffer> dm_buf_, t_buf_, wpre_buf_;
    std::shared_ptr<GpuBuffer> hc_fn_q8_buf_, hc_fn_scale_buf_, hc_up_q8_buf_, hc_up_scale_buf_;
    std::shared_ptr<GpuBuffer> xh_scratch_, zh_scratch_, xh_pair_buf_;
    std::shared_ptr<GpuBuffer> part_scratch_buf_, moe_part_buf_;
    std::shared_ptr<GpuBuffer> tok_ids_buf_;

    // GDN workspaces
    std::shared_ptr<GpuBuffer> qkv_buf_, z_buf_, a_in_buf_, b_in_buf_, ba_out_buf_;
    std::shared_ptr<GpuBuffer> gdn_core_buf_, gdn_normed_buf_, sub_out_buf_;

    // Attention workspaces
    std::shared_ptr<GpuBuffer> qg_buf_, k_in_buf_, v_in_buf_, q_out_buf_, attn_gate_buf_;
    std::shared_ptr<GpuBuffer> attn_o_buf_, idx_qk_buf_, idx_q_buf_, block_mask_buf_, score_scratch_buf_;
    std::shared_ptr<GpuBuffer> qsa_part_buf_, qsa_pf_count_buf_, qsa_pf_indices_buf_, qsa_pf_valid_buf_;
    uint32_t qsa_pf_index_stride_ = 0;

    // MoE workspaces
    std::shared_ptr<GpuBuffer> moe_sorted_buf_, moe_gdesc_buf_;
    std::shared_ptr<GpuBuffer> router_sel_buf_, router_w_buf_, router_logits_buf_, moe_xh_buf_, gate_out_buf_, up_out_buf_;
    std::shared_ptr<GpuBuffer> down_out_buf_, moe_out_buf_, sh_g_buf_, sh_u_buf_, sh_down_buf_, sh_logit_buf_;
    std::shared_ptr<GpuBuffer> x_fp16_buf_;
    std::shared_ptr<GpuBuffer> moe_gu_had_buf_, moe_gu_out_h_buf_, moe_down_h_buf_, moe_ord_buf_, moe_inv_buf_, moe_wgdesc_buf_;

    // PLE workspaces
    std::shared_ptr<GpuBuffer> ple_emb_buf_, ple_key_buf_, ple_key_n_buf_, ple_val_buf_, ple_q_n_buf_;
    std::shared_ptr<GpuBuffer> ple_gated_buf_, ple_nc_buf_;

    std::shared_ptr<GpuBuffer> logits_buf_, verify_logits_buf_, argmax_buf_, mixer_hidden_buf_;
    std::shared_ptr<GpuBuffer> logits_topk_ids_buf_, logits_topk_vals_buf_;
    std::shared_ptr<GpuBuffer> logits_topk_work_ids_buf_, logits_topk_work_vals_buf_;
    std::shared_ptr<GpuBuffer> dummy_buf_;
    std::shared_ptr<GpuBuffer> mtp_th_buf_, mtp_normed_h_buf_, mtp_h_out_buf_, mtp_emb_raw_buf_, mtp_emb_n_buf_, mtp_emb_out_buf_, mtp_stack_keep_buf_;

    std::vector<float> last_logits_;
    std::vector<int64_t> id_hist_;  // last (ngram_size - 1) token ids for PLE, size 2
};

} // namespace strixwin
