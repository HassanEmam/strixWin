#include "dflash2.hpp"

#include "half.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strixwin {
namespace {
struct Push16 { uint32_t u[16] = {}; };
constexpr uint32_t D = 2048, KV = 256, BLOCK = 8, DRAFTS = 7, WINDOW = 2048;
uint32_t float_bits(float value) { uint32_t bits; std::memcpy(&bits, &value, 4); return bits; }
}

DFlash2::DFlash2(Model& model, const std::string& dir) : m_(model) {
    if (m_.cfg.hidden_size != int(D) || m_.cfg.vocab_size != 248320)
        throw std::runtime_error("DFlash2 checkpoint requires Qwen4 hidden=2048 vocab=248320");
    SafeTensorsDir tensors(dir);
    std::vector<float> weights, vectors;
    std::vector<uint8_t> qbytes;
    std::vector<float> qscales;
    auto add_linear = [&](const std::string& name, uint32_t K, uint32_t N) {
        const auto& view = tensors.get(name);
        if (view.shape != std::vector<int64_t>{int64_t(N), int64_t(K)})
            throw std::runtime_error("Unexpected DFlash2 tensor shape: " + name);
        auto source = view.to_f32();
        DenseRef ref{};
        ref.K = K; ref.N = N; ref.w_off = uint32_t(weights.size());
        weights.resize(weights.size() + size_t(K) * N);
        for (uint32_t k = 0; k < K; ++k)
            for (uint32_t n = 0; n < N; ++n)
                weights[ref.w_off + size_t(k) * N + n] = source[size_t(n) * K + k];
        QWeight qweight{uint32_t(qbytes.size()), uint32_t(qscales.size())};
        qbytes.resize(qbytes.size() + size_t(N) * K);
        qscales.resize(qscales.size() + N);
        for (uint32_t n = 0; n < N; ++n) {
            float amax = 1e-12f;
            for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::abs(source[size_t(n) * K + k]));
            const float scale = amax / 127.0f;
            qscales[qweight.scale_offset + n] = scale;
            for (uint32_t k = 0; k < K; ++k) {
                int q = int(std::lrint(source[size_t(n) * K + k] / scale));
                qbytes[qweight.byte_offset + size_t(n) * K + k] = uint8_t(int8_t(std::clamp(q, -127, 127)));
            }
        }
        qweights_[ref.w_off] = qweight;
        return ref;
    };
    auto add_vector = [&](const std::string& name) {
        auto values = tensors.get(name).to_f32();
        uint32_t offset = uint32_t(vectors.size());
        vectors.insert(vectors.end(), values.begin(), values.end());
        return offset;
    };
    fc_ = add_linear("fc.weight", 5 * D, D);
    hidden_norm_ = add_vector("hidden_norm.weight");
    final_norm_ = add_vector("norm.weight");
    selector_projection_ = add_linear("candidate_selector.hidden_projection.weight", D, 256);
    layers_.resize(5);
    for (uint32_t i = 0; i < 5; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        Layer& layer = layers_[i];
        layer.q = add_linear(p + "self_attn.q_proj.weight", D, D);
        layer.k = add_linear(p + "self_attn.k_proj.weight", D, KV);
        layer.v = add_linear(p + "self_attn.v_proj.weight", D, KV);
        layer.o = add_linear(p + "self_attn.o_proj.weight", D, D);
        layer.gate = add_linear(p + "mlp.gate_proj.weight", D, 6144);
        layer.up = add_linear(p + "mlp.up_proj.weight", D, 6144);
        layer.down = add_linear(p + "mlp.down_proj.weight", 6144, D);
        layer.attention_projection = add_linear(p + "attention_conv.kernel_projection.weight", D, 512);
        layer.mlp_projection = add_linear(p + "mlp_conv.kernel_projection.weight", D, 512);
        layer.input_norm = add_vector(p + "input_layernorm.weight");
        layer.post_norm = add_vector(p + "post_attention_layernorm.weight");
        layer.q_norm = add_vector(p + "self_attn.q_norm.weight");
        layer.k_norm = add_vector(p + "self_attn.k_norm.weight");
        layer.attention_base = add_vector(p + "attention_conv.base_kernel");
        layer.mlp_base = add_vector(p + "mlp_conv.base_kernel");
    }
    auto pred = tensors.get("candidate_selector.predecessor_codebook").to_f32();
    auto succ = tensors.get("candidate_selector.successor_codebook").to_f32();
    auto& ctx = m_.ctx_;
    weights_ = ctx.create_buffer(weights.size() * 4ull);
    vectors_ = ctx.create_buffer(vectors.size() * 4ull);
    predecessor_ = ctx.create_buffer(pred.size() * 4ull);
    successor_ = ctx.create_buffer(succ.size() * 4ull);
    q8_weights_ = ctx.create_buffer(qbytes.size());
    q8_scales_ = ctx.create_buffer(qscales.size() * 4ull);
    ctx.upload(*weights_, weights.data(), weights.size() * 4ull);
    ctx.upload(*vectors_, vectors.data(), vectors.size() * 4ull);
    ctx.upload(*predecessor_, pred.data(), pred.size() * 4ull);
    ctx.upload(*successor_, succ.data(), succ.size() * 4ull);
    ctx.upload(*q8_weights_, qbytes.data(), qbytes.size());
    ctx.upload(*q8_scales_, qscales.data(), qscales.size() * 4ull);
    pred.clear(); pred.shrink_to_fit(); succ.clear(); succ.shrink_to_fit();
    weights.clear(); weights.shrink_to_fit(); vectors.clear(); vectors.shrink_to_fit();
    qbytes.clear(); qbytes.shrink_to_fit(); qscales.clear(); qscales.shrink_to_fit();

    context_accum_ = ctx.create_buffer(size_t(WINDOW) * D * 4);
    context_temp_ = ctx.create_buffer(size_t(WINDOW) * D * 4);
    context_norm_ = ctx.create_buffer(size_t(WINDOW) * D * 4);
    context_k_ = ctx.create_buffer(size_t(WINDOW) * KV * 4);
    context_v_ = ctx.create_buffer(size_t(WINDOW) * KV * 4);
    kv_k_ = ctx.create_buffer(size_t(5) * WINDOW * KV * 4);
    kv_v_ = ctx.create_buffer(size_t(5) * WINDOW * KV * 4);
    ids_ = ctx.create_buffer(BLOCK * 4);
    anchor_ = ctx.create_buffer(4);
    path_ = ctx.create_buffer(DRAFTS * 4);
    hidden_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    residual_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    normed_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    conv_out_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    coefficients_ = ctx.create_buffer(size_t(BLOCK) * 512 * 4);
    q_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    k_ = ctx.create_buffer(size_t(BLOCK) * KV * 4);
    v_ = ctx.create_buffer(size_t(BLOCK) * KV * 4);
    attention_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    attention_proj_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    gate_ = ctx.create_buffer(size_t(BLOCK) * 6144 * 4);
    up_ = ctx.create_buffer(size_t(BLOCK) * 6144 * 4);
    mid_ = ctx.create_buffer(size_t(BLOCK) * 6144 * 4);
    down_ = ctx.create_buffer(size_t(BLOCK) * D * 4);
    selector_hidden_ = ctx.create_buffer(size_t(DRAFTS) * 256 * 4);
    reset();
    std::printf("[strixwin] DFlash2 native drafter loaded: 5 layers, block 8, window 2048\n");
}

void DFlash2::reset() {
    context_rows_ = 0;
    context_global_start_ = 0;
}

void DFlash2::linear(const DenseRef& ref, const GpuBuffer* input, uint32_t input_offset, uint32_t input_stride,
                     GpuBuffer* output, uint32_t output_offset, uint32_t output_stride, uint32_t rows) {
    auto q = qweights_.find(ref.w_off);
    if (draft_linear_mode_ && rows <= 8 && q != qweights_.end() && !std::getenv("STRIXWIN_DFLASH_FP32")) {
        Push16 p{};
        p.u[0] = rows; p.u[1] = ref.K; p.u[2] = ref.N; p.u[3] = q->second.byte_offset;
        p.u[4] = q->second.scale_offset; p.u[5] = input_offset; p.u[6] = input_stride;
        p.u[7] = output_offset; p.u[8] = output_stride;
        m_.ctx_.record_dispatch("df_q8_gemm", p.u, sizeof(p.u), ref.N, 1, 1,
                                {{input, 0}, {q8_weights_.get(), 0}, {q8_scales_.get(), 0}, {output, 0}});
        return;
    }
    m_.dense_linear(ref, input, input_offset, input_stride, output, output_offset, output_stride, rows, weights_.get());
}

void DFlash2::rmsnorm(const GpuBuffer* input, GpuBuffer* output, uint32_t norm_offset, uint32_t rows,
                      GpuBuffer* residual, bool add_residual) {
    Push16 p{};
    p.u[0] = D; p.u[1] = norm_offset; p.u[2] = add_residual ? 1u : 0u;
    p.u[3] = float_bits(1e-6f);
    m_.ctx_.record_dispatch("df_rmsnorm", p.u, sizeof(p.u), rows, 1, 1,
                            {{input, 0}, {output, 0}, {vectors_.get(), 0},
                             {residual ? residual : m_.dummy_buf_.get(), 0}});
}

void DFlash2::convolve(const GpuBuffer* input, GpuBuffer* output, const GpuBuffer* coeff,
                       uint32_t base_offset, uint32_t side, uint32_t rows) {
    Push16 p{};
    p.u[0] = rows; p.u[1] = D; p.u[2] = base_offset; p.u[3] = side;
    m_.ctx_.record_dispatch("df_conv", p.u, sizeof(p.u), (rows * D + 255u) / 256u, 1, 1,
                            {{input, 0}, {output, 0}, {coeff, 0}, {vectors_.get(), 0}});
}

void DFlash2::capture_tap(uint32_t block_idx, uint32_t M) {
    uint32_t tap = 0;
    switch (block_idx) {
        case 20: tap = 0; break;
        case 24: tap = 1; break;
        case 28: tap = 2; break;
        case 32: tap = 3; break;
        case 36: tap = 4; break;
        default: return;
    }
    const uint32_t rows = std::min(M, WINDOW);
    const uint32_t row_start = M - rows;
    context_rows_ = rows;
    context_global_start_ = m_.chunk_past_len_ + row_start;
    DenseRef part = fc_;
    part.K = D; part.N = D; part.w_off = fc_.w_off + tap * D * D;
    GpuBuffer* output = tap == 0 ? context_accum_.get() : context_temp_.get();
    linear(part, m_.gr_mixed_buf_.get(), row_start * D, D, output, 0, D, rows);
    if (tap != 0) {
        Push16 add{};
        add.u[0] = rows * D;
        m_.ctx_.record_dispatch("df_add", add.u, sizeof(add.u), (add.u[0] + 255u) / 256u, 1, 1,
                                {{context_accum_.get(), 0}, {context_temp_.get(), 0}});
    }
    if (tap == 4) finalize_context();
}

void DFlash2::finalize_context() {
    const uint32_t rows = context_rows_;
    rmsnorm(context_accum_.get(), context_norm_.get(), hidden_norm_, rows);
    for (uint32_t i = 0; i < 5; ++i) {
        const Layer& layer = layers_[i];
        linear(layer.k, context_norm_.get(), 0, D, context_k_.get(), 0, KV, rows);
        linear(layer.v, context_norm_.get(), 0, D, context_v_.get(), 0, KV, rows);
        Push16 p{};
        p.u[0] = i; p.u[1] = context_global_start_; p.u[2] = WINDOW; p.u[3] = layer.k_norm;
        p.u[4] = float_bits(1e-6f);
        m_.ctx_.record_dispatch("df_context_kv", p.u, sizeof(p.u), rows, 2, 1,
                                {{context_k_.get(), 0}, {context_v_.get(), 0}, {kv_k_.get(), 0},
                                 {kv_v_.get(), 0}, {vectors_.get(), 0}});
    }
}

void DFlash2::record_draft_block(uint32_t past) {
    draft_linear_mode_ = true;
    auto& ctx = m_.ctx_;
    Push16 em{};
    em.u[0] = D; em.u[1] = BLOCK; em.u[2] = 1;
    ctx.record_dispatch("embed_expand", em.u, sizeof(em.u), BLOCK, 1, 1,
                        {{m_.embed_bf16_buf_.get(), 0}, {ids_.get(), 0}, {hidden_.get(), 0}, {m_.dummy_buf_.get(), 0}});
    Push16 copy{};
    copy.u[0] = BLOCK * D;
    ctx.record_dispatch("gpu_copy", copy.u, sizeof(copy.u), (BLOCK * D + 255u) / 256u, 1, 1,
                        {{hidden_.get(), 0}, {residual_.get(), 0}});
    for (uint32_t i = 0; i < 5; ++i) {
        const Layer& layer = layers_[i];
        rmsnorm(hidden_.get(), normed_.get(), layer.input_norm, BLOCK, residual_.get(), i != 0);
        linear(layer.attention_projection, normed_.get(), 0, D, coefficients_.get(), 0, 512, BLOCK);
        convolve(normed_.get(), conv_out_.get(), coefficients_.get(), layer.attention_base, 0, BLOCK);
        linear(layer.q, conv_out_.get(), 0, D, q_.get(), 0, D, BLOCK);
        linear(layer.k, conv_out_.get(), 0, D, k_.get(), 0, KV, BLOCK);
        linear(layer.v, conv_out_.get(), 0, D, v_.get(), 0, KV, BLOCK);
        Push16 rope{};
        rope.u[0] = past; rope.u[1] = i; rope.u[2] = layer.q_norm; rope.u[3] = layer.k_norm;
        rope.u[4] = float_bits(1e-6f);
        ctx.record_dispatch("df_qk_rope", rope.u, sizeof(rope.u), BLOCK, 18, 1,
                            {{q_.get(), 0}, {k_.get(), 0}, {v_.get(), 0}, {q_.get(), 0},
                             {kv_k_.get(), 0}, {kv_v_.get(), 0}, {vectors_.get(), 0}});
        Push16 attn{};
        attn.u[0] = past; attn.u[1] = i;
        ctx.record_dispatch("df_attention", attn.u, sizeof(attn.u), BLOCK, 16, 1,
                            {{q_.get(), 0}, {kv_k_.get(), 0}, {kv_v_.get(), 0}, {attention_.get(), 0}});
        linear(layer.o, attention_.get(), 0, D, attention_proj_.get(), 0, D, BLOCK);
        convolve(attention_proj_.get(), down_.get(), coefficients_.get(), layer.attention_base, 1, BLOCK);
        rmsnorm(down_.get(), normed_.get(), layer.post_norm, BLOCK, residual_.get(), true);
        linear(layer.mlp_projection, normed_.get(), 0, D, coefficients_.get(), 0, 512, BLOCK);
        convolve(normed_.get(), conv_out_.get(), coefficients_.get(), layer.mlp_base, 0, BLOCK);
        linear(layer.gate, conv_out_.get(), 0, D, gate_.get(), 0, 6144, BLOCK);
        linear(layer.up, conv_out_.get(), 0, D, up_.get(), 0, 6144, BLOCK);
        Push16 act{};
        act.u[0] = BLOCK * 6144;
        ctx.record_dispatch("df_silu", act.u, sizeof(act.u), (act.u[0] + 255u) / 256u, 1, 1,
                            {{gate_.get(), 0}, {up_.get(), 0}, {mid_.get(), 0}});
        linear(layer.down, mid_.get(), 0, 6144, hidden_.get(), 0, D, BLOCK);
        convolve(hidden_.get(), down_.get(), coefficients_.get(), layer.mlp_base, 1, BLOCK);
        copy.u[0] = BLOCK * D;
        ctx.record_dispatch("gpu_copy", copy.u, sizeof(copy.u), (BLOCK * D + 255u) / 256u, 1, 1,
                            {{down_.get(), 0}, {hidden_.get(), 0}});
    }
    rmsnorm(hidden_.get(), normed_.get(), final_norm_, BLOCK, residual_.get(), true);
    copy.u[0] = BLOCK * D;
    ctx.record_dispatch("gpu_copy", copy.u, sizeof(copy.u), (BLOCK * D + 255u) / 256u, 1, 1,
                        {{normed_.get(), 0}, {hidden_.get(), 0}});
    draft_linear_mode_ = false;
}

std::vector<int64_t> DFlash2::speculative_round() {
    if (m_.pos_ == 0 || m_.mtp_pending_tok_ < 0) return {};
    const uint32_t N = m_.pos_;
    const auto profile_start = std::chrono::steady_clock::now();
    const int64_t pending = m_.mtp_pending_tok_;
    uint32_t ids[BLOCK];
    ids[0] = uint32_t(pending);
    for (uint32_t i = 1; i < BLOCK; ++i) ids[i] = 248077;
    m_.ctx_.upload(*ids_, ids, sizeof(ids));
    m_.ctx_.upload(*anchor_, &ids[0], 4);
    m_.round_pos_ = N;
    m_.round_pooled_done_.clear();
    for (const auto& state : m_.attn_states_) m_.round_pooled_done_.push_back(state.pooled_done);
    m_.ctx_.begin_commands();
    record_draft_block(N);
    m_.exl3_linear(m_.lm_head_, hidden_.get(), D, D, m_.verify_logits_buf_.get(), 0,
                   uint32_t(m_.cfg.vocab_size), DRAFTS);
    for (uint32_t row = 0; row < DRAFTS; ++row)
        m_.record_logits_topk(*m_.verify_logits_buf_, size_t(row) * m_.cfg.vocab_size * 4, row, 16);
    linear(selector_projection_, hidden_.get(), D, D, selector_hidden_.get(), 0, 256, DRAFTS);
    Push16 selector{};
    m_.ctx_.record_dispatch("df_selector", selector.u, sizeof(selector.u), 1, 1, 1,
                            {{predecessor_.get(), 0}, {successor_.get(), 0}, {m_.logits_topk_ids_buf_.get(), 0},
                             {m_.logits_topk_vals_buf_.get(), 0}, {selector_hidden_.get(), 0}, {anchor_.get(), 0},
                             {path_.get(), 0}});
    m_.ctx_.submit_and_wait();
    std::vector<uint32_t> path(DRAFTS);
    m_.ctx_.download(*path_, path.data(), path.size() * 4);
    std::vector<int64_t> drafts(DRAFTS);
    for (uint32_t i = 0; i < DRAFTS; ++i) drafts[i] = path[i];
    const auto profile_draft_end = std::chrono::steady_clock::now();
    const double draft_gpu_ms = m_.ctx_.last_gpu_submit_ms;
    double verify_gpu_ms = 0.0;

    std::vector<uint32_t> predictions(DRAFTS);
    std::vector<int64_t> emitted;
    size_t accepted = 0;
    bool rejected = false;
    while (accepted < DRAFTS) {
        const uint32_t rows = uint32_t(std::min<size_t>(3, DRAFTS - accepted));
        std::vector<int64_t> verify(rows);
        for (uint32_t j = 0; j < rows; ++j) {
            const size_t index = accepted + j;
            verify[j] = index == 0 ? pending : drafts[index - 1];
        }
        m_.round_pos_ = m_.pos_;
        m_.round_pooled_done_.clear();
        for (const auto& state : m_.attn_states_) m_.round_pooled_done_.push_back(state.pooled_done);
        m_.forward_chunk_all_logits(verify, false);
        verify_gpu_ms += m_.ctx_.last_gpu_submit_ms;
        m_.ctx_.download(*m_.argmax_buf_, predictions.data() + accepted, rows * 4);
        size_t local_bad = rows;
        for (uint32_t j = 0; j < rows; ++j) {
            if (drafts[accepted + j] != int64_t(predictions[accepted + j])) { local_bad = j; break; }
        }
        if (local_bad != rows) {
            emitted.insert(emitted.end(), drafts.begin() + std::ptrdiff_t(accepted),
                           drafts.begin() + std::ptrdiff_t(accepted + local_bad));
            emitted.push_back(predictions[accepted + local_bad]);
            m_.restore_prefix_state(uint32_t(local_bad + 1));
            m_.hist_tokens_.resize(m_.round_pos_);
            for (uint32_t j = 0; j <= local_bad; ++j) m_.hist_tokens_.push_back(verify[j]);
            m_.mtp_pending_tok_ = emitted.back();
            accepted += local_bad;
            rejected = true;
            break;
        }
        emitted.insert(emitted.end(), drafts.begin() + std::ptrdiff_t(accepted),
                       drafts.begin() + std::ptrdiff_t(accepted + rows));
        accepted += rows;
    }
    if (!rejected) m_.mtp_pending_tok_ = drafts.back();
    ++m_.mtp_stats.rounds;
    m_.mtp_stats.draft_proposed += DRAFTS;
    m_.mtp_stats.draft_accepted += long long(accepted);
    m_.mtp_stats.tokens_emitted += long long(emitted.size());
    if (std::getenv("STRIXWIN_DFLASH_PROF")) {
        const auto now = std::chrono::steady_clock::now();
        const double draft_ms = std::chrono::duration<double, std::milli>(profile_draft_end - profile_start).count();
        const double verify_ms = std::chrono::duration<double, std::milli>(now - profile_draft_end).count();
        std::printf("[dflash-prof] accepted=%zu draft=%.2fms (gpu=%.2f) verify=%.2fms (gpu=%.2f)\n",
                    accepted, draft_ms, draft_gpu_ms, verify_ms, verify_gpu_ms);
    }
    return emitted;
}


} // namespace strixwin
