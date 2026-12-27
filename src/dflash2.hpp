#pragma once

#include "model.hpp"
#include <unordered_map>

namespace strixwin {

class DFlash2 {
public:
    explicit DFlash2(Model& model, const std::string& dir);
    void reset();
    void capture_tap(uint32_t block_idx, uint32_t M);
    std::vector<int64_t> speculative_round();

private:
    struct Layer {
        DenseRef q, k, v, o, gate, up, down, attention_projection, mlp_projection;
        uint32_t input_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0;
        uint32_t attention_base = 0, mlp_base = 0;
    };
    Model& m_;
    struct QWeight { uint32_t byte_offset = 0, scale_offset = 0; };
    std::unordered_map<uint32_t, QWeight> qweights_;
    bool draft_linear_mode_ = false;
    std::vector<Layer> layers_;
    DenseRef fc_, selector_projection_;
    uint32_t hidden_norm_ = 0, final_norm_ = 0;
    std::shared_ptr<GpuBuffer> weights_, vectors_, predecessor_, successor_;
    std::shared_ptr<GpuBuffer> q8_weights_, q8_scales_;
    std::shared_ptr<GpuBuffer> context_accum_, context_temp_, context_norm_, context_k_, context_v_;
    std::shared_ptr<GpuBuffer> kv_k_, kv_v_;
    std::shared_ptr<GpuBuffer> ids_, hidden_, residual_, normed_, conv_out_, coefficients_;
    std::shared_ptr<GpuBuffer> q_, k_, v_, attention_, attention_proj_, gate_, up_, mid_, down_;
    std::shared_ptr<GpuBuffer> selector_hidden_, anchor_, path_;
    uint32_t context_rows_ = 0;
    uint32_t context_global_start_ = 0;

    void linear(const DenseRef& ref, const GpuBuffer* input, uint32_t input_offset, uint32_t input_stride,
                GpuBuffer* output, uint32_t output_offset, uint32_t output_stride, uint32_t rows);
    void rmsnorm(const GpuBuffer* input, GpuBuffer* output, uint32_t norm_offset, uint32_t rows,
                 GpuBuffer* residual = nullptr, bool add_residual = false);
    void convolve(const GpuBuffer* input, GpuBuffer* output, const GpuBuffer* coefficients,
                  uint32_t base_offset, uint32_t side, uint32_t rows);
    void finalize_context();
    void record_draft_block(uint32_t past);
};

} // namespace strixwin
