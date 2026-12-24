#include "exl3.hpp"
#include "half.hpp"
#include "safetensors.hpp"
#include "vk_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

using namespace strixwin;

namespace {

struct Push { uint32_t u[16]; };

std::vector<float> cpu_exl3_forward(const Exl3Matrix& m, const std::vector<float>& x_rows, int M) {
    int K = m.in_features, N = m.out_features;
    std::vector<float> wc = exl3_decode_wcode(m);
    std::vector<float> xh(size_t(M) * K), yh(size_t(M) * N), out(size_t(M) * N);
    for (int r = 0; r < M; ++r) {
        for (int kb = 0; kb < K; kb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = x_rows[size_t(r) * K + kb + i] * m.suh[kb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) xh[size_t(r) * K + kb + i] = outb[i];
        }
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += xh[size_t(r) * K + k] * wc[size_t(k) * N + n];
            yh[size_t(r) * N + n] = sum;
        }
        for (int nb = 0; nb < N; nb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = yh[size_t(r) * N + nb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) out[size_t(r) * N + nb + i] = outb[i] * m.svh[nb + i];
        }
    }
    return out;
}

void test_matrix_gpu(VkContext& ctx, const Exl3Matrix& m, int M, const std::string& label) {
    int K = m.in_features, N = m.out_features;
    std::vector<float> x(size_t(M) * K), suh_f32(m.suh), svh_f32(m.svh);
    std::mt19937 rng(uint32_t(K * 31 + N));
    for (float& v : x) v = float(int(rng() % 2000) - 1000) / 1000.0f;

    // suh/svh from load_exl3_matrix were already converted to f32 vectors.
    auto b_trellis = ctx.create_buffer(m.trellis.size() * 2);
    auto b_suh = ctx.create_buffer(suh_f32.size() * 4);
    auto b_svh = ctx.create_buffer(svh_f32.size() * 4);
    auto b_x = ctx.create_buffer(x.size() * 4);
    auto b_xh = ctx.create_buffer(x.size() * 4);
    auto b_zh = ctx.create_buffer(size_t(M) * N * 4);
    auto b_y = ctx.create_buffer(size_t(M) * N * 4);
    std::vector<float> lut_vals(65536);
    for (int w = 0; w < 65536; ++w) lut_vals[w] = exl3_decode_codebook(m.cb, uint16_t(w));
    auto b_lut = ctx.create_buffer(lut_vals.size() * 4);

    ctx.upload(*b_lut, lut_vals.data(), lut_vals.size() * 4);
    ctx.upload(*b_trellis, m.trellis.data(), m.trellis.size() * 2);
    ctx.upload(*b_suh, suh_f32.data(), suh_f32.size() * 4);
    ctx.upload(*b_svh, svh_f32.data(), svh_f32.size() * 4);
    ctx.upload(*b_x, x.data(), x.size() * 4);

    // had_in
    Push hi{};
    hi.u[0] = uint32_t(K); hi.u[1] = uint32_t(M); hi.u[2] = 0; hi.u[3] = 0;
    hi.u[4] = 0; hi.u[5] = uint32_t(K); hi.u[6] = uint32_t(K);
    ctx.run_simple("had_in", hi.u, sizeof(hi.u), uint32_t(K / 128), uint32_t(M), 1,
                   {{b_x.get(), 0}, {b_suh.get(), 0}, {b_xh.get(), 0}});

    // gemm
    Push gm{};
    gm.u[0] = uint32_t(M); gm.u[1] = uint32_t(K); gm.u[2] = uint32_t(N);
    gm.u[3] = uint32_t(m.bits); gm.u[4] = uint32_t(m.cb);
    gm.u[5] = 0; gm.u[6] = 0; gm.u[7] = 0; gm.u[8] = uint32_t(N); gm.u[9] = uint32_t(N / 16);
    ctx.run_simple("exl3_gemm", gm.u, sizeof(gm.u), uint32_t((N + 127) / 128), uint32_t((M + 15) / 16), 1,
                   {{b_trellis.get(), 0}, {b_xh.get(), 0}, {b_zh.get(), 0}, {b_lut.get(), 0}});

    // had_out
    Push ho{};
    ho.u[0] = uint32_t(N); ho.u[1] = uint32_t(M); ho.u[2] = 0; ho.u[3] = 0;
    ho.u[4] = 0; ho.u[5] = uint32_t(N); ho.u[6] = uint32_t(N);
    ctx.run_simple("had_out", ho.u, sizeof(ho.u), uint32_t(N / 128), uint32_t(M), 1,
                   {{b_zh.get(), 0}, {b_svh.get(), 0}, {b_y.get(), 0}});

    // Stage-by-stage diagnostics
    std::vector<float> gpu_xh(size_t(M) * K), gpu_zh(size_t(M) * N);
    ctx.download(*b_xh, gpu_xh.data(), gpu_xh.size() * 4);
    ctx.download(*b_zh, gpu_zh.data(), gpu_zh.size() * 4);
    std::vector<float> wc_dbg = exl3_decode_wcode(m);
    std::vector<float> xh_cpu(size_t(M) * K), zh_cpu(size_t(M) * N);
    for (int r = 0; r < M; ++r) {
        for (int kb = 0; kb < K; kb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = x[size_t(r) * K + kb + i] * m.suh[kb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) xh_cpu[size_t(r) * K + kb + i] = outb[i];
        }
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(xh_cpu[size_t(r) * K + k]) * double(wc_dbg[size_t(k) * N + n]);
            zh_cpu[size_t(r) * N + n] = float(s);
        }
    }
    double xh_err = 0, xh_norm = 0, zh_err = 0, zh_norm = 0;
    for (size_t i = 0; i < gpu_xh.size(); ++i) { xh_err = std::max(xh_err, std::abs(double(gpu_xh[i]) - xh_cpu[i])); xh_norm = std::max(xh_norm, std::abs(double(xh_cpu[i]))); }
    for (size_t i = 0; i < gpu_zh.size(); ++i) { zh_err = std::max(zh_err, std::abs(double(gpu_zh[i]) - zh_cpu[i])); zh_norm = std::max(zh_norm, std::abs(double(zh_cpu[i]))); }
    std::cout << "  diag xh max_err=" << xh_err << "/" << xh_norm << " zh max_err=" << zh_err << "/" << zh_norm << "\n";

    std::vector<float> gpu_out(size_t(M) * N);
    ctx.download(*b_y, gpu_out.data(), gpu_out.size() * 4);
    std::vector<float> cpu_out = cpu_exl3_forward(m, x, M);

    double max_rel = 0.0, sum_abs = 0.0, sum_ref = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        double d = std::abs(double(gpu_out[i]) - double(cpu_out[i]));
        double r = std::max(std::abs(double(cpu_out[i])), 1.0);
        max_rel = std::max(max_rel, d / r);
        sum_abs += d;
        sum_ref += std::abs(double(cpu_out[i]));
        sum_sq_err += d * d;
        sum_sq_ref += double(cpu_out[i]) * double(cpu_out[i]);
    }
    double rel_l2 = sum_abs / std::max(1e-12, sum_ref);
    double l2_norm_rel = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    std::cout << "[" << label << "] M=" << M << " K=" << K << " N=" << N << " bits=" << m.bits
              << " cb=" << m.cb << " max_rel=" << max_rel << " L2_rel=" << l2_norm_rel << " mean_rel=" << rel_l2 << "\n";
    if (l2_norm_rel > 1e-4 || max_rel > 2e-3) throw std::runtime_error("GPU EXL3 output mismatch vs CPU on " + label);
} // namespace

void test_tr_fast_one(VkContext& ctx, const Exl3Matrix& m, const std::string& tag) {
    int K = m.in_features, N = m.out_features;
    std::vector<float> suh(m.suh), svh(m.svh), lut(65536);
    for (int w = 0; w < 65536; ++w) lut[w] = exl3_decode_codebook(m.cb, uint16_t(w));
    std::mt19937 rng(777 + K);
    std::vector<uint32_t> tr_u32(m.trellis.size() / 2);
    std::memcpy(tr_u32.data(), m.trellis.data(), m.trellis.size() * 2);
    auto b_tr = ctx.create_buffer(tr_u32.size() * 4);
    auto b_suh = ctx.create_buffer(K * 4);
    auto b_svh = ctx.create_buffer(N * 4);
    auto b_x = ctx.create_buffer(8 * K * 4);
    auto b_xh = ctx.create_buffer(8 * K * 4);
    auto b_part = ctx.create_buffer(64ull * 1024 * 1024);
    auto b_out = ctx.create_buffer(8 * N * 4);
    auto b_lut = ctx.create_buffer(lut.size() * 4);
    ctx.upload(*b_tr, tr_u32.data(), tr_u32.size() * 4);
    ctx.upload(*b_suh, suh.data(), suh.size() * 4);
    ctx.upload(*b_svh, svh.data(), svh.size() * 4);
    ctx.upload(*b_lut, lut.data(), lut.size() * 4);

    for (int M : {1, 4, 7}) {
        std::vector<float> x(size_t(M) * K);
        for (auto& v : x) v = float(int(rng() % 2000) - 1000) / 1000.0f;
        ctx.upload(*b_x, x.data(), x.size() * 4);
        std::vector<float> ref = cpu_exl3_forward(m, x, M);
        for (uint32_t ks : {4u, 16u}) {
            Push hi{}; hi.u[0] = K; hi.u[1] = M; hi.u[5] = K; hi.u[6] = K;
            ctx.run_simple("had_in", hi.u, sizeof(hi.u), K / 128, M, 1,
                           {{b_x.get(), 0}, {b_suh.get(), 0}, {b_xh.get(), 0}});
            Push rg{}; rg.u[0] = M; rg.u[1] = K; rg.u[2] = N; rg.u[3] = m.bits; rg.u[4] = ks;
            rg.u[9] = N / 16u; rg.u[10] = K; rg.u[11] = uint32_t(m.cb == 1 ? 1 : 0);
            ctx.run_simple("exl3_gemv_fast", rg.u, sizeof(rg.u), (N + 63) / 64, ks, 1,
                           {{b_tr.get(), 0}, {b_xh.get(), 0}, {b_part.get(), 0}, {b_lut.get(), 0}});
            Push so{}; so.u[0] = N; so.u[1] = M; so.u[5] = N; so.u[6] = ks; so.u[7] = N;
            ctx.run_simple("exl3_sum_had_out", so.u, sizeof(so.u), N / 128, M, 1,
                           {{b_part.get(), 0}, {b_svh.get(), 0}, {b_out.get(), 0}});
            std::vector<float> got(size_t(M) * N);
            ctx.download(*b_out, got.data(), got.size() * 4);
            double se = 0, sr = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                double d = got[i] - ref[i]; se += d * d; sr += double(ref[i]) * ref[i];
            }
            double l2 = std::sqrt(se / std::max(1e-12, sr));
            std::cout << "TRFAST TEST " << tag << " M=" << M << " ks=" << ks << " L2=" << l2 << "\n";
            if (l2 > 1e-4) throw std::runtime_error("exl3_gemv_fast mismatch on " + tag);
        }
    }
}

void test_moe_fast_gpu(VkContext& ctx, int cb_mode) {
    const int R = 8, K = 2048, N = 512;
    std::vector<int> exp_bits = {3, 4, 3, 4};
    std::vector<Exl3Matrix> mats(4);
    std::vector<uint32_t> offs(256, 0), bits_t(256, 0);
    std::vector<float> suh_slab(4 * K), svh_slab(4 * N);
    uint32_t cur_u32 = 0;
    std::vector<uint32_t> slab_u32;
    std::mt19937 rng(1234 + cb_mode);
    for (int e = 0; e < 4; ++e) {
        Exl3Matrix m;
        m.in_features = K; m.out_features = N; m.bits = exp_bits[e]; m.cb = cb_mode;
        size_t n_u16 = size_t(K / 16) * (N / 16) * (16 * m.bits);
        m.trellis.resize(n_u16);
        for (auto& w : m.trellis) w = uint16_t(rng());
        m.suh.resize(K); m.svh.resize(N);
        for (int i = 0; i < K; ++i) { m.suh[i] = 0.5f + float(rng() % 1000) / 1000.0f; suh_slab[e * K + i] = m.suh[i]; }
        for (int i = 0; i < N; ++i) { m.svh[i] = 0.5f + float(rng() % 1000) / 1000.0f; svh_slab[e * N + i] = m.svh[i]; }
        cur_u32 = (cur_u32 + 63u) & ~63u;
        if (slab_u32.size() < cur_u32) slab_u32.resize(cur_u32, 0u);
        size_t words = m.trellis.size() / 2;
        slab_u32.resize(cur_u32 + words);
        std::memcpy(slab_u32.data() + cur_u32, m.trellis.data(), words * 4);
        offs[e] = cur_u32; bits_t[e] = uint32_t(m.bits);
        cur_u32 += uint32_t(words);
        mats[e] = std::move(m);
    }
    std::vector<uint32_t> sel = {3, 0, 2, 1, 3, 3, 0, 2};
    std::vector<float> x(size_t(R) * K);
    for (auto& v : x) v = float(int(rng() % 2000) - 1000) / 1000.0f;

    auto b_slab = ctx.create_buffer(slab_u32.size() * 4);
    auto b_meta = ctx.create_buffer(4096);
    auto b_x = ctx.create_buffer(x.size() * 4);
    auto b_suh = ctx.create_buffer(suh_slab.size() * 4);
    auto b_svh = ctx.create_buffer(svh_slab.size() * 4);
    auto b_sel = ctx.create_buffer(sel.size() * 4);
    auto b_xh = ctx.create_buffer(size_t(R) * K * 4);
    auto b_part = ctx.create_buffer(32ull * 1024 * 1024);
    auto b_out = ctx.create_buffer(size_t(R) * N * 4);
    auto b_lut = ctx.create_buffer(65536 * 4);

    std::vector<float> lut(65536);
    for (int w = 0; w < 65536; ++w) lut[w] = exl3_decode_codebook(cb_mode, uint16_t(w));

    ctx.upload(*b_slab, slab_u32.data(), slab_u32.size() * 4);
    ctx.upload(*b_meta, offs.data(), offs.size() * 4, 0);
    ctx.upload(*b_meta, bits_t.data(), bits_t.size() * 4, 1024);
    ctx.upload(*b_x, x.data(), x.size() * 4);
    ctx.upload(*b_suh, suh_slab.data(), suh_slab.size() * 4);
    ctx.upload(*b_svh, svh_slab.data(), svh_slab.size() * 4);
    ctx.upload(*b_sel, sel.data(), sel.size() * 4);
    ctx.upload(*b_lut, lut.data(), lut.size() * 4);

    for (uint32_t ks : {1u, 3u, 8u, 16u}) {
        Push h{};
        h.u[0] = K; h.u[1] = R; h.u[2] = 0; h.u[3] = 0; h.u[4] = 0; h.u[5] = K; h.u[6] = K; h.u[7] = 1; h.u[8] = 8;
        ctx.run_simple("moe_had_in", h.u, sizeof(h.u), K / 128, R, 1,
                       {{b_x.get(), 0}, {b_suh.get(), 0}, {b_xh.get(), 0}, {b_sel.get(), 0}});
        Push mg{};
        mg.u[0] = R; mg.u[1] = K; mg.u[2] = N; mg.u[5] = 0; mg.u[7] = ks; mg.u[10] = K; mg.u[11] = uint32_t(cb_mode == 1 ? 1 : 0);
        ctx.run_simple("moe_expert_gemv_fast", mg.u, sizeof(mg.u), N / 64, R, ks,
                       {{b_slab.get(), 0}, {b_meta.get(), 0}, {b_meta.get(), 1024}, {b_xh.get(), 0},
                        {b_sel.get(), 0}, {b_svh.get(), 0}, {b_part.get(), 0}, {b_lut.get(), 0}});
        Push so{};
        so.u[0] = R; so.u[1] = N; so.u[2] = ks; so.u[3] = 0; so.u[4] = N; so.u[5] = 0; so.u[6] = N;
        ctx.run_simple("moe_sum_had_out", so.u, sizeof(so.u), N / 128, R, 1,
                       {{b_part.get(), 0}, {b_sel.get(), 0}, {b_svh.get(), 0}, {b_out.get(), 0}});

        std::vector<float> got(size_t(R) * N);
        ctx.download(*b_out, got.data(), got.size() * 4);
        double max_rel = 0.0, worst_l2 = 0.0;
        for (int r = 0; r < R; ++r) {
            int e = int(sel[r]);
            std::vector<float> xr(x.begin() + size_t(r) * K, x.begin() + size_t(r + 1) * K);
            std::vector<float> ref = cpu_exl3_forward(mats[e], xr, 1);
            double se = 0, sr = 0, mr = 0;
            for (int n = 0; n < N; ++n) {
                double d = std::abs(double(got[r * N + n]) - double(ref[n]));
                se += d * d; sr += double(ref[n]) * double(ref[n]);
                mr = std::max(mr, d / std::max(1.0, std::abs(double(ref[n]))));
            }
            max_rel = std::max(max_rel, mr);
            worst_l2 = std::max(worst_l2, std::sqrt(se / std::max(1e-12, sr)));
        }
        std::cout << "MOE FAST cb=" << cb_mode << " ks=" << ks << " max_rel=" << max_rel << " worst_L2=" << worst_l2 << "\n";
        if (worst_l2 > 1e-4 || max_rel > 2e-3) throw std::runtime_error("moe_expert_gemv_fast mismatch");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = argc > 1 ? argv[1]
        : "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    try {
        VkContext ctx;
        ctx.init(std::getenv("STRIXWIN_VALIDATION") != nullptr, -1);

        // Exhaustive codebook check on GPU vs CPU
        for (int cb : {0, 1, 2}) {
            auto b_lut = ctx.create_buffer(65536 * 4);
            Push dp{}; dp.u[0] = uint32_t(cb);
            ctx.run_simple("test_decode", dp.u, sizeof(dp.u), 256, 1, 1, {{b_lut.get(), 0}});
            std::vector<uint32_t> gpu_bits(65536);
            ctx.download(*b_lut, gpu_bits.data(), 65536 * 4);
            int diffs = 0;
            float max_d = 0.0f;
            for (uint32_t w = 0; w < 65536; ++w) {
                float cv = exl3_decode_codebook(cb, uint16_t(w));
                float gv = bits_f32(gpu_bits[w]);
                if (cv != gv) { ++diffs; max_d = std::max(max_d, std::abs(cv - gv)); }
            }
            std::cout << "Codebook cb=" << cb << " diffs=" << diffs << " max_d=" << max_d << "\n";
        }

        // Synthetic first (no model needed)
        {
            Exl3Matrix m;
            m.in_features = 256; m.out_features = 384; m.bits = 3; m.cb = 1;
            m.trellis.resize(size_t(16) * (384 / 16) * 48);
            std::mt19937 rng(42);
            for (auto& w : m.trellis) w = uint16_t(rng());
            m.suh.resize(256); m.svh.resize(384);
            for (auto& v : m.suh) v = 0.5f + float(rng() % 1000) / 1000.0f;
            for (auto& v : m.svh) v = 0.5f + float(rng() % 1000) / 1000.0f;
            test_matrix_gpu(ctx, m, 5, "synthetic_mcg_k3");
        }

        std::cout << "Loading safetensors index (CPU mmap)...\n";
        SafeTensorsDir st(model_dir);
        test_matrix_gpu(ctx, load_exl3_matrix(st, "model.language_model.layers.0.mlp.experts.0.gate_proj"), 3, "expert_gate_k3");
        test_matrix_gpu(ctx, load_exl3_matrix(st, "model.language_model.layers.0.mlp.experts.0.down_proj"), 3, "expert_down_k4");
        test_matrix_gpu(ctx, load_exl3_matrix(st, "model.language_model.layers.0.linear_attn.in_proj_qkv"), 2, "in_proj_qkv_k6");
        test_matrix_gpu(ctx, load_exl3_matrix(st, "model.language_model.layers.1.ple.key_proj"), 2, "ple_key_k6");

        test_moe_fast_gpu(ctx, 1);
        test_moe_fast_gpu(ctx, 0);
        {
            const int K = 2048, N = 512, M = 3;
            std::mt19937 r(4242);
            std::vector<uint16_t> wt_h(size_t(N) * K);
            std::vector<float> wtn(size_t(N) * K), xn(size_t(M) * K);
            for (size_t i = 0; i < wt_h.size(); ++i) { wtn[i] = float(int(r() % 2000) - 1000) / 1000.0f; wt_h[i] = float_to_half(wtn[i]); }
            for (auto& v : xn) v = float(int(r() % 2000) - 1000) / 1000.0f;
            auto bw = ctx.create_buffer(wt_h.size() * 2);
            auto bx = ctx.create_buffer(xn.size() * 4);
            auto by = ctx.create_buffer(size_t(M) * N * 4);
            ctx.upload(*bw, wt_h.data(), wt_h.size() * 2);
            ctx.upload(*bx, xn.data(), xn.size() * 4);
            Push f{}; f.u[0] = M; f.u[1] = K; f.u[2] = N; f.u[3] = 0; f.u[4] = 0; f.u[5] = N; f.u[6] = 0;
            ctx.run_simple("fp16_gemv_wv4", f.u, sizeof(f.u), N / 4, M, 1, {{bw.get(), 0}, {bx.get(), 0}, {by.get(), 0}});
            std::vector<float> got(size_t(M) * N);
            ctx.download(*by, got.data(), got.size() * 4);
            double se = 0, sr = 0;
            for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
                double s = 0; for (int k = 0; k < K; ++k) s += double(xn[m*K+k]) * double(half_to_float(wt_h[n*K+k]));
                double d = double(got[m*N+n]) - s; se += d*d; sr += s*s;
            }
            double l2 = std::sqrt(se / sr);
            std::cout << "FP16WV test L2=" << l2 << "\n";
            if (l2 > 1e-4) throw std::runtime_error("fp16_gemv_wv4 mismatch");
        }
        test_tr_fast_one(ctx, load_exl3_matrix(st, "model.language_model.layers.0.linear_attn.in_proj_qkv"), "qkv_b6");
        test_tr_fast_one(ctx, load_exl3_matrix(st, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down"), "hc_down_b8");
        {
            Exl3Matrix m; m.in_features = 512; m.out_features = 640; m.bits = 5; m.cb = 0;
            m.trellis.resize(size_t(32) * 40 * 80);
            std::mt19937 r(99); for (auto& w : m.trellis) w = uint16_t(r());
            m.suh.resize(512); m.svh.resize(640);
            for (auto& v : m.suh) v = 0.7f + float(r() % 500) / 1000.0f;
            for (auto& v : m.svh) v = 0.8f + float(r() % 500) / 1000.0f;
            test_tr_fast_one(ctx, m, "synthetic_b5_cb0_N640");
        }

        std::cout << "ALL GPU EXL3 TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "GPU TEST ERROR: " << e.what() << "\n";
        return 1;
    }
}
