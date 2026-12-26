#include "vk_context.hpp"
#include "half.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

int main() try {
    VkContext ctx;
    ctx.init(false, -1);
    uint64_t maxb = 3ull * 1024 * 1024 * 1024;
    auto b_w = ctx.create_buffer(maxb, true, 0, true);
    std::vector<uint16_t> fill(16 * 1024 * 1024);
    uint32_t seed = 777;
    for (auto& v : fill) { seed = seed * 1664525u + 1013904223u; v = float_to_half(float(int(seed & 0xffff) - 32768) / 32768.0f); }
    for (uint64_t off = 0; off < maxb; off += fill.size() * 2)
        ctx.upload(*b_w, fill.data(), fill.size() * 2, off);

    auto b_x = ctx.create_buffer(32 * 8192 * 4);
    std::vector<float> xf(32 * 8192, 0.01f);
    ctx.upload(*b_x, xf.data(), xf.size() * 4);
    auto b_y = ctx.create_buffer(32 * 1024 * 1024);

    // Correctness check on K=2048 N=512 M=3
    {
        uint32_t K = 2048, N = 512, M = 3;
        std::vector<uint16_t> wt(size_t(N) * K);
        for (size_t i = 0; i < wt.size(); ++i) wt[i] = float_to_half(float(i % 97) / 97.0f - 0.5f);
        auto bt = ctx.create_buffer(wt.size() * 2);
        ctx.upload(*bt, wt.data(), wt.size() * 2);
        P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[5] = N; p.u[7] = K;
        ctx.run_simple("weff_gemv_b4", p.u, 64, (N + 3) / 4, 1, 1, {{bt.get(), 0}, {b_x.get(), 0}, {b_y.get(), 0}});
        std::vector<float> got(size_t(M) * N);
        ctx.download(*b_y, got.data(), got.size() * 4);
        double maxd = 0;
        for (int m = 0; m < 3; ++m) for (int n = 0; n < 512; ++n) {
            float s = 0; for (uint32_t k = 0; k < K; ++k) s += xf[m*K+k] * half_to_float(wt[size_t(n)*K + k]);
            maxd = std::max(maxd, double(std::abs(s - got[m*N+n])));
        }
        std::cout << "weff_gemv_b4 correctness max diff=" << maxd << "\n";
        if (maxd > 1e-3) return 1;
        for (uint32_t rows : {5u, 8u, 12u, 15u}) {
            ctx.begin_commands();
            for (uint32_t mb = 0; mb < rows; mb += 8u) {
                p.u[0] = std::min(8u, rows - mb); p.u[3] = mb * K; p.u[4] = mb * N;
                ctx.record_dispatch("weff_gemv_b8", p.u, 64, (N + 3) / 4, 1, 1, {{bt.get(), 0}, {b_x.get(), 0}, {b_y.get(), 0}});
            }
            ctx.submit_and_wait();
            got.resize(size_t(rows) * N);
            ctx.download(*b_y, got.data(), got.size() * 4);
            maxd = 0;
            for (uint32_t m = 0; m < rows; ++m) for (uint32_t n = 0; n < N; ++n) {
                float s = 0; for (uint32_t k = 0; k < K; ++k) s += xf[m*K+k] * half_to_float(wt[size_t(n)*K + k]);
                maxd = std::max(maxd, double(std::abs(s - got[m*N+n])));
            }
            std::cout << "weff_gemv_b8 M=" << rows << " correctness max diff=" << maxd << "\n";
            if (maxd > 1e-3) return 1;
        }
    }

    auto bench = [&](const char* tag, uint32_t K, uint32_t N) {
        const bool use_b8 = std::getenv("WEFF_B8") != nullptr;
        const uint32_t batch = use_b8 ? 8u : 4u;
        uint32_t mat_u32 = K * N / 2;
        uint32_t ncopy = uint32_t(std::min<uint64_t>(512, (maxb / 4 - mat_u32 - 64) / mat_u32));
        if (ncopy == 0) ncopy = 1;
        std::vector<uint32_t> row_counts = {1u, 2u, 4u, 8u, 12u, 16u};
        if (std::getenv("WEFF_MID")) row_counts = {16u, 24u, 32u};
        for (uint32_t m : row_counts) {
            auto one = [&](uint32_t off) {
                for (uint32_t mb = 0; mb < m; mb += batch) {
                    uint32_t ms = std::min(batch, m - mb);
                    P16 p{}; p.u[0] = ms; p.u[1] = K; p.u[2] = N; p.u[3] = mb * K;
                    p.u[4] = mb * N; p.u[5] = N; p.u[6] = off; p.u[7] = K;
                    ctx.record_dispatch(use_b8 ? "weff_gemv_b8" : "weff_gemv_b4", p.u, 64, (N + 3) / 4, 1, 1,
                                        {{b_w.get(), 0}, {b_x.get(), 0}, {b_y.get(), 0}});
                }
            };
            ctx.begin_commands(); for (int i = 0; i < 16; ++i) one((uint32_t(i) * 73u % ncopy) * mat_u32); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 128; ++i) one((uint32_t(i) * 73u % ncopy) * mat_u32);
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 128.0;
            std::cout << (use_b8 ? "WEFFB8 " : "WEFFB4 ") << tag << " M=" << m << ": " << ms << " ms ("
                      << (double(K)*N*2.0/(ms*1e-3)/1e9) << " GB/s weights)\n" << std::flush;
        }
    };
    bench("qkv N8192 K2048", 2048, 8192);
    bench("gdn_z N4096 K2048", 2048, 4096);
    bench("gdn_out N2048 K4096", 4096, 2048);
    bench("hc_down N256 K8192", 8192, 256);
    bench("hc_up N8192 K256", 256, 8192);
    bench("sh_gate N512 K2048", 2048, 512);
    bench("sh_down N2048 K512", 512, 2048);
    bench("attn_o N2048 K4096", 4096, 2048);
    bench("lm_head N248320 K2048", 2048, 248320);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERR: " << e.what() << "\n";
    return 1;
}
