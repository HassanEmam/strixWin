#include "vk_context.hpp"
#include "half.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return std::sqrt(num / (den + 1e-30));
}

int main() {
    VkContext ctx;
    ctx.init(false, -1);
    std::mt19937 rng(88);
    bool ok = true;

    // 4 matrix copies rotated (>130 MB FP16 working set)
    for (auto sh : {std::pair<uint32_t, uint32_t>{2048u, 8192u}, {2048u, 512u}, {512u, 2048u}}) {
        uint32_t K = sh.first, N = sh.second;
        std::vector<uint32_t> w(size_t(4) * N * K / 2);
        for (auto& v : w) v = uint32_t(rng());
        // mask halfs to reasonable range: convert random floats via half to avoid NaN/Inf
        std::vector<uint16_t> hw(w.size());
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = float_to_half(float(int(rng() % 200) - 100) * 0.01f);

        auto bw = ctx.create_buffer(hw.size() * 2);
        ctx.upload(*bw, hw.data(), hw.size() * 2);

        for (uint32_t M : {64u, 100u, 256u, 512u}) {
            std::vector<float> x(size_t(4) * M * K, 0.0f);
            for (auto& v : x) v = float(int(rng() % 200) - 100) * 0.01f;
            auto bx = ctx.create_buffer(x.size() * 4), by_old = ctx.create_buffer(size_t(4) * M * N * 4), by_new = ctx.create_buffer(size_t(4) * M * N * 4);
            ctx.upload(*bx, x.data(), x.size() * 4);
            ctx.fill_zero(*by_old); ctx.fill_zero(*by_new);

            auto run_old = [&](int iters) {
                ctx.begin_commands();
                for (int it = 0; it < iters; ++it) {
                    uint32_t c = uint32_t(it % 4);
                    for (uint32_t mb = 0; mb < M; mb += 4u) {
                        uint32_t ms = std::min(4u, M - mb);
                        P16 p{}; p.u[0] = ms; p.u[1] = K; p.u[2] = N;
                        p.u[3] = c * M * K + mb * K; p.u[4] = mb * N; p.u[5] = N;
                        p.u[6] = c * (N * K / 2u); p.u[7] = K;
                        ctx.record_dispatch("weff_gemv_b4", p.u, 64, (N + 3) / 4, 1, 1, {{bw.get(), 0}, {bx.get(), 0}, {by_old.get(), 0}});
                    }
                }
                ctx.submit_and_wait();
            };
            auto run_t64 = [&](int iters) {
                ctx.begin_commands();
                for (int it = 0; it < iters; ++it) {
                    uint32_t c = uint32_t(it % 4);
                    P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N;
                    p.u[3] = c * M * K; p.u[4] = 0; p.u[5] = N;
                    p.u[6] = c * (N * K / 2u); p.u[7] = K;
                    ctx.record_dispatch("weff_gemm_t64", p.u, 64, (N + 63) / 64, (M + 63) / 64, 1, {{bx.get(), 0}, {bw.get(), 0}, {by_new.get(), 0}});
                }
                ctx.submit_and_wait();
            };
            run_old(1); run_t64(1);
            std::vector<float> yo(size_t(M) * N), yn(size_t(M) * N);
            ctx.download(*by_old, yo.data(), yo.size() * 4); ctx.download(*by_new, yn.data(), yn.size() * 4);
            double rl = rel_l2(yn, yo), mx = 0;
            for (size_t i = 0; i < yo.size(); ++i) mx = std::max(mx, double(std::abs(yo[i] - yn[i])) / (1.0 + std::abs(yo[i])));
            int iters = M >= 256 ? 12 : 32;
            run_old(2); run_t64(2);
            double to = 1e9, tn = 1e9;
            for (int r = 0; r < 7; ++r) {
                auto t0 = std::chrono::steady_clock::now(); run_old(iters); auto t1 = std::chrono::steady_clock::now();
                auto t2 = std::chrono::steady_clock::now(); run_t64(iters); auto t3 = std::chrono::steady_clock::now();
                to = std::min(to, std::chrono::duration<double, std::milli>(t1 - t0).count() / iters);
                tn = std::min(tn, std::chrono::duration<double, std::milli>(t3 - t2).count() / iters);
            }
            double flops = 2.0 * M * N * K;
            std::printf("weff_gemm_t64 K=%u N=%u M=%u: old_4row_gemv=%.3f ms | t64=%.3f ms (%.2f TF/s) | relL2=%.3e maxrel=%.4f | speedup=%.2fx\n",
                        K, N, M, to, tn, flops / (tn * 1e-3) / 1e12, rl, mx, to / tn);
            if (rl > 1e-4 || mx > 1e-2) ok = false;
        }
    }
    std::printf("test_gemm_t64: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
