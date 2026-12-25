#include "vk_context.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    ctx.gpu_timestamps_enabled = true;
    const uint32_t M = 1, K = 2048, N = 256;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> x(K), w(size_t(K) * N);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w) v = dist(rng);
    auto bx = ctx.create_buffer(x.size() * 4), bw = ctx.create_buffer(w.size() * 4);
    auto bo = ctx.create_buffer(N * 4), bp = ctx.create_buffer(16ull * 1024 * 1024);
    ctx.upload(*bx, x.data(), x.size() * 4);
    ctx.upload(*bw, w.data(), w.size() * 4);

    for (uint32_t mode = 0; mode < 3; ++mode) {
        double best = 1e9;
        for (int i = 0; i < 20; ++i) {
            ctx.begin_commands();
            if (mode == 0) {
                P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[3] = 0; p.u[4] = 0; p.u[5] = 0; p.u[6] = K; p.u[7] = N; p.u[8] = N;
                ctx.record_dispatch("dense_wg", p.u, 64, N, M, 1, {{bx.get(), 0}, {bw.get(), 0}, {bo.get(), 0}});
            } else if (mode == 1) {
                P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[3] = 0; p.u[4] = 0; p.u[5] = 0; p.u[6] = K; p.u[7] = N; p.u[8] = N;
                ctx.record_dispatch("dense_small", p.u, 64, (N + 127u) / 128u, M, 1, {{bx.get(), 0}, {bw.get(), 0}, {bo.get(), 0}});
            } else {
                uint32_t ks = 32;
                P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[3] = 0; p.u[4] = 0; p.u[5] = ks; p.u[6] = K; p.u[7] = 0; p.u[8] = N;
                ctx.record_dispatch("dense_gemv_reg", p.u, 64, (N + 63u) / 64u, ks, 1, {{bx.get(), 0}, {bw.get(), 0}, {bp.get(), 0}});
                P16 r{}; r.u[0] = N; r.u[1] = M; r.u[2] = 0; r.u[3] = 0; r.u[4] = N; r.u[5] = ks;
                ctx.record_dispatch("dense_part_reduce", r.u, 64, (N + 63u) / 64u, M, 1, {{bp.get(), 0}, {bo.get(), 0}});
            }
            ctx.submit_and_wait();
            best = std::min(best, ctx.last_gpu_submit_ms);
        }
        const char* names[] = {"dense_wg", "dense_small", "dense_gemv_reg+reduce"};
        std::printf("%s: %.4f ms\n", names[mode], best);
    }
    std::_Exit(0);
}
