#include "vk_context.hpp"
#include "half.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

int main() {
    VkContext ctx;
    ctx.init(false, -1);
    bool ok = true;

    // 1. weff_gemv_b4 across small and large K against CPU reference
    {
        uint32_t N = 384;
        std::mt19937 rng(42);
        for (uint32_t K : {256u, 512u, 1024u, 2048u}) {
            std::vector<uint16_t> wh(size_t(N) * K);
            std::vector<uint32_t> wu(size_t(N) * K / 2);
            std::vector<float> x(K);
            for (size_t i = 0; i < wh.size(); ++i) {
                wh[i] = float_to_half(float(int(i % 29) - 14) * 0.03f);
                if (i % 2 == 0) wu[i / 2] = wh[i]; else wu[i / 2] |= uint32_t(wh[i]) << 16;
            }
            for (uint32_t k = 0; k < K; ++k) x[k] = float(int(k % 17) - 8) * 0.05f;
            auto bw = ctx.create_buffer(wu.size() * 4), bx = ctx.create_buffer(x.size() * 4), by = ctx.create_buffer(N * 4);
            ctx.upload(*bw, wu.data(), wu.size() * 4);
            ctx.upload(*bx, x.data(), x.size() * 4);
            P16 p{}; p.u[0] = 1; p.u[1] = K; p.u[2] = N; p.u[5] = N; p.u[7] = K;
            ctx.run_simple("weff_gemv_b4", p.u, 64, (N + 3) / 4, 1, 1, {{bw.get(), 0}, {bx.get(), 0}, {by.get(), 0}});
            std::vector<float> got(N);
            ctx.download(*by, got.data(), N * 4);
            double md = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                float s = 0.0f;
                for (uint32_t k = 0; k < K; ++k) s += x[k] * half_to_float(wh[size_t(n) * K + k]);
                md = std::max(md, double(std::abs(s - got[n])));
            }
            std::printf("weff_gemv_b4 K=%u max_abs_err=%.6f\n", K, md);
            if (md > 2e-3) ok = false;
        }
    }

    // 2. gr_tail_post vs gr_tail + gr_post
    {
        uint32_t D = 2048, H = 4;
        std::vector<float> normed(8 * H * D), wpre(8 * H * D), inj(H * H * D);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (auto& v : normed) v = dist(rng);
        for (auto& v : wpre) v = dist(rng);
        for (auto& v : inj) v = dist(rng);
        auto bn = ctx.create_buffer(normed.size() * 4), bw = ctx.create_buffer(wpre.size() * 4), bi = ctx.create_buffer(inj.size() * 4);
        auto bm1 = ctx.create_buffer(8 * D * 4), bp1 = ctx.create_buffer(8 * H * 4), bm2 = ctx.create_buffer(8 * D * 4), bp2 = ctx.create_buffer(8 * H * 4);
        ctx.upload(*bn, normed.data(), normed.size() * 4);
        ctx.upload(*bw, wpre.data(), wpre.size() * 4);
        ctx.upload(*bi, inj.data(), inj.size() * 4);
        for (uint32_t M : {1u, 3u, 7u}) {
            P16 t{}; t.u[0] = M; t.u[1] = D; t.u[2] = H;
            ctx.run_simple("gr_tail", t.u, 64, D / 64, M, 1, {{bn.get(), 0}, {bw.get(), 0}, {bi.get(), 0}, {bm1.get(), 0}, {bp1.get(), 0}});
            P16 p{}; p.u[0] = M; p.u[1] = H; p.u[2] = D; p.u[4] = 0; p.u[5] = 0;
            ctx.run_simple("gr_post", p.u, 64, 1, M, 1, {{bn.get(), 0}, {bi.get(), 0}, {bn.get(), 0}, {bp1.get(), 0}});
            P16 tp{}; tp.u[0] = M; tp.u[1] = D; tp.u[2] = H; tp.u[4] = 0;
            ctx.run_simple("gr_tail_post", tp.u, 64, (D + 255) / 256 + 1, M, 1,
                           {{bn.get(), 0}, {bw.get(), 0}, {bi.get(), 0}, {bm2.get(), 0}, {bp2.get(), 0}, {bn.get(), 0}});
            std::vector<float> m1(M * D), m2(M * D), q1(M * H), q2(M * H);
            ctx.download(*bm1, m1.data(), m1.size() * 4); ctx.download(*bm2, m2.data(), m2.size() * 4);
            ctx.download(*bp1, q1.data(), q1.size() * 4); ctx.download(*bp2, q2.data(), q2.size() * 4);
            double dm = 0, dq = 0;
            for (size_t i = 0; i < m1.size(); ++i) dm = std::max(dm, double(std::abs(m1[i] - m2[i])));
            for (size_t i = 0; i < q1.size(); ++i) dq = std::max(dq, double(std::abs(q1[i] - q2[i])));
            std::printf("gr_tail_post M=%u mixed_maxdiff=%.6f post_maxdiff=%.6f\n", M, dm, dq);
            if (dm > 0 || dq > 0) ok = false;
        }
    }

    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
