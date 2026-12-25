#include "vk_context.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; se += d * d; sr += double(b[i]) * b[i]; }
    return std::sqrt(se / std::max(1e-20, sr));
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    for (uint32_t M : {1u, 4u, 17u}) {
        const uint32_t K = 256, N = 32;
        std::vector<float> x(size_t(M) * K), wa(size_t(K) * N), wb(wa.size());
        for (auto& v : x) v = dist(rng);
        for (auto& v : wa) v = dist(rng);
        for (auto& v : wb) v = dist(rng);
        auto bx = ctx.create_buffer(x.size() * 4), bwa = ctx.create_buffer(wa.size() * 4), bwb = ctx.create_buffer(wb.size() * 4);
        auto boa = ctx.create_buffer(size_t(M) * N * 4), bob = ctx.create_buffer(size_t(M) * N * 4);
        auto bra = ctx.create_buffer(size_t(M) * N * 4), brb = ctx.create_buffer(size_t(M) * N * 4);
        ctx.upload(*bx, x.data(), x.size() * 4);
        ctx.upload(*bwa, wa.data(), wa.size() * 4);
        ctx.upload(*bwb, wb.data(), wb.size() * 4);
        P16 a{}; a.u[0] = M; a.u[1] = K; a.u[2] = N; a.u[3] = 0; a.u[4] = 0; a.u[5] = 0;
        a.u[6] = K; a.u[7] = N; a.u[8] = N;
        if (M <= 16) {
            ctx.run_simple("dense_wg", a.u, 64, N, M, 1, {{bx.get(), 0}, {bwa.get(), 0}, {bra.get(), 0}});
            ctx.run_simple("dense_wg", a.u, 64, N, M, 1, {{bx.get(), 0}, {bwb.get(), 0}, {brb.get(), 0}});
        } else {
            ctx.run_simple("dense_small", a.u, 64, (N + 127u) / 128u, M, 1, {{bx.get(), 0}, {bwa.get(), 0}, {bra.get(), 0}});
            ctx.run_simple("dense_small", a.u, 64, (N + 127u) / 128u, M, 1, {{bx.get(), 0}, {bwb.get(), 0}, {brb.get(), 0}});
        }
        P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[3] = 0; p.u[4] = 0; p.u[5] = 0;
        p.u[6] = K; p.u[7] = N; p.u[8] = N; p.u[9] = 0; p.u[10] = 0; p.u[11] = N;
        ctx.run_simple(M <= 16 ? "dense_wg_pair" : "dense_small_pair", p.u, 64,
                       M <= 16 ? N : (N + 127u) / 128u, M, 1,
                       {{bx.get(), 0}, {bwa.get(), 0}, {bwb.get(), 0}, {boa.get(), 0}, {bob.get(), 0}});
        std::vector<float> ra(size_t(M) * N), rb(ra.size()), oa(ra.size()), ob(ra.size());
        ctx.download(*bra, ra.data(), ra.size() * 4); ctx.download(*brb, rb.data(), rb.size() * 4);
        ctx.download(*boa, oa.data(), oa.size() * 4); ctx.download(*bob, ob.data(), ob.size() * 4);
        double da = rel_l2(oa, ra), db = rel_l2(ob, rb);
        std::printf("dense pair M=%u relL2=%.3e / %.3e\n", M, da, db);
        if (da > 1e-6 || db > 1e-6) ok = false;
    }

    {
        const uint32_t M = 2, N = 256, second_N = 128, KS = 3;
        std::vector<float> part(size_t(2) * KS * M * N), svh(N * 2);
        for (auto& v : part) v = dist(rng);
        for (auto& v : svh) v = 0.5f + dist(rng);
        auto bp = ctx.create_buffer(part.size() * 4), bs = ctx.create_buffer(svh.size() * 4);
        auto bo1 = ctx.create_buffer(size_t(M) * N * 4), bo2 = ctx.create_buffer(size_t(M) * second_N * 4);
        auto br1 = ctx.create_buffer(size_t(M) * N * 4), br2 = ctx.create_buffer(size_t(M) * second_N * 4);
        ctx.upload(*bp, part.data(), part.size() * 4);
        ctx.upload(*bs, svh.data(), svh.size() * 4);
        P16 p{}; p.u[0] = N; p.u[1] = M; p.u[2] = second_N; p.u[3] = 0; p.u[4] = 0; p.u[5] = N;
        p.u[6] = KS; p.u[8] = N; p.u[9] = 0; p.u[10] = second_N;
        ctx.run_simple("sum_had_pair", p.u, 64, N / 128u, M, 1,
                       {{bp.get(), 0}, {bs.get(), 0}, {bo1.get(), 0}, {bo2.get(), 0}});
        P16 r{}; r.u[0] = N; r.u[1] = M; r.u[2] = 0; r.u[3] = 0; r.u[4] = 0; r.u[5] = N; r.u[6] = KS; r.u[7] = N;
        ctx.run_simple("exl3_sum_had_out", r.u, 64, N / 128u, M, 1,
                       {{bp.get(), 0}, {bs.get(), 0}, {br1.get(), 0}});
        r.u[5] = second_N;
        ctx.run_simple("exl3_sum_had_out", r.u, 64, second_N / 128u, M, 1,
                       {{bp.get(), size_t(KS) * M * N * 4}, {bs.get(), size_t(N) * 4}, {br2.get(), 0}});
        std::vector<float> o1(size_t(M) * N), o2(size_t(M) * second_N), r1(o1.size()), r2(o2.size());
        ctx.download(*bo1, o1.data(), o1.size() * 4); ctx.download(*bo2, o2.data(), o2.size() * 4);
        ctx.download(*br1, r1.data(), r1.size() * 4); ctx.download(*br2, r2.data(), r2.size() * 4);
        double d1 = rel_l2(o1, r1), d2 = rel_l2(o2, r2);
        std::printf("sum_had_pair relL2=%.3e / %.3e\n", d1, d2);
        if (d1 > 1e-6 || d2 > 1e-6) ok = false;
    }
    std::printf("test_gdn_pair: %s\n", ok ? "PASS" : "FAIL");
    std::_Exit(ok ? 0 : 1);
}
