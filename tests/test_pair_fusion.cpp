#include "vk_context.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        m = std::max(m, double(std::abs(a[i] - b[i])));
    }
    return m;
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    std::mt19937 rng(2026);
    bool ok = true;

    auto rand_u = [&](size_t n) {
        auto b = ctx.create_buffer(n * 4ull);
        std::vector<uint32_t> h(n);
        for (auto& v : h) v = uint32_t(rng());
        ctx.upload(*b, h.data(), h.size() * 4ull);
        return b;
    };
    auto rand_f = [&](size_t n, float base, float amp) {
        auto b = ctx.create_buffer(n * 4ull);
        std::vector<float> h(n);
        std::uniform_real_distribution<float> d(base - amp, base + amp);
        for (size_t i = 0; i < n; ++i) h[i] = d(rng);
        ctx.upload(*b, h.data(), h.size() * 4ull);
        return b;
    };
    auto zeros = [&](size_t n) {
        auto b = ctx.create_buffer(n * 4ull);
        ctx.fill_zero(*b);
        return b;
    };
    auto getf = [&](const GpuBuffer& b, size_t n) {
        std::vector<float> h(n);
        ctx.download(b, h.data(), n * 4ull);
        return h;
    };

    auto lut = rand_u(65536);
    auto suh = rand_f(65536, 1.0f, 0.5f), svh = rand_f(65536, 1.0f, 0.5f);

    // Non-expert shared pair test: K=2048, N=512 (nt=32 not multiple of 8, tests b_ld clamp)
    for (uint32_t M : {1u, 3u, 4u}) {
        uint32_t K = 2048, N = 512, ks = 16;
        size_t tw = size_t(K / 16) * (N / 16) * 48;
        auto tr1_h = std::vector<uint32_t>(tw), tr2_h = std::vector<uint32_t>(tw);
        for (size_t i = 0; i < tw; ++i) { tr1_h[i] = uint32_t(rng()); tr2_h[i] = uint32_t(rng()); }
        std::vector<uint32_t> both(2 * tw);
        std::copy(tr1_h.begin(), tr1_h.end(), both.begin());
        std::copy(tr2_h.begin(), tr2_h.end(), both.begin() + tw);
        auto tr_both = ctx.create_buffer(both.size() * 4ull);
        ctx.upload(*tr_both, both.data(), both.size() * 4ull);
        auto xin = rand_f(size_t(M) * K, 0.0f, 2.0f);
        auto xhp = zeros(2 * M * K);
        // pair had_in
        P16 hp{}; hp.u[0] = K; hp.u[1] = M; hp.u[2] = 0; hp.u[3] = 100; hp.u[4] = 0; hp.u[5] = K; hp.u[6] = K; hp.u[8] = 777;
        ctx.run_simple("had_in_pair", hp.u, 64, K / 128, 2 * M, 1, {{xin.get(), 0}, {suh.get(), 0}, {xhp.get(), 0}});
        // reference two had_in
        auto xh1 = zeros(M * K), xh2 = zeros(M * K);
        P16 h1{}; h1.u[0] = K; h1.u[1] = M; h1.u[3] = 100; h1.u[5] = K; h1.u[6] = K;
        P16 h2 = h1; h2.u[3] = 777;
        ctx.run_simple("had_in", h1.u, 64, K / 128, M, 1, {{xin.get(), 0}, {suh.get(), 0}, {xh1.get(), 0}});
        ctx.run_simple("had_in", h2.u, 64, K / 128, M, 1, {{xin.get(), 0}, {suh.get(), 0}, {xh2.get(), 0}});
        auto hpa = getf(*xhp, 2 * M * K), ha = getf(*xh1, M * K), hb = getf(*xh2, M * K);
        double dx1 = max_abs(std::vector<float>(hpa.begin(), hpa.begin() + M * K), ha);
        double dx2 = max_abs(std::vector<float>(hpa.begin() + M * K, hpa.end()), hb);
        if (dx1 != 0 || dx2 != 0) { std::printf("FAIL had_in_pair diff %g %g\n", dx1, dx2); ok = false; }

        // Pair GEMV partials
        size_t psz1 = size_t(2) * ks * M * N;
        auto part_pair = zeros(psz1);
        P16 rp{}; rp.u[0] = M; rp.u[1] = K; rp.u[2] = N; rp.u[3] = 6; rp.u[4] = ks;
        rp.u[5] = 0; rp.u[7] = 0; rp.u[8] = uint32_t(tw); rp.u[9] = N / 16; rp.u[10] = K; rp.u[11] = 1;
        ctx.run_simple("exl3_gemv_wave_pair_b6", rp.u, 64, (N + 127) / 128, ks, 2,
                       {{tr_both.get(), 0}, {xhp.get(), 0}, {part_pair.get(), 0}, {lut.get(), 0}});

        // Reference: run exl3_gemv_wave_b6 separately on tr1 with xh1 and tr2 with xh2
        auto part_ref = zeros(psz1);
        P16 rg1 = rp; rg1.u[5] = 0; rg1.u[6] = 0; rg1.u[7] = 0;
        ctx.run_simple("exl3_gemv_wave_b6", rg1.u, 64, (N + 127) / 128, ks, 1,
                       {{tr_both.get(), 0}, {xh1.get(), 0}, {part_ref.get(), 0}, {lut.get(), 0}});
        P16 rg2 = rg1; rg2.u[5] = uint32_t(tw); rg2.u[7] = ks * M * N;
        ctx.run_simple("exl3_gemv_wave_b6", rg2.u, 64, (N + 127) / 128, ks, 1,
                       {{tr_both.get(), 0}, {xh2.get(), 0}, {part_ref.get(), 0}, {lut.get(), 0}});

        auto p_pa = getf(*part_pair, psz1), p_pr = getf(*part_ref, psz1);
        double pd = max_abs(p_pa, p_pr);
        if (pd != 0) { std::printf("FAIL pair gemv partials M=%u maxdiff=%g\n", M, pd); ok = false; }

        // Reference sum_had_out + silu vs sum_had_pair_silu
        uint32_t out_str = N;
        auto g_ref = zeros(M * out_str), u_ref = zeros(M * out_str), ref_mid = zeros(M * out_str), pair_mid = zeros(M * out_str);
        P16 so{}; so.u[0] = N; so.u[1] = M; so.u[3] = 10; so.u[5] = out_str; so.u[6] = ks; so.u[7] = N;
        ctx.run_simple("exl3_sum_had_out", so.u, 64, (N + 127) / 128, M, 1, {{part_ref.get(), 0}, {svh.get(), 0}, {g_ref.get(), 0}});
        so.u[2] = ks * M * N; so.u[3] = 300;
        ctx.run_simple("exl3_sum_had_out", so.u, 64, (N + 127) / 128, M, 1, {{part_ref.get(), 0}, {svh.get(), 0}, {u_ref.get(), 0}});
        P16 sm{}; sm.u[0] = M * N; sm.u[1] = 0; sm.u[2] = 0; sm.u[3] = 0;
        // silu_mul with non-tight out stride? Use tight out buffer for ref then compare per row
        auto ref_tight = zeros(M * N);
        ctx.run_simple("silu_mul", sm.u, 64, (M * N + 255) / 256, 1, 1, {{g_ref.get(), 0}, {u_ref.get(), 0}, {ref_tight.get(), 0}});

        P16 sp{}; sp.u[0] = N; sp.u[1] = M; sp.u[3] = 10; sp.u[4] = 0; sp.u[5] = out_str; sp.u[6] = ks; sp.u[8] = 300;
        ctx.run_simple("sum_had_pair_silu", sp.u, 64, (N + 127) / 128, M, 1,
                       {{part_pair.get(), 0}, {svh.get(), 0}, {pair_mid.get(), 0}});
        auto hr = getf(*ref_tight, M * N), hp2 = getf(*pair_mid, M * out_str);
        double od = 0;
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) od = std::max(od, double(std::abs(hp2[m * out_str + n] - hr[m * N + n])));
        double se = 0, sr = 0;
        for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
            double d = double(hp2[m * out_str + n]) - hr[m * N + n];
            se += d * d; sr += double(hr[m * N + n]) * hr[m * N + n];
        }
        double rl = std::sqrt(se / std::max(1e-12, sr));
        std::printf("non-expert pair M=%u partial_diff=%g out_maxdiff=%g relL2=%.3e\n", M, pd, od, rl);
        if (pd != 0 || rl > 1e-5) { ok = false; }
    }

    // MoE routed pair test (K=2048 N=512 bits=3, ks=8, R=24) + ks=4
    {
        const uint32_t K = 2048, N = 512, E = 256, R = 24;
        uint32_t gtw = (K / 16) * (N / 16) * 24u;
        auto slab = rand_u(2ull * E * gtw);
        auto meta = ctx.create_buffer(16384 * 4ull);
        {
            std::vector<uint32_t> safe(16384, 0);
            for (uint32_t e = 0; e < E; ++e) {
                safe[e] = e * gtw;
                safe[1024 + e] = E * gtw + e * gtw;
                safe[4096 + e] = 3;
                safe[8192 + e] = 3;
            }
            ctx.upload(*meta, safe.data(), safe.size() * 4ull);
        }
        auto msel = rand_u(4096);
        {
            std::vector<uint32_t> ids(4096);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(rng() % E);
            ctx.upload(*msel, ids.data(), ids.size() * 4ull);
        }
        auto msuh = rand_f(size_t(2) * E * K, 1.0f, 0.3f);
        auto msvh = rand_f(size_t(2) * E * N, 1.0f, 0.3f);
        auto mxh = zeros(size_t(2) * R * K), mxh_ref = zeros(size_t(2) * R * K);
        auto xin = rand_f(size_t(3) * K, 0.0f, 2.0f);
        uint32_t gsuh_off = 0, usuh_off = E * K, gsvh_off = 0, usvh_off = E * N;

        for (uint32_t ks : {8u, 4u}) {
            ctx.fill_zero(*mxh); ctx.fill_zero(*mxh_ref);
            P16 hg{}; hg.u[0] = K; hg.u[1] = R; hg.u[5] = K; hg.u[6] = K; hg.u[8] = 8;
            // reference two moe_had_in into separate offsets of mxh_ref
            P16 h_g{}; h_g.u[0] = K; h_g.u[1] = R; h_g.u[3] = gsuh_off; h_g.u[5] = K; h_g.u[6] = K; h_g.u[7] = 0; h_g.u[8] = 8;
            ctx.run_simple("moe_had_in", h_g.u, 64, K / 128, R, 1, {{xin.get(), 0}, {msuh.get(), 0}, {mxh_ref.get(), 0}, {msel.get(), 0}});
            // moe_had_in writes b2.data[p.u4 + r*K + k] -> p.u4 out_off = R*K for up
            P16 h_u = h_g; h_u.u[3] = usuh_off; h_u.u[4] = R * K;
            ctx.run_simple("moe_had_in", h_u.u, 64, K / 128, R, 1, {{xin.get(), 0}, {msuh.get(), 0}, {mxh_ref.get(), 0}, {msel.get(), 0}});

            P16 hpg{}; hpg.u[0] = K; hpg.u[1] = R; hpg.u[3] = gsuh_off; hpg.u[5] = K; hpg.u[6] = K; hpg.u[8] = 8; hpg.u[9] = usuh_off;
            ctx.run_simple("moe_had_in_gu", hpg.u, 64, K / 128, 2 * R, 1, {{xin.get(), 0}, {msuh.get(), 0}, {mxh.get(), 0}, {msel.get(), 0}});
            double mxd = max_abs(getf(*mxh, 2 * R * K), getf(*mxh_ref, 2 * R * K));

            size_t psz = size_t(ks) * (2 * R) * N;
            auto p_ref = zeros(psz), p_pair = zeros(psz);
            P16 mg{}; mg.u[0] = R; mg.u[1] = K; mg.u[2] = N; mg.u[7] = ks; mg.u[10] = K; mg.u[11] = 1;
            // ref gemv gate partials into p_ref[0..ks*R*N) via part_off=0 and moe_expert_gemv_wave writes ((ks*p.u0 + r)*N) layout -> p.u5 part_off
            ctx.run_simple("moe_expert_gemv_wave_b3", mg.u, 64, (N + 127) / 128, R, ks,
                           {{slab.get(), 0}, {meta.get(), 0}, {meta.get(), 4096 * 4}, {mxh_ref.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {p_ref.get(), 0}, {lut.get(), 0}});
            // For up reference run into separate temp then copy into p_ref at [ks][R][N] positions? Easier: run ref gate/up chains separately and compare final silu outputs!
            auto pg_only = zeros(size_t(ks) * R * N), pu_only = zeros(size_t(ks) * R * N);
            P16 mgu = mg; mgu.u[5] = 0;
            ctx.run_simple("moe_expert_gemv_wave_b3", mgu.u, 64, (N + 127) / 128, R, ks,
                           {{slab.get(), 0}, {meta.get(), 0}, {meta.get(), 4096 * 4}, {mxh_ref.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {pg_only.get(), 0}, {lut.get(), 0}});
            P16 mgu2 = mgu; mgu2.u[5] = 0;
            // up off tab at byte offset 1024*4, xh_ref up rows at float offset R*K (pass moe_xh binding offset R*K*4!)
            ctx.run_simple("moe_expert_gemv_wave_b3", mgu2.u, 64, (N + 127) / 128, R, ks,
                           {{slab.get(), 0}, {meta.get(), 1024 * 4}, {meta.get(), 8192 * 4}, {mxh_ref.get(), size_t(R) * K * 4}, {msel.get(), 0}, {msvh.get(), 0}, {pu_only.get(), 0}, {lut.get(), 0}});
            (void)p_ref;

            // pair gemv
            ctx.run_simple("moe_expert_gemv_wave_gu_b3", mg.u, 64, (N + 127) / 128, 2 * R, ks,
                           {{slab.get(), 0}, {meta.get(), 0}, {meta.get(), 4096 * 4}, {mxh.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {p_pair.get(), 0}, {lut.get(), 0},
                            {meta.get(), 1024 * 4}});

            auto rg_out = zeros(size_t(R) * N), ru_out = zeros(size_t(R) * N), ref_mid = zeros(size_t(R) * N), pair_mid = zeros(size_t(R) * N);
            P16 so{}; so.u[0] = R; so.u[1] = N; so.u[2] = ks; so.u[4] = N; so.u[6] = N;
            ctx.run_simple("moe_sum_had_out", so.u, 64, (N + 127) / 128, R, 1,
                           {{pg_only.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {rg_out.get(), 0}});
            so.u[3] = usvh_off;
            ctx.run_simple("moe_sum_had_out", so.u, 64, (N + 127) / 128, R, 1,
                           {{pu_only.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {ru_out.get(), 0}});
            P16 sm{}; sm.u[0] = R * N;
            ctx.run_simple("silu_mul", sm.u, 64, (R * N + 255) / 256, 1, 1, {{rg_out.get(), 0}, {ru_out.get(), 0}, {ref_mid.get(), 0}});

            P16 sp{}; sp.u[0] = R; sp.u[1] = N; sp.u[2] = ks; sp.u[3] = gsvh_off; sp.u[4] = N; sp.u[6] = N; sp.u[8] = usvh_off;
            ctx.run_simple("moe_sum_had_gu_silu", sp.u, 64, (N + 127) / 128, R, 1,
                           {{p_pair.get(), 0}, {msel.get(), 0}, {msvh.get(), 0}, {pair_mid.get(), 0}});
            auto hm = getf(*ref_mid, R * N), hp2 = getf(*pair_mid, R * N);
            double od = max_abs(hm, hp2), se = 0, sr = 0;
            for (size_t i = 0; i < hm.size(); ++i) { double d = double(hm[i]) - hp2[i]; se += d * d; sr += double(hm[i]) * hm[i]; }
            double rl = std::sqrt(se / std::max(1e-12, sr));
            std::printf("MoE pair ks=%u moe_xh_diff=%g out_maxdiff=%g relL2=%.3e\n", ks, mxd, od, rl);
            if (mxd != 0 || rl > 1e-5) ok = false;
        }
    }

    std::printf("test_pair_fusion: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 3;
}
