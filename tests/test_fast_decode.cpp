#include "vk_context.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static float fbits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        se += d * d; sr += double(a[i]) * double(a[i]);
    }
    return std::sqrt(se / std::max(1e-20, sr));
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    bool ok = true;
    std::mt19937 rng(4242);

    auto bu32 = [&](size_t words) { return ctx.create_buffer(words * 4ull); };
    auto rand_buf = [&](size_t words, float scale) {
        auto b = ctx.create_buffer(words * 4ull);
        std::vector<float> h(words);
        std::uniform_real_distribution<float> d(-scale, scale);
        for (size_t i = 0; i < words; ++i) h[i] = d(rng);
        ctx.upload(*b, h.data(), h.size() * 4ull);
        return b;
    };
    auto dl = [&](const GpuBuffer& b, size_t words) {
        std::vector<uint32_t> h(words);
        ctx.download(b, h.data(), h.size() * 4ull);
        return h;
    };
    auto dlf = [&](const GpuBuffer& b, size_t words) {
        std::vector<float> h(words);
        ctx.download(b, h.data(), h.size() * 4ull);
        return h;
    };

    if (std::getenv("QSA_BENCH")) {
        ctx.gpu_timestamps_enabled = true;
        const uint32_t M = std::getenv("QSA_BENCH_M") ? uint32_t(std::atoi(std::getenv("QSA_BENCH_M"))) : 256u;
        const int inner = std::getenv("QSA_BENCH_INNER") ? std::max(1, std::atoi(std::getenv("QSA_BENCH_INNER"))) : 3;
        for (uint32_t target : {2048u, 3072u, 4096u, 8192u, 16384u, 32768u}) {
            const uint32_t past = target - M, nb = target / 4u, max_blocks = nb + 2u;
            const uint32_t min_mw = (max_blocks + 31u) / 32u;
            const uint32_t mw = std::getenv("QSA_MASK_WORDS")
                ? std::max(min_mw, uint32_t(std::atoi(std::getenv("QSA_MASK_WORDS")))) : min_mw;
            std::vector<float> qh(size_t(M) * 512u), pk_h(size_t(nb) * 128u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            for (auto& v : qh) v = std::getenv("QSA_TIES") ? float(int(rng() % 16) - 8) : dist(rng);
            if (std::getenv("QSA_CORRELATED")) {
                for (uint32_t m0 = 0; m0 < M; m0 += 4u)
                    for (uint32_t r = 1; r < 4u && m0 + r < M; ++r)
                        for (uint32_t c = 0; c < 512u; ++c)
                            qh[(size_t(m0) + r) * 512u + c] = qh[size_t(m0) * 512u + c] + dist(rng) * 0.02f;
            }
            for (auto& v : pk_h) v = std::getenv("QSA_TIES") ? float(int(rng() % 16) - 8) : dist(rng);
            auto iq = ctx.create_buffer(qh.size() * 4ull), pk = ctx.create_buffer(pk_h.size() * 4ull);
            ctx.upload(*iq, qh.data(), qh.size() * 4ull);
            ctx.upload(*pk, pk_h.data(), pk_h.size() * 4ull);
            std::shared_ptr<GpuBuffer> masks[7] = {bu32(size_t(M) * mw), bu32(size_t(M) * mw), bu32(size_t(M) * mw), bu32(size_t(M) * mw), bu32(size_t(M) * mw), bu32(size_t(M) * mw), bu32(size_t(M) * mw)};
            for (auto& mask : masks) ctx.fill_zero(*mask);
            auto ss = bu32(size_t(M) * max_blocks);
            P16 qs{};
            qs.u[0] = M; qs.u[1] = past; qs.u[2] = 512u; qs.u[3] = mw; qs.u[4] = mw;
            qs.u[7] = max_blocks; qs.u[8] = nb;
            auto run = [&](int variant) {
                const char* pipes[7] = {"qsa_select_fast", "qsa_select_long", "qsa_select_long_share4", "qsa_select_long", "qsa_select_long", "qsa_select_long_share4", "qsa_select_fast"};
                uint32_t groups = (variant == 2 || variant == 5) ? (M + 3u) / 4u : M;
                P16 q = qs;
                if (variant == 3) q.u[9] = 1u;
                if (variant == 4 || variant == 5 || variant == 6) q.u[10] = 1u;
                ctx.begin_commands();
                for (int i = 0; i < inner; ++i)
                    ctx.record_dispatch(pipes[variant], q.u, 64, groups, 1, 1,
                                        {{iq.get(), 0}, {pk.get(), 0}, {masks[variant].get(), 0}, {ss.get(), 0}});
                ctx.submit_and_wait();
                return ctx.last_gpu_submit_ms / double(inner);
            };
            run(0); run(1); run(2); run(3); run(4); run(5); run(6);
            double sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, best[7] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9};
            const int reps = 6;
            for (int r = 0; r < reps; ++r) {
                for (int pass = 0; pass < 7; ++pass) {
                    int variant = (r + pass) % 7;
                    double ms = run(variant);
                    sum[variant] += ms;
                    best[variant] = std::min(best[variant], ms);
                }
            }
            run(0); run(1); run(2); run(3); run(4); run(5); run(6);
            auto mf = dl(*masks[0], size_t(M) * mw), ml = dl(*masks[1], size_t(M) * mw);
            auto ms = dl(*masks[2], size_t(M) * mw), mo = dl(*masks[3], size_t(M) * mw), mt = dl(*masks[4], size_t(M) * mw);
            auto mss = dl(*masks[5], size_t(M) * mw), mfs = dl(*masks[6], size_t(M) * mw);
            uint32_t long_diffs = 0, share_diffs = 0, fast_diffs = 0;
            uint64_t reference_bits = 0, shared_bits = 0, intersection_bits = 0;
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t avail = std::min((past + m + 1u) / 4u, nb);
                uint32_t active_words = (avail + 31u) / 32u;
                for (uint32_t w = 0; w < active_words; ++w) {
                    size_t i = size_t(m) * mw + w;
                    if (mf[i] != ml[i] || ml[i] != mo[i] || ml[i] != mt[i]) ++long_diffs;
                    if (ms[i] != mss[i]) ++share_diffs;
                    if (mf[i] != mfs[i]) ++fast_diffs;
                }
                for (uint32_t j = 0; j < avail; ++j) {
                    bool a = ((mf[size_t(m) * mw + (j >> 5u)] >> (j & 31u)) & 1u) != 0;
                    bool b = ((ms[size_t(m) * mw + (j >> 5u)] >> (j & 31u)) & 1u) != 0;
                    reference_bits += a; shared_bits += b; intersection_bits += a && b;
                }
            }
            double af = sum[0] / reps, al = sum[1] / reps, ash = sum[2] / reps, ao = sum[3] / reps, at = sum[4] / reps, ass = sum[5] / reps, afs = sum[6] / reps;
            double recall = reference_bits ? double(intersection_bits) / reference_bits : 1.0;
            double precision = shared_bits ? double(intersection_bits) / shared_bits : 1.0;
            std::printf("QSA_BENCH M=%u tokens=%u blocks=%u fast=%.3f long=%.3f share4=%.3f long_old=%.3f tie_scan=%.3f share_scan=%.3f fast_scan=%.3f ms best=%.3f/%.3f/%.3f/%.3f/%.3f/%.3f/%.3f old/new=%.3f tie/orig=%.3f share/orig=%.3f fast/orig=%.3f recall=%.4f precision=%.4f mask_diffs=%u/%u/%u\n",
                        M, target, nb, af, al, ash, ao, at, ass, afs, best[0], best[1], best[2], best[3], best[4], best[5], best[6], ao / al, at / al, ass / ash, afs / af, recall, precision, long_diffs, share_diffs, fast_diffs);
            if (long_diffs || share_diffs || fast_diffs) ok = false;
        }
        std::printf("QSA_BENCH: %s\n", ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        std::_Exit(ok ? 0 : 1);
    }

    // 1. Non-expert wave GEMV generic + specialized vs exl3_gemv_fast
    {
        auto blut = bu32(65536);
        std::vector<uint32_t> lut(65536, 0x3c003c00u);
        ctx.upload(*blut, lut.data(), lut.size() * 4ull);

        struct Case { uint32_t K, N, bits; bool spec; };
        std::vector<Case> cases = {
            {2048, 256, 1, false}, {2048, 640, 2, false}, {2048, 640, 3, true}, {2048, 640, 3, false},
            {2048, 512, 4, true}, {2048, 640, 4, false}, {2048, 8192, 6, true}, {2048, 640, 6, false},
            {4096, 2048, 6, true}, {2048, 512, 5, false}, {2048, 512, 7, false}, {2048, 512, 8, false},
        };
        for (auto& c : cases) {
            uint32_t nt = c.N / 16u, W = 8u * c.bits, kt = c.K / 16u;
            size_t tw = size_t(kt) * nt * W;
            auto btr = bu32(tw);
            std::vector<uint32_t> trh(tw);
            for (auto& v : trh) v = uint32_t(rng());
            ctx.upload(*btr, trh.data(), trh.size() * 4ull);

            for (uint32_t M : {1u, 3u, 4u}) {
                for (uint32_t ks : {3u, 4u, 16u}) {
                    ks = std::min(ks, kt);
                    auto bx = rand_buf(size_t(M) * c.K, 0.5f);
                    size_t psz = size_t(ks) * M * c.N;
                    auto bp1 = bu32(psz), bp2 = bu32(psz);
                    ctx.fill_zero(*bp1); ctx.fill_zero(*bp2);

                    P16 pf{};
                    pf.u[0] = M; pf.u[1] = c.K; pf.u[2] = c.N; pf.u[3] = c.bits; pf.u[4] = ks;
                    pf.u[9] = nt; pf.u[10] = c.K; pf.u[11] = 1;
                    ctx.run_simple("exl3_gemv_fast", pf.u, 64, (c.N + 63u) / 64u, ks, 1,
                                   {{btr.get(), 0}, {bx.get(), 0}, {bp1.get(), 0}, {blut.get(), 0}});
                    std::string pipe = c.spec ? ("exl3_gemv_wave_b" + std::to_string(c.bits)) : "exl3_gemv_wave";
                    ctx.run_simple(pipe, pf.u, 64, (c.N + 127u) / 128u, ks, 1,
                                   {{btr.get(), 0}, {bx.get(), 0}, {bp2.get(), 0}, {blut.get(), 0}});
                    auto p1 = dlf(*bp1, psz), p2 = dlf(*bp2, psz);
                    double rl = rel_l2(p2, p1);
                    if (!(rl < 2e-5)) {
                        std::printf("FAIL NE wave pipe=%s K=%u N=%u bits=%u M=%u ks=%u relL2=%.3e\n",
                                    pipe.c_str(), c.K, c.N, c.bits, M, ks, rl);
                        ok = false;
                    }
                }
            }
        }
        std::printf("1. exl3_gemv_wave generic + b3/b4/b6 vs exl3_gemv_fast: %s\n", ok ? "PASS" : "CHECK");
    }

    // 2. MoE wave GEMV generic (mixed expert bits) + specialized b3/b4 vs moe_expert_gemv_fast partials
    {
        const uint32_t E = 64;
        for (int mode = 0; mode < 3; ++mode) { // 0: uniform b3 (spec), 1: uniform b4 (spec), 2: mixed 3/4 (generic)
            uint32_t K = (mode == 1) ? 512u : 2048u, N = (mode == 1) ? 2048u : 512u;
            std::vector<uint32_t> bits_t(E), offs(E);
            uint32_t cur = 0, nt = N / 16u, kt = K / 16u;
            for (uint32_t e = 0; e < E; ++e) {
                uint32_t b = (mode == 0) ? 3u : (mode == 1) ? 4u : (e % 2u ? 3u : 4u);
                bits_t[e] = b; offs[e] = cur; cur += kt * nt * (8u * b);
            }
            auto slab = bu32(cur);
            std::vector<uint32_t> sh(cur);
            for (auto& v : sh) v = uint32_t(rng());
            ctx.upload(*slab, sh.data(), sh.size() * 4ull);
            auto meta = bu32(2048);
            ctx.upload(*meta, offs.data(), E * 4, 0);
            ctx.upload(*meta, bits_t.data(), E * 4, 1024);
            auto sel = bu32(4096);
            std::vector<uint32_t> selh(4096);
            for (size_t i = 0; i < selh.size(); ++i) selh[i] = uint32_t(rng() % E);
            ctx.upload(*sel, selh.data(), selh.size() * 4ull);
            auto blut = bu32(65536);

            for (uint32_t R : {8u, 24u}) {
                for (uint32_t ks : {2u, 4u, 8u, 3u}) {
                    ks = std::min(ks, kt);
                    size_t psz = size_t(ks) * R * N;
                    auto bp1 = bu32(psz), bp2 = bu32(psz);
                    ctx.fill_zero(*bp1); ctx.fill_zero(*bp2);
                    auto mxh = rand_buf(size_t(R) * K, 0.5f);
                    P16 mg{};
                    mg.u[0] = R; mg.u[1] = K; mg.u[2] = N; mg.u[7] = ks; mg.u[10] = K; mg.u[11] = 1;
                    std::vector<BufferBinding> b1 = {{slab.get(), 0}, {meta.get(), 0}, {meta.get(), 1024}, {mxh.get(), 0},
                                                     {sel.get(), 0}, {sel.get(), 0}, {bp1.get(), 0}, {blut.get(), 0}};
                    ctx.run_simple("moe_expert_gemv_fast", mg.u, 64, (N + 63u) / 64u, R, ks, b1);
                    std::string pipe = (mode < 2) ? ("moe_expert_gemv_wave_b" + std::to_string(mode == 0 ? 3 : 4)) : "moe_expert_gemv_wave";
                    b1[6] = {bp2.get(), 0};
                    ctx.run_simple(pipe, mg.u, 64, (N + 127u) / 128u, R, ks, b1);
                    auto p1 = dlf(*bp1, psz), p2 = dlf(*bp2, psz);
                    double rl = rel_l2(p2, p1);
                    if (!(rl < 2e-5)) {
                        std::printf("FAIL MoE wave mode=%d R=%u ks=%u pipe=%s relL2=%.3e\n", mode, R, ks, pipe.c_str(), rl);
                        ok = false;
                    }
                }
            }
        }
        std::printf("2. moe_expert_gemv_wave generic + b3/b4 vs moe_expert_gemv_fast: done\n");
    }

    // 3. dense_small vs dense_gemm (non-tight strides) + row independence
    {
        auto bw = rand_buf(4096ull * 2048ull, 0.02f); // 32 MB max K*N = 2048*2048 = 4M floats -> allocate exact per case below
        (void)bw;
        struct DC { uint32_t K, N; };
        for (DC dc : std::vector<DC>{{2048, 1}, {2048, 32}, {2048, 256}, {512, 2048}, {2048, 640}, {2048, 2048}, {1000, 130}}) {
            auto w = rand_buf(size_t(dc.K) * dc.N, 0.02f);
            for (uint32_t M : {1u, 3u, 16u}) {
                uint32_t in_str = dc.K + 32u, out_str = dc.N + 16u;
                auto x = rand_buf(size_t(M) * in_str, 1.0f);
                auto o1 = bu32(size_t(M) * out_str), o2 = bu32(size_t(M) * out_str);
                ctx.fill_zero(*o1); ctx.fill_zero(*o2);
                P16 pg{}; pg.u[0] = M; pg.u[1] = dc.K; pg.u[2] = dc.N; pg.u[3] = 0; pg.u[4] = 0;
                pg.u[5] = 0; pg.u[6] = in_str; pg.u[7] = out_str; pg.u[8] = dc.N;
                ctx.run_simple("dense_gemm", pg.u, 64, (dc.N + 63u) / 64u, (M + 15u) / 16u, 1,
                               {{x.get(), 0}, {w.get(), 0}, {o1.get(), 0}});
                ctx.run_simple("dense_small", pg.u, 64, (dc.N + 127u) / 128u, M, 1,
                               {{x.get(), 0}, {w.get(), 0}, {o2.get(), 0}});
                // compare only valid cols
                auto h1 = dlf(*o1, size_t(M) * out_str), h2 = dlf(*o2, size_t(M) * out_str);
                if (dc.N <= 64u) {
                    auto ow = bu32(size_t(M) * out_str);
                    ctx.run_simple("dense_wg", pg.u, 64, dc.N, M, 1, {{x.get(), 0}, {w.get(), 0}, {ow.get(), 0}});
                    auto hw = dlf(*ow, size_t(M) * out_str);
                    std::vector<float> vw1, vw2;
                    for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < dc.N; ++n) { vw1.push_back(h1[m*out_str+n]); vw2.push_back(hw[m*out_str+n]); }
                    double rlw = rel_l2(vw2, vw1);
                    if (!(rlw < 1e-4)) { std::printf("FAIL dense_wg K=%u N=%u M=%u relL2=%.3e\n", dc.K, dc.N, M, rlw); ok = false; }
                }
                std::vector<float> v1, v2;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < dc.N; ++n) { v1.push_back(h1[m * out_str + n]); v2.push_back(h2[m * out_str + n]); }
                double rl = rel_l2(v2, v1);
                if (!(rl < 1e-4)) {
                    std::printf("FAIL dense_small K=%u N=%u M=%u relL2=%.3e\n", dc.K, dc.N, M, rl);
                    ok = false;
                }
            }
        }
        std::printf("3. dense_small vs dense_gemm: done\n");
    }

    // 4. attn_qsa_fast + merge vs attn_qsa + row-exactness across M
    {
        const uint32_t nq = 16, nk = 2, hd = 256;
        const uint32_t P = 4100, cap_tokens = P + 16;
        auto kc = rand_buf(size_t(cap_tokens) * nk * hd, 1.0f);
        auto vc = rand_buf(size_t(cap_tokens) * nk * hd, 1.0f);
        auto q = rand_buf(16u * nq * hd, 1.0f);
        auto gate = rand_buf(16u * nq * hd, 1.0f);
        uint32_t max_blocks = 8192 / 4 + 2, mw = (max_blocks + 31u) / 32u;
        auto bmask = bu32(16u * mw);
        auto o_old = bu32(16u * nq * hd), o_new = bu32(16u * nq * hd);
        auto part = bu32(16u * 32u * 4u * 272u);
        ctx.fill_zero(*o_old); ctx.fill_zero(*o_new);

        for (uint32_t past : {0u, 1u, 3u, 4u, 31u, 32u, 33u, 127u, 255u, 511u, 2047u, 2048u, 4095u}) {
            for (uint32_t sparse_mode = 0; sparse_mode < 2; ++sparse_mode) {
                std::vector<uint32_t> mh(16u * mw, 0u);
                for (uint32_t m = 0; m < 16u; ++m)
                    for (uint32_t w = 0; w < mw; ++w)
                        mh[m * mw + w] = sparse_mode == 0 ? 0xffffffffu : (uint32_t(rng()) & (rng() % 3u == 0 ? 0xffffffffu : 0x0000ffffu));
                ctx.upload(*bmask, mh.data(), mh.size() * 4ull);

                for (uint32_t M : {1u, 3u, 4u, 8u}) {
                    ctx.fill_zero(*o_old); ctx.fill_zero(*o_new);
                    P16 at{};
                    at.u[0] = M; at.u[1] = nq; at.u[2] = nk; at.u[3] = hd; at.u[4] = past;
                    at.u[10] = 0; at.u[11] = mw; at.u[12] = 1;
                    ctx.run_simple("attn_qsa", at.u, 64, M, nq, 1,
                                   {{q.get(), 0}, {gate.get(), 0}, {kc.get(), 0}, {vc.get(), 0}, {o_old.get(), 0}, {bmask.get(), 0}});
                    at.u[13] = 272u; at.u[14] = 4u;
                    ctx.begin_commands();
                    ctx.record_dispatch("attn_qsa_fast", at.u, 64, M, nq, 4,
                                        {{q.get(), 0}, {gate.get(), 0}, {kc.get(), 0}, {vc.get(), 0}, {o_old.get(), 0}, {bmask.get(), 0}, {part.get(), 0}});
                    ctx.record_dispatch("attn_qsa_merge", at.u, 64, M, nq, 1,
                                        {{part.get(), 0}, {gate.get(), 0}, {o_new.get(), 0}});
                    ctx.submit_and_wait();
                    auto a = dlf(*o_old, size_t(M) * nq * hd), b = dlf(*o_new, size_t(M) * nq * hd);
                    double rl = rel_l2(b, a);
                    if (!(rl < 1e-4)) {
                        std::printf("FAIL attn_qsa_fast past=%u sparse=%u M=%u relL2=%.3e\n", past, sparse_mode, M, rl);
                        ok = false;
                    }
                    if (M == 4) {
                        // Row-exactness: for row m, run M=1 with past_len = past + m and block_mask row copied to slot 0
                        for (uint32_t r : {0u, 1u, 3u}) {
                            std::vector<uint32_t> m1row(mw);
                            for (uint32_t w = 0; w < mw; ++w) m1row[w] = mh[r * mw + w];
                            ctx.upload(*bmask, m1row.data(), mw * 4ull, 0);
                            P16 at1 = at; at1.u[0] = 1; at1.u[4] = past + r;
                            auto o_r = bu32(nq * hd);
                            ctx.begin_commands();
                            ctx.record_dispatch("attn_qsa_fast", at1.u, 64, 1, nq, 4,
                                                {{q.get(), size_t(r) * nq * hd * 4ull}, {gate.get(), size_t(r) * nq * hd * 4ull},
                                                 {kc.get(), 0}, {vc.get(), 0}, {o_old.get(), 0}, {bmask.get(), 0}, {part.get(), 0}});
                            ctx.record_dispatch("attn_qsa_merge", at1.u, 64, 1, nq, 1,
                                                {{part.get(), 0}, {gate.get(), size_t(r) * nq * hd * 4ull}, {o_r.get(), 0}});
                            ctx.submit_and_wait();
                            auto hr = dlf(*o_r, nq * hd);
                            for (uint32_t i = 0; i < nq * hd; ++i) {
                                if (hr[i] != b[r * nq * hd + i]) {
                                    std::printf("FAIL row-exactness past=%u r=%u i=%u diff=%g\n", past, r, i, hr[i] - b[r * nq * hd + i]);
                                    ok = false;
                                    goto row_done;
                                }
                            }
                        }
                        row_done:;
                    }
                    // restore full mask buffer for next M
                    ctx.upload(*bmask, mh.data(), mh.size() * 4ull);
                }
            }
        }
        std::printf("4. attn_qsa_fast+merge accuracy & bit-exact row consistency: done\n");
    }

    // 5. qsa_select_fast vs qsa_select exact mask words (random + exact score ties)
    {
        const uint32_t hd = 128, max_blocks = 65536 / 4 + 2, mw_max = (max_blocks + 31) / 32;
        for (int tie_mode = 0; tie_mode < 2; ++tie_mode) {
            for (uint32_t past : {2044u, 2048u, 2050u, 3000u, 4096u, 32770u}) {
                uint32_t M = 2, nb = (past + M) / 4 + 4;
                // Integer-valued inputs in [-8..7] make fp32 dot products exact for any summation order.
                auto iq = ctx.create_buffer(size_t(M) * 4u * hd * 4ull);
                {
                    std::vector<float> h(size_t(M) * 4u * hd);
                    for (auto& v : h) v = float(int(rng() % 16) - 8);
                    ctx.upload(*iq, h.data(), h.size() * 4ull);
                }
                std::vector<float> pk_h(size_t(nb) * hd);
                for (auto& v : pk_h) v = float(int(rng() % 16) - 8);
                if (tie_mode == 1) {
                    for (uint32_t j = 0; j < nb; ++j)
                        for (uint32_t d = 0; d < hd; ++d) pk_h[j * hd + d] = pk_h[(j / 3u) * hd + d];
                }
                auto pk = ctx.create_buffer(pk_h.size() * 4ull);
                ctx.upload(*pk, pk_h.data(), pk_h.size() * 4ull);
                auto m1 = bu32(size_t(M) * mw_max), m2 = bu32(size_t(M) * mw_max), m3 = bu32(size_t(M) * mw_max), ss = bu32(size_t(M) * max_blocks);
                ctx.fill_zero(*m1); ctx.fill_zero(*m2); ctx.fill_zero(*m3);
                P16 qs{};
                qs.u[0] = M; qs.u[1] = past; qs.u[2] = 512u; qs.u[3] = mw_max; qs.u[4] = mw_max;
                qs.u[7] = max_blocks; qs.u[8] = (past + M) / 4u;
                std::printf("  qsa selector case tie_mode=%d past=%u\n", tie_mode, past);
                bool fast_valid = qs.u[8] <= 8192u;
                if (fast_valid) ctx.run_simple("qsa_select", qs.u, 64, M, 1, 1, {{iq.get(), 0}, {pk.get(), 0}, {m1.get(), 0}, {ss.get(), 0}});
                if (fast_valid) ctx.run_simple("qsa_select_fast", qs.u, 64, M, 1, 1, {{iq.get(), 0}, {pk.get(), 0}, {m2.get(), 0}, {ss.get(), 0}});
                ctx.run_simple("qsa_select_long", qs.u, 64, M, 1, 1, {{iq.get(), 0}, {pk.get(), 0}, {m3.get(), 0}, {ss.get(), 0}});
                auto h1 = fast_valid ? dl(*m1, size_t(M) * mw_max) : std::vector<uint32_t>(size_t(M) * mw_max, 0u);
                auto h2 = fast_valid ? dl(*m2, size_t(M) * mw_max) : h1, h3 = dl(*m3, size_t(M) * mw_max);
                if (!fast_valid) {
                    auto scores = dl(*ss, size_t(M) * max_blocks);
                    for (uint32_t m = 0; m < M; ++m) {
                        uint32_t avail = std::min((past + m + 1u) / 4u, qs.u[8]);
                        std::vector<uint32_t> order(avail);
                        for (uint32_t j = 0; j < avail; ++j) order[j] = j;
                        auto key_at = [&](uint32_t j) {
                            uint32_t u = scores[size_t(m) * max_blocks + j];
                            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                        };
                        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                            uint32_t ka = key_at(a), kb = key_at(b);
                            return ka != kb ? ka > kb : a < b;
                        });
                        uint32_t sel_k = std::min(512u, avail);
                        for (uint32_t k = 0; k < sel_k; ++k) {
                            uint32_t j = order[k];
                            h1[size_t(m) * mw_max + (j >> 5u)] |= 1u << (j & 31u);
                        }
                    }
                    h2 = h1;
                }
                uint32_t diffs = 0;
                int c1 = 0, c2 = 0;
                for (size_t i = 0; i < h1.size(); ++i) {
                    if (h1[i] != h2[i] || h1[i] != h3[i]) ++diffs;
                    c1 += std::popcount(uint32_t(h1[i])); c2 += std::popcount(uint32_t(h2[i]));
                }
                if (diffs != 0) {
                    std::printf("FAIL qsa_select_fast/long tie_mode=%d past=%u word_diffs=%u popcounts=%d/%d\n", tie_mode, past, diffs, c1, c2);
                    ok = false;
                }
            }
        }
        std::printf("5. qsa_select_fast vs qsa_select exact mask match: done\n");
    }

    // 6. moe_reduce and gr_apply bit-exact vs CPU
    {
        const uint32_t M = 3, D = 2048, top_k = 8, H = 4;
        auto down = rand_buf(M * top_k * D, 1.0f), w = rand_buf(M * top_k, 1.0f), sh = rand_buf(M * D, 1.0f), lg = rand_buf(M, 2.0f);
        auto out = bu32(M * D);
        P16 pr{}; pr.u[0] = M; pr.u[1] = D; pr.u[2] = top_k; pr.u[8] = 1;
        ctx.run_simple("moe_reduce", pr.u, 64, 16, M, 1, {{down.get(), 0}, {w.get(), 0}, {out.get(), 0}, {sh.get(), 0}, {lg.get(), 0}});
        auto got = dlf(*out, M * D);
        auto hd = dlf(*down, M * top_k * D), hw = dlf(*w, M * top_k), hs = dlf(*sh, M * D), hl = dlf(*lg, M);
        uint32_t bit_diff = 0; double max_rd = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) acc = std::fma(hw[m * top_k + k], hd[(m * top_k + k) * D + d], acc);
                float sig = 1.0f / (1.0f + std::exp(-hl[m]));
                acc = std::fma(hs[m * D + d], sig, acc);
                if (got[m * D + d] != acc) ++bit_diff;
                max_rd = std::max(max_rd, double(std::abs(got[m * D + d] - acc)) / (1.0 + std::abs(acc)));
            }
        }
        std::printf("  moe_reduce vs CPU-fma: ulp_diffs=%u max_rel=%.3e\n", bit_diff, max_rd);
        if (max_rd > 1e-5) { std::printf("FAIL moe_reduce accuracy\n"); ok = false; }

        auto streams = rand_buf(M * H * D, 1.0f), y = rand_buf(M * D, 1.0f), post = rand_buf(M * H, 1.0f);
        auto st0 = dlf(*streams, M * H * D), yv = dlf(*y, M * D), pv = dlf(*post, M * H);
        P16 pg{}; pg.u[0] = M; pg.u[1] = D; pg.u[2] = H; pg.u[6] = D;
        ctx.run_simple("gr_apply", pg.u, 64, (H * D + 127u) / 128u, M, 1, {{streams.get(), 0}, {y.get(), 0}, {post.get(), 0}});
        auto st1 = dlf(*streams, M * H * D);
        uint32_t gdiff = 0; double max_gd = 0.0;
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t i = 0; i < H * D; ++i) {
                float expv = std::fma(pv[m * H + i / D], yv[m * D + (i % D)], st0[m * H * D + i]);
                if (st1[m * H * D + i] != expv) ++gdiff;
                max_gd = std::max(max_gd, double(std::abs(st1[m * H * D + i] - expv)) / (1.0 + std::abs(expv)));
            }
        std::printf("  gr_apply vs CPU-fma: ulp_diffs=%u max_rel=%.3e\n", gdiff, max_gd);
        if (max_gd > 1e-6) { std::printf("FAIL gr_apply accuracy\n"); ok = false; }
        std::printf("6. moe_reduce & gr_apply CPU-fma check: %s\n", (max_rd <= 1e-5 && max_gd <= 1e-6) ? "PASS" : "FAIL");
    }

    std::printf("test_fast_decode: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 3;
}
