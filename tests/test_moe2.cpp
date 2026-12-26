#include "exl3.hpp"
#include "half.hpp"
#include "vk_context.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        se += d * d; sr += double(a[i]) * double(a[i]);
    }
    return std::sqrt(se / std::max(1e-20, sr));
}

static void exl3_fwd_cpu(const Exl3Matrix& m, const std::vector<float>& x_rows, int M, const std::vector<float>& wc,
                         std::vector<float>& out) {
    int K = m.in_features, N = m.out_features;
    out.assign(size_t(M) * N, 0.0f);
    std::vector<float> xh(size_t(M) * K), yh(size_t(M) * N);
    for (int r = 0; r < M; ++r) {
        for (int kb = 0; kb < K; kb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = x_rows[size_t(r) * K + kb + i] * m.suh[kb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) xh[size_t(r) * K + kb + i] = outb[i];
        }
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += double(xh[size_t(r) * K + k]) * double(wc[size_t(k) * N + n]);
            yh[size_t(r) * N + n] = float(s);
        }
        for (int nb = 0; nb < N; nb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = yh[size_t(r) * N + nb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) out[size_t(r) * N + nb + i] = outb[i] * m.svh[nb + i];
        }
    }
}

static void record_moe(VkContext& ctx, int variant, uint32_t MT, uint32_t M, uint32_t R, uint32_t E, uint32_t D, uint32_t K, uint32_t inter,
                       uint32_t top_k, uint32_t gsuh, uint32_t usuh, uint32_t dsuh,
                       uint32_t gsvh, uint32_t usvh, uint32_t dsvh,
                       const std::shared_ptr<GpuBuffer>& x, const std::shared_ptr<GpuBuffer>& rsel,
                       const std::shared_ptr<GpuBuffer>& rw, const std::shared_ptr<GpuBuffer>& slab,
                       const std::shared_ptr<GpuBuffer>& meta, const std::shared_ptr<GpuBuffer>& msuh,
                       const std::shared_ptr<GpuBuffer>& msvh, const std::shared_ptr<GpuBuffer>& lut,
                       const std::shared_ptr<GpuBuffer>& gu_had, const std::shared_ptr<GpuBuffer>& gu_out,
                       const std::shared_ptr<GpuBuffer>& down_out, const std::shared_ptr<GpuBuffer>& gdesc,
                       const std::shared_ptr<GpuBuffer>& ord, const std::shared_ptr<GpuBuffer>& inv,
                       const std::shared_ptr<GpuBuffer>& mout, const std::shared_ptr<GpuBuffer>& shd,
                       const std::shared_ptr<GpuBuffer>& shlg) {
    uint32_t max_groups = R / MT + E + 2u;
    P16 gb{}; gb.u[0] = R; gb.u[1] = E; gb.u[2] = MT;
    ctx.record_dispatch("moe_wm_group_build", gb.u, 64, 1, 1, 1,
                        {{rsel.get(), 0}, {gdesc.get(), 0}, {ord.get(), 0}, {inv.get(), 0}});
    P16 gh{}; gh.u[0] = R; gh.u[1] = K; gh.u[3] = gsuh; gh.u[5] = D; gh.u[6] = top_k; gh.u[8] = usuh;
    uint32_t gj = R * (K / 128u);
    ctx.record_dispatch("moe_pf_gather_had", gh.u, 64, (gj + 7u) / 8u, 1, 1,
                        {{x.get(), 0}, {msuh.get(), 0}, {gu_had.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
    P16 mg{}; mg.u[0] = R; mg.u[1] = K; mg.u[2] = inter; mg.u[3] = K / 8u; mg.u[4] = R * (K / 8u); mg.u[5] = R * inter; mg.u[6] = 1u; mg.u[7] = MT;
    const char* g3 = (variant == 2) ? "moe_wmma2_b3" : ((variant == 5) ? "moe_wmma5_b3" : ((variant == 4) ? "moe_wmma4_b3" : "moe_group_wmma_b3"));
    ctx.record_dispatch(g3, mg.u, 64, (inter + 127u) / 128u, max_groups, 2,
                        {{slab.get(), 0}, {meta.get(), 0}, {gdesc.get(), 0}, {gu_had.get(), 0}, {lut.get(), 0}, {gu_out.get(), 0}, {meta.get(), 1024 * 4}});
    P16 ac{}; ac.u[0] = R; ac.u[1] = inter; ac.u[2] = gsvh; ac.u[3] = usvh; ac.u[4] = dsuh; ac.u[5] = 0;
    uint32_t aj = R * (inter / 128u);
    ctx.record_dispatch("moe_pf_act", ac.u, 64, (aj + 7u) / 8u, 1, 1,
                        {{gu_out.get(), 0}, {msvh.get(), 0}, {msuh.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
    P16 md{}; md.u[0] = R; md.u[1] = inter; md.u[2] = D; md.u[3] = inter / 8u; md.u[4] = 0; md.u[5] = 0; md.u[6] = 1u; md.u[7] = MT;
    const char* g4 = (variant == 2) ? "moe_wmma2_b4" : ((variant == 5) ? "moe_wmma5_b4" : ((variant == 4) ? "moe_wmma4_b4" : "moe_group_wmma_b4"));
    ctx.record_dispatch(g4, md.u, 64, (D + 127u) / 128u, max_groups, 1,
                        {{slab.get(), 0}, {meta.get(), 2048 * 4}, {gdesc.get(), 0}, {gu_out.get(), 0}, {lut.get(), 0}, {down_out.get(), 0}, {meta.get(), 0}});
    P16 rd{}; rd.u[0] = M; rd.u[1] = D; rd.u[2] = top_k; rd.u[3] = dsvh; rd.u[8] = 1;
    uint32_t rj = M * (D / 128u);
    ctx.record_dispatch("moe_pf_reduce_had", rd.u, 64, (rj + 7u) / 8u, 1, 1,
                        {{down_out.get(), 0}, {rsel.get(), 0}, {rw.get(), 0}, {inv.get(), 0}, {msvh.get(), 0}, {mout.get(), 0}, {shd.get(), 0}, {shlg.get(), 0}});
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    ctx.gpu_timestamps_enabled = true;
    ctx.skip_redundant_binds = true;
    bool ok = true;
    std::mt19937 rng(321);

    const uint32_t D = 2048, K = 2048, inter = 512, top_k = 8;
    const bool bench_only = std::getenv("MOE_BENCH_ONLY") != nullptr;
    const uint32_t bench_m = std::getenv("MOE_BENCH_M") ? uint32_t(std::atoi(std::getenv("MOE_BENCH_M"))) : 0u;
    for (uint32_t E : {64u, 256u}) {
        if (bench_only && E != 256u) continue;
        bool is_bench = (E == 256u);
        std::vector<Exl3Matrix> gm(E), um(E), dm(E);
        std::vector<uint32_t> slab_u32, meta_h(65536, 0);
        auto add_mat = [&](Exl3Matrix& m, int Kin, int Nin, int bits) {
            m.in_features = Kin; m.out_features = Nin; m.bits = bits; m.cb = 1;
            m.trellis.resize(size_t(Kin / 16) * (Nin / 16) * (16 * bits));
            for (auto& v : m.trellis) v = uint16_t(rng());
            m.suh.resize(Kin); m.svh.resize(Nin);
            for (auto& v : m.suh) v = 0.8f + float(rng() % 1000) / 1000.0f;
            for (auto& v : m.svh) v = 0.8f + float(rng() % 1000) / 1000.0f;
        };
        for (uint32_t e = 0; e < E; ++e) { add_mat(gm[e], K, inter, 3); add_mat(um[e], K, inter, 3); add_mat(dm[e], inter, D, 4); }
        auto push_u32_vec = [&](const Exl3Matrix& m) {
            uint32_t off = uint32_t(slab_u32.size());
            for (size_t i = 0; i < m.trellis.size(); i += 2)
                slab_u32.push_back(uint32_t(m.trellis[i]) | (uint32_t(m.trellis[i + 1]) << 16));
            return off;
        };
        for (uint32_t e = 0; e < E; ++e) { meta_h[e] = push_u32_vec(gm[e]); meta_h[1024+e] = push_u32_vec(um[e]); meta_h[2048+e] = push_u32_vec(dm[e]); }
        auto b_slab = ctx.create_buffer(slab_u32.size() * 4ull);
        ctx.upload(*b_slab, slab_u32.data(), slab_u32.size() * 4ull);
        auto b_meta = ctx.create_buffer(meta_h.size() * 4ull);
        ctx.upload(*b_meta, meta_h.data(), meta_h.size() * 4ull);

        std::vector<float> msuh_h(size_t(E) * K * 2 + size_t(E) * inter, 1.0f), msvh_h(size_t(E) * inter * 2 + size_t(E) * D, 1.0f);
        for (uint32_t e = 0; e < E; ++e) {
            std::copy(gm[e].suh.begin(), gm[e].suh.end(), msuh_h.begin() + size_t(e) * K);
            std::copy(um[e].suh.begin(), um[e].suh.end(), msuh_h.begin() + size_t(E) * K + size_t(e) * K);
            std::copy(dm[e].suh.begin(), dm[e].suh.end(), msuh_h.begin() + size_t(2 * E) * K + size_t(e) * inter);
            std::copy(gm[e].svh.begin(), gm[e].svh.end(), msvh_h.begin() + size_t(e) * inter);
            std::copy(um[e].svh.begin(), um[e].svh.end(), msvh_h.begin() + size_t(E) * inter + size_t(e) * inter);
            std::copy(dm[e].svh.begin(), dm[e].svh.end(), msvh_h.begin() + size_t(2 * E) * inter + size_t(e) * D);
        }
        uint32_t gsuh_off = 0, usuh_off = E * K, dsuh_off = uint32_t(2 * E) * K;
        uint32_t gsvh_off = 0, usvh_off = E * inter, dsvh_off = uint32_t(2 * E) * inter;
        auto b_msuh = ctx.create_buffer(msuh_h.size() * 4ull), b_msvh = ctx.create_buffer(msvh_h.size() * 4ull);
        ctx.upload(*b_msuh, msuh_h.data(), msuh_h.size() * 4ull);
        ctx.upload(*b_msvh, msvh_h.data(), msvh_h.size() * 4ull);
        auto b_lut = ctx.create_buffer(65536 * 4ull);

        if (!is_bench) {
            for (bool v2 : {true}) {
                (void)v2;
                for (uint32_t MT : {128u}) {
                    for (uint32_t M : {16u, 33u, 64u}) {
                        uint32_t R = M * top_k;
                        auto x = ctx.create_buffer(size_t(M) * D * 4);
                        std::vector<float> xh(size_t(M) * D);
                        for (auto& v : xh) v = float(int(rng() % 2000) - 1000) * 0.0001f;
                        ctx.upload(*x, xh.data(), xh.size() * 4ull);
                        auto rlog = ctx.create_buffer(size_t(M) * E * 4), rsel = ctx.create_buffer(size_t(R) * 4), rw = ctx.create_buffer(size_t(R) * 4);
                        {
                            std::vector<float> rl(size_t(M) * E);
                            for (auto& v : rl) v = float(int(rng() % 2000) - 1000) * 0.01f;
                            ctx.upload(*rlog, rl.data(), rl.size() * 4ull);
                        }
                        P16 tp{}; tp.u[0] = M; tp.u[1] = E; tp.u[2] = top_k;
                        ctx.run_simple("moe_topk", tp.u, 64, M, 1, 1, {{rlog.get(), 0}, {rsel.get(), 0}, {rw.get(), 0}});
                        auto gu_had = ctx.create_buffer(size_t(2) * R * K * 2), gu_out = ctx.create_buffer(size_t(2) * R * inter * 2), down_out = ctx.create_buffer(size_t(R) * D * 2);
                        auto gdesc = ctx.create_buffer(65536 * 4ull), ord = ctx.create_buffer(R * 4), inv = ctx.create_buffer(R * 4);
                        auto mout = ctx.create_buffer(size_t(M) * D * 4), shd = ctx.create_buffer(size_t(M) * D * 4), shlg = ctx.create_buffer(size_t(M) * 4);
                        {
                            std::vector<float> s1(size_t(M) * D, 0.05f), s2(size_t(M), 0.1f);
                            ctx.upload(*shd, s1.data(), s1.size() * 4ull); ctx.upload(*shlg, s2.data(), s2.size() * 4ull);
                        }
                        ctx.begin_commands();
                        record_moe(ctx, std::getenv("MOE_VARIANT") ? std::atoi(std::getenv("MOE_VARIANT")) : 5, MT, M, R, E, D, K, inter, top_k, gsuh_off, usuh_off, dsuh_off, gsvh_off, usvh_off, dsvh_off,
                                   x, rsel, rw, b_slab, b_meta, b_msuh, b_msvh, b_lut, gu_had, gu_out, down_out, gdesc, ord, inv, mout, shd, shlg);
                        ctx.submit_and_wait();

                        std::vector<float> got, rw_h;
                        got.resize(size_t(M)*D); rw_h.resize(size_t(R));
                        std::vector<uint32_t> rsel_h;
                        rsel_h.resize(size_t(R));
                        ctx.download(*mout, got.data(), got.size()*4);
                        ctx.download(*rsel, rsel_h.data(), rsel_h.size()*4);
                        ctx.download(*rw, rw_h.data(), rw_h.size()*4);
                        std::vector<std::vector<float>> wcg(E), wcu(E), wcd(E);
                        for (uint32_t e = 0; e < E; ++e) { wcg[e] = exl3_decode_wcode(gm[e]); wcu[e] = exl3_decode_wcode(um[e]); wcd[e] = exl3_decode_wcode(dm[e]); }
                        std::vector<float> ref(size_t(M)*D, 0.0f);
                        std::vector<std::vector<float>> g_rows, u_rows, gx, d_rows;
                        g_rows.resize(size_t(R)); u_rows.resize(size_t(R)); gx.resize(size_t(R)); d_rows.resize(size_t(R), std::vector<float>(D));
                        for (uint32_t i = 0; i < R; ++i) {
                            uint32_t m = i / top_k, e = rsel_h[i];
                            std::vector<float> xx(xh.begin() + size_t(m)*D, xh.begin() + size_t(m+1)*D);
                            exl3_fwd_cpu(gm[e], xx, 1, wcg[e], g_rows[i]);
                            exl3_fwd_cpu(um[e], xx, 1, wcu[e], u_rows[i]);
                            std::vector<float> mid(inter);
                            for (uint32_t j = 0; j < inter; ++j) { float g = g_rows[i][j]; mid[j] = (g / (1.0f + std::exp(-g))) * u_rows[i][j]; }
                            gx[i] = mid;
                            exl3_fwd_cpu(dm[e], gx[i], 1, wcd[e], d_rows[i]);
                            for (uint32_t d = 0; d < D; ++d) ref[size_t(m)*D + d] += rw_h[i] * d_rows[i][d];
                        }
                        for (uint32_t d = 0; d < D; ++d) for (uint32_t m = 0; m < M; ++m) ref[size_t(m)*D+d] += 0.05f / (1.0f + std::exp(-0.1f));
                        double rl = rel_l2(ref, got);
                        std::printf("v2 MT=%u M=%u E=%u: relL2=%.3e\n", MT, M, E, rl);
                        if (!(rl < 8e-3)) ok = false;
                    }
                }
            }
        } else {
            for (uint32_t MT : {128u}) {
                for (uint32_t M : {2987u, 4096u}) {
                    if (bench_m != 0u && M != bench_m) continue;
                    uint32_t R = M * top_k;
                    auto x = ctx.create_buffer(size_t(M) * D * 4);
                    std::vector<float> xh(size_t(M) * D, 0.001f);
                    ctx.upload(*x, xh.data(), xh.size() * 4ull);
                    auto rlog = ctx.create_buffer(size_t(M) * E * 4), rsel = ctx.create_buffer(size_t(R) * 4), rw = ctx.create_buffer(size_t(R) * 4);
                    {
                        std::vector<float> rl(size_t(M) * E);
                        for (size_t i = 0; i < rl.size(); ++i) rl[i] = std::sin(float(i) * 0.713f) * 3.0f;
                        ctx.upload(*rlog, rl.data(), rl.size() * 4ull);
                    }
                    P16 tp{}; tp.u[0] = M; tp.u[1] = E; tp.u[2] = top_k;
                    ctx.run_simple("moe_topk", tp.u, 64, M, 1, 1, {{rlog.get(), 0}, {rsel.get(), 0}, {rw.get(), 0}});
                    auto gu_had = ctx.create_buffer(size_t(2) * R * K * 2), gu_out = ctx.create_buffer(size_t(2) * R * inter * 2), down_out = ctx.create_buffer(size_t(R) * D * 2);
                    auto gdesc = ctx.create_buffer(65536 * 4ull), ord = ctx.create_buffer(R * 4), inv = ctx.create_buffer(R * 4);
                    auto mout = ctx.create_buffer(size_t(M) * D * 4), shd = ctx.create_buffer(size_t(M) * D * 4), shlg = ctx.create_buffer(size_t(M) * 4);

                    auto rec = [&]() {
                        record_moe(ctx, 5, MT, M, R, E, D, K, inter, top_k, gsuh_off, usuh_off, dsuh_off, gsvh_off, usvh_off, dsvh_off,
                                   x, rsel, rw, b_slab, b_meta, b_msuh, b_msvh, b_lut, gu_had, gu_out, down_out, gdesc, ord, inv, mout, shd, shlg);
                    };
                    double best = 1e9;
                    for (int t = 0; t < 5; ++t) {
                        ctx.begin_commands();
                        for (int i = 0; i < 5; ++i) rec();
                        ctx.submit_and_wait();
                        best = std::min(best, ctx.last_gpu_submit_ms / 5.0);
                    }
                    std::printf("  MT=%u M=%u v2 6-kernel MoE layer: %.3f ms -> 40 layers %.1f ms\n", MT, M, best, best * 40.0);
                    // per kernel:
                    for (int k = 0; k < 6; ++k) {
                        auto one = [&]() {
                            uint32_t max_groups = R / MT + E + 2u;
                            P16 u{};
                            if (k == 0) { u.u[0]=R; u.u[1]=E; u.u[2]=MT; ctx.record_dispatch("moe_wm_group_build", u.u, 64, 1,1,1, {{rsel.get(),0},{gdesc.get(),0},{ord.get(),0},{inv.get(),0}}); }
                            else if (k == 1) { u.u[0]=R; u.u[1]=K; u.u[3]=gsuh_off; u.u[5]=D; u.u[6]=top_k; u.u[8]=usuh_off; uint32_t gj=R*(K/128u); ctx.record_dispatch("moe_pf_gather_had", u.u, 64, (gj+7u)/8u,1,1, {{x.get(),0},{b_msuh.get(),0},{gu_had.get(),0},{ord.get(),0},{rsel.get(),0}}); }
                            else if (k == 2) { u.u[0]=R; u.u[1]=K; u.u[2]=inter; u.u[3]=K/8u; u.u[4]=R*(K/8u); u.u[5]=R*inter; u.u[6]=1u; u.u[7]=MT; ctx.record_dispatch("moe_wmma5_b3", u.u, 64, (inter+127u)/128u, max_groups, 2, {{b_slab.get(),0},{b_meta.get(),0},{gdesc.get(),0},{gu_had.get(),0},{b_lut.get(),0},{gu_out.get(),0},{b_meta.get(),1024*4}}); }
                            else if (k == 3) { u.u[0]=R; u.u[1]=inter; u.u[2]=gsvh_off; u.u[3]=usvh_off; u.u[4]=dsuh_off; uint32_t aj=R*(inter/128u); ctx.record_dispatch("moe_pf_act", u.u, 64, (aj+7u)/8u,1,1, {{gu_out.get(),0},{b_msvh.get(),0},{b_msuh.get(),0},{ord.get(),0},{rsel.get(),0}}); }
                            else if (k == 4) { u.u[0]=R; u.u[1]=inter; u.u[2]=D; u.u[3]=inter/8u; u.u[6]=1u; u.u[7]=MT; ctx.record_dispatch("moe_wmma5_b4", u.u, 64, (D+127u)/128u, max_groups, 1, {{b_slab.get(),0},{b_meta.get(),2048*4},{gdesc.get(),0},{gu_out.get(),0},{b_lut.get(),0},{down_out.get(),0},{b_meta.get(),0}}); }
                            else { u.u[0]=M; u.u[1]=D; u.u[2]=top_k; u.u[3]=dsvh_off; u.u[8]=1u; uint32_t rj=M*(D/128u); ctx.record_dispatch("moe_pf_reduce_had", u.u, 64, (rj+7u)/8u,1,1, {{down_out.get(),0},{rsel.get(),0},{rw.get(),0},{inv.get(),0},{b_msvh.get(),0},{mout.get(),0},{shd.get(),0},{shlg.get(),0}}); }
                        };
                        double bk = 1e9;
                        for (int t = 0; t < 5; ++t) {
                            ctx.begin_commands();
                            for (int i = 0; i < 10; ++i) one();
                            ctx.submit_and_wait();
                            bk = std::min(bk, ctx.last_gpu_submit_ms / 10.0);
                        }
                        std::printf("    k%d: %.3f ms\n", k, bk);
                    }
                }
            }
        }
    }
    std::printf("test_moe2: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 3;
}
