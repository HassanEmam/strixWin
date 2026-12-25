#include "vk_context.hpp"
#include "half.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }
static float sig_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return float(std::sqrt(num / (den + 1e-30)));
}

int main() {
    VkContext ctx;
    ctx.init(false, -1);
    bool ok = true;

    // 1. gdn_recur_reg vs gdn_recur
    {
        const uint32_t nk = 16, nv = 32, dk = 128, dv = 128;
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (uint32_t M : {1u, 3u, 16u, 64u}) {
            for (uint32_t save_hist : {0u, 1u}) {
                std::vector<float> qkv(size_t(M) * 8192), ba(size_t(M) * nv * 2), s0(size_t(nv) * dk * dv);
                for (auto& v : qkv) v = dist(rng);
                for (size_t i = 0; i < ba.size() / 2; ++i) {
                    ba[i] = 0.5f + 0.5f * dist(rng);                     // beta in (0, 1)
                    ba[i + size_t(M) * nv] = 0.9f + 0.05f * (dist(rng) + 1.0f); // expg ~ 0.85..1.0
                }
                for (auto& v : s0) v = 0.2f * dist(rng);

                auto bqkv = ctx.create_buffer(qkv.size() * 4);
                auto bba = ctx.create_buffer(ba.size() * 4);
                auto bs1 = ctx.create_buffer(s0.size() * 4), bs2 = ctx.create_buffer(s0.size() * 4);
                auto bo1 = ctx.create_buffer(size_t(M) * nv * dv * 4), bo2 = ctx.create_buffer(size_t(M) * nv * dv * 4);
                size_t hist_floats = size_t(M) * nv * dk * dv;
                auto bh1 = ctx.create_buffer(hist_floats * 4), bh2 = ctx.create_buffer(hist_floats * 4);
                ctx.upload(*bqkv, qkv.data(), qkv.size() * 4);
                ctx.upload(*bba, ba.data(), ba.size() * 4);
                ctx.upload(*bs1, s0.data(), s0.size() * 4);
                ctx.upload(*bs2, s0.data(), s0.size() * 4);
                ctx.fill_zero(*bo1); ctx.fill_zero(*bo2);
                ctx.fill_zero(*bh1); ctx.fill_zero(*bh2);

                P16 p{};
                p.u[0] = M; p.u[1] = nk; p.u[2] = nv; p.u[3] = dk; p.u[4] = dv;
                p.u[5] = 0; p.u[6] = 0; p.u[7] = M * nv; p.u[8] = 0; p.u[9] = 0; p.u[10] = 8192; p.u[11] = save_hist;

                std::vector<BufferBinding> b1 = {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs1.get(), 0}, {bo1.get(), 0}, {bh1.get(), 0}};
                std::vector<BufferBinding> b2 = {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs2.get(), 0}, {bo2.get(), 0}, {bh2.get(), 0}};
                ctx.run_simple("gdn_recur", p.u, 64, nv, 1, 1, b1);
                ctx.run_simple("gdn_recur_reg", p.u, 64, nv, 1, 1, b2);

                std::vector<float> o1(M * nv * dv), o2(M * nv * dv), ss1(s0.size()), ss2(s0.size()), hh1(hist_floats), hh2(hist_floats);
                ctx.download(*bo1, o1.data(), o1.size() * 4);
                ctx.download(*bo2, o2.data(), o2.size() * 4);
                ctx.download(*bs1, ss1.data(), ss1.size() * 4);
                ctx.download(*bs2, ss2.data(), ss2.size() * 4);
                double ho = 0.0, hs = 0.0, hh = 0.0;
                for (size_t i = 0; i < o1.size(); ++i) ho = std::max(ho, double(std::abs(o1[i] - o2[i])));
                for (size_t i = 0; i < ss1.size(); ++i) hs = std::max(hs, double(std::abs(ss1[i] - ss2[i])));
                if (save_hist) {
                    ctx.download(*bh1, hh1.data(), hh1.size() * 4);
                    ctx.download(*bh2, hh2.data(), hh2.size() * 4);
                    for (size_t i = 0; i < hh1.size(); ++i) hh = std::max(hh, double(std::abs(hh1[i] - hh2[i])));
                }
                float rlo = rel_l2(o2, o1), rls = rel_l2(ss2, ss1);
                std::printf("gdn_recur_reg M=%u hist=%u: out relL2=%.3e maxdiff=%.5f | state relL2=%.3e maxdiff=%.5f | hist maxdiff=%.5f\n",
                            M, save_hist, rlo, ho, rls, hs, hh);
                if (M == 1u && save_hist == 0u) {
                    std::vector<float> Sc(s0), ocpu(size_t(nv) * dv, 0.0f);
                    double h1max = 0.0, h2max = 0.0;
                    for (uint32_t head = 0; head < nv; ++head) {
                        uint32_t kh = head / (nv / nk);
                        float sq = 0.0f, sk = 0.0f;
                        for (uint32_t k = 0; k < dk; ++k) {
                            float qv = qkv[kh * dk + k], kv = qkv[(nk + kh) * dk + k];
                            sq += qv * qv; sk += kv * kv;
                        }
                        float iq = 1.0f / std::sqrt(sq + 1e-6f), ik = 1.0f / std::sqrt(sk + 1e-6f);
                        float beta = ba[head], eg = ba[M * nv + head];
                        for (uint32_t v = 0; v < dv; ++v) {
                            float vv = qkv[2 * nk * dk + head * dv + v];
                            float kvm = 0.0f;
                            for (uint32_t k = 0; k < dk; ++k) kvm += Sc[head * dk * dv + k * dv + v] * (qkv[(nk + kh) * dk + k] * ik);
                            float vnew = vv - kvm * eg;
                            float ov = 0.0f;
                            for (uint32_t k = 0; k < dk; ++k) {
                                size_t si = head * dk * dv + k * dv + v;
                                Sc[si] = Sc[si] * eg + beta * (qkv[(nk + kh) * dk + k] * ik) * vnew;
                                ov += Sc[si] * (qkv[kh * dk + k] * iq);
                            }
                            ocpu[head * dv + v] = ov / std::sqrt(float(dk));
                        }
                    }
                    for (size_t i = 0; i < o1.size(); ++i) {
                        h1max = std::max(h1max, double(std::abs(o1[i] - ocpu[i])));
                        h2max = std::max(h2max, double(std::abs(o2[i] - ocpu[i])));
                    }
                    std::printf("   vs CPU: gdn_recur maxdiff=%.6f  gdn_recur_reg maxdiff=%.6f\n", h1max, h2max);
                }
                if (rlo > 1e-3f || rls > 1e-3f || ho > 1e-3 || hs > 1e-3 || (save_hist && hh > 1e-3)) ok = false;
            }
        }
    }

    // 2. Fused convolution + register recurrence vs separate kernels
    {
        const uint32_t nk = 16, nv = 32, dk = 128, dv = 128;
        std::mt19937 rng(321);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        ctx.gpu_timestamps_enabled = true;
        for (uint32_t M : {1u, 3u, 4u}) {
            std::vector<float> qkv(size_t(M) * 8192), ba(size_t(M) * nv * 2), s0(size_t(nv) * dk * dv);
            std::vector<float> cw(8192 * 4), cs0(8192 * 3);
            for (auto& v : qkv) v = dist(rng);
            for (size_t i = 0; i < ba.size() / 2; ++i) {
                ba[i] = 0.5f + 0.5f * dist(rng);
                ba[i + size_t(M) * nv] = 0.9f + 0.05f * (dist(rng) + 1.0f);
            }
            for (auto& v : s0) v = 0.2f * dist(rng);
            for (auto& v : cw) v = 0.2f * dist(rng);
            for (auto& v : cs0) v = 0.1f * dist(rng);

            auto bq0 = ctx.create_buffer(qkv.size() * 4), bq1 = ctx.create_buffer(qkv.size() * 4);
            auto bba = ctx.create_buffer(ba.size() * 4);
            auto bs0 = ctx.create_buffer(s0.size() * 4), bs1 = ctx.create_buffer(s0.size() * 4);
            auto bo0 = ctx.create_buffer(size_t(M) * nv * dv * 4), bo1 = ctx.create_buffer(size_t(M) * nv * dv * 4);
            auto bw = ctx.create_buffer(cw.size() * 4);
            auto bc0 = ctx.create_buffer(cs0.size() * 4), bc1 = ctx.create_buffer(cs0.size() * 4);
            auto bd = ctx.create_buffer(1024);
            ctx.upload(*bq0, qkv.data(), qkv.size() * 4); ctx.upload(*bq1, qkv.data(), qkv.size() * 4);
            ctx.upload(*bba, ba.data(), ba.size() * 4);
            ctx.upload(*bs0, s0.data(), s0.size() * 4); ctx.upload(*bs1, s0.data(), s0.size() * 4);
            ctx.upload(*bw, cw.data(), cw.size() * 4);
            ctx.upload(*bc0, cs0.data(), cs0.size() * 4); ctx.upload(*bc1, cs0.data(), cs0.size() * 4);

            P16 cv{}; cv.u[0] = 8192; cv.u[1] = M;
            ctx.run_simple("gdn_conv", cv.u, 64, 128, 1, 1,
                           {{bq0.get(), 0}, {bw.get(), 0}, {bc0.get(), 0}, {bd.get(), 0}});
            P16 p{}; p.u[0] = M; p.u[1] = nk; p.u[2] = nv; p.u[3] = dk; p.u[4] = dv;
            p.u[7] = M * nv; p.u[10] = 8192;
            std::vector<BufferBinding> separate = {{bq0.get(), 0}, {bba.get(), 0}, {bba.get(), 0},
                                                   {bs0.get(), 0}, {bo0.get(), 0}, {bd.get(), 0}};
            std::vector<BufferBinding> fused = {{bq1.get(), 0}, {bba.get(), 0}, {bba.get(), 0},
                                                {bs1.get(), 0}, {bo1.get(), 0}, {bd.get(), 0}, {bw.get(), 0}, {bc1.get(), 0}};
            ctx.run_simple("gdn_recur_reg", p.u, 64, nv, 1, 1, separate);
            ctx.run_simple("gdn_recur_reg_conv", p.u, 64, nv, 1, 1, fused);

            std::vector<float> o1(size_t(M) * nv * dv), ss0(s0.size()), ss1(s0.size()), cc0(cs0.size()), cc1(cs0.size());
            std::vector<float> out0(size_t(M) * nv * dv);
            ctx.download(*bo0, out0.data(), out0.size() * 4); ctx.download(*bo1, o1.data(), o1.size() * 4);
            ctx.download(*bs0, ss0.data(), ss0.size() * 4); ctx.download(*bs1, ss1.data(), ss1.size() * 4);
            ctx.download(*bc0, cc0.data(), cc0.size() * 4); ctx.download(*bc1, cc1.data(), cc1.size() * 4);
            double mo = 0.0, ms = 0.0, mc = 0.0;
            for (size_t i = 0; i < o1.size(); ++i) mo = std::max(mo, double(std::abs(out0[i] - o1[i])));
            for (size_t i = 0; i < ss0.size(); ++i) ms = std::max(ms, double(std::abs(ss0[i] - ss1[i])));
            for (size_t i = 0; i < cc0.size(); ++i) mc = std::max(mc, double(std::abs(cc0[i] - cc1[i])));
            std::printf("gdn_recur_reg_conv M=%u: out maxdiff=%.3e state maxdiff=%.3e conv maxdiff=%.3e\n", M, mo, ms, mc);
            if (mo != 0.0 || ms != 0.0 || mc != 0.0) ok = false;

            auto run_sep = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) {
                    ctx.record_dispatch("gdn_conv", cv.u, 64, 128, 1, 1,
                                        {{bq0.get(), 0}, {bw.get(), 0}, {bc0.get(), 0}, {bd.get(), 0}});
                    ctx.record_dispatch("gdn_recur_reg", p.u, 64, nv, 1, 1, separate);
                }
                ctx.submit_and_wait();
            };
            auto run_fused = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) ctx.record_dispatch("gdn_recur_reg_conv", p.u, 64, nv, 1, 1, fused);
                ctx.submit_and_wait();
            };
            run_sep(); run_fused();
            double best_sep = 1e9, best_fused = 1e9;
            for (int rep = 0; rep < 7; ++rep) {
                run_sep(); best_sep = std::min(best_sep, ctx.last_gpu_submit_ms / 40.0);
                run_fused(); best_fused = std::min(best_fused, ctx.last_gpu_submit_ms / 40.0);
            }
            std::printf("  separate=%.3f ms fused=%.3f ms (%+.1f%%)\n",
                        best_sep, best_fused, (best_fused / best_sep - 1.0) * 100.0);
        }
    }

    // 3. Fused residual apply + HC normalization
    {
        const uint32_t D = 2048, H = 4, HD = D * H;
        std::mt19937 rng(654);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (uint32_t M : {1u, 3u, 4u}) {
            std::vector<float> streams(size_t(M) * HD), y(size_t(M) * D), post(size_t(M) * H), weights(HD);
            for (auto& v : streams) v = dist(rng);
            for (auto& v : y) v = dist(rng);
            for (auto& v : post) v = dist(rng);
            for (auto& v : weights) v = 0.1f * dist(rng);
            auto bs0 = ctx.create_buffer(streams.size() * 4), bs1 = ctx.create_buffer(streams.size() * 4);
            auto by = ctx.create_buffer(y.size() * 4), bp = ctx.create_buffer(post.size() * 4), bw = ctx.create_buffer(weights.size() * 4);
            auto bo0 = ctx.create_buffer(streams.size() * 4), bo1 = ctx.create_buffer(streams.size() * 4);
            ctx.upload(*bs0, streams.data(), streams.size() * 4); ctx.upload(*bs1, streams.data(), streams.size() * 4);
            ctx.upload(*by, y.data(), y.size() * 4); ctx.upload(*bp, post.data(), post.size() * 4);
            ctx.upload(*bw, weights.data(), weights.size() * 4);
            P16 pa{}; pa.u[0] = M; pa.u[1] = D; pa.u[2] = H; pa.u[6] = D;
            P16 gn{}; gn.u[0] = D; gn.u[1] = H; gn.u[2] = M; gn.u[6] = HD; gn.u[7] = HD; gn.u[8] = 1; gn.u[9] = 0x358637bd;
            P16 pf{}; pf.u[0] = M; pf.u[1] = D; pf.u[2] = H; pf.u[6] = D; pf.u[9] = 0x358637bd;
            std::vector<BufferBinding> apply = {{bs0.get(), 0}, {by.get(), 0}, {bp.get(), 0}};
            std::vector<BufferBinding> norm = {{bs0.get(), 0}, {bw.get(), 0}, {bo0.get(), 0}};
            std::vector<BufferBinding> fused = {{bs1.get(), 0}, {by.get(), 0}, {bp.get(), 0}, {bw.get(), 0}, {bo1.get(), 0}};
            ctx.run_simple("gr_apply", pa.u, 64, HD / 128u, M, 1, apply);
            ctx.run_simple("gr_norm", gn.u, 64, M, H, 1, norm);
            ctx.run_simple("gr_apply_norm", pf.u, 64, M, H, 1, fused);
            std::vector<float> st0(streams.size()), st1(streams.size()), o0(streams.size()), o1(streams.size());
            ctx.download(*bs0, st0.data(), st0.size() * 4); ctx.download(*bs1, st1.data(), st1.size() * 4);
            ctx.download(*bo0, o0.data(), o0.size() * 4); ctx.download(*bo1, o1.data(), o1.size() * 4);
            uint32_t stream_diffs = 0, out_diffs = 0;
            for (size_t i = 0; i < st0.size(); ++i) stream_diffs += st0[i] != st1[i];
            for (size_t i = 0; i < o0.size(); ++i) out_diffs += o0[i] != o1[i];
            std::printf("gr_apply_norm M=%u: stream_diffs=%u out_diffs=%u\n", M, stream_diffs, out_diffs);
            if (stream_diffs || out_diffs) ok = false;

            auto run_sep = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) {
                    ctx.record_dispatch("gr_apply", pa.u, 64, HD / 128u, M, 1, apply);
                    ctx.record_dispatch("gr_norm", gn.u, 64, M, H, 1, norm);
                }
                ctx.submit_and_wait();
            };
            auto run_fused = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) ctx.record_dispatch("gr_apply_norm", pf.u, 64, M, H, 1, fused);
                ctx.submit_and_wait();
            };
            run_sep(); run_fused();
            double best_sep = 1e9, best_fused = 1e9;
            for (int rep = 0; rep < 7; ++rep) {
                run_sep(); best_sep = std::min(best_sep, ctx.last_gpu_submit_ms / 40.0);
                run_fused(); best_fused = std::min(best_fused, ctx.last_gpu_submit_ms / 40.0);
            }
            std::printf("  separate=%.4f ms fused=%.4f ms (%+.1f%%)\n",
                        best_sep, best_fused, (best_fused / best_sep - 1.0) * 100.0);
        }
    }

    // 4. gr_fn_q8 + gr_up_q8_gate vs CPU reference on the quantized weights
    {
        const uint32_t D = 2048, H = 4, rank = 256, K = H * D;
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

        auto quant_row = [](const std::vector<float>& src, size_t off, uint32_t k, std::vector<int8_t>& dst, size_t doff) -> float {
            float amax = 1e-12f;
            for (uint32_t i = 0; i < k; ++i) amax = std::max(amax, std::abs(src[off + i]));
            float sc = amax / 127.0f;
            for (uint32_t i = 0; i < k; ++i) {
                int q = int(std::lrint(src[off + i] / sc));
                q = std::max(-127, std::min(127, q));
                dst[doff + i] = int8_t(q);
            }
            return sc;
        };

        for (uint32_t M : {1u, 3u, 4u}) {
            std::vector<float> normed(size_t(M) * K), down_f(size_t(rank) * K), inj_f(size_t(H) * K), up_f(size_t(H * D) * rank);
            for (auto& v : normed) v = dist(rng);
            for (auto& v : down_f) v = dist(rng);
            for (auto& v : inj_f) v = dist(rng);
            for (auto& v : up_f) v = dist(rng);

            std::vector<int8_t> fn_q(size_t(rank + H) * K), up_q(size_t(H * D) * rank);
            std::vector<float> fn_sc(rank + H), up_sc(H * D);
            for (uint32_t r = 0; r < rank; ++r) fn_sc[r] = quant_row(down_f, size_t(r) * K, K, fn_q, size_t(r) * K);
            for (uint32_t r = 0; r < H; ++r) fn_sc[rank + r] = quant_row(inj_f, size_t(r) * K, K, fn_q, size_t(rank + r) * K);
            for (uint32_t c = 0; c < H * D; ++c) up_sc[c] = quant_row(up_f, size_t(c) * rank, rank, up_q, size_t(c) * rank);

            auto bn = ctx.create_buffer(normed.size() * 4);
            auto bfn = ctx.create_buffer(fn_q.size());
            auto bfsc = ctx.create_buffer(fn_sc.size() * 4);
            auto bup = ctx.create_buffer(up_q.size());
            auto busc = ctx.create_buffer(up_sc.size() * 4);
            auto bdm = ctx.create_buffer(size_t(M) * rank * 4);
            auto bpost = ctx.create_buffer(size_t(M) * H * 4);
            auto bmix = ctx.create_buffer(size_t(M) * D * 4);
            ctx.upload(*bn, normed.data(), normed.size() * 4);
            ctx.upload(*bfn, fn_q.data(), fn_q.size());
            ctx.upload(*bfsc, fn_sc.data(), fn_sc.size() * 4);
            ctx.upload(*bup, up_q.data(), up_q.size());
            ctx.upload(*busc, up_sc.data(), up_sc.size() * 4);

            P16 pf{}; pf.u[0] = K; pf.u[1] = rank; pf.u[2] = H;
            ctx.run_simple("gr_fn_q8", pf.u, 64, (rank + H + 3) / 4, M, 1,
                           {{bn.get(), 0}, {bfn.get(), 0}, {bfsc.get(), 0}, {bdm.get(), 0}, {bpost.get(), 0}});
            P16 pu{}; pu.u[0] = D; pu.u[1] = H; pu.u[2] = rank;
            ctx.run_simple("gr_up_q8_gate", pu.u, 64, (D + 3) / 4, M, 1,
                           {{bdm.get(), 0}, {bup.get(), 0}, {busc.get(), 0}, {bn.get(), 0}, {bmix.get(), 0}});

            std::vector<float> dm_g(size_t(M) * rank), post_g(size_t(M) * H), mix_g(size_t(M) * D);
            ctx.download(*bdm, dm_g.data(), dm_g.size() * 4);
            ctx.download(*bpost, post_g.data(), post_g.size() * 4);
            ctx.download(*bmix, mix_g.data(), mix_g.size() * 4);

            std::vector<float> dm_ref(size_t(M) * rank), post_ref(size_t(M) * H), mix_ref(size_t(M) * D);
            std::vector<float> t(size_t(M) * rank);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < rank; ++n) {
                    float s = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) s += normed[size_t(m) * K + k] * float(fn_q[size_t(n) * K + k]);
                    dm_ref[size_t(m) * rank + n] = s * fn_sc[n];
                    t[size_t(m) * rank + n] = silu_ref(dm_ref[size_t(m) * rank + n] / float(H));
                }
                for (uint32_t h = 0; h < H; ++h) {
                    float s = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) s += normed[size_t(m) * K + k] * float(fn_q[size_t(rank + h) * K + k]);
                    post_ref[size_t(m) * H + h] = 2.0f * sig_ref(s * fn_sc[rank + h] / float(H));
                }
                for (uint32_t d = 0; d < D; ++d) {
                    float o = 0.0f;
                    for (uint32_t h = 0; h < H; ++h) {
                        uint32_t col = h * D + d;
                        float gs = 0.0f;
                        for (uint32_t k = 0; k < rank; ++k) gs += t[size_t(m) * rank + k] * float(up_q[size_t(col) * rank + k]);
                        float g = gs * up_sc[col];
                        o += sig_ref(g) * normed[size_t(m) * K + h * D + d];
                    }
                    mix_ref[size_t(m) * D + d] = half_to_float(float_to_half(o / float(H)));
                }
            }
            double mdm = 0.0, mp = 0.0, mm = 0.0;
            for (size_t i = 0; i < dm_g.size(); ++i) mdm = std::max(mdm, double(std::abs(dm_g[i] - dm_ref[i])) / (1.0 + std::abs(dm_ref[i])));
            for (size_t i = 0; i < post_g.size(); ++i) mp = std::max(mp, double(std::abs(post_g[i] - post_ref[i])));
            for (size_t i = 0; i < mix_g.size(); ++i) mm = std::max(mm, double(std::abs(mix_g[i] - mix_ref[i])));
            float rdm = rel_l2(dm_g, dm_ref), rmx = rel_l2(mix_g, mix_ref);
            std::printf("HC q8 M=%u: dm relL2=%.3e relmax=%.5f | post maxdiff=%.5f | mix relL2=%.3e maxdiff=%.5f\n",
                        M, rdm, mdm, mp, rmx, mm);
            if (rdm > 1e-2f || mp > 0.02 || rmx > 2e-2f) ok = false;
        }
    }

    // 5. lmhead_q8_gemv vs CPU reference on quantized rows (with nonzero x offset)
    {
        const uint32_t N = 500, K = 2048;
        std::mt19937 rng(99);
        std::vector<float> x(K, 0.0f), w_f(size_t(N) * K);
        std::vector<float> xfull(K + 16, 0.0f);
        for (auto& v : x) v = float(int(rng() % 200) - 100) * 0.01f;
        for (uint32_t k = 0; k < K; ++k) xfull[16 + k] = x[k];
        for (auto& v : w_f) v = float(int(rng() % 200) - 100) * 0.02f;
        std::vector<uint8_t> wq(size_t(N) * K);
        std::vector<float> sc(N);
        std::vector<float> deq(size_t(N) * K);
        for (uint32_t n = 0; n < N; ++n) {
            float am = 1e-12f;
            for (uint32_t k = 0; k < K; ++k) am = std::max(am, std::abs(w_f[size_t(n) * K + k]));
            float s = am / 127.0f; sc[n] = s;
            for (uint32_t k = 0; k < K; ++k) {
                int q = int(std::lrint(w_f[size_t(n) * K + k] / s));
                q = std::max(-127, std::min(127, q));
                wq[size_t(n) * K + k] = uint8_t(int8_t(q));
                deq[size_t(n) * K + k] = float(q) * s;
            }
        }
        auto bx = ctx.create_buffer(xfull.size() * 4), bw = ctx.create_buffer(wq.size()), bsc = ctx.create_buffer(sc.size() * 4);
        auto bo = ctx.create_buffer(N * 4);
        ctx.upload(*bx, xfull.data(), xfull.size() * 4);
        ctx.upload(*bw, wq.data(), wq.size());
        ctx.upload(*bsc, sc.data(), sc.size() * 4);
        P16 p{}; p.u[0] = K; p.u[1] = N; p.u[5] = 16;
        ctx.run_simple("lmhead_q8_gemv", p.u, 64, (N + 7) / 8, 1, 1, {{bx.get(), 0}, {bw.get(), 0}, {bsc.get(), 0}, {bo.get(), 0}});
        std::vector<float> got(N);
        ctx.download(*bo, got.data(), got.size() * 4);
        std::vector<float> ref(N);
        double max_rel = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            float s = 0.0f;
            for (uint32_t k = 0; k < K; ++k) s += x[k] * float(int8_t(wq[size_t(n) * K + k]));
            ref[n] = s * sc[n];
            max_rel = std::max(max_rel, double(std::abs(ref[n] - got[n])) / (1.0 + std::abs(ref[n])));
        }
        std::printf("lmhead_q8_gemv relL2=%.3e max_rel=%.6f\n", rel_l2(got, ref), max_rel);
        if (rel_l2(got, ref) > 1e-4f) ok = false;
    }

    // 6. exl3_gemv_wave vs exl3_gemv_fast partials across all bit widths 1..8 and M=1,2,3,4
    {
        std::mt19937 rng(2024);
        for (uint32_t bits = 1; bits <= 8; ++bits) {
            uint32_t K = 2048, N = 256, W = 8u * bits;
            uint32_t nt = N / 16u;
            std::vector<uint32_t> tr(size_t(K / 16u) * nt * W);
            for (auto& v : tr) v = uint32_t(rng());
            std::vector<uint32_t> lut(65536, 0x3c003c00u);
            auto btr = ctx.create_buffer(tr.size() * 4), blut = ctx.create_buffer(lut.size() * 4);
            ctx.upload(*btr, tr.data(), tr.size() * 4); ctx.upload(*blut, lut.data(), lut.size() * 4);
            for (uint32_t M : {1u, 2u, 3u, 4u}) {
                auto bx = ctx.create_buffer(size_t(M) * K * 4), bp1 = ctx.create_buffer(size_t(4) * M * N * 4), bp2 = ctx.create_buffer(size_t(4) * M * N * 4);
                std::vector<float> xh(size_t(M) * K);
                for (auto& v : xh) v = float(int(rng() % 100) - 50) * 0.02f;
                ctx.upload(*bx, xh.data(), xh.size() * 4);
                P16 pf{}; pf.u[0] = M; pf.u[1] = K; pf.u[2] = N; pf.u[3] = bits; pf.u[4] = 4; pf.u[5] = 0; pf.u[9] = nt; pf.u[10] = K; pf.u[11] = 1;
                ctx.run_simple("exl3_gemv_fast", pf.u, 64, N / 64, 4, 1, {{btr.get(), 0}, {bx.get(), 0}, {bp1.get(), 0}, {blut.get(), 0}});
                P16 pw = pf;
                ctx.run_simple("exl3_gemv_wave", pw.u, 64, (N + 127) / 128, 4, 1, {{btr.get(), 0}, {bx.get(), 0}, {bp2.get(), 0}, {blut.get(), 0}});
                std::vector<float> p1(size_t(4) * M * N), p2(size_t(4) * M * N);
                ctx.download(*bp1, p1.data(), p1.size() * 4); ctx.download(*bp2, p2.data(), p2.size() * 4);
                double rl = rel_l2(p2, p1);
                double mx = 0.0; for (size_t i = 0; i < p1.size(); ++i) mx = std::max(mx, double(std::abs(p1[i] - p2[i])) / (1.0 + std::abs(p1[i])));
                if (rl > 2e-5 || mx > 1e-4) {
                    std::printf("exl3_gemv_wave FAIL bits=%u M=%u relL2=%.3e maxrel=%.5f\n", bits, M, rl, mx);
                    ok = false;
                }
                if (M == 3) std::printf("exl3_gemv_wave bits=%u M=%u relL2=%.3e\n", bits, M, rl);
            }
        }
    }

    std::printf("test_ported_kernels: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
