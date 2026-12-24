#include "vk_context.hpp"
#include "half.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

int main() {
    VkContext ctx;
    ctx.init(false, -1);

    // GDN microbench: measure via repeated run_simple and also batched record_dispatch
    const uint32_t nv = 32, nk = 16, dk = 128, dv = 128;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (uint32_t M : {1u, 4u}) {
        std::vector<float> qkv(size_t(M) * 8192, 0.1f), ba(size_t(M) * nv * 2, 0.95f), s0(size_t(nv) * dk * dv, 0.01f);
        for (auto& v : qkv) v = dist(rng);
        auto bq = ctx.create_buffer(qkv.size() * 4), bb = ctx.create_buffer(ba.size() * 4), bs = ctx.create_buffer(s0.size() * 4);
        auto bo = ctx.create_buffer(size_t(M) * nv * dv * 4), bd = ctx.create_buffer(1024);
        ctx.upload(*bq, qkv.data(), qkv.size() * 4);
        ctx.upload(*bb, ba.data(), ba.size() * 4);
        ctx.upload(*bs, s0.data(), s0.size() * 4);
        P16 p{}; p.u[0] = M; p.u[1] = nk; p.u[2] = nv; p.u[3] = dk; p.u[4] = dv; p.u[7] = M * nv; p.u[10] = 8192;
        std::vector<BufferBinding> binds = {{bq.get(), 0}, {bb.get(), 0}, {bb.get(), 0}, {bs.get(), 0}, {bo.get(), 0}, {bd.get(), 0}};

        double best_old = 1e9, best_reg = 1e9;
        for (int rep = 0; rep < 7; ++rep) {
            auto run_n = [&](const char* name) {
                auto t0 = std::chrono::steady_clock::now();
                ctx.begin_commands();
                for (int i = 0; i < 60; ++i) ctx.record_dispatch(name, p.u, 64, nv, 1, 1, binds);
                ctx.submit_and_wait();
                auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / 60.0;
            };
            best_old = std::min(best_old, run_n("gdn_recur"));
            best_reg = std::min(best_reg, run_n("gdn_recur_reg"));
        }
        std::printf("GDN M=%u: old=%.1f us  reg=%.1f us  (%+.1f%%)\n", M, best_old, best_reg, (best_reg / best_old - 1.0) * 100.0);
    }

    // HC mix microbench: old (gr_norm + weff_gemv_b4 down + act_vec + weff_gemv_b4 up + gr_tail_post) vs q8 (gr_norm + gr_fn_q8 + gr_up_q8_gate)
    {
        const uint32_t D = 2048, H = 4, rank = 256, K = H * D, V = H * D;
        std::vector<uint32_t> wdown_u32(size_t(rank) * K / 2), wup_u32(size_t(V) * rank / 2);
        for (auto& w : wdown_u32) w = 0x3c003c00u; // nonzero halfs (1.0)
        for (auto& w : wup_u32) w = 0x3b803b80u;
        std::vector<float> vecbuf(K + H * K, 1.0f), streams(size_t(4) * K, 0.1f);
        for (size_t i = K; i < vecbuf.size(); ++i) vecbuf[i] = 0.01f;

        auto bwdown = ctx.create_buffer(wdown_u32.size() * 4), bwup = ctx.create_buffer(wup_u32.size() * 4);
        auto bvec = ctx.create_buffer(vecbuf.size() * 4), bstr = ctx.create_buffer(streams.size() * 4);
        auto bnormed = ctx.create_buffer(size_t(4) * K * 4), bdm = ctx.create_buffer(size_t(4) * rank * 4);
        auto bt = ctx.create_buffer(size_t(4) * rank * 4), bwpre = ctx.create_buffer(size_t(4) * K * 4);
        auto bpost = ctx.create_buffer(size_t(4) * H * 4), bmix = ctx.create_buffer(size_t(4) * D * 4);
        ctx.upload(*bwdown, wdown_u32.data(), wdown_u32.size() * 4);
        ctx.upload(*bwup, wup_u32.data(), wup_u32.size() * 4);
        ctx.upload(*bvec, vecbuf.data(), vecbuf.size() * 4);
        ctx.upload(*bstr, streams.data(), streams.size() * 4);

        // int8 buffers for one site
        std::vector<uint8_t> fnq(size_t(rank + H) * K, 1), upq(size_t(V) * rank, 1);
        std::vector<float> fnsc(rank + H, 0.01f), upsc(V, 0.01f);
        auto bfnq = ctx.create_buffer(fnq.size()), bfsc = ctx.create_buffer(fnsc.size() * 4);
        auto bupq = ctx.create_buffer(upq.size()), busc = ctx.create_buffer(upsc.size() * 4);
        ctx.upload(*bfnq, fnq.data(), fnq.size()); ctx.upload(*bfsc, fnsc.data(), fnsc.size() * 4);
        ctx.upload(*bupq, upq.data(), upq.size()); ctx.upload(*busc, upsc.data(), upsc.size() * 4);

        for (uint32_t M : {1u, 3u}) {
            P16 gn{}; gn.u[0] = D; gn.u[1] = H; gn.u[2] = M; gn.u[4] = 0; gn.u[6] = K; gn.u[7] = K; gn.u[8] = 1;
            gn.u[9] = 0x358637bd; // 1e-6f
            P16 dn{}; dn.u[0] = M; dn.u[1] = K; dn.u[2] = rank; dn.u[5] = rank; dn.u[7] = K;
            P16 av{}; av.u[0] = M * rank; av.u[4] = 0; av.u[5] = 0x40800000; // silu(x/4) mode 0 default u4=0
            P16 up{}; up.u[0] = M; up.u[1] = rank; up.u[2] = K; up.u[5] = K; up.u[7] = rank;
            P16 tp{}; tp.u[0] = M; tp.u[1] = D; tp.u[2] = H; tp.u[4] = K;

            P16 fn{}; fn.u[0] = K; fn.u[1] = rank; fn.u[2] = H;
            P16 uq{}; uq.u[0] = D; uq.u[1] = H; uq.u[2] = rank;

            std::vector<BufferBinding> gnb = {{bstr.get(), 0}, {bvec.get(), 0}, {bnormed.get(), 0}};
            std::vector<BufferBinding> dnb = {{bwdown.get(), 0}, {bnormed.get(), 0}, {bdm.get(), 0}};
            std::vector<BufferBinding> avb = {{bdm.get(), 0}, {bt.get(), 0}};
            std::vector<BufferBinding> upb = {{bwup.get(), 0}, {bt.get(), 0}, {bwpre.get(), 0}};
            std::vector<BufferBinding> tpb = {{bnormed.get(), 0}, {bwpre.get(), 0}, {bvec.get(), 0}, {bmix.get(), 0}, {bpost.get(), 0}, {bnormed.get(), 0}};
            std::vector<BufferBinding> fnb = {{bnormed.get(), 0}, {bfnq.get(), 0}, {bfsc.get(), 0}, {bdm.get(), 0}, {bpost.get(), 0}};
            std::vector<BufferBinding> uqb = {{bdm.get(), 0}, {bupq.get(), 0}, {busc.get(), 0}, {bnormed.get(), 0}, {bmix.get(), 0}};

            auto run_old = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) {
                    ctx.record_dispatch("gr_norm", gn.u, 64, M, H, 1, gnb);
                    ctx.record_dispatch("weff_gemv_b4", dn.u, 64, (rank + 3) / 4, 1, 1, dnb);
                    ctx.record_dispatch("act_vec", av.u, 64, (M * rank + 255) / 256, 1, 1, avb);
                    ctx.record_dispatch("weff_gemv_b4", up.u, 64, (K + 3) / 4, 1, 1, upb);
                    ctx.record_dispatch("gr_tail_post", tp.u, 64, (D + 255) / 256 + 1, M, 1, tpb);
                }
                ctx.submit_and_wait();
            };
            auto run_q8 = [&]() {
                ctx.begin_commands();
                for (int i = 0; i < 40; ++i) {
                    ctx.record_dispatch("gr_norm", gn.u, 64, M, H, 1, gnb);
                    ctx.record_dispatch("gr_fn_q8", fn.u, 64, (rank + H + 3) / 4, M, 1, fnb);
                    ctx.record_dispatch("gr_up_q8_gate", uq.u, 64, (D + 3) / 4, M, 1, uqb);
                }
                ctx.submit_and_wait();
            };
            run_old(); run_q8();
            double bo = 1e9, bq = 1e9;
            for (int r = 0; r < 7; ++r) {
                auto t0 = std::chrono::steady_clock::now(); run_old(); auto t1 = std::chrono::steady_clock::now();
                auto t2 = std::chrono::steady_clock::now(); run_q8(); auto t3 = std::chrono::steady_clock::now();
                double o_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 40.0;
                double q_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / 40.0;
                bo = std::min(bo, o_us); bq = std::min(bq, q_us);
            }
            std::printf("HC mix M=%u: old=%.1f us  q8=%.1f us  (%+.1f%%, saves %.1f us -> ~%.2f tok/s equivalent if bound by HC)\n",
                        M, bo, bq, (bq / bo - 1.0) * 100.0, bo - bq, 1000000.0 / (bq + 1.0));
        }
    }

    // Draft head: FP16 weff_gemv_b4 (98304 x 2048 halfs = 400 MB) vs per-row int8 lmhead_q8_gemv (200 MB)
    {
        const uint32_t N = 98304, K = 2048;
        std::vector<uint32_t> wfp16(size_t(N) * K / 2, 0x3c003c00u);
        std::vector<uint8_t> wq8(size_t(N) * K, 1u);
        std::vector<float> sc(N, 0.01f), x(K, 0.5f);
        auto bf16 = ctx.create_buffer(wfp16.size() * 4), bq8 = ctx.create_buffer(wq8.size());
        auto bsc = ctx.create_buffer(sc.size() * 4), bx = ctx.create_buffer(x.size() * 4), by = ctx.create_buffer(N * 4);
        ctx.upload(*bf16, wfp16.data(), wfp16.size() * 4);
        ctx.upload(*bq8, wq8.data(), wq8.size());
        ctx.upload(*bsc, sc.data(), sc.size() * 4);
        ctx.upload(*bx, x.data(), x.size() * 4);

        auto run_fp16 = [&]() {
            ctx.begin_commands();
            for (int i = 0; i < 10; ++i) {
                P16 p{}; p.u[0] = 1; p.u[1] = K; p.u[2] = N; p.u[4] = 0; p.u[5] = N; p.u[6] = 0; p.u[7] = K;
                ctx.record_dispatch("weff_gemv_b4", p.u, 64, (N + 3) / 4, 1, 1, {{bf16.get(), 0}, {bx.get(), 0}, {by.get(), 0}});
            }
            ctx.submit_and_wait();
        };
        auto run_q8 = [&]() {
            ctx.begin_commands();
            for (int i = 0; i < 10; ++i) {
                P16 p{}; p.u[0] = K; p.u[1] = N;
                ctx.record_dispatch("lmhead_q8_gemv", p.u, 64, (N + 7) / 8, 1, 1, {{bx.get(), 0}, {bq8.get(), 0}, {bsc.get(), 0}, {by.get(), 0}});
            }
            ctx.submit_and_wait();
        };
        run_fp16(); run_q8();
        double b16 = 1e9, bq = 1e9;
        for (int r = 0; r < 7; ++r) {
            auto t0 = std::chrono::steady_clock::now(); run_fp16(); auto t1 = std::chrono::steady_clock::now();
            auto t2 = std::chrono::steady_clock::now(); run_q8(); auto t3 = std::chrono::steady_clock::now();
            b16 = std::min(b16, std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0);
            bq = std::min(bq, std::chrono::duration<double, std::milli>(t3 - t2).count() / 10.0);
        }
        std::printf("Draft head N=98304 K=2048: fp16_gemv=%.3f ms  q8_gemv=%.3f ms (%+.1f%%)\n", b16, bq, (bq / b16 - 1.0) * 100.0);
    }

    std::fflush(stdout);
    std::_Exit(0);
}
