#include "vk_context.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace strixwin;

struct P16 { uint32_t u[16] = {0}; };
uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() try {
    VkContext ctx;
    ctx.init(false, -1);

    // Initialize a 4 GB buffer with random nonzero data to defeat zero-page/compression effects.
    uint64_t buf_bytes = 3904ull * 1024 * 1024;
    auto b_w = ctx.create_buffer(buf_bytes);
    std::vector<uint32_t> host(16 * 1024 * 1024);
    uint32_t seed = 123456789u;
    for (auto& v : host) { seed = seed * 1664525u + 1013904223u; v = seed | 0x3c003c00u; } // half-like values + trellis random
    for (uint64_t off = 0; off < buf_bytes; off += host.size() * 4)
        ctx.upload(*b_w, host.data(), host.size() * 4, off);

    auto b_xh = ctx.create_buffer(16 * 1024 * 1024);
    std::vector<float> xf(4 * 1024 * 1024, 0.01f);
    ctx.upload(*b_xh, xf.data(), xf.size() * 4);
    auto b_part = ctx.create_buffer(128ull * 1024 * 1024);
    auto b_y = ctx.create_buffer(16 * 1024 * 1024);
    auto b_svh = ctx.create_buffer(4 * 1024 * 1024);
    auto b_lut = ctx.create_buffer(65536 * 4);
    std::vector<float> lut(65536, 0.25f);
    ctx.upload(*b_lut, lut.data(), lut.size() * 4);

    auto run_timed = [&](int dispatches, const std::function<void(int)>& fn) {
        auto t0 = std::chrono::steady_clock::now();
        ctx.begin_commands();
        for (int i = 0; i < dispatches; ++i) fn(i);
        ctx.submit_and_wait();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / dispatches;
    };

    // Trellis GEMV pair (trellis offset rotated across 8 slices per iteration to avoid L2 hits)
    auto trellis_pair = [&](const char* tag, uint32_t K, uint32_t N, uint32_t bits, uint32_t ksp) {
        uint32_t tr_words_per_mat = uint32_t(K * N * bits) / 32u;
        uint32_t stride_u32 = tr_words_per_mat * 8; // space mats 8 apart (>L2 footprint rotation)
        // warm pipeline
        for (int w = 0; w < 2; ++w) {
            P16 rg{}; rg.u[0]=1; rg.u[1]=K; rg.u[2]=N; rg.u[3]=bits; rg.u[4]=ksp; rg.u[5]=(w*stride_u32); rg.u[8]=N; rg.u[9]=N/16;
            P16 so{}; so.u[0]=N; so.u[1]=1; so.u[2]=0; so.u[3]=0; so.u[4]=0; so.u[5]=N; so.u[6]=ksp; so.u[7]=N;
            ctx.begin_commands();
            ctx.record_dispatch("exl3_gemv_reg", rg.u, 64, (N+63)/64, ksp, 1, {{b_w.get(),0},{b_xh.get(),0},{b_part.get(),0},{b_lut.get(),0}});
            ctx.record_dispatch("exl3_sum_had_out", so.u, 64, (N+127)/128, 1, 1, {{b_part.get(),0},{b_svh.get(),0},{b_y.get(),0}});
            ctx.submit_and_wait();
        }
        auto t0 = std::chrono::steady_clock::now();
        ctx.begin_commands();
        for (int i = 0; i < 16; ++i) {
            P16 rg{}; rg.u[0]=1; rg.u[1]=K; rg.u[2]=N; rg.u[3]=bits; rg.u[4]=ksp; rg.u[5]=(uint32_t(i%4) * stride_u32); rg.u[8]=N; rg.u[9]=N/16;
            P16 so{}; so.u[0]=N; so.u[1]=1; so.u[2]=0; so.u[3]=0; so.u[4]=0; so.u[5]=N; so.u[6]=ksp; so.u[7]=N;
            ctx.record_dispatch("exl3_gemv_reg", rg.u, 64, (N+63)/64, ksp, 1, {{b_w.get(),0},{b_xh.get(),0},{b_part.get(),0},{b_lut.get(),0}});
            ctx.record_dispatch("exl3_sum_had_out", so.u, 64, (N+127)/128, 1, 1, {{b_part.get(),0},{b_svh.get(),0},{b_y.get(),0}});
        }
        ctx.submit_and_wait();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 16.0;
        double tr_bytes = double(K) * N * bits / 8.0;
        std::cout << "TRELLIS " << tag << " KSP=" << ksp << ": " << ms << " ms (" << (tr_bytes/(ms*1e-3)/1e9) << " GB/s trellis)\n";
    };

    bool bench_all = std::getenv("BENCH_ALL") != nullptr;
    if (bench_all) {
    for (uint32_t ksp : {16u, 32u, 64u, 128u}) trellis_pair("N512 K2048 b3", 2048, 512, 3, ksp);
    for (uint32_t ksp : {4u, 8u, 16u, 32u}) trellis_pair("N8192 K2048 b6", 2048, 8192, 6, ksp);
    for (uint32_t ksp : {32u, 64u, 128u, 256u}) trellis_pair("HCdown N256 K8192 b8", 8192, 256, 8, ksp);

    // MoE real: 8 distinct experts offsets spaced by ~2MB, rotate across 8 expert groups
    auto b_meta = ctx.create_buffer(4096);
    for (uint32_t ksp : {4u, 8u, 16u, 32u}) {
        std::vector<uint32_t> offs(256), bits(256, 3);
        for (int e = 0; e < 256; ++e) offs[e] = uint32_t(e) * (2048u*512u*3u/32u);
        ctx.upload(*b_meta, offs.data(), 256*4, 0);
        ctx.upload(*b_meta, bits.data(), 256*4, 1024);
        auto b_sel = ctx.create_buffer(64); std::vector<uint32_t> sel(8); for(int e=0;e<8;++e) sel[e]=e*3;
        ctx.upload(*b_sel, sel.data(), 32);
        auto run_moe = [&](uint32_t N, uint32_t K, const char* tag) {
            P16 mg{}; mg.u[0]=8; mg.u[1]=K; mg.u[2]=N; mg.u[5]=0; mg.u[7]=ksp; mg.u[10]=K;
            uint32_t gx = (N+63)/64;
            ctx.begin_commands();
            for (int i = 0; i < 2; ++i) ctx.record_dispatch("moe_expert_gemv_reg", mg.u, 64, gx, 8, ksp,
                {{b_w.get(),0},{b_meta.get(),0},{b_meta.get(),1024},{b_xh.get(),0},{b_sel.get(),0},{b_svh.get(),0},{b_part.get(),0},{b_lut.get(),0}});
            ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 16; ++i) ctx.record_dispatch("moe_expert_gemv_reg", mg.u, 64, gx, 8, ksp,
                {{b_w.get(),0},{b_meta.get(),0},{b_meta.get(),1024},{b_xh.get(),0},{b_sel.get(),0},{b_svh.get(),0},{b_part.get(),0},{b_lut.get(),0}});
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 16.0;
            std::cout << "MOE " << tag << " KSP=" << ksp << ": " << ms << " ms (active bytes GB/s ~" << ((8.0*K*N*3/8)/(ms*1e-3)/1e9) << ")\n";
        };
        run_moe(512, 2048, "gate N512 K2048");
        run_moe(2048, 512, "down N2048 K512");
    }

    // FP16 pair + reduction for real initialized weights with rotation (offsets in half2 uint words)
    auto fp16_bench = [&](const char* tag, uint32_t K, uint32_t N, uint32_t ksp) {
        uint32_t w_row_u32 = N / 2u;
        uint32_t mat_words = K * w_row_u32;
        uint32_t stride = mat_words * 6; // 6 mats rotated
        uint32_t gx = (N/2u + 63u)/64u;
        for (int w = 0; w < 2; ++w) {
            P16 f{}; f.u[0]=1; f.u[1]=K; f.u[2]=N; f.u[4]=ksp; f.u[5]=w*stride; f.u[7]=0;
            ctx.begin_commands();
            ctx.record_dispatch("fp16_gemv_split", f.u, 64, gx, ksp, 1, {{b_w.get(),0},{b_xh.get(),0},{b_part.get(),0}});
            ctx.submit_and_wait();
        }
        auto t0 = std::chrono::steady_clock::now();
        ctx.begin_commands();
        for (int i = 0; i < 16; ++i) {
            P16 f{}; f.u[0]=1; f.u[1]=K; f.u[2]=N; f.u[4]=ksp; f.u[5]=(i%4)*stride; f.u[7]=0;
            ctx.record_dispatch("fp16_gemv_split", f.u, 64, gx, ksp, 1, {{b_w.get(),0},{b_xh.get(),0},{b_part.get(),0}});
        }
        ctx.submit_and_wait();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 16.0;
        double wb = double(K)*N*2.0;
        std::cout << "FP16 " << tag << " KSP=" << ksp << ": " << ms << " ms (" << (wb/(ms*1e-3)/1e9) << " GB/s)\n";
    };
    for (uint32_t ksp : {4u, 8u, 16u, 32u}) fp16_bench("in_proj_qkv N8192 K2048", 2048, 8192, ksp);
    for (uint32_t ksp : {8u, 16u, 32u, 64u}) fp16_bench("N512 K2048", 2048, 512, ksp);
    for (uint32_t ksp : {1u, 2u, 4u, 8u}) fp16_bench("lm_head N248320 K2048", 2048, 248320, ksp);

    // Fast LDS MoE GEMV vs old on random initialized data, varying bits and KSPLIT
    auto b_sel_f = ctx.create_buffer(64);
    { std::vector<uint32_t> sel(8); for (int e = 0; e < 8; ++e) sel[e] = e * 3; ctx.upload(*b_sel_f, sel.data(), 32); }
    if (bench_all) for (uint32_t ksp : {1u, 2u, 4u, 8u}) {
        std::vector<uint32_t> offs(256), bits3(256, 3), bits4(256, 4);
        for (int e = 0; e < 256; ++e) offs[e] = uint32_t(e) * (2048u * 512u * 4u / 32u) * 4u;
        ctx.upload(*b_meta, offs.data(), 256 * 4, 0);
        ctx.upload(*b_meta, bits3.data(), 256 * 4, 1024);
        auto run_fast = [&](uint32_t N, uint32_t K, const char* tag, bool use4) {
            if (use4) ctx.upload(*b_meta, bits4.data(), 256 * 4, 1024);
            else ctx.upload(*b_meta, bits3.data(), 256 * 4, 1024);
            uint32_t gx = (N + 63u) / 64u;
            auto disp = [&]() {
                P16 mg{}; mg.u[0] = 8; mg.u[1] = K; mg.u[2] = N; mg.u[5] = 0; mg.u[7] = ksp; mg.u[10] = K; mg.u[11] = 1;
                ctx.record_dispatch("moe_expert_gemv_fast", mg.u, 64, gx, 8, ksp,
                    {{b_w.get(), 0}, {b_meta.get(), 0}, {b_meta.get(), 1024}, {b_xh.get(), 0},
                     {b_sel_f.get(), 0}, {b_svh.get(), 0}, {b_part.get(), 0}, {b_lut.get(), 0}});
            };
            ctx.begin_commands(); for (int i = 0; i < 2; ++i) disp(); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands(); for (int i = 0; i < 16; ++i) disp(); ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 16.0;
            double bts = use4 ? 4.0 : 3.0;
            std::cout << "MOEFAST " << tag << " KSP=" << ksp << ": " << ms << " ms (active bytes GB/s ~"
                      << ((8.0 * K * N * bts / 8.0) / (ms * 1e-3) / 1e9) << ")\n";
        };
        run_fast(512, 2048, "gate N512 K2048 b3", false);
        run_fast(512, 2048, "gate N512 K2048 b4", true);
        run_fast(2048, 512, "down N2048 K512 b4", true);
    }
    for (uint32_t ksp : {2u, 4u, 8u, 16u, 32u}) fp16_bench("HCup N8192 K256", 256, 8192, ksp);
    for (uint32_t ksp : {16u, 32u, 64u, 128u}) fp16_bench("HCdown N256 K8192", 8192, 256, ksp);
    for (uint32_t ksp : {16u, 32u, 64u}) fp16_bench("sh_gate N512 K2048", 2048, 512, ksp);

    auto fp16_fast_bench = [&](const char* tag, uint32_t K, uint32_t N, uint32_t ksp, uint32_t M = 1) {
        uint32_t mat_words = K * (N / 2u);
        uint64_t max_off_words64 = (buf_bytes / 4) - mat_words - 64;
        uint32_t ncopy = uint32_t(std::min<uint64_t>(256, max_off_words64 / mat_words));
        if (ncopy == 0) ncopy = 1;
        for (int mode = 0; mode < 3; ++mode) {
            if (mode == 1 && M > 4) continue;
            if (mode == 2 && (M > 4 || K % 256 != 0 || ksp != 1)) continue;
            uint32_t ggx = (mode == 2) ? (N + 3u) / 4u : ((mode == 1) ? (N + 255u) / 256u : (N + 127u) / 128u);
            auto disp2 = [&](uint32_t off) {
                P16 f{}; f.u[0] = M; f.u[1] = K; f.u[2] = N;
                if (mode == 2) { f.u[3] = 0; f.u[4] = 0; f.u[5] = N; f.u[6] = off; }
                else { f.u[4] = ksp; f.u[5] = off; f.u[6] = 0; f.u[7] = 0; }
                const GpuBuffer* ob = (mode == 2) ? b_y.get() : b_part.get();
                ctx.record_dispatch(mode == 2 ? "fp16_gemv_wv4" : (mode == 1 ? "fp16_gemv_u4" : "fp16_gemv_split"), f.u, 64, ggx, (mode == 2 ? M : ksp), 1,
                                    {{b_w.get(), 0}, {b_xh.get(), 0}, {ob, 0}});
            };
            ctx.begin_commands(); for (int i = 0; i < 32; ++i) disp2(uint32_t(i) * 73u % ncopy * mat_words); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 128; ++i) disp2((uint32_t(i) * 73u % ncopy) * mat_words);
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 128.0;
            double wb = double(K) * N * 2.0 * (mode == 2 ? M : 1);
            const char* nm = mode == 2 ? "FP16WV " : (mode == 1 ? "FP16U4 " : "FP16SP ");
            std::cout << nm << tag << " M=" << M << " KSP=" << (mode == 2 ? 0 : ksp) << ": " << ms << " ms ("
                      << (wb / (ms * 1e-3) / 1e9) << " GB/s)\n";
        }
    };
    struct Shape { const char* name; uint32_t K, N; };
    Shape shapes[] = {
        {"qkv/z N8192 K2048", 2048, 8192}, {"z N4096 K2048", 2048, 4096}, {"gdn_out N2048 K4096", 4096, 2048},
        {"hc_down N256 K8192", 8192, 256}, {"hc_up N8192 K256", 256, 8192},
        {"sh_gate N512 K2048", 2048, 512}, {"sh_down N2048 K512", 512, 2048},
        {"attn_q N8192", 2048, 8192}, {"attn_k N512 K2048", 2048, 512}, {"attn_o N2048 K4096", 4096, 2048},
        {"lm_head N248320 K2048", 2048, 248320},
    };
    if (bench_all) {
    for (const auto& s : shapes) {
        for (uint32_t ksp : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
            uint64_t pf = uint64_t(ksp) * s.N * 4ull;
            if (pf > 100ull * 1024 * 1024) continue;
            if (s.K / ksp < 32) continue;
            fp16_fast_bench(s.name, s.K, s.N, ksp, 1);
        }
    }
    for (uint32_t ksp : {1u}) { fp16_fast_bench("qkv N8192 K2048", 2048, 8192, ksp, 4); fp16_fast_bench("lm_head N248320 K2048", 2048, 248320, ksp, 4); }
    }
    }

    auto tr_fast_bench = [&](const char* tag, uint32_t K, uint32_t N, uint32_t bits, uint32_t ks, uint32_t M = 1) {
        uint32_t W = 8u * bits;
        uint32_t mat_u32 = (K / 16u) * (N / 16u) * W;
        uint64_t max_off64 = (buf_bytes / 4) - mat_u32 - 64;
        uint32_t ncopy = uint32_t(std::min<uint64_t>(512, max_off64 / mat_u32));
        if (ncopy == 0) ncopy = 1;
        uint32_t gx = (N + 63u) / 64u;
        auto disp = [&](uint32_t off) {
            P16 rg{}; rg.u[0] = M; rg.u[1] = K; rg.u[2] = N; rg.u[3] = bits; rg.u[4] = ks;
            rg.u[5] = off; rg.u[6] = 0; rg.u[7] = 0; rg.u[9] = N / 16u; rg.u[10] = K; rg.u[11] = 1;
            ctx.record_dispatch("exl3_gemv_fast", rg.u, 64, gx, ks, 1,
                                {{b_w.get(), 0}, {b_xh.get(), 0}, {b_part.get(), 0}, {b_lut.get(), 0}});
            P16 so{}; so.u[0] = N; so.u[1] = M; so.u[2] = 0; so.u[3] = 0; so.u[4] = 0; so.u[5] = N; so.u[6] = ks; so.u[7] = N;
            ctx.record_dispatch("exl3_sum_had_out", so.u, 64, (N + 127u) / 128u, M, 1,
                                {{b_part.get(), 0}, {b_svh.get(), 0}, {b_y.get(), 0}});
        };
        ctx.begin_commands(); for (int i = 0; i < 64; ++i) disp(uint32_t(i) * 73u % ncopy * mat_u32); ctx.submit_and_wait();
        auto t0 = std::chrono::steady_clock::now();
        ctx.begin_commands();
        for (int i = 0; i < 128; ++i) disp((uint32_t(i) * 73u % ncopy) * mat_u32);
        ctx.submit_and_wait();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 128.0;
        double tb = double(K) * N * bits / 8.0;
        std::cout << "TRFAST " << tag << " b=" << bits << " M=" << M << " KS=" << ks << ": " << ms << " ms ("
                  << (tb / (ms * 1e-3) / 1e9) << " GB/s trellis)\n";
    };
    struct TShape { const char* name; uint32_t K, N, bits; };
    TShape tshapes[] = {
        {"qkv N8192 K2048", 2048, 8192, 6}, {"gdn_z N4096 K2048", 2048, 4096, 6}, {"gdn_out N2048 K4096", 4096, 2048, 6},
        {"hc_down N256 K8192", 8192, 256, 8}, {"hc_up N8192 K256", 256, 8192, 8},
        {"sh_gate N512 K2048", 2048, 512, 6}, {"sh_down N2048 K512", 512, 2048, 6},
        {"lm_head N248320 K2048", 2048, 248320, 6},
    };
    for (const auto& ts : tshapes) {
        for (uint32_t ks : {4u, 8u, 16u, 32u, 64u}) {
            if (ts.K / 16u < ks * 2u) continue;
            uint64_t pf = uint64_t(ks) * ts.N * 4ull;
            if (pf > 40ull * 1024 * 1024) continue;
            tr_fast_bench(ts.name, ts.K, ts.N, ts.bits, ks, 1);
        }
    }
    tr_fast_bench("qkv N8192 K2048", 2048, 8192, 6, 8, 4);
    tr_fast_bench("qkv N8192 K2048", 2048, 8192, 6, 16, 4);

    // Sustained burst tests: measure GPU clock / launch / barrier behavior over long continuous GPU runs
    {
        P16 np{};
        for (int nwg : {64, 1024, 4096}) {
            ctx.begin_commands(); for (int i = 0; i < 16; ++i) ctx.record_dispatch("noop", np.u, 64, uint32_t(nwg), 1, 1, {{b_y.get(), 0}}); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 2048; ++i) ctx.record_dispatch("noop", np.u, 64, uint32_t(nwg), 1, 1, {{b_y.get(), 0}});
            ctx.submit_and_wait();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2048.0;
            std::cout << "NOOP nwg=" << nwg << ": " << us << " us per dispatch (incl barrier)\n";
        }
        // Sustained GEMV chain of 512 linears (same shape qkv) in one submit with rotating non-overlapping weights
        uint32_t K = 2048, N = 8192, bits = 6, W = 48, ks = 16;
        uint32_t mat_u32 = (K / 16u) * (N / 16u) * W;
        uint32_t ncopy = uint32_t(((buf_bytes / 4) - mat_u32 - 64) / mat_u32);
        if (ncopy > 512) ncopy = 512;
        for (uint32_t kk : {8u, 16u, 32u}) {
            auto one = [&](uint32_t off) {
                P16 rg{}; rg.u[0] = 1; rg.u[1] = K; rg.u[2] = N; rg.u[3] = bits; rg.u[4] = kk;
                rg.u[5] = off; rg.u[9] = N / 16u; rg.u[10] = K; rg.u[11] = 1;
                ctx.record_dispatch("exl3_gemv_fast", rg.u, 64, N / 64u, kk, 1,
                                    {{b_w.get(), 0}, {b_xh.get(), 0}, {b_part.get(), 0}, {b_lut.get(), 0}});
                P16 so{}; so.u[0] = N; so.u[1] = 1; so.u[5] = N; so.u[6] = kk; so.u[7] = N;
                ctx.record_dispatch("exl3_sum_had_out", so.u, 64, N / 128u, 1, 1,
                                    {{b_part.get(), 0}, {b_svh.get(), 0}, {b_y.get(), 0}});
            };
            ctx.begin_commands(); for (int i = 0; i < 64; ++i) one((uint32_t(i) * 73u % ncopy) * mat_u32); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 512; ++i) one((uint32_t(i) * 73u % ncopy) * mat_u32);
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 512.0;
            std::cout << "SUSTAINED qkv trellis KS=" << kk << ": " << ms << " ms/linear (" << (K*N*6/8.0/(ms*1e-3)/1e9) << " GB/s)\n";
        }
        uint32_t fmat = K * (N / 2u);
        uint32_t fncopy = uint32_t(((buf_bytes / 4) - fmat - 64) / fmat);
        if (fncopy > 256) fncopy = 256;
        for (uint32_t kk : {4u, 8u, 16u}) {
            auto onef = [&](uint32_t off) {
                P16 f{}; f.u[0] = 1; f.u[1] = K; f.u[2] = N; f.u[4] = kk; f.u[5] = off; f.u[6] = 0; f.u[7] = 0;
                ctx.record_dispatch("fp16_gemv_split", f.u, 64, N / 128u, kk, 1, {{b_w.get(), 0}, {b_xh.get(), 0}, {b_part.get(), 0}});
            };
            ctx.begin_commands(); for (int i = 0; i < 32; ++i) onef((uint32_t(i) * 37u % fncopy) * fmat); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 256; ++i) onef((uint32_t(i) * 37u % fncopy) * fmat);
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 256.0;
            std::cout << "SUSTAINED qkv FP16 KS=" << kk << ": " << ms << " ms/linear (" << (K*N*2.0/(ms*1e-3)/1e9) << " GB/s)\n";
        }
    }
    for (const auto& s : tshapes) {
        if (s.K % 256 != 0) continue;
        for (uint32_t M : {1u, 4u}) {
            uint32_t fmat = s.K * (s.N / 2u);
            uint64_t max_off64 = (buf_bytes / 4) - fmat - 64;
            uint32_t ncopy = uint32_t(std::min<uint64_t>(128, max_off64 / fmat));
            if (ncopy == 0) ncopy = 1;
            auto disp = [&](uint32_t off) {
                P16 f{}; f.u[0] = M; f.u[1] = s.K; f.u[2] = s.N; f.u[3] = 0; f.u[4] = 0; f.u[5] = s.N; f.u[6] = off;
                ctx.record_dispatch("fp16_gemv_wv4", f.u, 64, (s.N + 3u) / 4u, M, 1, {{b_w.get(), 0}, {b_xh.get(), 0}, {b_y.get(), 0}});
            };
            ctx.begin_commands(); for (int i = 0; i < 64; ++i) disp(uint32_t(i) * 37u % ncopy * fmat); ctx.submit_and_wait();
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 128; ++i) disp((uint32_t(i) * 73u % ncopy) * fmat);
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 128.0;
            double wb = double(s.K) * s.N * 2.0 * M;
            std::cout << "WV2 " << s.name << " M=" << M << ": " << ms << " ms (" << (wb / (ms * 1e-3) / 1e9) << " GB/s)\n";
        }
    }
    // Pure DRAM bandwidth sweep on 2 GB random data with small grids matching GEMV parallelism
    {
        uint32_t total_u32 = uint32_t(buf_bytes / 4);
        uint32_t count_vec4 = total_u32 / 4u;
        for (uint32_t mode : {0u, 1u, 2u}) {
            for (uint32_t gx : {256u, 512u, 1024u, 2048u, 8192u}) {
                auto t0 = std::chrono::steady_clock::now();
                ctx.begin_commands();
                for (int i = 0; i < 8; ++i) {
                    P16 b{}; b.u[0] = total_u32; b.u[1] = mode; b.u[2] = count_vec4;
                    ctx.record_dispatch("bw_sweep", b.u, 64, gx, 1, 1, {{b_w.get(), 0}, {b_w.get(), 0}, {b_y.get(), 0}});
                }
                ctx.submit_and_wait();
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
                std::cout << "BWSWEEP mode=" << mode << " gx=" << gx << " (64thr/wg): " << ms << " ms for 2GB -> "
                          << (double(buf_bytes) / (ms * 1e-3) / 1e9) << " GB/s\n";
            }
        }
    }
    // Compare read bandwidth of pure DEVICE_LOCAL (non-host-mapped) vs HOST_VISIBLE|COHERENT on 1 GB random buffers
    {
        ctx.print_memory_types();
        uint64_t test_bytes = 1024ull * 1024 * 1024;
        auto b_dev = ctx.create_buffer(test_bytes, true, 0, false);   // pure DEVICE_LOCAL
        std::vector<uint32_t> fill(16 * 1024 * 1024, 0x3c003c00u);
        for (auto& v : fill) v ^= uint32_t(uintptr_t(&v));
        uint32_t seed = 98765u;
        for (auto& v : fill) { seed = seed * 1664525u + 1013904223u; v = seed; }
        for (uint64_t off = 0; off < test_bytes; off += fill.size() * 4)
            ctx.upload(*b_dev, fill.data(), fill.size() * 4, off);
        uint32_t count_vec4 = uint32_t(test_bytes / 16);
        for (uint32_t gx : {512u, 1024u, 2048u, 4096u}) {
            P16 b{}; b.u[0] = uint32_t(test_bytes / 4); b.u[1] = 1; b.u[2] = count_vec4;
            ctx.run_simple("bw_sweep", b.u, 64, gx, 1, 1, {{b_dev.get(), 0}, {b_dev.get(), 0}, {b_y.get(), 0}});
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_commands();
            for (int i = 0; i < 8; ++i) ctx.record_dispatch("bw_sweep", b.u, 64, gx, 1, 1, {{b_dev.get(), 0}, {b_dev.get(), 0}, {b_y.get(), 0}});
            ctx.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
            std::cout << "PURE DEV_LOCAL bw gx=" << gx << ": " << ms << " ms -> " << (test_bytes / (ms * 1e-3) / 1e9) << " GB/s\n";
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "BENCH ERROR: " << e.what() << "\n";
    return 1;
}
