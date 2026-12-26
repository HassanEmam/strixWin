#include "exl3.hpp"
#include "half.hpp"
#include "vk_context.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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

static void record_moe_wmma(VkContext& ctx, uint32_t M, uint32_t R, uint32_t E, uint32_t D, uint32_t K, uint32_t inter,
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
    P16 gb{}; gb.u[0] = R; gb.u[1] = E;
    ctx.record_dispatch("moe_wm_group_build", gb.u, 64, 1, 1, 1,
                        {{rsel.get(), 0}, {gdesc.get(), 0}, {ord.get(), 0}, {inv.get(), 0}});
    P16 gh{}; gh.u[0] = R; gh.u[1] = K; gh.u[3] = gsuh; gh.u[5] = D; gh.u[6] = top_k; gh.u[8] = usuh;
    uint32_t gj = 2u * R * (K / 128u);
    ctx.record_dispatch("moe_pf_gather_had", gh.u, 64, (gj + 7u) / 8u, 1, 1,
                        {{x.get(), 0}, {msuh.get(), 0}, {gu_had.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
    uint32_t max_groups = R / 64u + E + 2u;
    P16 mg{}; mg.u[0] = R; mg.u[1] = K; mg.u[2] = inter; mg.u[3] = K / 8u; mg.u[4] = R * (K / 8u); mg.u[5] = R * inter; mg.u[6] = 1u;
    ctx.record_dispatch("moe_group_wmma_b3", mg.u, 64, (inter + 127u) / 128u, max_groups, 2,
                        {{slab.get(), 0}, {meta.get(), 0}, {gdesc.get(), 0}, {gu_had.get(), 0}, {lut.get(), 0}, {gu_out.get(), 0}, {meta.get(), 1024 * 4}});
    P16 ac{}; ac.u[0] = R; ac.u[1] = inter; ac.u[2] = gsvh; ac.u[3] = usvh; ac.u[4] = dsuh; ac.u[5] = 0;
    uint32_t aj = R * (inter / 128u);
    ctx.record_dispatch("moe_pf_act", ac.u, 64, (aj + 7u) / 8u, 1, 1,
                        {{gu_out.get(), 0}, {msvh.get(), 0}, {msuh.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
    P16 md{}; md.u[0] = R; md.u[1] = inter; md.u[2] = D; md.u[3] = inter / 8u; md.u[4] = 0; md.u[5] = 0; md.u[6] = 1u;
    ctx.record_dispatch("moe_group_wmma_b4", md.u, 64, (D + 127u) / 128u, max_groups, 1,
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
    std::mt19937 rng(123);

    if (std::getenv("WMMA_SK_BENCH")) {
        const uint32_t K = std::getenv("WMMA_K") ? uint32_t(std::atoi(std::getenv("WMMA_K"))) : 8192u;
        const uint32_t N = std::getenv("WMMA_N") ? uint32_t(std::atoi(std::getenv("WMMA_N"))) : 256u;
        const uint32_t M = std::getenv("WMMA_M") ? uint32_t(std::atoi(std::getenv("WMMA_M"))) : 2987u;
        const bool use_m16 = std::getenv("WMMA_NEW") != nullptr;
        const bool use_m32 = std::getenv("WMMA_NEW32") != nullptr;
        const bool use_m64 = std::getenv("WMMA_NEW64") != nullptr;
        const bool use_small = use_m16 || use_m32 || use_m64;
        const char* m16_name = use_m64 ? "wgemm_wmma_m64" : (use_m32 ? "wgemm_wmma_m32" : "wgemm_wmma_m16");
        const char* bench_name = use_m64 ? "m64" : (use_m32 ? "m32" : (use_m16 ? "m16" : "HC-down"));
        const uint32_t copies = std::max(1u, std::min(16u, uint32_t((256ull * 1024 * 1024) / (uint64_t(K) * N * 2ull))));
        const uint32_t w_words = K * N / 2u;
        std::vector<uint32_t> wh(size_t(w_words) * copies);
        for (uint32_t i = 0; i < w_words; ++i) {
            uint16_t a = float_to_half(float(int(rng() % 2000) - 1000) * 0.0005f);
            uint16_t b = float_to_half(float(int(rng() % 2000) - 1000) * 0.0005f);
            wh[i] = uint32_t(a) | (uint32_t(b) << 16u);
        }
        for (uint32_t c = 1; c < copies; ++c)
            std::memcpy(wh.data() + size_t(c) * w_words, wh.data(), size_t(w_words) * 4);
        auto bw = ctx.create_buffer(wh.size() * 4ull);
        ctx.upload(*bw, wh.data(), wh.size() * 4ull);
        std::vector<uint16_t> xh(size_t(M) * K);
        for (auto& v : xh) v = float_to_half(float(int(rng() % 2000) - 1000) * 0.002f);
        auto bx = ctx.create_buffer(xh.size() * 2ull);
        ctx.upload(*bx, xh.data(), xh.size() * 2ull);
        auto bp = ctx.create_buffer(size_t(16) * M * N * 4ull);
        auto bo = ctx.create_buffer(size_t(M) * N * 4ull);
        const std::vector<uint32_t> configs = std::getenv("WMMA_CONFIG")
            ? std::vector<uint32_t>{uint32_t(std::atoi(std::getenv("WMMA_CONFIG")))}
            : std::vector<uint32_t>{0u, 1u, 2u, 4u, 8u, 16u};
        std::vector<double> best(configs.size(), 1e9);
        std::vector<float> ref;
        auto valid_config = [&](uint32_t ks) { return ks <= 1u || (K % ks == 0u && (K / ks) % 32u == 0u); };

        auto record = [&](uint32_t ks, uint32_t off) {
            P16 p{}; p.u[0] = M; p.u[1] = K; p.u[2] = N; p.u[5] = N;
            p.u[6] = off; p.u[7] = K; p.u[8] = 8u; p.u[9] = ks;
            if (ks == 0u) {
                ctx.record_dispatch(use_small ? m16_name : "wgemm_wmma", p.u, 64, (N + 127u) / 128u, (M + 127u) / 128u, 1,
                                    {{bx.get(), 0}, {bw.get(), 0}, {bo.get(), 0}, {bo.get(), 0}, {bo.get(), 0}});
            } else {
                ctx.record_dispatch(use_small ? m16_name : "wgemm_wmma_sk", p.u, 64, (N + 127u) / 128u, (M + 127u) / 128u, ks,
                                    {{bx.get(), 0}, {bw.get(), 0}, {bp.get(), 0}, {bp.get(), 0}, {bp.get(), 0}});
                P16 dr{}; dr.u[0] = N; dr.u[1] = M; dr.u[4] = N; dr.u[5] = ks;
                ctx.record_dispatch("dense_part_reduce", dr.u, 64, (N + 63u) / 64u, M, 1,
                                    {{bp.get(), 0}, {bo.get(), 0}});
            }
        };
        for (size_t ci = 0; ci < configs.size(); ++ci) {
            uint32_t ks = configs[ci];
            if (!valid_config(ks)) continue;
            ctx.begin_commands(); record(ks, 0); ctx.submit_and_wait();
            std::vector<float> got(size_t(M) * N);
            ctx.download(*bo, got.data(), got.size() * 4ull);
            if (ci == 0u) ref = got;
            if (!ref.empty()) {
                double rl = rel_l2(ref, got);
                if (!(rl < 2e-3)) { std::printf("FAIL split-K=%u relL2=%.3e\n", ks, rl); ok = false; }
            }
        }
        for (int rep = 0; rep < 7; ++rep) {
            for (size_t ci = 0; ci < configs.size(); ++ci) {
                uint32_t ks = configs[ci];
            if (!valid_config(ks)) continue;
                ctx.begin_commands();
                for (uint32_t i = 0; i < 5; ++i) record(ks, ((i + rep) % copies) * w_words);
                ctx.submit_and_wait();
                best[ci] = std::min(best[ci], ctx.last_gpu_submit_ms / 5.0);
            }
        }
        for (size_t ci = 0; ci < configs.size(); ++ci) {
            uint32_t ks = configs[ci];
            if (!valid_config(ks)) continue;
            double tf = 2.0 * M * K * N / (best[ci] * 1e-3) / 1e12;
            if (ks == 0u) std::printf("%s M=%u K=%u N=%u regular: %.3f ms (%.2f TF/s)\n", bench_name, M, K, N, best[ci], tf);
            else std::printf("%s M=%u K=%u N=%u split-K=%u: %.3f ms (%.2f TF/s)\n", bench_name, M, K, N, ks, best[ci], tf);
        }
        std::printf("WMMA split-K bench: %s\n", ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        std::_Exit(ok ? 0 : 1);
    }

    {
        struct S { uint32_t K, N, M; };
        std::vector<S> shapes = {
            {2048, 8192, 2987}, {2048, 4096, 2987}, {4096, 2048, 2987}, {2048, 512, 2987},
            {2048, 640, 2987}, {512, 2048, 2987}, {8192, 256, 2987}, {256, 8192, 2987}, {2048, 8192, 512},
        };
        if (std::getenv("WMMA_SMALL")) shapes = {
            {2048, 512, 5}, {2048, 512, 8}, {2048, 512, 15}, {2048, 512, 16},
            {2048, 8192, 8}, {2048, 4096, 8}, {4096, 2048, 8}, {2048, 640, 8},
            {512, 2048, 8}, {8192, 256, 8}, {256, 8192, 8},
        };
        if (std::getenv("WMMA_M32")) shapes = {
            {2048, 512, 17}, {2048, 512, 24}, {2048, 512, 31}, {2048, 512, 32},
            {2048, 8192, 24}, {2048, 4096, 24}, {4096, 2048, 24}, {2048, 640, 24},
            {512, 2048, 24}, {8192, 256, 24}, {256, 8192, 24},
        };
        if (std::getenv("WMMA_M64")) shapes = {
            {2048, 512, 33}, {2048, 512, 48}, {2048, 512, 63}, {2048, 512, 64},
            {2048, 8192, 48}, {2048, 4096, 48}, {4096, 2048, 48}, {2048, 640, 48},
            {512, 2048, 48}, {8192, 256, 48}, {256, 8192, 48},
        };
        auto bx = ctx.create_buffer(3000ull * 8192 * 4);
        auto bo = ctx.create_buffer(3000ull * 24832 * 4);
        struct VCfg { const char* name; uint32_t u8; bool fp16a; };
        std::vector<VCfg> vc = {{"wgemm_wmma", 0, true}, {"wgemm_wmma", 1, true}, {"wgemm_wmma", 2, true}, {"wgemm_wmma", 4, true}, {"wgemm_wmma", 8, true}, {"wgemm_wmma_m16", 0, true}, {"wgemm_wmma_m32", 0, true}, {"wgemm_wmma_m64", 0, true}};
        for (auto& cfg : vc) {
          const char* gname = cfg.name;
          if (std::getenv("WMMA_ONLY_M16") && std::strstr(gname, "wgemm_wmma_m16") != gname) continue;
          if (std::getenv("WMMA_ONLY_M32") && std::strcmp(gname, "wgemm_wmma_m32") != 0) continue;
          if (std::getenv("WMMA_ONLY_M64") && std::strcmp(gname, "wgemm_wmma_m64") != 0) continue;
          if (std::getenv("WMMA_ONLY_OLD") && std::strstr(gname, "wgemm_wmma_m") == gname) continue;
          const char* gname_disp = gname;
        for (auto& s : shapes) {
            if (s.M > 16u && std::strstr(gname, "wgemm_wmma_m16") == gname) continue;
            if (s.M > 32u && std::strcmp(gname, "wgemm_wmma_m32") == 0) continue;
            if (s.M > 64u && std::strcmp(gname, "wgemm_wmma_m64") == 0) continue;
            uint32_t w_words_per = (s.K * s.N) / 2u;
            uint32_t copies = std::max(1u, std::min(4u, uint32_t((256ull * 1024 * 1024) / std::max<uint32_t>(1u, s.K * s.N * 2ull))));
            std::vector<uint32_t> wh(size_t(w_words_per) * copies);
            std::vector<uint16_t> w_h(size_t(s.K) * s.N);
            std::vector<float> w_f(size_t(s.K) * s.N);
            for (size_t i = 0; i < w_h.size(); ++i) {
                float f = (float(int(rng() % 2000) - 1000)) * 0.0005f;
                uint16_t hb = float_to_half(f);
                w_h[i] = hb; w_f[i] = half_to_float(hb);
                if (i % 2 == 0) wh[i / 2] = uint32_t(hb);
                else wh[i / 2] |= (uint32_t(hb) << 16);
            }
            for (uint32_t c = 1; c < copies; ++c)
                std::memcpy(wh.data() + size_t(c) * w_words_per, wh.data(), size_t(w_words_per) * 4);
            auto bw = ctx.create_buffer(wh.size() * 4ull);
            ctx.upload(*bw, wh.data(), wh.size() * 4ull);

            std::vector<float> x(size_t(s.M) * s.K);
            for (auto& v : x) v = float(int(rng() % 2000) - 1000) * 0.002f;
            ctx.upload(*bx, x.data(), x.size() * 4ull);

            std::vector<uint16_t> xh(size_t(s.M) * s.K);
            for (size_t i = 0; i < xh.size(); ++i) xh[i] = float_to_half(x[i]);
            auto bxh = ctx.create_buffer(xh.size() * 2);
            if (cfg.fp16a) ctx.upload(*bxh, xh.data(), xh.size() * 2);
            P16 p{}; p.u[0] = s.M; p.u[1] = s.K; p.u[2] = s.N; p.u[3] = 0; p.u[4] = 0;
            p.u[5] = s.N; p.u[6] = 0; p.u[7] = cfg.fp16a ? s.K : s.K; p.u[8] = cfg.u8;
            if (cfg.fp16a) ctx.run_simple(gname, p.u, 64, (s.N+127u)/128u, (s.M+127u)/128u, 1, {{bxh.get(),0},{bw.get(),0},{bo.get(),0},{bo.get(),0},{bo.get(),0}});
            else ctx.run_simple(gname, p.u, 64, (s.N+127u)/128u, (s.M+127u)/128u, 1, {{bx.get(),0},{bw.get(),0},{bo.get(),0},{bo.get(),0},{bo.get(),0}});
            std::vector<float> got(size_t(s.M) * s.N);
            ctx.download(*bo, got.data(), got.size() * 4ull);

            uint32_t m_check = std::min<uint32_t>(s.M, 64u);
            std::vector<float> xr(size_t(m_check) * s.K), ref(size_t(m_check) * s.N);
            for (size_t i = 0; i < xr.size(); ++i) xr[i] = half_to_float(float_to_half(x[i]));
            for (uint32_t m = 0; m < m_check; ++m)
                for (uint32_t n = 0; n < s.N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < s.K; ++k) acc += double(xr[size_t(m) * s.K + k]) * double(w_f[size_t(n) * s.K + k]);
                    ref[size_t(m) * s.N + n] = float(acc);
                }
            std::vector<float> got_c(size_t(m_check) * s.N);
            for (uint32_t m = 0; m < m_check; ++m)
                std::memcpy(got_c.data() + size_t(m) * s.N, got.data() + size_t(m) * s.N, s.N * 4);
            double rl = rel_l2(ref, got_c);
            if (!(rl < 2e-3)) { std::printf("FAIL wgemm_wmma K=%u N=%u M=%u\n", s.K, s.N, s.M); ok = false; }

            double best_ms = 1e9;
            for (int t = 0; t < 5; ++t) {
                ctx.begin_commands();
                for (int i = 0; i < 10; ++i) {
                    P16 q = p; q.u[6] = (uint32_t(i % int(copies)) * w_words_per);
                    if (cfg.fp16a) ctx.record_dispatch(gname, q.u, 64, (s.N+127u)/128u, (s.M+127u)/128u, 1, {{bxh.get(),0},{bw.get(),0},{bo.get(),0},{bo.get(),0},{bo.get(),0}});
                    else ctx.record_dispatch(gname, q.u, 64, (s.N+127u)/128u, (s.M+127u)/128u, 1, {{bx.get(),0},{bw.get(),0},{bo.get(),0},{bo.get(),0},{bo.get(),0}});
                }
                ctx.submit_and_wait();
                best_ms = std::min(best_ms, ctx.last_gpu_submit_ms / 10.0);
            }
            double tflops = 2.0 * s.M * s.K * s.N / (best_ms * 1e-3) / 1e12;
            std::printf("%-15s u8=%-2u K=%4u N=%5u M=%4u: %.3f ms  (%.2f TF/s)  relL2=%.3e\n", gname_disp, cfg.u8, s.K, s.N, s.M, best_ms, tflops, rl);
        }
        }
    }
    if (std::getenv("WMMA_SKIP_MOE")) { std::printf("test_wmma Part1: %s\n", ok ? "PASS" : "FAIL"); std::fflush(stdout); std::_Exit(ok ? 0 : 1); }

    {
        const uint32_t D = 2048, K = 2048, inter = 512, top_k = 8;
        const uint32_t E_acc = 64, E_bench = 256;
        for (uint32_t E : {E_acc, E_bench}) {
            bool is_bench = (E == E_bench);
            std::vector<Exl3Matrix> gm(E), um(E), dm(E);
            std::vector<uint32_t> slab_u32;
            std::vector<uint32_t> meta_h(65536, 0);
            auto add_mat = [&](Exl3Matrix& m, int Kin, int Nin, int bits) {
                m.in_features = Kin; m.out_features = Nin; m.bits = bits; m.cb = 1;
                size_t n_u16 = size_t(Kin / 16) * (Nin / 16) * (16 * bits);
                m.trellis.resize(n_u16);
                for (auto& v : m.trellis) v = uint16_t(rng());
                m.suh.resize(Kin); m.svh.resize(Nin);
                for (auto& v : m.suh) v = 0.8f + float(rng() % 1000) / 1000.0f;
                for (auto& v : m.svh) v = 0.8f + float(rng() % 1000) / 1000.0f;
            };
            for (uint32_t e = 0; e < E; ++e) {
                add_mat(gm[e], K, inter, 3);
                add_mat(um[e], K, inter, 3);
                add_mat(dm[e], inter, D, 4);
            }
            auto push_u32_vec = [&](const Exl3Matrix& m) {
                uint32_t off = uint32_t(slab_u32.size());
                for (size_t i = 0; i < m.trellis.size(); i += 2)
                    slab_u32.push_back(uint32_t(m.trellis[i]) | (uint32_t(m.trellis[i + 1]) << 16));
                return off;
            };
            for (uint32_t e = 0; e < E; ++e) {
                meta_h[e] = push_u32_vec(gm[e]);
                meta_h[1024 + e] = push_u32_vec(um[e]);
                meta_h[2048 + e] = push_u32_vec(dm[e]);
            }
            auto b_slab = ctx.create_buffer(size_t(slab_u32.size()) * 4ull);
            ctx.upload(*b_slab, slab_u32.data(), slab_u32.size() * 4ull);
            auto b_meta = ctx.create_buffer(meta_h.size() * 4ull);
            ctx.upload(*b_meta, meta_h.data(), meta_h.size() * 4ull);

            std::vector<float> msuh_h(size_t(E) * K * 2 + size_t(E) * inter, 1.0f);
            std::vector<float> msvh_h(size_t(E) * inter * 2 + size_t(E) * D, 1.0f);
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
            auto lut_h = std::vector<uint32_t>(65536, 0);
            auto b_lut = ctx.create_buffer(lut_h.size() * 4ull);

            if (!is_bench) {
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

                    auto gu_had = ctx.create_buffer(size_t(2) * R * K * 2);
                    auto gu_out = ctx.create_buffer(size_t(2) * R * inter * 2);
                    auto down_out = ctx.create_buffer(size_t(R) * D * 2);
                    auto gdesc = ctx.create_buffer(65536 * 4ull), ord = ctx.create_buffer(R * 4), inv = ctx.create_buffer(R * 4);
                    auto mout = ctx.create_buffer(size_t(M) * D * 4), shd = ctx.create_buffer(size_t(M) * D * 4), shlg = ctx.create_buffer(size_t(M) * 4);
                    {
                        std::vector<float> s1(size_t(M) * D, 0.05f), s2(size_t(M), 0.1f);
                        ctx.upload(*shd, s1.data(), s1.size() * 4ull); ctx.upload(*shlg, s2.data(), s2.size() * 4ull);
                    }
                    ctx.begin_commands();
                    record_moe_wmma(ctx, M, R, E, D, K, inter, top_k, gsuh_off, usuh_off, dsuh_off, gsvh_off, usvh_off, dsvh_off,
                                    x, rsel, rw, b_slab, b_meta, b_msuh, b_msvh, b_lut,
                                    gu_had, gu_out, down_out, gdesc, ord, inv, mout, shd, shlg);
                    ctx.submit_and_wait();

                    std::vector<float> got, rw_h;
                    got.resize(size_t(M) * D); rw_h.resize(size_t(R));
                    std::vector<uint32_t> rsel_h;
                    rsel_h.resize(size_t(R));
                    ctx.download(*mout, got.data(), got.size() * 4ull);
                    ctx.download(*rsel, rsel_h.data(), rsel_h.size() * 4ull);
                    ctx.download(*rw, rw_h.data(), rw_h.size() * 4ull);

                    std::vector<std::vector<float>> wcg(E), wcu(E), wcd(E);
                    for (uint32_t e = 0; e < E; ++e) {
                        wcg[e] = exl3_decode_wcode(gm[e]);
                        wcu[e] = exl3_decode_wcode(um[e]);
                        wcd[e] = exl3_decode_wcode(dm[e]);
                    }
                    std::vector<float> ref(size_t(M) * D, 0.0f);
                    std::vector<std::vector<float>> g_rows, u_rows, d_rows, gx;
                    g_rows.resize(size_t(R)); u_rows.resize(size_t(R)); gx.resize(size_t(R));
                    d_rows.resize(size_t(R), std::vector<float>(D));
                    const unsigned nthr = 8;
                    std::vector<std::thread> pool;
                    for (unsigned t = 0; t < nthr; ++t) {
                        pool.emplace_back([&, t]() {
                            for (uint32_t i = t; i < R; i += nthr) {
                                uint32_t m = i / top_k, e = rsel_h[i];
                                std::vector<float> xx(xh.begin() + size_t(m) * D, xh.begin() + size_t(m + 1) * D);
                                exl3_fwd_cpu(gm[e], xx, 1, wcg[e], g_rows[i]);
                                exl3_fwd_cpu(um[e], xx, 1, wcu[e], u_rows[i]);
                            }
                        });
                    }
                    for (auto& th : pool) th.join();
                    pool.clear();
                    for (uint32_t i = 0; i < R; ++i) {
                        std::vector<float> mid(inter);
                        for (uint32_t j = 0; j < inter; ++j) {
                            float g = g_rows[i][j];
                            mid[j] = (g / (1.0f + std::exp(-g))) * u_rows[i][j];
                        }
                        gx[i] = mid;
                    }
                    for (unsigned t = 0; t < nthr; ++t) {
                        pool.emplace_back([&, t]() {
                            for (uint32_t i = t; i < R; i += nthr) {
                                uint32_t e = rsel_h[i];
                                exl3_fwd_cpu(dm[e], gx[i], 1, wcd[e], d_rows[i]);
                            }
                        });
                    }
                    for (auto& th : pool) th.join();
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t k = 0; k < top_k; ++k) {
                            uint32_t i = m * top_k + k;
                            float w = rw_h[i];
                            for (uint32_t d = 0; d < D; ++d) ref[size_t(m) * D + d] += w * d_rows[i][d];
                        }
                        for (uint32_t d = 0; d < D; ++d) ref[size_t(m) * D + d] += 0.05f * (1.0f / (1.0f + std::exp(-0.1f)));
                    }
                    double rl = rel_l2(ref, got);
                    std::printf("MoE WMMA pipeline M=%u E=%u: relL2=%.3e\n", M, E, rl);
                    if (!(rl < 8e-3)) ok = false;
                }
            } else {
                for (uint32_t M : {2987u, 4096u}) {
                    uint32_t R = M * top_k;
                    auto x = ctx.create_buffer(size_t(M) * D * 4);
                    std::vector<float> xh(size_t(M) * D, 0.02f);
                    ctx.upload(*x, xh.data(), xh.size() * 4ull);
                    auto rlog = ctx.create_buffer(size_t(M) * E * 4), rsel = ctx.create_buffer(size_t(R) * 4), rw = ctx.create_buffer(size_t(R) * 4);
                    {
                        std::vector<float> rl(size_t(M) * E);
                        for (size_t i = 0; i < rl.size(); ++i) rl[i] = std::sin(float(i) * 0.713f) * 3.0f;
                        ctx.upload(*rlog, rl.data(), rl.size() * 4ull);
                    }
                    P16 tp{}; tp.u[0] = M; tp.u[1] = E; tp.u[2] = top_k;
                    ctx.run_simple("moe_topk", tp.u, 64, M, 1, 1, {{rlog.get(), 0}, {rsel.get(), 0}, {rw.get(), 0}});

                    auto gu_had = ctx.create_buffer(size_t(2) * R * K * 2);
                    auto gu_out = ctx.create_buffer(size_t(2) * R * inter * 2);
                    auto down_out = ctx.create_buffer(size_t(R) * D * 2);
                    auto gdesc = ctx.create_buffer(65536 * 4ull), ord = ctx.create_buffer(R * 4), inv = ctx.create_buffer(R * 4);
                    auto mout = ctx.create_buffer(size_t(M) * D * 4), shd = ctx.create_buffer(size_t(M) * D * 4), shlg = ctx.create_buffer(size_t(M) * 4);
                    auto run_rec = [&]() {
                        record_moe_wmma(ctx, M, R, E, D, K, inter, top_k, gsuh_off, usuh_off, dsuh_off, gsvh_off, usvh_off, dsvh_off,
                                        x, rsel, rw, b_slab, b_meta, b_msuh, b_msvh, b_lut,
                                        gu_had, gu_out, down_out, gdesc, ord, inv, mout, shd, shlg);
                    };
                    double best = 1e9;
                    for (int t = 0; t < 5; ++t) {
                        ctx.begin_commands();
                        for (int i = 0; i < 5; ++i) run_rec();
                        ctx.submit_and_wait();
                        best = std::min(best, ctx.last_gpu_submit_ms / 5.0);
                    }
                    double ms_layer = best;
                    std::printf("  M=%u moe WMMA 6-kernel layer: %.3f ms -> 40-layer MoE %.1f ms (MoE-only %.1f tok/s)\n",
                                M, ms_layer, ms_layer * 40.0, double(M) / (ms_layer * 40.0 / 1000.0));
                    const char* names[6] = {"moe_wm_group_build", "moe_pf_gather_had", "moe_group_wmma_b3", "moe_pf_act", "moe_group_wmma_b4", "moe_pf_reduce_had"};
                    for (int k = 0; k < 6; ++k) {
                        auto record_one = [&]() {
                            P16 u{};
                            if (k == 0) {
                                u.u[0] = R; u.u[1] = E;
                                ctx.record_dispatch(names[k], u.u, 64, 1, 1, 1, {{rsel.get(), 0}, {gdesc.get(), 0}, {ord.get(), 0}, {inv.get(), 0}});
                            } else if (k == 1) {
                                u.u[0] = R; u.u[1] = K; u.u[3] = gsuh_off; u.u[5] = D; u.u[6] = top_k; u.u[8] = usuh_off;
                                uint32_t gj = 2u * R * (K / 128u);
                                ctx.record_dispatch(names[k], u.u, 64, (gj + 7u) / 8u, 1, 1, {{x.get(), 0}, {b_msuh.get(), 0}, {gu_had.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
                            } else if (k == 2) {
                                u.u[0] = R; u.u[1] = K; u.u[2] = inter; u.u[3] = K / 8u; u.u[4] = R * (K / 8u); u.u[5] = R * inter; u.u[6] = 1u;
                                uint32_t mg = R / 64u + E + 2u;
                                ctx.record_dispatch(names[k], u.u, 64, (inter + 127u) / 128u, mg, 2, {{b_slab.get(), 0}, {b_meta.get(), 0}, {gdesc.get(), 0}, {gu_had.get(), 0}, {b_lut.get(), 0}, {gu_out.get(), 0}, {b_meta.get(), 1024 * 4}});
                            } else if (k == 3) {
                                u.u[0] = R; u.u[1] = inter; u.u[2] = gsvh_off; u.u[3] = usvh_off; u.u[4] = dsuh_off;
                                uint32_t aj = R * (inter / 128u);
                                ctx.record_dispatch(names[k], u.u, 64, (aj + 7u) / 8u, 1, 1, {{gu_out.get(), 0}, {b_msvh.get(), 0}, {b_msuh.get(), 0}, {ord.get(), 0}, {rsel.get(), 0}});
                            } else if (k == 4) {
                                u.u[0] = R; u.u[1] = inter; u.u[2] = D; u.u[3] = inter / 8u; u.u[6] = 1u;
                                uint32_t mg = R / 64u + E + 2u;
                                ctx.record_dispatch(names[k], u.u, 64, (D + 127u) / 128u, mg, 1, {{b_slab.get(), 0}, {b_meta.get(), 2048 * 4}, {gdesc.get(), 0}, {gu_out.get(), 0}, {b_lut.get(), 0}, {down_out.get(), 0}, {b_meta.get(), 0}});
                            } else {
                                u.u[0] = M; u.u[1] = D; u.u[2] = top_k; u.u[3] = dsvh_off; u.u[8] = 1u;
                                uint32_t rj = M * (D / 128u);
                                ctx.record_dispatch(names[k], u.u, 64, (rj + 7u) / 8u, 1, 1, {{down_out.get(), 0}, {rsel.get(), 0}, {rw.get(), 0}, {inv.get(), 0}, {b_msvh.get(), 0}, {mout.get(), 0}, {shd.get(), 0}, {shlg.get(), 0}});
                            }
                        };
                        double bk = 1e9;
                        for (int t = 0; t < 5; ++t) {
                            ctx.begin_commands();
                            for (int i = 0; i < 10; ++i) record_one();
                            ctx.submit_and_wait();
                            bk = std::min(bk, ctx.last_gpu_submit_ms / 10.0);
                        }
                        std::printf("    k%d %-22s: %.3f ms\n", k, names[k], bk);
                    }
                }
            }
        }
    }

    std::printf("test_wmma: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 3;
}
