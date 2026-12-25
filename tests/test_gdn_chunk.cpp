#include "vk_context.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b, size_t n, double& max_abs) {
    double se = 0.0, sr = 0.0; max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        se += d * d; sr += double(b[i]) * b[i]; max_abs = std::max(max_abs, std::abs(d));
    }
    return std::sqrt(se / std::max(1e-20, sr));
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    ctx.gpu_timestamps_enabled = true;
    const uint32_t nk = 16, nv = 32, dk = 128, dv = 128, max_m = 2987;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> qkv(size_t(max_m) * 8192), ba(size_t(max_m) * nv * 2), s0(size_t(nv) * dk * dv);
    for (auto& v : qkv) v = dist(rng);
    for (size_t i = 0; i < ba.size() / 2; ++i) {
        ba[i] = 0.5f + 0.5f * dist(rng);
        ba[i + size_t(max_m) * nv] = 0.94f + 0.03f * (dist(rng) + 1.0f);
    }
    for (auto& v : s0) v = 0.2f * dist(rng);
    auto bqkv = ctx.create_buffer(qkv.size() * 4);
    auto bba = ctx.create_buffer(ba.size() * 4);
    auto bs1 = ctx.create_buffer(s0.size() * 4), bs2 = ctx.create_buffer(s0.size() * 4);
    auto bo1 = ctx.create_buffer(size_t(max_m) * nv * dv * 4), bo2 = ctx.create_buffer(size_t(max_m) * nv * dv * 4);
    auto dummy = ctx.create_buffer(256);
    ctx.upload(*bqkv, qkv.data(), qkv.size() * 4);
    ctx.upload(*bba, ba.data(), ba.size() * 4);
    std::vector<float> o1(size_t(max_m) * nv * dv), o2(o1.size()), ss1(s0.size()), ss2(s0.size());
    bool ok = true;

    for (uint32_t M : {1u, 2u, 4u, 8u, 16u, 17u, 64u, 257u}) {
        ctx.upload(*bs1, s0.data(), s0.size() * 4);
        ctx.upload(*bs2, s0.data(), s0.size() * 4);
        P16 p{};
        p.u[0] = M; p.u[1] = nk; p.u[2] = nv; p.u[3] = dk; p.u[4] = dv;
        p.u[6] = 0; p.u[7] = max_m * nv; p.u[10] = 8192;
        ctx.run_simple("gdn_recur_reg", p.u, 64, nv, 1, 1,
                       {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs1.get(), 0}, {bo1.get(), 0}, {dummy.get(), 0}});
        ctx.run_simple("gdn_chunk", p.u, 64, nv, 1, 1,
                       {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs2.get(), 0}, {bo2.get(), 0}, {dummy.get(), 0}});
        size_t on = size_t(M) * nv * dv;
        ctx.download(*bo1, o1.data(), on * 4);
        ctx.download(*bo2, o2.data(), on * 4);
        ctx.download(*bs1, ss1.data(), ss1.size() * 4);
        ctx.download(*bs2, ss2.data(), ss2.size() * 4);
        double mo, ms;
        double ro = rel_l2(o2, o1, on, mo), rs = rel_l2(ss2, ss1, ss1.size(), ms);
        std::printf("gdn_chunk M=%u: out relL2=%.4e max=%.4e | state relL2=%.4e max=%.4e\n", M, ro, mo, rs, ms);
        if (!(ro < 0.03 && rs < 0.03)) ok = false;
    }

    P16 p{};
    p.u[0] = max_m; p.u[1] = nk; p.u[2] = nv; p.u[3] = dk; p.u[4] = dv;
    p.u[6] = 0; p.u[7] = max_m * nv; p.u[10] = 8192;
    double old_ms = 1e9, new_ms = 1e9;
    for (int i = 0; i < 5; ++i) {
        ctx.run_simple("gdn_recur_reg", p.u, 64, nv, 1, 1,
                       {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs1.get(), 0}, {bo1.get(), 0}, {dummy.get(), 0}});
        old_ms = std::min(old_ms, ctx.last_gpu_submit_ms);
        ctx.run_simple("gdn_chunk", p.u, 64, nv, 1, 1,
                       {{bqkv.get(), 0}, {bba.get(), 0}, {bba.get(), 0}, {bs2.get(), 0}, {bo2.get(), 0}, {dummy.get(), 0}});
        new_ms = std::min(new_ms, ctx.last_gpu_submit_ms);
    }
    std::printf("gdn_chunk M=%u: recurrent=%.3f ms chunk=%.3f ms speedup=%.2fx | %s\n",
                max_m, old_ms, new_ms, old_ms / new_ms, ok ? "PASS" : "FAIL");
    std::_Exit(ok ? 0 : 1);
}
