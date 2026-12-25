#include "vk_context.hpp"
#include "half.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strixwin;
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i]-b[i]; se += d*d; sr += double(a[i])*a[i]; }
    return std::sqrt(se / std::max(1e-20, sr));
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    ctx.gpu_timestamps_enabled = true;
    ctx.skip_redundant_binds = true;
    std::mt19937 rng(77);
    uint32_t nq = 16, nk = 2, hd = 256, cr = 4;

    for (auto cfg : {std::pair<uint32_t, uint32_t>{33u, 37u}, {129u, 0u}, {256u, 512u}}) {
        uint32_t M = cfg.first, past_len = cfg.second, total = past_len + M;
        uint32_t max_blocks = total / cr + 64u, mw = (max_blocks + 31u) / 32u;
        uint32_t topk = std::min(max_blocks, 512u);
        std::vector<uint32_t> q(size_t(M)*nq*hd), g(size_t(M)*nq*hd), kc(size_t(total)*nk*hd), vc(size_t(total)*nk*hd), mask(size_t(M)*mw, 0);
        for (auto* v : {&q, &g, &kc, &vc}) for (auto& x : *v) x = fbits(float(int(rng()%2000)-1000)*0.001f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t b = 0; b < topk && b < (past_len+m+1)/cr; ++b) {
                uint32_t blk = (b * 2654435761u) % std::max(1u, (past_len+m+1)/cr);
                mask[size_t(m)*mw + blk/32u] |= (1u << (blk&31u));
            }
        }
        auto bq = ctx.create_buffer(q.size()*4), bg = ctx.create_buffer(g.size()*4), bk = ctx.create_buffer(kc.size()*4), bv = ctx.create_buffer(vc.size()*4);
        auto bm = ctx.create_buffer(mask.size()*4), bo_ref = ctx.create_buffer(size_t(M)*nq*hd*4), bo_new = ctx.create_buffer(size_t(M)*nq*hd*4);
        ctx.upload(*bq, q.data(), q.size()*4); ctx.upload(*bg, g.data(), g.size()*4);
        ctx.upload(*bk, kc.data(), kc.size()*4); ctx.upload(*bv, vc.data(), vc.size()*4);
        ctx.upload(*bm, mask.data(), mask.size()*4);
        ctx.fill_zero(*bo_ref); ctx.fill_zero(*bo_new);

        P16 pr{}; pr.u[0]=M; pr.u[1]=nq; pr.u[2]=nk; pr.u[3]=hd; pr.u[4]=past_len; pr.u[11]=mw; pr.u[12]=1;
        ctx.run_simple("attn_qsa", pr.u, 64, M, nq, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_ref.get(),0},{bm.get(),0}});
        P16 pn = pr; pn.u[13] = cr;
        ctx.run_simple("attn_qsa_pf", pn.u, 64, (M+15u)/16u, nq, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_new.get(),0},{bm.get(),0}});
        std::vector<float> r(M*nq*hd), n(M*nq*hd);
        ctx.download(*bo_ref, r.data(), r.size()*4); ctx.download(*bo_new, n.data(), n.size()*4);
        std::printf("attn_qsa_pf M=%u past=%u relL2 vs attn_qsa = %.4e\n", M, past_len, rel_l2(r, n));
    }

    // Speed benchmark M=2987 past=0 with realistic topk=512 QSA blocks per row
    uint32_t M = 2987, total = M, mw = (M/cr + 63u)/32u;
    std::vector<uint32_t> q(size_t(M)*nq*hd), g(size_t(M)*nq*hd), kc(size_t(total)*nk*hd), vc(size_t(total)*nk*hd), mask(size_t(M)*mw, 0);
    for (auto* v : {&q, &g, &kc, &vc}) for (auto& x : *v) x = fbits(float(int(rng()%2000)-1000)*0.001f);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t nbq = (m+1)/cr;
        for (uint32_t b = 0; b < 512u && b < nbq; ++b) { uint32_t blk = (b*7919u + m*13u) % nbq; mask[size_t(m)*mw + blk/32u] |= (1u << (blk&31u)); }
    }
    auto bq = ctx.create_buffer(q.size()*4), bg = ctx.create_buffer(g.size()*4), bk = ctx.create_buffer(kc.size()*4), bv = ctx.create_buffer(vc.size()*4), bm = ctx.create_buffer(mask.size()*4), bo = ctx.create_buffer(size_t(M)*nq*hd*4);
    ctx.upload(*bq, q.data(), q.size()*4); ctx.upload(*bg, g.data(), g.size()*4);
    ctx.upload(*bk, kc.data(), kc.size()*4); ctx.upload(*bv, vc.data(), vc.size()*4); ctx.upload(*bm, mask.data(), mask.size()*4);

    P16 pn{}; pn.u[0]=M; pn.u[1]=nq; pn.u[2]=nk; pn.u[3]=hd; pn.u[4]=0; pn.u[11]=mw; pn.u[12]=1; pn.u[13]=cr;
    double best_new = 1e9;
    for (int t = 0; t < 5; ++t) {
        ctx.begin_commands();
        for (int i = 0; i < 5; ++i) ctx.record_dispatch("attn_qsa_pf", pn.u, 64, (M+15u)/16u, nq, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo.get(),0},{bm.get(),0}});
        ctx.submit_and_wait();
        best_new = std::min(best_new, ctx.last_gpu_submit_ms/5.0);
    }
    P16 pr = pn;
    double best_old = 1e9;
    for (int t = 0; t < 3; ++t) {
        ctx.begin_commands();
        ctx.record_dispatch("attn_qsa", pr.u, 64, M, nq, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo.get(),0},{bm.get(),0}});
        ctx.submit_and_wait();
        best_old = std::min(best_old, ctx.last_gpu_submit_ms);
    }
    std::printf("M=%u speed: legacy attn_qsa=%.3f ms vs attn_qsa_pf=%.3f ms (x%.1f faster)\n", M, best_old, best_new, best_old/best_new);
    std::fflush(stdout);
    std::_Exit(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 3;
}
