#include "exl3.hpp"
#include "half.hpp"
#include "vk_context.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strixwin;
struct P16 { uint32_t u[16] = {0}; };

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i]-b[i]; se += d*d; sr += double(a[i])*a[i]; }
    return std::sqrt(se / std::max(1e-20, sr));
}

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int variant = argc > 1 ? std::atoi(argv[1]) : 5; // 2 -> moe_wmma2, 5 -> moe_wmma5
    uint32_t gate_bits = argc > 2 ? uint32_t(std::atoi(argv[2])) : 3;
    VkContext ctx;
    ctx.init(false, -1, true);
    std::mt19937 rng(42);

    const uint32_t E = 256, D = 2048, K = 2048, inter = 512, top_k = 8;
    std::vector<uint16_t> gt(E * (K/16)*(inter/16)*(16*gate_bits)), ut(gt.size());
    // Use trellis via Exl3Matrix? Build packed u32 slabs directly with random u32 words (valid codebook patterns for mcg):
    // For exact CPU decode use Exl3Matrix so exl3_decode_wcode matches layout:
    std::vector<Exl3Matrix> gm(E), um(E), dm(E);
    std::vector<uint32_t> slab, meta(8192, 0);
    auto mk = [&](Exl3Matrix& m, int Kin, int Nin, int bits) {
        m.in_features = Kin; m.out_features = Nin; m.bits = bits; m.cb = 1;
        m.trellis.resize(size_t(Kin/16)*(Nin/16)*(16*bits));
        for (auto& v : m.trellis) v = uint16_t(rng());
        m.suh.resize(Kin); m.svh.resize(Nin);
        for (auto& v : m.suh) v = 0.9f + float(rng()%200)/1000.0f;
        for (auto& v : m.svh) v = 0.9f + float(rng()%200)/1000.0f;
    };
    auto pack = [&](const Exl3Matrix& m, uint32_t& slab_cur) {
        uint32_t off = slab_cur;
        for (size_t i = 0; i < m.trellis.size(); i += 2) slab.push_back(uint32_t(m.trellis[i]) | (uint32_t(m.trellis[i+1])<<16));
        slab_cur = uint32_t(slab.size());
        return off;
    };
    uint32_t sc = 0;
    for (uint32_t e = 0; e < E; ++e) {
        mk(gm[e], K, inter, gate_bits); mk(um[e], K, inter, gate_bits); mk(dm[e], inter, D, 4);
        meta[e] = pack(gm[e], sc); meta[1024+e] = pack(um[e], sc); meta[2048+e] = pack(dm[e], sc);
    }
    auto b_slab = ctx.create_buffer(slab.size()*4ull); ctx.upload(*b_slab, slab.data(), slab.size()*4ull);
    auto b_meta = ctx.create_buffer(meta.size()*4ull); ctx.upload(*b_meta, meta.data(), meta.size()*4ull);
    std::vector<float> msuh(size_t(2)*E*K + size_t(E)*inter), msvh(size_t(2)*E*inter + size_t(E)*D);
    for (uint32_t e = 0; e < E; ++e) {
        std::copy(gm[e].suh.begin(), gm[e].suh.end(), msuh.begin() + size_t(e)*K);
        std::copy(um[e].suh.begin(), um[e].suh.end(), msuh.begin() + size_t(E)*K + size_t(e)*K);
        std::copy(dm[e].suh.begin(), dm[e].suh.end(), msuh.begin() + size_t(2*E)*K + size_t(e)*inter);
        std::copy(gm[e].svh.begin(), gm[e].svh.end(), msvh.begin() + size_t(e)*inter);
        std::copy(um[e].svh.begin(), um[e].svh.end(), msvh.begin() + size_t(E)*inter + size_t(e)*inter);
        std::copy(dm[e].svh.begin(), dm[e].svh.end(), msvh.begin() + size_t(2*E)*inter + size_t(e)*D);
    }
    auto b_msuh = ctx.create_buffer(msuh.size()*4), b_msvh = ctx.create_buffer(msvh.size()*4);
    ctx.upload(*b_msuh, msuh.data(), msuh.size()*4); ctx.upload(*b_msvh, msvh.data(), msvh.size()*4);
    auto b_lut = ctx.create_buffer(65536*4ull);

    for (uint32_t M : {16u, 128u, 257u}) {
        uint32_t R = M * top_k, MT = 128u, BN = 128u;
        std::vector<float> xh(size_t(M)*D);
        for (auto& v : xh) v = float(int(rng()%2000)-1000)*0.0001f;
        auto x = ctx.create_buffer(xh.size()*4); ctx.upload(*x, xh.data(), xh.size()*4);
        auto rlog = ctx.create_buffer(size_t(M)*E*4), rsel = ctx.create_buffer(size_t(R)*4), rw = ctx.create_buffer(size_t(R)*4);
        {
            std::vector<float> rl(size_t(M)*E);
            for (auto& v : rl) v = std::sin(float(rng()%10000)*0.1f);
            ctx.upload(*rlog, rl.data(), rl.size()*4);
        }
        P16 tp{}; tp.u[0]=M; tp.u[1]=E; tp.u[2]=top_k;
        ctx.run_simple("moe_topk", tp.u, 64, M, 1, 1, {{rlog.get(),0},{rsel.get(),0},{rw.get(),0}});

        auto gu_had = ctx.create_buffer(size_t(2)*R*K*2), gu_out = ctx.create_buffer(size_t(2)*R*inter*2), down_out = ctx.create_buffer(size_t(R)*D*2);
        auto gdesc = ctx.create_buffer(65536*4ull), ord = ctx.create_buffer(R*4), inv = ctx.create_buffer(R*4);
        auto mout = ctx.create_buffer(size_t(M)*D*4), shd = ctx.create_buffer(size_t(M)*D*4), shlg = ctx.create_buffer(size_t(M)*4);
        { std::vector<float> s1(size_t(M)*D, 0.05f), s2(size_t(M), 0.1f); ctx.upload(*shd, s1.data(), s1.size()*4); ctx.upload(*shlg, s2.data(), s2.size()*4); }

        ctx.begin_commands();
        P16 gb{}; gb.u[0]=R; gb.u[1]=E; gb.u[2]=MT;
        ctx.record_dispatch("moe_wm_group_build", gb.u, 64, 1, 1, 1, {{rsel.get(),0},{gdesc.get(),0},{ord.get(),0},{inv.get(),0}});
        P16 gh{}; gh.u[0]=R; gh.u[1]=K; gh.u[3]=0; gh.u[5]=D; gh.u[6]=top_k; gh.u[8]=E*K;
        uint32_t gj = R*(K/128u);
        ctx.record_dispatch("moe_pf_gather_had", gh.u, 64, (gj+7u)/8u, 1, 1, {{x.get(),0},{b_msuh.get(),0},{gu_had.get(),0},{ord.get(),0},{rsel.get(),0}});
        uint32_t max_groups = R/MT + E + 2u;
        P16 mg{}; mg.u[0]=R; mg.u[1]=K; mg.u[2]=inter; mg.u[3]=K/8u; mg.u[4]=R*(K/8u); mg.u[5]=R*inter; mg.u[6]=1u; mg.u[7]=MT;
        std::string gpipe = (variant == 5 ? "moe_wmma5_b" : "moe_wmma2_b") + std::to_string(gate_bits);
        ctx.record_dispatch(gpipe, mg.u, 64, (inter+BN-1u)/BN, max_groups, 2,
                            {{b_slab.get(),0},{b_meta.get(),0},{gdesc.get(),0},{gu_had.get(),0},{b_lut.get(),0},{gu_out.get(),0},{b_meta.get(),1024*4}});
        P16 ac{}; ac.u[0]=R; ac.u[1]=inter; ac.u[2]=0; ac.u[3]=E*inter; ac.u[4]=uint32_t(2*E)*K; ac.u[5]=0;
        uint32_t aj = R*(inter/128u);
        ctx.record_dispatch("moe_pf_act", ac.u, 64, (aj+7u)/8u, 1, 1, {{gu_out.get(),0},{b_msvh.get(),0},{b_msuh.get(),0},{ord.get(),0},{rsel.get(),0}});
        P16 md{}; md.u[0]=R; md.u[1]=inter; md.u[2]=D; md.u[3]=inter/8u; md.u[4]=0; md.u[5]=0; md.u[6]=1u; md.u[7]=MT;
        std::string dpipe = (variant == 5 ? "moe_wmma5_b" : "moe_wmma2_b") + std::string("4");
        ctx.record_dispatch(dpipe, md.u, 64, (D+BN-1u)/BN, max_groups, 1,
                            {{b_slab.get(),0},{b_meta.get(),2048*4},{gdesc.get(),0},{gu_out.get(),0},{b_lut.get(),0},{down_out.get(),0},{b_meta.get(),0}});
        P16 rd{}; rd.u[0]=M; rd.u[1]=D; rd.u[2]=top_k; rd.u[3]=uint32_t(2*E)*inter; rd.u[8]=1u;
        uint32_t rj = M*(D/128u);
        ctx.record_dispatch("moe_pf_reduce_had", rd.u, 64, (rj+7u)/8u, 1, 1,
                            {{down_out.get(),0},{rsel.get(),0},{rw.get(),0},{inv.get(),0},{b_msvh.get(),0},{mout.get(),0},{shd.get(),0},{shlg.get(),0}});
        ctx.submit_and_wait();

        std::vector<float> got, rw_h; got.resize(size_t(M)*D); rw_h.resize(size_t(R));
        std::vector<uint32_t> rsel_h; rsel_h.resize(size_t(R));
        ctx.download(*mout, got.data(), got.size()*4); ctx.download(*rsel, rsel_h.data(), rsel_h.size()*4); ctx.download(*rw, rw_h.data(), rw_h.size()*4);
        std::vector<bool> have(E, false);
        std::vector<std::vector<float>> wcg(E), wcu(E), wcd(E);
        std::vector<float> ref(size_t(M)*D, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t i = m*top_k + k, e = rsel_h[i];
                if (!have[e]) {
                    wcg[e] = exl3_decode_wcode(gm[e]); wcu[e] = exl3_decode_wcode(um[e]); wcd[e] = exl3_decode_wcode(dm[e]); have[e] = true;
                }
                std::vector<float> xx(xh.begin()+size_t(m)*D, xh.begin()+size_t(m+1)*D), gr, ur, dr;
                // inline exl3 forward via local lambda
                auto fwd = [&](const Exl3Matrix& mm, const std::vector<float>& xin, const std::vector<float>& wc, std::vector<float>& out) {
                    out.assign(mm.out_features, 0.0f);
                    std::vector<float> xh1(mm.in_features), yh(mm.out_features);
                    for (int kb = 0; kb < mm.in_features; kb += 128) {
                        float inb[128], outb[128];
                        for (int t = 0; t < 128; ++t) inb[t] = xin[kb+t]*mm.suh[kb+t];
                        hadamard128_vec(inb, outb);
                        for (int t = 0; t < 128; ++t) xh1[kb+t] = outb[t];
                    }
                    for (int n = 0; n < mm.out_features; ++n) { double s=0; for (int kk=0;kk<mm.in_features;++kk) s += xh1[kk]*wc[size_t(kk)*mm.out_features+n]; yh[n] = float(s); }
                    for (int nb = 0; nb < mm.out_features; nb += 128) {
                        float inb[128], outb[128];
                        for (int t = 0; t < 128; ++t) inb[t] = yh[nb+t];
                        hadamard128_vec(inb, outb);
                        for (int t = 0; t < 128; ++t) out[nb+t] = outb[t]*mm.svh[nb+t];
                    }
                };
                fwd(gm[e], xx, wcg[e], gr); fwd(um[e], xx, wcu[e], ur);
                std::vector<float> mid(inter);
                for (uint32_t j=0;j<inter;++j) { float g=gr[j]; mid[j] = g/(1.0f+std::exp(-g))*ur[j]; }
                fwd(dm[e], mid, wcd[e], dr);
                for (uint32_t d=0;d<D;++d) ref[size_t(m)*D+d] += rw_h[i]*dr[d];
            }
            for (uint32_t d=0;d<D;++d) ref[size_t(m)*D+d] += 0.05f/(1.0f+std::exp(-0.1f));
        }
        std::printf("variant=%d gate_bits=%u M=%u E=256: relL2=%.4e\n", variant, gate_bits, M, rel_l2(ref, got));
        std::fflush(stdout);
    }
    std::_Exit(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 3;
}
