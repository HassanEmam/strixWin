#include "vk_context.hpp"
#include "half.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strixwin;
static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float ufloat(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
struct P16 { uint32_t u[16] = {0}; };
static constexpr uint32_t NQ = 16, NK = 2, HD = 256, CR = 4;

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i]-b[i]; se += d*d; sr += double(a[i])*a[i]; }
    return std::sqrt(se / std::max(1e-20, sr));
}

static bool check_case(VkContext& ctx, uint32_t M, uint32_t past_len, std::mt19937& rng) {
    uint32_t total = past_len + M, pairs = (M + 1) / 2;
    uint32_t max_blocks = total / CR + 64u, mw = (max_blocks + 31u) / 32u;
    uint32_t topk = std::min(max_blocks, 512u), index_stride = total + CR;
    std::vector<uint32_t> q(size_t(M)*NQ*HD), g(size_t(M)*NQ*HD), kc(size_t(total)*NK*HD), vc(size_t(total)*NK*HD), mask(size_t(M)*mw, 0);
    for (auto* v : {&q, &g, &kc, &vc}) for (auto& x : *v) x = fbits(float(int(rng()%2000)-1000)*0.001f);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t nbq = (past_len + m + 1) / CR;
        if (M <= 2) {
            for (uint32_t b = 0; b < nbq; ++b) mask[size_t(m)*mw + b/32u] |= 1u << (b&31u);
        } else {
            for (uint32_t b = 0; b < topk && b < nbq; ++b) {
                uint32_t blk = (b * 2654435761u) % nbq;
                mask[size_t(m)*mw + blk/32u] |= 1u << (blk&31u);
            }
        }
    }
    auto bq = ctx.create_buffer(q.size()*4), bg = ctx.create_buffer(g.size()*4), bk = ctx.create_buffer(kc.size()*4), bv = ctx.create_buffer(vc.size()*4);
    auto bm = ctx.create_buffer(mask.size()*4), bo_pf = ctx.create_buffer(size_t(M)*NQ*HD*4), bo_new = ctx.create_buffer(size_t(M)*NQ*HD*4);
    auto bc = ctx.create_buffer(size_t(pairs)*4), bi = ctx.create_buffer(size_t(pairs)*index_stride*4), bvalid = ctx.create_buffer(size_t(pairs)*index_stride*4);
    auto bs = ctx.create_buffer(size_t(M)*NQ*index_stride*4), bml = ctx.create_buffer(size_t(M)*NQ*2*4);
    ctx.upload(*bq, q.data(), q.size()*4); ctx.upload(*bg, g.data(), g.size()*4);
    ctx.upload(*bk, kc.data(), kc.size()*4); ctx.upload(*bv, vc.data(), vc.size()*4); ctx.upload(*bm, mask.data(), mask.size()*4);
    ctx.fill_zero(*bo_pf); ctx.fill_zero(*bo_new);

    P16 p{}; p.u[0]=M; p.u[1]=NQ; p.u[2]=NK; p.u[3]=HD; p.u[4]=past_len; p.u[11]=mw; p.u[12]=1; p.u[13]=CR; p.u[15]=index_stride;
    ctx.run_simple("attn_qsa_pf", p.u, 64, (M+15u)/16u, NQ, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_pf.get(),0},{bm.get(),0}});
    ctx.run_simple("qsa_pf_expand2", p.u, 64, pairs, 1, 1, {{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0}});
    p.u[14] = 1;
    ctx.run_simple("attn_qsa_gqa2_pf", p.u, 64, pairs, NK, 1,
                   {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_new.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0},{bs.get(),0},{bml.get(),0}});

    std::vector<uint32_t> counts(pairs), indices(size_t(pairs)*index_stride), valid(size_t(pairs)*index_stride);
    std::vector<uint32_t> pbits(size_t(M)*NQ*HD), nbits(size_t(M)*NQ*HD);
    std::vector<float> scores(size_t(M)*NQ*index_stride), ml(size_t(M)*NQ*2);
    ctx.download(*bc, counts.data(), counts.size()*4); ctx.download(*bi, indices.data(), indices.size()*4); ctx.download(*bvalid, valid.data(), valid.size()*4);
    ctx.download(*bo_pf, pbits.data(), pbits.size()*4); ctx.download(*bo_new, nbits.data(), nbits.size()*4);
    ctx.download(*bs, scores.data(), scores.size()*4); ctx.download(*bml, ml.data(), ml.size()*4);
    std::vector<float> pf(size_t(M)*NQ*HD), out(size_t(M)*NQ*HD);
    std::memcpy(pf.data(), pbits.data(), pf.size()*4); std::memcpy(out.data(), nbits.data(), out.size()*4);

    auto selected = [&](uint32_t m, uint32_t t) {
        if (t > past_len + m) return false;
        uint32_t blk = t / CR, nbq = (past_len + m + 1) / CR;
        return blk >= nbq || ((mask[size_t(m)*mw + blk/32u] >> (blk&31u)) & 1u) != 0;
    };
    uint32_t index_errors = 0, bit_errors = 0;
    double qk_se = 0, qk_sr = 0, ml_se = 0, ml_sr = 0;
    for (uint32_t pair = 0; pair < pairs; ++pair) {
        uint32_t m0 = pair*2, m1 = std::min(m0+1, M-1), abs_max = past_len + m1;
        std::vector<uint32_t> expected, expected_valid;
        for (uint32_t t = 0; t <= abs_max; ++t) {
            bool a0 = selected(m0, t), a1 = selected(m1, t);
            if (a0 || a1) { expected.push_back(t); expected_valid.push_back((a0?1u:0u)|(a1?2u:0u)); }
        }
        if (counts[pair] != expected.size()) ++index_errors;
        for (uint32_t j = 0; j < std::min<uint32_t>(counts[pair], expected.size()); ++j) {
            if (indices[size_t(pair)*index_stride+j] != expected[j]) ++index_errors;
            if (valid[size_t(pair)*index_stride+j] != expected_valid[j]) ++index_errors;
        }
    }
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t pair = m/2, token = m&1, count = std::min(counts[pair], index_stride);
        for (uint32_t h = 0; h < NQ; ++h) {
            uint32_t kvh = h / (NQ/NK);
            float m_run = -1e30f, l_run = 0.0f;
            for (uint32_t tile = 0; tile < count; tile += 32) {
                float tile_max = -1e30f;
                for (uint32_t j = tile; j < std::min<uint32_t>(tile+32, count); ++j) {
                    if ((valid[size_t(pair)*index_stride+j] & (1u<<token)) == 0) continue;
                    uint32_t t = indices[size_t(pair)*index_stride+j];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) {
                        float qh = half_to_float(float_to_half(ufloat(q[(size_t(m)*NQ+h)*HD+d])));
                        float kh = half_to_float(float_to_half(ufloat(kc[(size_t(t)*NK+kvh)*HD+d])));
                        dot += double(qh) * double(kh);
                    }
                    float ref_score = float(dot / std::sqrt(double(HD)));
                    float got_score = scores[(size_t(m)*NQ+h)*index_stride+j];
                    double ds = double(got_score)-double(ref_score);
                    qk_se += ds*ds; qk_sr += double(ref_score)*double(ref_score);
                    tile_max = std::max(tile_max, got_score);
                }
                float m_new = std::max(m_run, tile_max);
                float alpha = (m_run > -1e20f && m_new > -1e20f) ? std::exp(m_run-m_new) : 0.0f;
                float l_sum = 0.0f;
                for (uint32_t j = tile; j < std::min<uint32_t>(tile+32, count); ++j) {
                    if ((valid[size_t(pair)*index_stride+j] & (1u<<token)) == 0) continue;
                    float sc = scores[(size_t(m)*NQ+h)*index_stride+j];
                    l_sum += std::exp(sc-m_new);
                }
                l_run = l_run*alpha+l_sum; m_run = m_new;
            }
            float gm = ml[(size_t(m)*NQ+h)*2], gl = ml[(size_t(m)*NQ+h)*2+1];
            ml_se += double(gm-m_run)*double(gm-m_run) + double(gl-l_run)*double(gl-l_run);
            ml_sr += double(m_run)*double(m_run) + double(l_run)*double(l_run);
        }
    }
    for (size_t i = 0; i < pbits.size(); ++i) if (pbits[i] != nbits[i]) ++bit_errors;
    double qk_rel = std::sqrt(qk_se/std::max(1e-20, qk_sr));
    double ml_rel = std::sqrt(ml_se/std::max(1e-20, ml_sr));
    double out_rel = rel_l2(pf, out);
    bool ok = index_errors == 0 && qk_rel < 2e-3 && ml_rel < 2e-3 && out_rel < 4e-4;
    std::printf("attn_qsa_gqa2_pf M=%u past=%u index_errors=%u bit_deltas=%u QK_rel=%.3e ML_rel=%.3e out_rel=%.3e %s\n",
                M, past_len, index_errors, bit_errors, qk_rel, ml_rel, out_rel, ok ? "PASS" : "FAIL");
    return ok;
}

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    VkContext ctx;
    ctx.init(false, -1, true);
    ctx.gpu_timestamps_enabled = true;
    ctx.skip_redundant_binds = true;
    std::mt19937 rng(77);
    bool ok = true;
    for (auto cfg : {std::pair<uint32_t, uint32_t>{1u, 0u}, {2u, 3u}, {33u, 37u}, {129u, 0u}, {256u, 512u}})
        ok = check_case(ctx, cfg.first, cfg.second, rng) && ok;

    uint32_t M = 2987, past = std::getenv("ATTN_BENCH_PAST") ? uint32_t(std::atoi(std::getenv("ATTN_BENCH_PAST"))) : 0u;
    uint32_t total = past + M, pairs = (M+1)/2, mw = (total/CR + 63u)/32u, index_stride = 2u*512u*CR+CR;
    std::vector<uint32_t> q(size_t(M)*NQ*HD), g(size_t(M)*NQ*HD), kc(size_t(total)*NK*HD), vc(size_t(total)*NK*HD), mask(size_t(M)*mw, 0);
    for (auto* v : {&q, &g, &kc, &vc}) for (auto& x : *v) x = fbits(float(int(rng()%2000)-1000)*0.001f);
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t nbq = (past+m+1)/CR;
        for (uint32_t b = 0; b < 512u && b < nbq; ++b) { uint32_t blk = (b*7919u + m*13u) % nbq; mask[size_t(m)*mw + blk/32u] |= 1u << (blk&31u); }
    }
    auto bq = ctx.create_buffer(q.size()*4), bg = ctx.create_buffer(g.size()*4), bk = ctx.create_buffer(kc.size()*4), bv = ctx.create_buffer(vc.size()*4), bm = ctx.create_buffer(mask.size()*4);
    auto bo_pf = ctx.create_buffer(size_t(M)*NQ*HD*4), bo_new = ctx.create_buffer(size_t(M)*NQ*HD*4);
    auto bo_h16 = ctx.create_buffer(size_t(M)*NQ*HD*4);
    auto bo_skip = ctx.create_buffer(size_t(M)*NQ*HD*4);
    auto bc = ctx.create_buffer(size_t(pairs)*4), bi = ctx.create_buffer(size_t(pairs)*index_stride*4), bvalid = ctx.create_buffer(size_t(pairs)*index_stride*4);
    auto bd0 = ctx.create_buffer(16), bd1 = ctx.create_buffer(16);
    ctx.upload(*bq, q.data(), q.size()*4); ctx.upload(*bg, g.data(), g.size()*4);
    ctx.upload(*bk, kc.data(), kc.size()*4); ctx.upload(*bv, vc.data(), vc.size()*4); ctx.upload(*bm, mask.data(), mask.size()*4);
    std::vector<uint16_t> kc_h(kc.size()), vc_h(vc.size());
    for (size_t i = 0; i < kc.size(); ++i) kc_h[i] = float_to_half(ufloat(kc[i]));
    for (size_t i = 0; i < vc.size(); ++i) vc_h[i] = float_to_half(ufloat(vc[i]));
    auto bkh = ctx.create_buffer(kc_h.size()*2), bvh = ctx.create_buffer(vc_h.size()*2);
    ctx.upload(*bkh, kc_h.data(), kc_h.size()*2); ctx.upload(*bvh, vc_h.data(), vc_h.size()*2);
    P16 p{}; p.u[0]=M; p.u[1]=NQ; p.u[2]=NK; p.u[3]=HD; p.u[4]=past; p.u[11]=mw; p.u[12]=1; p.u[13]=CR; p.u[15]=index_stride;
    double best_expand = 1e9;
    for (int t = 0; t < 5; ++t) {
        ctx.run_simple("qsa_pf_expand2", p.u, 64, pairs, 1, 1, {{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0}});
        best_expand = std::min(best_expand, ctx.last_gpu_submit_ms);
    }
    double best_new = 1e9;
    for (int t = 0; t < 5; ++t) {
        ctx.begin_commands();
        for (int i = 0; i < 5; ++i) ctx.record_dispatch("attn_qsa_gqa2_pf", p.u, 64, pairs, NK, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_new.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0},{bd0.get(),0},{bd1.get(),0}});
        ctx.submit_and_wait();
        best_new = std::min(best_new, ctx.last_gpu_submit_ms/5.0);
    }
    double best_h16 = 1e9;
    p.u[12] = 1;
    for (int t = 0; t < 5; ++t) {
        ctx.begin_commands();
        for (int i = 0; i < 5; ++i) ctx.record_dispatch("attn_qsa_gqa2_h16_pf", p.u, 64, pairs, NK, 1, {{bq.get(),0},{bg.get(),0},{bkh.get(),0},{bvh.get(),0},{bo_h16.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0},{bd0.get(),0},{bd1.get(),0}});
        ctx.submit_and_wait();
        best_h16 = std::min(best_h16, ctx.last_gpu_submit_ms/5.0);
    }
    auto run_h16 = [&](bool skip_rescale) {
        p.u[12] = skip_rescale ? 3u : 1u;
        auto& out = skip_rescale ? bo_skip : bo_h16;
        ctx.begin_commands();
        for (int i = 0; i < 5; ++i) ctx.record_dispatch("attn_qsa_gqa2_h16_pf", p.u, 64, pairs, NK, 1, {{bq.get(),0},{bg.get(),0},{bkh.get(),0},{bvh.get(),0},{out.get(),0},{bm.get(),0},{bc.get(),0},{bi.get(),0},{bvalid.get(),0},{bd0.get(),0},{bd1.get(),0}});
        ctx.submit_and_wait();
        return ctx.last_gpu_submit_ms/5.0;
    };
    double inter_old = 1e9, inter_skip = 1e9;
    for (int t = 0; t < 8; ++t) {
        if ((t & 1) == 0) {
            inter_old = std::min(inter_old, run_h16(false));
            inter_skip = std::min(inter_skip, run_h16(true));
        } else {
            inter_skip = std::min(inter_skip, run_h16(true));
            inter_old = std::min(inter_old, run_h16(false));
        }
    }
    p.u[12] = 1;
    double best_pf = 1e9;
    for (int t = 0; t < 5; ++t) {
        ctx.begin_commands();
        for (int i = 0; i < 5; ++i) ctx.record_dispatch("attn_qsa_pf", p.u, 64, (M+15u)/16u, NQ, 1, {{bq.get(),0},{bg.get(),0},{bk.get(),0},{bv.get(),0},{bo_pf.get(),0},{bm.get(),0}});
        ctx.submit_and_wait();
        best_pf = std::min(best_pf, ctx.last_gpu_submit_ms/5.0);
    }
    std::vector<float> pf(size_t(M)*NQ*HD), out(size_t(M)*NQ*HD), h16out(size_t(M)*NQ*HD), skipout(size_t(M)*NQ*HD);
    ctx.download(*bo_pf, pf.data(), pf.size()*4); ctx.download(*bo_new, out.data(), out.size()*4); ctx.download(*bo_h16, h16out.data(), h16out.size()*4);
    ctx.download(*bo_skip, skipout.data(), skipout.size()*4);
    double out_rel = rel_l2(pf, out);
    bool h16_exact = std::memcmp(out.data(), h16out.data(), out.size()*4) == 0;
    bool skip_exact = std::memcmp(h16out.data(), skipout.data(), out.size()*4) == 0;
    std::printf("M=%u past=%u speed: attn_qsa_pf=%.3f ms expand2=%.3f ms attn_qsa_gqa2_pf=%.3f ms h16=%.3f ms (x%.2f, x%.2f with expand) out_rel=%.3e h16_bit_exact=%d\n",
                M, past, best_pf, best_expand, best_new, best_h16, best_pf/best_new, best_pf/(best_new+best_expand), out_rel, h16_exact ? 1 : 0);
    std::printf("rescale skip: old=%.3f ms new=%.3f ms (x%.3f) bit_exact=%d\n", inter_old, inter_skip, inter_old/inter_skip, skip_exact ? 1 : 0);
    ok = ok && out_rel < 4e-4 && h16_exact && skip_exact;
    std::printf("test_attn_pf: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 3;
}
