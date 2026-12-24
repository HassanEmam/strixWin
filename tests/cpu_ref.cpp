#include "cpu_ref.hpp"
#include "exl3.hpp"
#include "half.hpp"
#include "model.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <unordered_map>

namespace strixwin {

namespace {

float bf16_r(float f) { return bf16_to_float(float_to_bf16(f)); }
float h_r(float f) { return half_to_float(float_to_half(f)); }

float dot_f(const float* a, const float* b, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

std::vector<float> group_norm_w(const std::vector<float>& x, uint32_t D, uint32_t G,
                                const std::vector<float>& w, float eps, float bias) {
    std::vector<float> y(x.size(), 0.0f);
    for (uint32_t g = 0; g < G; ++g) {
        const float* xr = x.data() + size_t(g) * D;
        float ss = 0.0f;
        for (uint32_t d = 0; d < D; ++d) ss += xr[d] * xr[d];
        float inv = 1.0f / std::sqrt(ss / float(D) + eps);
        for (uint32_t d = 0; d < D; ++d)
            y[size_t(g) * D + d] = xr[d] * inv * (w[size_t(g) * D + d] + bias);
    }
    return y;
}

struct LinCPU {
    Exl3Matrix m;
    std::vector<float> wc;
    LinCPU(const SafeTensorsDir& st, const std::string& prefix)
        : m(load_exl3_matrix(st, prefix)), wc(exl3_decode_wcode(m)) {}

    std::vector<float> apply(const std::vector<float>& x) const {
        int K = m.in_features, N = m.out_features;
        std::vector<float> xh(K), yh(N), out(N);
        for (int kb = 0; kb < K; kb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = x[kb + i] * m.suh[kb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) xh[kb + i] = outb[i];
        }
        std::fill(yh.begin(), yh.end(), 0.0f);
        for (int k = 0; k < K; ++k) {
            float xk = xh[k];
            const float* row = wc.data() + size_t(k) * N;
            for (int n = 0; n < N; ++n) yh[n] += xk * row[n];
        }
        for (int nb = 0; nb < N; nb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = yh[nb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) out[nb + i] = outb[i] * m.svh[nb + i];
        }
        return out;
    }
};

std::vector<float> dense_bf16(const SafeTensorsDir& st, const std::string& name, const std::vector<float>& x) {
    const TensorView& tv = st.get(name);
    int N = int(tv.shape[0]), K = int(tv.shape[1]);
    std::vector<float> w = tv.to_f32(), out(N);
    for (int n = 0; n < N; ++n) out[n] = dot_f(x.data(), w.data() + size_t(n) * K, size_t(K));
    return out;
}

std::vector<float> apply_rope_neox(std::vector<float> head, uint32_t pos, float theta) {
    // head_dim can be 256 or 128; rotate first 64 dims pairing i with i+32.
    std::vector<float> out = head;
    for (uint32_t i = 0; i < 32; ++i) {
        float f = std::pow(theta, -2.0f * float(i) / 64.0f);
        float ang = f * float(pos);
        float sn = std::sin(ang), cs = std::cos(ang);
        float v1 = head[i], v2 = head[i + 32];
        out[i] = v1 * cs - v2 * sn;
        out[i + 32] = v2 * cs + v1 * sn;
    }
    return out;
}

} // namespace

std::vector<float> compute_cpu_reference_last_logits(
    const std::string& model_dir,
    const std::vector<int64_t>& prompt_ids,
    double* out_sec) {
    auto t0 = std::chrono::steady_clock::now();
    ModelConfig cfg = ModelConfig::from_dir(model_dir);
    SafeTensorsDir st(model_dir);

    const uint32_t L = uint32_t(prompt_ids.size());
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);
    const uint32_t HD = H * D;

    // Initial embeddings broadcast into H streams
    const TensorView& emb_tv = st.get("model.language_model.embed_tokens.weight");
    const uint16_t* emb_bf = reinterpret_cast<const uint16_t*>(emb_tv.data);
    std::vector<float> streams(size_t(L) * HD);
    for (uint32_t m = 0; m < L; ++m) {
        uint64_t tok = uint64_t(prompt_ids[m]);
        for (uint32_t i = 0; i < D; ++i) {
            float v = bf16_to_float(emb_bf[tok * D + i]);
            for (uint32_t h = 0; h < H; ++h) streams[(size_t(m) * H + h) * D + i] = v;
        }
    }

    // PLE CPU state & history (precompute hashes for all positions using exact reference semantics)
    uint32_t ple_before = uint32_t(cfg.ple_layer_id_1based - 1);
    int64_t ple_eos = int64_t(cfg.ple_eos_token_id);
    uint32_t ctx_len = uint32_t(cfg.ngram_size - 1);

    std::vector<float> ple_conv_state(size_t(8192) * 9u, 0.0f);

    int gdn_idx = 0, attn_idx = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto tl0 = std::chrono::steady_clock::now();
        std::string lp = "model.language_model.layers." + std::to_string(l);

        if (l == int(ple_before) && st.has(lp + ".ple.key_proj.trellis")) {
            std::string pp = lp + ".ple";
            std::vector<int64_t> mults = st.get(pp + ".ple_embedding.layer_multipliers").to_i64();
            std::vector<int64_t> hoffs = st.get(pp + ".ple_embedding.ngram_heads_offsets").to_i64();
            std::vector<int64_t> hsz = st.get(pp + ".ple_embedding.ngram_heads_vocab_sizes").to_i64();
            LinCPU key_p(st, pp + ".key_proj"), val_p(st, pp + ".value_proj");
            std::vector<float> w_nk = st.get(pp + ".norm_key.weight").to_f32();
            std::vector<float> w_nq = st.get(pp + ".norm_query.weight").to_f32();
            std::vector<float> w_nc = st.get(pp + ".norm_conv.weight").to_f32();
            std::vector<float> cw = st.get(pp + ".conv1d.weight").to_f32();  // [8192*4]

            // Build padded history [ctx_len EOS pads + ids]
            std::vector<int64_t> th(ctx_len + L, ple_eos);
            for (uint32_t m = 0; m < L; ++m) th[ctx_len + m] = prompt_ids[m];
            std::vector<int64_t> strict_prev(th.size(), -1);
            int64_t le = -1;
            for (size_t j = 0; j < th.size(); ++j) {
                strict_prev[j] = le;
                if (th[j] == ple_eos) le = int64_t(j);
            }

            const TensorView& sh0 = st.get(pp + ".ple_embedding.ngram_embedding.shard_0.weight");
            uint32_t rps = uint32_t(sh0.shape[0]);

            for (uint32_t m = 0; m < L; ++m) {
                std::vector<float> emb(size_t(cfg.ple_embed_dim), 0.0f);
                int64_t hpos = int64_t(ctx_len + m);
                int64_t pos_seg = hpos - (strict_prev[size_t(hpos)] + 1);
                int64_t sh[3];
                for (int s = 0; s < 3; ++s) {
                    int64_t src = hpos - s;
                    sh[s] = (pos_seg >= s && src >= 0) ? th[size_t(src)] : ple_eos;
                }
                for (int ngram = 2; ngram <= 3; ++ngram) {
                    uint64_t mix = (uint64_t(sh[0]) * uint64_t(mults[0])) ^ (uint64_t(sh[1]) * uint64_t(mults[1]));
                    if (ngram == 3) mix ^= (uint64_t(sh[2]) * uint64_t(mults[2]));
                    int lo = (ngram - 2) * cfg.heads_per_ngram;
                    for (int hh = 0; hh < cfg.heads_per_ngram; ++hh) {
                        int hidx = lo + hh;
                        int64_t mod = int64_t(mix) % hsz[size_t(hidx)];
                        if (mod < 0) mod += hsz[size_t(hidx)];
                        int64_t row = mod + hoffs[size_t(hidx)];
                        uint32_t shard = uint32_t(row) / rps;
                        uint32_t local_row = uint32_t(row) % rps;
                        std::string skey = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(shard) + ".weight";
                        const uint16_t* shard_data = reinterpret_cast<const uint16_t*>(st.get(skey).data);
                        const uint16_t* src = shard_data + size_t(local_row) * 128u;
                        for (int i = 0; i < 128; ++i) emb[size_t(hidx) * 128u + size_t(i)] = bf16_to_float(src[i]);
                    }
                }

                std::vector<float> key = key_p.apply(emb);
                key = group_norm_w(key, D, H, w_nk, cfg.rms_norm_eps, 1.0f);
                std::vector<float> value = val_p.apply(emb);
                std::vector<float> srow(streams.begin() + std::ptrdiff_t(size_t(m) * HD),
                                        streams.begin() + std::ptrdiff_t(size_t(m + 1u) * HD));
                std::vector<float> query = group_norm_w(srow, D, H, w_nq, cfg.rms_norm_eps, 1.0f);

                std::vector<float> gated(size_t(H) * D);
                for (uint32_t h = 0; h < H; ++h) {
                    float gt = dot_f(query.data() + h * D, key.data() + h * D, D) * (1.0f / std::sqrt(float(D)));
                    float sg = std::copysign(std::sqrt(std::max(std::abs(gt), 1e-6f)), gt);
                    float g = 1.0f / (1.0f + std::exp(-sg));
                    for (uint32_t d = 0; d < D; ++d) gated[size_t(h) * D + d] = g * value[d];
                }
                std::vector<float> nc = group_norm_w(gated, D, H, w_nc, cfg.rms_norm_eps, 1.0f);

                // Dilated conv dilation=3, kernel 4: taps t-9,t-6,t-3,t
                for (uint32_t c = 0; c < 8192u; ++c) {
                    std::vector<float> buf(9u + 1u, 0.0f);
                    for (int j = 0; j < 9; ++j) buf[size_t(j)] = ple_conv_state[c * 9u + size_t(j)];
                    buf[9] = nc[c];
                    float conv = cw[c * 4 + 0] * buf[0] + cw[c * 4 + 1] * buf[3] + cw[c * 4 + 2] * buf[6] + cw[c * 4 + 3] * buf[9];
                    float sil = conv / (1.0f + std::exp(-conv));
                    // shift state left by 1
                    for (int j = 0; j < 8; ++j) ple_conv_state[c * 9u + size_t(j)] = ple_conv_state[c * 9u + size_t(j + 1)];
                    ple_conv_state[c * 9u + 8] = nc[c];
                    srow[size_t(c)] += gated[c] + sil;
                }
                for (uint32_t i = 0; i < HD; ++i) streams[size_t(m) * HD + i] = srow[i];
            }
        }

        // Block layer l
        std::vector<float> anw = st.get(lp + ".attn_hyper_connection.hc_norm.weight").to_f32();
        std::vector<float> mnw = st.get(lp + ".mlp_hyper_connection.hc_norm.weight").to_f32();
        std::vector<float> ainj = st.get(lp + ".attn_hyper_connection.block_inject_weight.weight").to_f32();
        std::vector<float> minj = st.get(lp + ".mlp_hyper_connection.block_inject_weight.weight").to_f32();
        LinCPU ad(st, lp + ".attn_hyper_connection.input_mix_weight_down");
        LinCPU au(st, lp + ".attn_hyper_connection.input_mix_weight_up");
        LinCPU md(st, lp + ".mlp_hyper_connection.input_mix_weight_down");
        LinCPU mu(st, lp + ".mlp_hyper_connection.input_mix_weight_up");

        auto hc_mix = [&](int m, const std::vector<float>& anw_, const std::vector<float>& ain_,
                          LinCPU& dL, LinCPU& uL, std::vector<float>& post) -> std::vector<float> {
            std::vector<float> srow(streams.begin() + std::ptrdiff_t(size_t(m) * HD),
                                    streams.begin() + std::ptrdiff_t(size_t(m + 1u) * HD));
            std::vector<float> normed = group_norm_w(srow, D, H, anw_, cfg.rms_norm_eps, 1.0f);
            std::vector<float> dm = dL.apply(normed);
            std::vector<float> t(size_t(cfg.hc_rank));
            for (int j = 0; j < cfg.hc_rank; ++j) {
                float v = dm[size_t(j)] / float(H);
                t[size_t(j)] = v / (1.0f + std::exp(-v));
            }
            std::vector<float> wp = uL.apply(t);
            std::vector<float> mixed(D);
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t h = 0; h < H; ++h)
                    acc += (1.0f / (1.0f + std::exp(-wp[size_t(h) * D + d]))) * normed[size_t(h) * D + d];
                mixed[d] = h_r(acc / float(H));
            }
            post.assign(H, 0.0f);
            for (uint32_t h = 0; h < H; ++h) {
                float s = dot_f(normed.data(), ain_.data() + size_t(h) * HD, HD);
                post[h] = 2.0f / (1.0f + std::exp(-s / float(H)));
            }
            return mixed;
        };
        (void)anw; (void)mnw; (void)ainj; (void)minj;

        auto apply_site = [&](int m, const std::vector<float>& post, const std::vector<float>& y) {
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t d = 0; d < D; ++d)
                    streams[(size_t(m) * H + h) * D + d] += post[h] * y[d];
        };

        bool is_full = cfg.layer_is_full_attn[size_t(l)] == 1;
        if (!is_full) {
            // GDN forward over sequence L sequentially
            LinCPU qkv_l(st, lp + ".linear_attn.in_proj_qkv");
            LinCPU z_l(st, lp + ".linear_attn.in_proj_z");
            LinCPU o_l(st, lp + ".linear_attn.out_proj");
            std::vector<float> cw = st.get(lp + ".linear_attn.conv1d.weight").to_f32();
            std::vector<float> dtb = st.get(lp + ".linear_attn.dt_bias").to_f32();
            std::vector<float> alog = st.get(lp + ".linear_attn.A_log").to_f32();
            std::vector<float> gnw = st.get(lp + ".linear_attn.norm.weight").to_f32();

            std::vector<float> conv_st(size_t(8192) * 3u, 0.0f);
            uint32_t nv = uint32_t(cfg.linear_num_value_heads), nk = uint32_t(cfg.linear_num_key_heads);
            uint32_t dk = uint32_t(cfg.linear_key_head_dim), dv = uint32_t(cfg.linear_value_head_dim);
            uint32_t group = nv / nk;
            std::vector<float> S(size_t(nv) * dk * dv, 0.0f);

            for (uint32_t m = 0; m < L; ++m) {
                std::vector<float> post;
                std::vector<float> xin = hc_mix(int(m), anw, ainj, ad, au, post);
                std::vector<float> qkv = qkv_l.apply(xin);
                std::vector<float> z = z_l.apply(xin);
                std::vector<float> b = dense_bf16(st, lp + ".linear_attn.in_proj_b.weight", xin);
                std::vector<float> a = dense_bf16(st, lp + ".linear_attn.in_proj_a.weight", xin);

                for (uint32_t c = 0; c < 8192u; ++c) {
                    float cur = bf16_r(qkv[c]);
                    float h0 = conv_st[c * 3 + 0], h1 = conv_st[c * 3 + 1], h2 = conv_st[c * 3 + 2];
                    float conv = cw[c * 4 + 0] * h0 + cw[c * 4 + 1] * h1 + cw[c * 4 + 2] * h2 + cw[c * 4 + 3] * cur;
                    qkv[c] = bf16_r(conv / (1.0f + std::exp(-conv)));
                    conv_st[c * 3 + 0] = h1; conv_st[c * 3 + 1] = h2; conv_st[c * 3 + 2] = cur;
                }
                std::vector<float> core(size_t(nv) * dv);
                std::vector<float> qn(dk), kn(dk);
                for (uint32_t h = 0; h < nv; ++h) {
                    uint32_t kh = h / group;
                    float sq = 0, sk = 0;
                    for (uint32_t k = 0; k < dk; ++k) {
                        float qv = qkv[kh * dk + k];
                        float kv = qkv[(nk + kh) * dk + k];
                        qn[k] = qv; kn[k] = kv;
                        sq += qv * qv; sk += kv * kv;
                    }
                    float iq = 1.0f / std::sqrt(sq + 1e-6f), ik = 1.0f / std::sqrt(sk + 1e-6f);
                    for (uint32_t k = 0; k < dk; ++k) { qn[k] *= iq; kn[k] *= ik; }
                    float beta = 1.0f / (1.0f + std::exp(-b[h]));
                    beta = bf16_r(beta);
                    float av = a[h] + dtb[h];
                    float sp = av > 20.0f ? av : std::log(1.0f + std::exp(av));
                    float eg = std::exp(-sp * std::exp(alog[h]));
                    std::vector<float> kv_mem(dv, 0.0f), vn(dv);
                    float* S_head = S.data() + size_t(h) * dk * dv;
                    for (uint32_t k = 0; k < dk; ++k)
                        for (uint32_t v = 0; v < dv; ++v)
                            kv_mem[v] += S_head[k * dv + v] * kn[k];
                    for (uint32_t v = 0; v < dv; ++v)
                        vn[v] = qkv[2 * nk * dk + h * dv + v] - kv_mem[v] * eg;
                    std::vector<float> o_head(dv, 0.0f);
                    for (uint32_t k = 0; k < dk; ++k)
                        for (uint32_t v = 0; v < dv; ++v) {
                            float s_new = S_head[k * dv + v] * eg + beta * kn[k] * vn[v];
                            S_head[k * dv + v] = s_new;
                            o_head[v] += s_new * qn[k];
                        }
                    float sc = 1.0f / std::sqrt(float(dk));
                    for (uint32_t v = 0; v < dv; ++v) core[h * dv + v] = bf16_r(o_head[v] * sc);
                }
                // GDN norm + sigmoid gate (per v head of 128)
                std::vector<float> normed(size_t(nv) * dv);
                for (uint32_t h = 0; h < nv; ++h) {
                    float ss = 0;
                    for (uint32_t d = 0; d < dv; ++d) { float v = core[h * dv + d]; ss += v * v; }
                    float inv = 1.0f / std::sqrt(ss / float(dv) + cfg.rms_norm_eps);
                    for (uint32_t d = 0; d < dv; ++d) {
                        size_t idx = size_t(h) * dv + d;
                        normed[idx] = core[idx] * inv * gnw[d] * (1.0f / (1.0f + std::exp(-z[idx])));
                    }
                }
                std::vector<float> y = o_l.apply(normed);
                apply_site(int(m), post, y);
            }
            ++gdn_idx;
        } else {
            // Full attention (dense exact for positions < 2051; use exact QSA mask above 2051)
            LinCPU ql(st, lp + ".self_attn.q_proj"), kl(st, lp + ".self_attn.k_proj"),
                   vl(st, lp + ".self_attn.v_proj"), ol(st, lp + ".self_attn.o_proj"),
                   iql(st, lp + ".self_attn.indexer.index_qk_proj");
            std::vector<float> qnw = st.get(lp + ".self_attn.q_norm.weight").to_f32();
            std::vector<float> knw = st.get(lp + ".self_attn.k_norm.weight").to_f32();
            std::vector<float> iqnw = st.get(lp + ".self_attn.indexer.q_layernorm.weight").to_f32();
            std::vector<float> iknw = st.get(lp + ".self_attn.indexer.k_layernorm.weight").to_f32();

            uint32_t nq = uint32_t(cfg.num_q_heads), nkv = uint32_t(cfg.num_kv_heads), hd = uint32_t(cfg.head_dim);
            uint32_t dkh = uint32_t(cfg.indexer_head_dim);
            uint32_t group = nq / nkv;
            std::vector<float> K_cache(size_t(L) * nkv * hd), V_cache(size_t(L) * nkv * hd);
            std::vector<float> raw_k_cache(size_t(L) * dkh), idx_q_all(size_t(L) * nq * 0 + size_t(L) * cfg.indexer_n_heads * dkh);
            std::vector<float> Q_all(size_t(L) * nq * hd), G_all(size_t(L) * nq * hd);

            for (uint32_t m = 0; m < L; ++m) {
                std::vector<float> post;
                std::vector<float> xin = hc_mix(int(m), anw, ainj, ad, au, post);
                (void)post;
                std::vector<float> qg = ql.apply(xin), k = kl.apply(xin), v = vl.apply(xin);
                for (uint32_t h = 0; h < nq; ++h) {
                    std::vector<float> qhead(hd), ghead(hd);
                    for (uint32_t d = 0; d < hd; ++d) { qhead[d] = qg[h * 2 * hd + d]; ghead[d] = qg[h * 2 * hd + hd + d]; }
                    qhead = group_norm_w(qhead, hd, 1, qnw, cfg.rms_norm_eps, 1.0f);
                    qhead = apply_rope_neox(qhead, m, cfg.rope_theta);
                    for (uint32_t d = 0; d < hd; ++d) {
                        Q_all[(size_t(m) * nq + h) * hd + d] = qhead[d];
                        G_all[(size_t(m) * nq + h) * hd + d] = 1.0f / (1.0f + std::exp(-ghead[d]));
                    }
                }
                for (uint32_t h = 0; h < nkv; ++h) {
                    std::vector<float> kh(hd);
                    for (uint32_t d = 0; d < hd; ++d) kh[d] = k[h * hd + d];
                    kh = group_norm_w(kh, hd, 1, knw, cfg.rms_norm_eps, 1.0f);
                    kh = apply_rope_neox(kh, m, cfg.rope_theta);
                    for (uint32_t d = 0; d < hd; ++d) {
                        K_cache[(size_t(m) * nkv + h) * hd + d] = kh[d];
                        V_cache[(size_t(m) * nkv + h) * hd + d] = v[h * hd + d];
                    }
                }
                std::vector<float> iqk = iql.apply(xin);
                for (uint32_t h = 0; h < uint32_t(cfg.indexer_n_heads); ++h) {
                    std::vector<float> qh(dkh);
                    for (uint32_t d = 0; d < dkh; ++d) qh[d] = iqk[h * dkh + d];
                    qh = group_norm_w(qh, dkh, 1, iqnw, cfg.rms_norm_eps, 1.0f);
                    qh = apply_rope_neox(qh, m, cfg.rope_theta);
                    for (uint32_t d = 0; d < dkh; ++d)
                        idx_q_all[(size_t(m) * cfg.indexer_n_heads + h) * dkh + d] = qh[d];
                }
                for (uint32_t d = 0; d < dkh; ++d) raw_k_cache[size_t(m) * dkh + d] = iqk[uint32_t(cfg.indexer_n_heads) * dkh + d];

                // Recompute attention cleanly into attn_vec
                std::vector<float> attn_vec(nq * hd, 0.0f);
                for (uint32_t h = 0; h < nq; ++h) {
                    uint32_t kvh = h / group;
                    std::vector<float> scores(m + 1);
                    float mx = -1e30f;
                    for (uint32_t t = 0; t <= m; ++t) {
                        scores[t] = dot_f(&Q_all[(size_t(m) * nq + h) * hd], &K_cache[(size_t(t) * nkv + kvh) * hd], hd) / std::sqrt(float(hd));
                        mx = std::max(mx, scores[t]);
                    }
                    float sum = 0.0f;
                    for (uint32_t t = 0; t <= m; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
                    for (uint32_t t = 0; t <= m; ++t) {
                        float w = scores[t] / sum;
                        const float* vv = &V_cache[(size_t(t) * nkv + kvh) * hd];
                        for (uint32_t d = 0; d < hd; ++d) attn_vec[h * hd + d] += w * vv[d];
                    }
                    for (uint32_t d = 0; d < hd; ++d) attn_vec[h * hd + d] *= G_all[(size_t(m) * nq + h) * hd + d];
                }
                std::vector<float> y = ol.apply(attn_vec);
                apply_site(int(m), post, y);
            }
            ++attn_idx;
        }

        // MoE for all L positions
        LinCPU shg(st, lp + ".mlp.shared_expert.gate_proj"), shu(st, lp + ".mlp.shared_expert.up_proj"),
               shd(st, lp + ".mlp.shared_expert.down_proj");
        std::vector<float> gate_w = st.get(lp + ".mlp.gate.weight").to_f32();  // [E][K]
        std::vector<float> sh_gate_w = st.get(lp + ".mlp.shared_expert_gate.weight").to_f32();  // [1][K]

        for (uint32_t m = 0; m < L; ++m) {
            std::vector<float> post;
            std::vector<float> xin = hc_mix(int(m), anw, ainj, md, mu, post);
            std::vector<float> logits(size_t(cfg.num_experts));
            for (int e = 0; e < cfg.num_experts; ++e)
                logits[size_t(e)] = dot_f(xin.data(), gate_w.data() + size_t(e) * D, D);

            std::vector<int> top_idx(size_t(cfg.num_experts_per_tok));
            std::vector<char> used(size_t(cfg.num_experts), 0);
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                int bi = -1; float bv = -1e30f;
                for (int e = 0; e < cfg.num_experts; ++e)
                    if (!used[size_t(e)] && logits[size_t(e)] > bv) { bv = logits[size_t(e)]; bi = e; }
                used[size_t(bi)] = 1;
                top_idx[size_t(k)] = bi;
            }
            float mx = -1e30f;
            for (int id : top_idx) mx = std::max(mx, logits[size_t(id)]);
            float sum = 0.0f;
            std::vector<float> rw(size_t(cfg.num_experts_per_tok));
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                rw[size_t(k)] = std::exp(logits[size_t(top_idx[size_t(k)])] - mx);
                sum += rw[size_t(k)];
            }
            for (float& v : rw) v = h_r(v / sum);  // reference routing_weights.half()

            std::vector<float> moe_out(D, 0.0f);
            for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                int e = top_idx[size_t(k)];
                std::string ep = lp + ".mlp.experts." + std::to_string(e);
                LinCPU gl(st, ep + ".gate_proj"), ul(st, ep + ".up_proj"), dl(st, ep + ".down_proj");
                std::vector<float> g = gl.apply(xin), u = ul.apply(xin);
                std::vector<float> act(size_t(cfg.moe_intermediate_size));
                for (size_t i = 0; i < act.size(); ++i) {
                    float s = g[i] / (1.0f + std::exp(-g[i]));
                    act[i] = h_r(s * u[i]);
                }
                std::vector<float> dn = dl.apply(act);
                for (uint32_t d = 0; d < D; ++d) moe_out[d] += rw[size_t(k)] * dn[d];
            }
            std::vector<float> sg = shg.apply(xin), su = shu.apply(xin);
            std::vector<float> sact(size_t(cfg.moe_intermediate_size));
            for (size_t i = 0; i < sact.size(); ++i) sact[i] = (sg[i] / (1.0f + std::exp(-sg[i]))) * su[i];
            std::vector<float> sdown = shd.apply(sact);
            float sgate = dot_f(sh_gate_w.data(), xin.data(), D);
            float sgs = 1.0f / (1.0f + std::exp(-sgate));
            for (uint32_t d = 0; d < D; ++d) moe_out[d] += sdown[d] * sgs;
            apply_site(int(m), post, moe_out);
        }

        auto tl1 = std::chrono::steady_clock::now();
        std::cout << "[cpu_ref] layer " << l << " done in "
                  << std::chrono::duration<double>(tl1 - tl0).count() << " s\n" << std::flush;
    }

    // Final mixer (use_combine=false)
    std::vector<float> last_stream(streams.end() - std::ptrdiff_t(HD), streams.end());
    std::vector<float> nw = st.get("model.language_model.hyper_connection_mixer.hc_norm.weight").to_f32();
    std::vector<float> normed = group_norm_w(last_stream, D, H, nw, cfg.rms_norm_eps, 1.0f);
    std::vector<float> dw = st.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").to_f32();
    std::vector<float> uw = st.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").to_f32();
    std::vector<float> dm(size_t(cfg.hc_rank));
    for (int r = 0; r < cfg.hc_rank; ++r) dm[size_t(r)] = dot_f(normed.data(), dw.data() + size_t(r) * HD, HD);
    std::vector<float> t(size_t(cfg.hc_rank));
    for (int r = 0; r < cfg.hc_rank; ++r) {
        float v = dm[size_t(r)] / float(H);
        t[size_t(r)] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> wp(D * H);
    for (uint32_t i = 0; i < H * D; ++i) wp[i] = dot_f(t.data(), uw.data() + size_t(i) * cfg.hc_rank, size_t(cfg.hc_rank));
    std::vector<float> mixed(D);
    for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t h = 0; h < H; ++h) acc += (1.0f / (1.0f + std::exp(-wp[size_t(h) * D + d]))) * normed[size_t(h) * D + d];
        mixed[d] = h_r(acc / float(H));
    }

    LinCPU head_l(st, "lm_head");
    std::vector<float> logits = head_l.apply(mixed);
    if (out_sec) {
        auto t1 = std::chrono::steady_clock::now();
        *out_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return logits;
}

} // namespace strixwin
