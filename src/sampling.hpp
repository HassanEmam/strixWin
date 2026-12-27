#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace strixwin {

struct SamplingConfig {
    double temperature = 1.0;
    double top_p = 0.95;
    int top_k = 20;
    double min_p = 0.0;
    uint64_t seed = 0;
    bool has_seed = false;
};

inline int64_t sample_token(const std::vector<float>& logits, const SamplingConfig& cfg, std::mt19937_64& rng) {
    const size_t N = logits.size();
    if (N == 0) return 0;
    if (cfg.temperature <= 1e-5) {
        size_t best = 0;
        float bv = logits[0];
        for (size_t i = 1; i < N; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        return int64_t(best);
    }

    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    size_t cand_count = N;
    if (cfg.top_k > 0 && size_t(cfg.top_k) < N) cand_count = size_t(cfg.top_k);
    else if (cfg.top_k <= 0) cand_count = std::min<size_t>(N, 2048);

    auto cmp = [&](int a, int b) { return logits[size_t(a)] > logits[size_t(b)]; };
    std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(cand_count), idx.end(), cmp);
    float max_logit = logits[size_t(idx[0])];

    size_t cutoff = cand_count;
    if (cfg.top_p > 0.0 && cfg.top_p < 1.0) {
        std::vector<double> exps(cand_count);
        double sum = 0.0;
        for (size_t i = 0; i < cand_count; ++i) {
            exps[i] = std::exp(double(logits[size_t(idx[i])] - max_logit) / cfg.temperature);
            sum += exps[i];
        }
        double cum = 0.0;
        cutoff = cand_count;
        for (size_t i = 0; i < cand_count; ++i) {
            cum += exps[i];
            if (cum / sum >= cfg.top_p) { cutoff = i + 1; break; }
        }
    }

    std::vector<double> probs(cutoff, 0.0);
    double max_p = 0.0, psum = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        probs[i] = std::exp(double(logits[size_t(idx[i])] - max_logit) / cfg.temperature);
        max_p = std::max(max_p, probs[i]);
    }
    double min_p_thresh = cfg.min_p > 0.0 ? max_p * cfg.min_p : 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        if (probs[i] < min_p_thresh) probs[i] = 0.0;
        psum += probs[i];
    }
    if (psum <= 0.0) return int64_t(idx[0]);

    std::uniform_real_distribution<double> uni(0.0, psum);
    double r = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return int64_t(idx[i]);
    }
    return int64_t(idx[cutoff - 1]);
}

inline int64_t sample_topk_candidates(const std::vector<int>& ids, const std::vector<float>& logits,
                                      const SamplingConfig& cfg, std::mt19937_64& rng) {
    const size_t N = logits.size();
    if (N == 0) return 0;
    size_t cand_count = cfg.top_k > 0 ? std::min<size_t>(N, size_t(cfg.top_k)) : N;
    float max_logit = logits[0];
    size_t cutoff = cand_count;
    if (cfg.top_p > 0.0 && cfg.top_p < 1.0) {
        std::vector<double> exps(cand_count);
        double sum = 0.0;
        for (size_t i = 0; i < cand_count; ++i) {
            exps[i] = std::exp(double(logits[i] - max_logit) / cfg.temperature);
            sum += exps[i];
        }
        double cum = 0.0;
        for (size_t i = 0; i < cand_count; ++i) {
            cum += exps[i];
            if (cum / sum >= cfg.top_p) { cutoff = i + 1; break; }
        }
    }
    std::vector<double> probs(cutoff, 0.0);
    double max_p = 0.0, psum = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        probs[i] = std::exp(double(logits[i] - max_logit) / cfg.temperature);
        max_p = std::max(max_p, probs[i]);
    }
    double min_p_thresh = cfg.min_p > 0.0 ? max_p * cfg.min_p : 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        if (probs[i] < min_p_thresh) probs[i] = 0.0;
        psum += probs[i];
    }
    if (psum <= 0.0) return int64_t(ids[0]);
    std::uniform_real_distribution<double> uni(0.0, psum);
    double r = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return int64_t(ids[i]);
    }
    return int64_t(ids[cutoff - 1]);
}

} // namespace strixwin
