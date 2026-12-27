#pragma once
#include "sampling.hpp"

#include <unordered_set>

namespace strixwin {

struct SampleDistribution {
    std::vector<int> ids;
    std::vector<double> probabilities;
};

inline SampleDistribution make_sample_distribution(const std::vector<float>& logits, const SamplingConfig& cfg) {
    SampleDistribution out;
    const size_t n = logits.size();
    if (n == 0) return out;
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    size_t count = n;
    if (cfg.top_k > 0 && size_t(cfg.top_k) < n) count = size_t(cfg.top_k);
    else if (cfg.top_k <= 0) count = std::min<size_t>(n, 2048);
    auto cmp = [&](int a, int b) { return logits[size_t(a)] > logits[size_t(b)]; };
    std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(count), ids.end(), cmp);
    const float max_logit = logits[size_t(ids[0])];
    if (cfg.top_p > 0.0 && cfg.top_p < 1.0) {
        std::vector<double> exps(count);
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            exps[i] = std::exp(double(logits[size_t(ids[i])] - max_logit) / cfg.temperature);
            sum += exps[i];
        }
        double cumulative = 0.0;
        for (size_t i = 0; i < count; ++i) {
            cumulative += exps[i];
            if (cumulative / sum >= cfg.top_p) { count = i + 1; break; }
        }
    }
    ids.resize(count);
    out.probabilities.resize(count);
    double max_p = 0.0, sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double p = std::exp(double(logits[size_t(ids[i])] - max_logit) / cfg.temperature);
        out.probabilities[i] = p;
        max_p = std::max(max_p, p);
    }
    const double threshold = cfg.min_p > 0.0 ? max_p * cfg.min_p : 0.0;
    for (double& p : out.probabilities) {
        if (p < threshold) p = 0.0;
        sum += p;
    }
    if (sum <= 0.0) {
        out.ids = {ids[0]};
        out.probabilities = {1.0};
        return out;
    }
    for (double& p : out.probabilities) p /= sum;
    out.ids = std::move(ids);
    return out;
}

inline SampleDistribution make_candidate_distribution(const std::vector<int>& ids, const std::vector<float>& logits,
                                                       const SamplingConfig& cfg) {
    SampleDistribution out;
    size_t count = cfg.top_k > 0 ? std::min(ids.size(), size_t(cfg.top_k)) : ids.size();
    if (count == 0) return out;
    const float max_logit = logits[0];
    if (cfg.top_p > 0.0 && cfg.top_p < 1.0) {
        std::vector<double> exps(count);
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            exps[i] = std::exp(double(logits[i] - max_logit) / cfg.temperature);
            sum += exps[i];
        }
        double cumulative = 0.0;
        for (size_t i = 0; i < count; ++i) {
            cumulative += exps[i];
            if (cumulative / sum >= cfg.top_p) { count = i + 1; break; }
        }
    }
    out.ids.assign(ids.begin(), ids.begin() + std::ptrdiff_t(count));
    out.probabilities.resize(count);
    double max_p = 0.0, sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double p = std::exp(double(logits[i] - max_logit) / cfg.temperature);
        out.probabilities[i] = p;
        max_p = std::max(max_p, p);
    }
    const double threshold = cfg.min_p > 0.0 ? max_p * cfg.min_p : 0.0;
    for (double& p : out.probabilities) {
        if (p < threshold) p = 0.0;
        sum += p;
    }
    if (sum <= 0.0) {
        out.ids.resize(1);
        out.probabilities = {1.0};
        return out;
    }
    for (double& p : out.probabilities) p /= sum;
    return out;
}

inline int sample_from_distribution(const SampleDistribution& distribution, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double r = uniform(rng);
    double cumulative = 0.0;
    for (size_t i = 0; i < distribution.probabilities.size(); ++i) {
        cumulative += distribution.probabilities[i];
        if (r <= cumulative) return distribution.ids[i];
    }
    return distribution.ids.back();
}

inline double distribution_probability(const SampleDistribution& distribution, int id) {
    for (size_t i = 0; i < distribution.ids.size(); ++i)
        if (distribution.ids[i] == id) return distribution.probabilities[i];
    return 0.0;
}

inline SampleDistribution residual_distribution(const SampleDistribution& target, const SampleDistribution& draft) {
    SampleDistribution residual = target;
    for (size_t i = 0; i < residual.probabilities.size(); ++i) {
        const double q = distribution_probability(draft, residual.ids[i]);
        residual.probabilities[i] = std::max(0.0, residual.probabilities[i] - q);
    }
    std::unordered_set<int> present(target.ids.begin(), target.ids.end());
    for (size_t i = 0; i < draft.ids.size(); ++i) {
        if (present.insert(draft.ids[i]).second) {
            residual.ids.push_back(draft.ids[i]);
            residual.probabilities.push_back(0.0);
        }
    }
    double sum = 0.0;
    for (double p : residual.probabilities) sum += p;
    if (sum <= 0.0) return target;
    for (double& p : residual.probabilities) p /= sum;
    return residual;
}

} // namespace strixwin
