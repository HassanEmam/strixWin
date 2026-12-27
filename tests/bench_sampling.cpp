#include "model.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace strixwin;

int main() try {
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage", "C:/Users/hassa/inference/strixWin/pack_cache", 256, 64, -1);
    auto prompt = model.tokenizer().encode("The capital of France is", true);
    model.forward_chunk(prompt, true);
    SamplingConfig cfg;
    cfg.temperature = 0.8;
    cfg.top_k = 20;
    cfg.top_p = 0.95;
    std::vector<double> gpu_ms, cpu_ms;
    bool exact = true;
    std::vector<int> ids;
    std::vector<float> values;
    for (int rep = 0; rep < 55; ++rep) {
        std::mt19937_64 rng1(123), rng2(123);
        auto t0 = std::chrono::steady_clock::now();
        model.last_logits_topk_gpu(ids, values, cfg.top_k);
        int64_t a = sample_topk_candidates(ids, values, cfg, rng1);
        auto t1 = std::chrono::steady_clock::now();
        int64_t b = sample_token(model.last_logits(), cfg, rng2);
        auto t2 = std::chrono::steady_clock::now();
        std::vector<int> ref(model.last_logits().size());
        std::iota(ref.begin(), ref.end(), 0);
        auto cmp = [&](int x, int y) { return model.last_logits()[size_t(x)] > model.last_logits()[size_t(y)]; };
        std::partial_sort(ref.begin(), ref.begin() + cfg.top_k, ref.end(), cmp);
        for (int i = 0; i < cfg.top_k; ++i) exact = exact && ids[size_t(i)] == ref[size_t(i)];
        exact = exact && a == b;
        if (rep >= 5) {
            gpu_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            cpu_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
    }
    auto mean = [](const std::vector<double>& v) {
        double s = 0; for (double x : v) s += x; return s / v.size();
    };
    std::printf("SAMPLING_BENCH reps=%zu exact=%d gpu_ms=%.4f cpu_ms=%.4f speedup=%.2fx\n",
                gpu_ms.size(), int(exact), mean(gpu_ms), mean(cpu_ms), mean(cpu_ms) / mean(gpu_ms));
    std::fflush(stdout);
    std::_Exit(exact ? 0 : 2);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 1;
}
