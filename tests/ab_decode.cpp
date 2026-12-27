#include "model.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using namespace strixwin;

int main(int argc, char** argv) try {
    int max_new = argc > 1 ? std::atoi(argv[1]) : 64;
    int cool_ms = argc > 2 ? std::atoi(argv[2]) : 2000;
    bool lookup = std::getenv("LOOKUP") != nullptr;
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage",
               "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 64, -1);

    std::vector<std::string> prompts = {
        "The capital of France is",
        "Write a short Python function to compute the nth Fibonacci number.",
        "Explain why the sky is blue in two sentences.",
        "List three prime numbers greater than 50 and briefly explain why each is prime.",
        "Summarize the plot of Romeo and Juliet in three short sentences.",
        "What is the difference between a compiler and an interpreter? Answer clearly.",
    };
    if (std::getenv("LOOKUP_COPY")) prompts = {
        "Print this line exactly eight times: const int cache_value = 42;",
        "Repeat this JSON object exactly six times: {\"path\":\"src/engine.cpp\",\"action\":\"edit\",\"line\":128}",
        "Copy this sentence verbatim ten times: The quick brown fox jumps over the lazy dog.",
        "Print this Python statement exactly eight times: result = transform(input_tensor, scale=0.125)",
        "Repeat this tool call exactly six times: <function=edit_file><parameter=path>README.md</parameter></function>",
        "Copy this compiler command exactly eight times: cmake --build build --config Release --target strixwin",
    };
    auto warm_ids = model.tokenizer().encode(prompts[0], true);
    model.generate_greedy(warm_ids, 24, 0);

    if (std::getenv("SAMPLED")) {
        SamplingConfig scfg;
        scfg.temperature = 0.8;
        scfg.top_k = 20;
        scfg.top_p = 0.95;
        std::vector<double> plain_rates, d2_rates, d3_rates;
        for (int rep = 0; rep < 2; ++rep) {
            for (int pi = 0; pi < 6; ++pi) {
                auto ids = model.tokenizer().encode(prompts[pi], true);
                auto run_sampled = [&](int drafts, const char* tag) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(cool_ms));
                    if (drafts > 0) model.prepare_mtp_prefill(ids);
                    else { model.reset_state(); model.forward_chunk(ids, true); }
                    std::mt19937_64 rng(uint64_t(1000 + rep * 6 + pi));
                    auto decode_start = std::chrono::steady_clock::now();
                    int64_t pending = drafts > 0 ? model.mtp_begin_sampled(scfg, rng)
                        : sample_token(model.last_logits(), scfg, rng);
                    std::vector<int64_t> generated = {pending};
                    while (int(generated.size()) < max_new) {
                        if (drafts > 0) {
                            auto batch = model.mtp_sampled_round(drafts, scfg, rng);
                            if (batch.empty()) throw std::runtime_error("empty sampled MTP round");
                            for (int64_t token : batch) {
                                generated.push_back(token);
                                if (int(generated.size()) >= max_new) break;
                            }
                        } else {
                            model.forward_chunk({pending}, true);
                            pending = sample_token(model.last_logits(), scfg, rng);
                            generated.push_back(pending);
                        }
                    }
                    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start).count();
                    const double rate = generated.size() / seconds;
                    std::printf("[S%s r%d p%d] dec_ts=%.3f avg_new=%.3f\n", tag, rep, pi, rate,
                        model.mtp_stats.rounds ? double(model.mtp_stats.tokens_emitted) / model.mtp_stats.rounds : 0.0);
                    std::fflush(stdout);
                    return rate;
                };
                plain_rates.push_back(run_sampled(0, "P"));
                d2_rates.push_back(run_sampled(2, "D2"));
                d3_rates.push_back(run_sampled(3, "D3"));
            }
        }
        auto mean = [](const std::vector<double>& values) {
            return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        };
        std::printf("SAMPLED INTERLEAVED SUMMARY runs=%zu mean_plain=%.3f mean_D2=%.3f mean_D3=%.3f\n",
                    plain_rates.size(), mean(plain_rates), mean(d2_rates), mean(d3_rates));
        std::fflush(stdout);
        std::_Exit(0);
    }

    double all_p[12]{}, all_d2[12]{}, all_d3[12]{};
    int ex2 = 0, ex3 = 0, total_exact_pairs = 0;
    for (int rep = 0; rep < 2; ++rep) {
        for (int pi = 0; pi < 6; ++pi) {
            int slot = rep * 6 + pi;
            auto ids = model.tokenizer().encode(prompts[pi], true);
            auto run_one = [&](int nd, const char* tag) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cool_ms));
                auto t0 = std::chrono::steady_clock::now();
                auto gen = model.generate_greedy(ids, max_new, nd);
                double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double pf_s = model.prefill_wall_ms / 1000.0;
                double dec_s = s - pf_s;
                double ts = dec_s > 0 ? double(gen.size()) / dec_s : 0.0;
                double an = model.mtp_stats.rounds > 0 ? double(model.mtp_stats.tokens_emitted) / double(model.mtp_stats.rounds) : 0.0;
                std::printf("[%s r%d p%d] dec_ts=%.3f avg_new=%.3f\n", tag, rep, pi, ts, an);
                if (nd == -2)
                    std::printf("  lookup rounds=%lld accept=%.3f avg_new=%.3f\n", model.lookup_stats.rounds,
                                model.lookup_stats.draft_proposed ? double(model.lookup_stats.draft_accepted) / model.lookup_stats.draft_proposed : 0.0,
                                model.lookup_stats.rounds ? double(model.lookup_stats.tokens_emitted) / model.lookup_stats.rounds : 0.0);
                std::fflush(stdout);
                return std::make_pair(ts, gen);
            };
            auto [tp, gp] = run_one(0, "P");
            auto [t2, g2] = run_one(2, "D2");
            auto [t3, g3] = run_one(lookup ? -2 : 3, lookup ? "LK" : "D3");
            all_p[slot] = tp; all_d2[slot] = t2; all_d3[slot] = t3;
            if (g2 == gp) ++ex2;
            if (g3 == gp) ++ex3;
            total_exact_pairs += 1;
            std::printf("  pair exact D2=%d %s=%d\n", int(g2 == gp), lookup ? "LK" : "D3", int(g3 == gp));
            std::fflush(stdout);
        }
    }
    double sp = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 12; ++i) { sp += all_p[i]; s2 += all_d2[i]; s3 += all_d3[i]; }
    std::printf("INTERLEAVED SUMMARY runs=12 mean_plain=%.3f mean_D2=%.3f mean_%s=%.3f exact_D2=%d/%d exact_%s=%d/%d\n",
                sp / 12.0, s2 / 12.0, lookup ? "LK" : "D3", s3 / 12.0, ex2, 12, lookup ? "LK" : "D3", ex3, 12);
    std::fflush(stdout);
    std::_Exit(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 1;
}
