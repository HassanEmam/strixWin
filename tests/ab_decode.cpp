#include "model.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <thread>
#include <vector>

using namespace strixwin;

int main(int argc, char** argv) try {
    int max_new = argc > 1 ? std::atoi(argv[1]) : 64;
    int cool_ms = argc > 2 ? std::atoi(argv[2]) : 2000;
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
    auto warm_ids = model.tokenizer().encode(prompts[0], true);
    model.generate_greedy(warm_ids, 24, 0);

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
                std::fflush(stdout);
                return std::make_pair(ts, gen);
            };
            auto [tp, gp] = run_one(0, "P");
            auto [t2, g2] = run_one(2, "D2");
            auto [t3, g3] = run_one(3, "D3");
            all_p[slot] = tp; all_d2[slot] = t2; all_d3[slot] = t3;
            if (g2 == gp) ++ex2;
            if (g3 == gp) ++ex3;
            total_exact_pairs += 1;
            std::printf("  pair exact D2=%d D3=%d\n", int(g2 == gp), int(g3 == gp));
            std::fflush(stdout);
        }
    }
    double sp = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 12; ++i) { sp += all_p[i]; s2 += all_d2[i]; s3 += all_d3[i]; }
    std::printf("INTERLEAVED SUMMARY runs=12 mean_plain=%.3f mean_D2=%.3f mean_D3=%.3f exact_D2=%d/%d exact_D3=%d/%d\n",
                sp / 12.0, s2 / 12.0, s3 / 12.0, ex2, 12, ex3, 12);
    std::fflush(stdout);
    std::_Exit(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 1;
}
