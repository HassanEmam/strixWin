#include "model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using namespace strixwin;

struct DraftResult { std::vector<int64_t> tokens; double rate = 0, accepted = 0, rounds = 0; };

DraftResult run_dflash(Model& model, const std::vector<int64_t>& ids, int max_new) {
    model.set_dflash2_active(true);
    model.reset_state();
    model.mtp_stats = {};
    int64_t first = model.forward_chunk_argmax_gpu(ids);
    auto start = std::chrono::steady_clock::now();
    model.mtp_begin_greedy();
    DraftResult result;
    result.tokens = {first};
    while (int(result.tokens.size()) < max_new) {
        auto batch = model.dflash2_round();
        if (batch.empty()) break;
        for (int64_t token : batch) {
            result.tokens.push_back(token);
            if (int(result.tokens.size()) >= max_new) break;
        }
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.rate = result.tokens.size() / seconds;
    result.rounds = double(model.mtp_stats.rounds);
    result.accepted = model.mtp_stats.draft_proposed
        ? double(model.mtp_stats.draft_accepted) / model.mtp_stats.draft_proposed : 0.0;
    return result;
}

int main(int argc, char** argv) try {
    int max_new = argc > 1 ? std::atoi(argv[1]) : 64;
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage", "C:/Users/hassa/inference/strixWin/pack_cache",
               8192, 64, -1);
    const char* dflash_dir = std::getenv("DFLASH_DIR");
    model.enable_dflash2(dflash_dir ? dflash_dir : "C:/Users/hassa/inference/strixWin/pack_cache/cyber_dflash2");
    std::vector<std::string> prompts = {
        "The capital of France is",
        "Write a short Python function to compute the nth Fibonacci number.",
        "Explain why the sky is blue in two sentences.",
        "List three prime numbers greater than 50 and briefly explain why each is prime.",
        "Summarize the plot of Romeo and Juliet in three short sentences.",
        "What is the difference between a compiler and an interpreter? Answer clearly.",
    };
    const int prompt_count = std::getenv("DFLASH_BENCH") ? 6 : 3;
    const int repetitions = std::getenv("DFLASH_BENCH") ? 2 : 1;
    double plain_sum = 0, d2_sum = 0, dflash_sum = 0;
    int exact_d2 = 0, exact_dflash = 0, runs = 0;
    for (int rep = 0; rep < repetitions; ++rep) {
        for (int pi = 0; pi < prompt_count; ++pi) {
            auto ids = model.tokenizer().encode(prompts[pi], true);
            model.set_dflash2_active(false);
            auto t0 = std::chrono::steady_clock::now();
            auto plain = model.generate_greedy(ids, max_new, 0);
            double plain_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double plain_rate = plain.size() / (plain_s - model.prefill_wall_ms / 1000.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            model.set_dflash2_active(false);
            t0 = std::chrono::steady_clock::now();
            auto d2 = model.generate_greedy(ids, max_new, 2);
            double d2_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double d2_rate = d2.size() / (d2_s - model.prefill_wall_ms / 1000.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            auto df = run_dflash(model, ids, max_new);
            exact_d2 += d2 == plain;
            exact_dflash += df.tokens == plain;
            plain_sum += plain_rate; d2_sum += d2_rate; dflash_sum += df.rate;
            ++runs;
            std::printf("[r%d p%d] P=%.3f D2=%.3f DF=%.3f exact=%d/%d DF_AL=%.3f accept=%.3f\n",
                        rep, pi, plain_rate, d2_rate, df.rate, int(d2 == plain), int(df.tokens == plain),
                        df.rounds ? double(df.tokens.size()) / df.rounds : 0.0, df.accepted);
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        }
    }
    std::printf("DFLASH SUMMARY runs=%d P=%.3f D2=%.3f DF=%.3f exact_D2=%d/%d exact_DF=%d/%d\n",
                runs, plain_sum / runs, d2_sum / runs, dflash_sum / runs,
                exact_d2, runs, exact_dflash, runs);
    std::fflush(stdout);
    std::_Exit(exact_dflash == runs ? 0 : 2);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC: %s\n", e.what());
    return 1;
}
