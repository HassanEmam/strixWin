#include "model.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace strixwin;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) try {
    int prefill_max = argc > 1 ? std::atoi(argv[1]) : 1024;
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage",
               "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 256, -1);
    std::cout << "Loaded (chunk_size=256). Plain and MTP D=2/D=3 throughput on 6 standard prompts.\n" << std::flush;

    std::vector<std::string> prompts = {
        "The capital of France is",
        "Write a short Python function to compute the nth Fibonacci number.",
        "Explain why the sky is blue in two sentences.",
        "List three prime numbers greater than 50 and briefly explain why each is prime.",
        "Summarize the plot of Romeo and Juliet in three short sentences.",
        "What is the difference between a compiler and an interpreter? Answer clearly.",
    };

    std::vector<int64_t> long_ids;
    for (auto& p : prompts) {
        auto t = model.tokenizer().encode(p, true);
        long_ids.insert(long_ids.end(), t.begin(), t.end());
    }
    std::string filler = "The quick brown fox jumps over the lazy dog while engineers measure matrix throughput. ";
    while (long_ids.size() < size_t(prefill_max)) {
        auto t = model.tokenizer().encode(filler, true);
        long_ids.insert(long_ids.end(), t.begin(), t.end());
    }
    long_ids.resize(size_t(std::max(prefill_max, 64)));

    model.forward_chunk(std::vector<int64_t>(long_ids.begin(), long_ids.begin() + 64), true);

    for (int L : {128, 512, 1024}) {
        if (L > prefill_max) continue;
        double best_ms = 1e30;
        for (int rep = 0; rep < 2; ++rep) {
            model.reset_state();
            double t0 = now_ms();
            model.forward_chunk(std::vector<int64_t>(long_ids.begin(), long_ids.begin() + L), true);
            best_ms = std::min(best_ms, now_ms() - t0);
        }
        std::cout << "PREFILL L=" << L << " best_ms=" << best_ms << " tok_s=" << (double(L) / (best_ms / 1000.0)) << "\n" << std::flush;
    }

    double plain_sum = 0.0;
    for (auto& p : prompts) {
        auto ids = model.tokenizer().encode(p, true);
        double t0 = now_ms();
        auto gen = model.generate_greedy(ids, 96, 0);
        double wall_s = (now_ms() - t0) / 1000.0;
        double dec_s = wall_s - model.prefill_wall_ms / 1000.0;
        double ts = dec_s > 0 ? double(gen.size()) / dec_s : 0.0;
        plain_sum += ts;
        std::cout << "PLAIN decode_tok_s=" << ts << " text=" << model.tokenizer().decode(gen, true).substr(0, 40) << "\n" << std::flush;
    }
    std::cout << "PLAIN_MEAN tok_s=" << plain_sum / prompts.size() << "\n" << std::flush;

    if (model.mtp_available()) {
        for (int D : {2, 3}) {
            double mtp_sum = 0.0;
            for (auto& p : prompts) {
                auto ids = model.tokenizer().encode(p, true);
                double t0 = now_ms();
                auto gen = model.generate_greedy(ids, 96, D);
                double wall_s = (now_ms() - t0) / 1000.0;
                double dec_s = wall_s - model.prefill_wall_ms / 1000.0;
                double ts = dec_s > 0 ? double(gen.size()) / dec_s : 0.0;
                mtp_sum += ts;
            }
            std::cout << "MTP_MEAN D=" << D << " tok_s=" << mtp_sum / prompts.size() << "\n" << std::flush;
        }
    }
    std::fflush(stdout);
    std::_Exit(0);
} catch (const std::exception& e) {
    std::cerr << "BENCH ERROR: " << e.what() << "\n";
    return 1;
}
