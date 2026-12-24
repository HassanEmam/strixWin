#include "model.hpp"
#include <chrono>
#include <iostream>
#include <vector>

using namespace strixwin;

int main(int argc, char** argv) {
    int max_new = argc > 1 ? std::atoi(argv[1]) : 96;
    int rc = 0;
    try {
        {
        Model model;
        model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
                   "C:/Users/hassa/inference/.cyber-frost-stage",
                   "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 64, -1);
        std::cout << "MTP available: " << model.mtp_available() << "\n" << std::flush;

        std::vector<std::string> prompts = {
            "The capital of France is",
            "Write a short Python function to compute the nth Fibonacci number.",
            "Explain why the sky is blue in two sentences.",
            "List three prime numbers greater than 50 and briefly explain why each is prime.",
            "Summarize the plot of Romeo and Juliet in three short sentences.",
            "What is the difference between a compiler and an interpreter? Answer clearly.",
        };

        auto warm_ids = model.tokenizer().encode(prompts[0], true);
        model.generate_greedy(warm_ids, 32, 0);

        std::vector<std::vector<int64_t>> plain_all;
        double plain_dec_sum = 0, plain_pf_sum = 0;
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            auto ids = model.tokenizer().encode(prompts[pi], true);
            auto t0 = std::chrono::steady_clock::now();
            auto gen = model.generate_greedy(ids, max_new, 0);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double pf_s = model.prefill_wall_ms / 1000.0;
            double dec_s = s - pf_s;
            double dec_ts = dec_s > 0 ? double(gen.size()) / dec_s : 0.0;
            double pf_ts = pf_s > 0 ? double(ids.size()) / pf_s : 0.0;
            plain_dec_sum += dec_ts; plain_pf_sum += pf_ts;
            plain_all.push_back(gen);
            std::cout << "[PLAIN p" << pi << "] prompt_toks=" << ids.size() << " gen_toks=" << gen.size()
                      << " decode_tok_s=" << dec_ts << " prefill_tok_s=" << pf_ts
                      << " text: " << model.tokenizer().decode(gen, true).substr(0, 60) << "\n" << std::flush;
        }

        if (model.mtp_available()) {
            for (int nd : {2, 3}) {
                double mtp_dec_sum = 0;
                int exact_count = 0;
                for (size_t pi = 0; pi < prompts.size(); ++pi) {
                    auto ids = model.tokenizer().encode(prompts[pi], true);
                    auto t0 = std::chrono::steady_clock::now();
                    auto gen = model.generate_greedy(ids, max_new, nd);
                    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    double pf_s = model.prefill_wall_ms / 1000.0;
                    double dec_s = s - pf_s;
                    double ts = dec_s > 0 ? double(gen.size()) / dec_s : 0.0;
                    mtp_dec_sum += ts;
                    const auto& ref = plain_all[pi];
                    bool exact = (gen == ref);
                    if (exact) exact_count++;
                    double acc = model.mtp_stats.draft_proposed > 0
                        ? double(model.mtp_stats.draft_accepted) / double(model.mtp_stats.draft_proposed) : 0.0;
                    std::cout << "[MTP D=" << nd << " p" << pi << "] prompt_toks=" << ids.size() << " gen_toks=" << gen.size()
                              << " decode_tok_s=" << ts << " prefill_tok_s=" << (pf_s > 0 ? double(ids.size()) / pf_s : 0.0)
                              << " draft_accept_rate=" << acc << " exact_vs_plain=" << exact
                              << " avg_new_per_round=" << (model.mtp_stats.rounds > 0 ? double(model.mtp_stats.tokens_emitted) / double(model.mtp_stats.rounds) : 0.0)
                              << "\n" << std::flush;
                    if (!exact) {
                        size_t min_n = std::min(gen.size(), ref.size());
                        size_t diff_at = 0;
                        while (diff_at < min_n && gen[diff_at] == ref[diff_at]) ++diff_at;
                        std::cout << "  DIFF at index " << diff_at << "\n" << std::flush;
                        // Measure plain greedy top-2 logit gap around that index for margin diagnosis
                        model.reset_state();
                        model.forward_chunk(ids, true);
                        float margin = 0.0f;
                        for (size_t s = 0; s <= diff_at; ++s) {
                            const auto& lg = model.last_logits();
                            int b1i = 0, b2i = -1; float b2v = -1e30f;
                            for (size_t j = 0; j < lg.size(); ++j) {
                                if (lg[j] > lg[size_t(b1i)]) { b2i = b1i; b2v = lg[size_t(b1i)]; b1i = int(j); }
                                else if (int(j) != b1i && lg[j] > b2v) { b2v = lg[j]; b2i = int(j); }
                            }
                            margin = lg[size_t(b1i)] - (b2i >= 0 ? b2v : lg[size_t(b1i)]);
                            if (s == diff_at)
                                std::printf("  plain step %zu top1=%d top2=%d margin=%.5f top1_logit=%.4f\n",
                                            s, b1i, b2i, margin, lg[size_t(b1i)]);
                            if (s < diff_at) model.forward_chunk({ref[s]}, true);
                        }
                        std::fflush(stdout);
                    }
                }
                std::cout << "SUMMARY D=" << nd << " mean_mtp_decode_tok_s=" << (mtp_dec_sum / prompts.size())
                          << " mean_plain_decode_tok_s=" << (plain_dec_sum / prompts.size())
                          << " mean_plain_prefill_tok_s=" << (plain_pf_sum / prompts.size())
                          << " exact_prompts=" << exact_count << "/" << prompts.size() << "\n" << std::flush;
            }
        }
        } // scope: destroy Model and VkContext cleanly before _Exit
    } catch (const std::exception& e) {
        std::cerr << "TEST MTP ERROR: " << e.what() << "\n";
        rc = 1;
    }
    std::fflush(stdout);
    std::_Exit(rc);
    return rc;
}
