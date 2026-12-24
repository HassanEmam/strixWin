#include "model.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace strixwin;

int main(int argc, char** argv) {
    std::string model_dir = argc > 1 ? argv[1]
        : "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    std::string tok_dir = argc > 2 ? argv[2] : "C:/Users/hassa/inference/.cyber-frost-stage";
    std::string pack_dir = argc > 3 ? argv[3] : "C:/Users/hassa/inference/strixWin/pack_cache";
    int gen_tokens = argc > 4 ? std::atoi(argv[4]) : 32;

    try {
        Model model;
        auto t0 = std::chrono::steady_clock::now();
        model.load(model_dir, tok_dir, pack_dir, 16384, 128, -1);
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "[test_model] Model loaded in "
                  << std::chrono::duration<double>(t1 - t0).count() << " s\n" << std::flush;

        std::vector<ChatMessage> msgs;
        ChatMessage user{"user", "Explain gradient descent in two concise sentences.", "", false};
        msgs.push_back(user);
        std::vector<int64_t> prompt_ids = model.tokenizer().encode_chat(msgs, true, true, false);
        std::cout << "[test_model] prompt tokens: " << prompt_ids.size() << "\n" << std::flush;

        auto tp0 = std::chrono::steady_clock::now();
        std::vector<int64_t> prefill = prompt_ids;
        model.forward_chunk(prefill, true);
        auto tp1 = std::chrono::steady_clock::now();

        const auto& logits = model.last_logits();
        int best = 0;
        for (size_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[best]) best = int(i);
        std::cout << "[test_model] prefill " << prefill.size() << " tok in "
                  << std::chrono::duration<double>(tp1 - tp0).count() << " s; top1 after prefill = "
                  << best << " logit=" << logits[best] << "\n" << std::flush;

        std::vector<int64_t> out_ids;
        out_ids.push_back(best);
        auto tg0 = std::chrono::steady_clock::now();
        for (int i = 1; i < gen_tokens; ++i) {
            if (i == 3) model.profile_next_token = true;
            int64_t next = model.forward_argmax_next({out_ids.back()});
            if (i <= 6) {
                std::cout << "  [decode " << i << "] upload=" << model.last_upload_s*1000 << "ms record=" << model.last_record_s*1000
                          << "ms submit_wait=" << model.last_submit_s*1000 << "ms download=" << model.last_download_s*1000 << "ms\n" << std::flush;
            }
            out_ids.push_back(next);
        }
        auto tg1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(tg1 - tg0).count();
        std::string text = model.tokenizer().decode(out_ids, false);
        std::cout << "[test_model] generated " << out_ids.size() << " tokens in " << dec_s
                  << " s (" << (double(out_ids.size()) / dec_s) << " tok/s)\n";
        std::cout << "[test_model] output text:\n" << text << "\n";
        std::cout << "[test_model] token ids: ";
        for (int64_t id : out_ids) std::cout << id << " ";
        std::cout << "\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST_MODEL EXCEPTION: " << e.what() << "\n" << std::flush;
        return 1;
    }
}
