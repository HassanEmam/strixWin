#include "model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace strixwin;

static std::string make_prompt_text(int seed, int sections) {
    std::string s = "Document " + std::to_string(seed) + ": The quick brown fox jumps over the lazy dog while turbine " +
                    std::to_string(seed * 7919) + " spins at " + std::to_string(seed * 131) + " rpm. ";
    for (int i = 0; i < sections; ++i) {
        s += "Section " + std::to_string(seed) + "." + std::to_string(i) + ": Engineer " + std::to_string(i) +
             " inspected valve " + std::to_string(seed * 100 + i) + ", recorded pressure " + std::to_string(1000 + i * 7) +
             ", and verified that line " + std::to_string(i) + " carries coolant at " + std::to_string(20 + (i % 19)) +
             " degrees. ";
    }
    return s;
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { dot += double(a[i])*b[i]; na += double(a[i])*a[i]; nb += double(b[i])*b[i]; }
    return dot / std::sqrt(na * nb);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = argc > 1 ? argv[1]
        : "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    std::string tok_dir = argc > 2 ? argv[2] : "C:/Users/hassa/inference/.cyber-frost-stage";
    std::string pack_dir = argc > 3 ? argv[3] : "C:/Users/hassa/inference/strixWin/pack_cache";
    int chunk_size = std::getenv("BENCH_CHUNK") ? std::atoi(std::getenv("BENCH_CHUNK")) : 4096;

    try {
        Model model;
        auto t0 = std::chrono::steady_clock::now();
        int max_ctx = std::getenv("BENCH_MAX_CTX") ? std::atoi(std::getenv("BENCH_MAX_CTX")) : 32768;
        model.load(model_dir, tok_dir, pack_dir, max_ctx, chunk_size, -1);
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "[bench_prefill] loaded in " << std::chrono::duration<double>(t1 - t0).count()
                  << " s, chunk_size=" << chunk_size << "\n";

        int sections = std::getenv("PROMPT_SECTIONS") ? std::atoi(std::getenv("PROMPT_SECTIONS")) : 66;
        std::vector<int> seeds = {707, 808, 909};
        if (const char* sv = std::getenv("SEEDS")) {
            seeds.clear();
            std::string s(sv); size_t pos = 0;
            while (pos <= s.size()) { size_t c = s.find(',', pos); seeds.push_back(std::stoi(s.substr(pos, c == std::string::npos ? std::string::npos : c - pos))); if (c == std::string::npos) break; pos = c + 1; }
        }

        // Reference baseline prompt tokens for comparison
        std::vector<int64_t> base_ids;
        std::vector<float> ref_logits;
        for (int s_idx = 0; s_idx < int(seeds.size()); ++s_idx) {
            std::vector<int64_t> ids = model.tokenizer().encode(make_prompt_text(seeds[s_idx], sections), false);
            model.reset_state();
            if (s_idx == 0 && !std::getenv("NO_PROF")) {
                model.profile_next_chunk();
            }
            auto tp0 = std::chrono::steady_clock::now();
            if (std::getenv("USE_MTP")) (void)model.generate_greedy(ids, 1, 2);
            else model.forward_chunk(ids, true);
            auto tp1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(tp1 - tp0).count();
            double toks = double(ids.size()) / sec;
            const auto& lg = model.last_logits();
            size_t best = 0; for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[best]) best = i;
            if (s_idx == 0) {
                ref_logits = lg;
                if (const char* lp = std::getenv("LOGITS_OUT")) {
                    std::ofstream f(lp, std::ios::binary);
                    f.write(reinterpret_cast<const char*>(lg.data()), std::streamsize(lg.size() * 4));
                }
            }
            double cos_s = cosine(ref_logits, lg);
            std::cout << "[bench_prefill] seed=" << seeds[s_idx] << " L=" << ids.size() << " wall_s=" << sec
                      << " tok/s=" << toks << " gpu_ms=" << model.gpu_ms_accum << " top1=" << best << " top1_logit=" << lg[best] << "\n" << std::flush;
        }
        // Also short lengths L=512, 1024 and exact sibling L~2987 avg
        if (!std::getenv("ONLY_MAIN")) {
            for (int target : {512, 1024, 2048, 4096}) {
                std::vector<int64_t> ids = model.tokenizer().encode(make_prompt_text(555, sections * 2), false);
                if (int(ids.size()) > target) ids.resize(size_t(target));
                model.reset_state();
                auto p0 = std::chrono::steady_clock::now();
                model.forward_chunk(ids, true);
                auto p1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(p1 - p0).count();
                std::cout << "[bench_prefill] L=" << ids.size() << " wall_s=" << sec << " tok/s=" << (double(ids.size()) / sec) << "\n" << std::flush;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXC: %s\n", e.what());
        return 3;
    }
    return 0;
}
