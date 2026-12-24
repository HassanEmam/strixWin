#include "cpu_ref.hpp"
#include "model.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

using namespace strixwin;

int main(int argc, char** argv) {
    std::string model_dir = argc > 1 ? argv[1]
        : "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    std::string tok_dir = "C:/Users/hassa/inference/.cyber-frost-stage";
    std::string pack_dir = "C:/Users/hassa/inference/strixWin/pack_cache";
    int ntok = argc > 2 ? std::atoi(argv[2]) : 12;

    try {
        Model model;
        auto t0 = std::chrono::steady_clock::now();
        model.load(model_dir, tok_dir, pack_dir, 8192, 64, -1);
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "Model loaded from pack in "
                  << std::chrono::duration<double>(t1 - t0).count() << " s\n" << std::flush;

        // Use a short deterministic prompt without thinking for clean comparison
        std::vector<int64_t> ids = model.tokenizer().encode(
            "The capital of France is Paris. The capital of Japan is", true);
        if (int(ids.size()) > ntok) ids.resize(size_t(ntok));
        std::cout << "Prompt token count: " << ids.size() << " ids: ";
        for (auto id : ids) std::cout << id << " ";
        std::cout << "\n" << std::flush;

        model.forward_chunk(ids, true);
        const auto& gpu_lg = model.last_logits();
        std::vector<int64_t> gpu_top(10);
        std::vector<char> used(gpu_lg.size(), 0);
        for (int k = 0; k < 10; ++k) {
            int bi = 0; float bv = -1e30f;
            for (size_t i = 0; i < gpu_lg.size(); ++i) if (!used[i] && gpu_lg[i] > bv) { bv = gpu_lg[i]; bi = int(i); }
            used[bi] = 1; gpu_top[k] = bi;
        }

        double cpu_sec = 0;
        std::vector<float> cpu_lg = compute_cpu_reference_last_logits(model_dir, ids, &cpu_sec);
        std::vector<int64_t> cpu_top(10);
        std::fill(used.begin(), used.end(), 0);
        for (int k = 0; k < 10; ++k) {
            int bi = 0; float bv = -1e30f;
            for (size_t i = 0; i < cpu_lg.size(); ++i) if (!used[i] && cpu_lg[i] > bv) { bv = cpu_lg[i]; bi = int(i); }
            used[bi] = 1; cpu_top[k] = bi;
        }

        double dot = 0, ng = 0, nc = 0, mse = 0;
        for (size_t i = 0; i < gpu_lg.size(); ++i) {
            dot += double(gpu_lg[i]) * cpu_lg[i];
            ng += double(gpu_lg[i]) * gpu_lg[i];
            nc += double(cpu_lg[i]) * cpu_lg[i];
            double d = double(gpu_lg[i]) - cpu_lg[i];
            mse += d * d;
        }
        double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nc));
        std::cout << "CPU ref took " << cpu_sec << " s\n";
        std::cout << "Cosine similarity GPU vs CPU logits: " << cos_sim << "\n";
        std::cout << "GPU top10: "; for (int t : gpu_top) std::cout << t << "(" << gpu_lg[t] << ") "; std::cout << "\n";
        std::cout << "CPU top10: "; for (int t : cpu_top) std::cout << t << "(" << cpu_lg[t] << ") "; std::cout << "\n";
        std::cout << "GPU top1 token: " << gpu_top[0] << " ('" << model.tokenizer().decode({gpu_top[0]}, false) << "')\n";
        std::cout << "CPU top1 token: " << cpu_top[0] << " ('" << model.tokenizer().decode({cpu_top[0]}, false) << "')\n";
        std::cout << "decode(gpu top10): " << model.tokenizer().decode(gpu_top, false) << "\n";
        return (cos_sim > 0.99 && gpu_top[0] == cpu_top[0]) ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "test_ref exception: " << e.what() << "\n";
        return 1;
    }
}
