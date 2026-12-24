#include "model.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace strixwin;

int main(int argc, char** argv) try {
    std::string out_path = argc > 1 ? argv[1] : "build/ple_out.bin";
    auto t0 = std::chrono::steady_clock::now();
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage",
               "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 512, -1);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<int64_t> ids = model.tokenizer().encode("The capital of France is Paris. Explain why the sky is blue in detail.", true);
    uint32_t M = uint32_t(ids.size());
    model.debug_stop_after_ple = true;
    model.forward_chunk(ids, true);
    model.debug_stop_after_ple = false;
    std::vector<float> pe = model.debug_read_vec(0, M * 2048u);

    model.reset_state();
    model.forward_chunk(ids, true);
    std::vector<float> lg = model.last_logits();

    std::ofstream f(out_path, std::ios::binary);
    uint32_t n1 = uint32_t(pe.size()), n2 = uint32_t(lg.size());
    f.write(reinterpret_cast<const char*>(&n1), 4);
    f.write(reinterpret_cast<const char*>(pe.data()), std::streamsize(pe.size() * 4ull));
    f.write(reinterpret_cast<const char*>(&n2), 4);
    f.write(reinterpret_cast<const char*>(lg.data()), std::streamsize(lg.size() * 4ull));

    std::printf("PLE_STREAM_CHECK load_s=%.2f M=%u ple_n=%u logits_n=%u\n", load_s, M, n1, n2);
    std::fflush(stdout);
    std::_Exit(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
    return 3;
}
