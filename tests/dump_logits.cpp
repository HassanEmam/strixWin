#include "model.hpp"
#include <chrono>
#include <fstream>
#include <iostream>

using namespace strixwin;

int main(int argc, char** argv) {
    std::string out_path = argc > 1 ? argv[1] : "C:/Users/hassa/inference/strixWin/build/gpu_full_logits.bin";
    int ngen = argc > 2 ? std::atoi(argv[2]) : 1;
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage",
               "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 64, -1);
    model.reset_state();
    model.debug_collect_streams = true;
    std::vector<int64_t> ids = {760, 6511, 314, 9338, 369};
    auto t0 = std::chrono::steady_clock::now();
    model.forward_chunk(ids, true);
    auto t1 = std::chrono::steady_clock::now();
    model.debug_collect_streams = false;
    {
        std::ofstream sf("C:/Users/hassa/inference/strixWin/build/gpu_layer_streams.bin", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(model.debug_collected_streams.data()),
                 std::streamsize(model.debug_collected_streams.size() * 4));
    }
    std::vector<float> lg = model.last_logits();
    std::ofstream f(out_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(lg.data()), std::streamsize(lg.size() * 4));
    f.close();

    int best = 0;
    for (size_t i = 1; i < lg.size(); ++i) if (lg[i] > lg[best]) best = int(i);
    std::cout << "GPU prefill+lmhead ms=" << std::chrono::duration<double, std::milli>(t1 - t0).count() << " top1=" << best << " logit=" << lg[best] << "\n";

    std::vector<int64_t> gen{best};
    auto g0 = std::chrono::steady_clock::now();
    for (int i = 1; i < ngen; ++i) gen.push_back(model.forward_argmax_next({gen.back()}));
    auto g1 = std::chrono::steady_clock::now();
    std::cout << "decode steps=" << (gen.size() - 1) << " seconds=" << std::chrono::duration<double>(g1 - g0).count()
              << " tok/s=" << (gen.size() > 1 ? double(gen.size() - 1) / std::chrono::duration<double>(g1 - g0).count() : 0.0) << "\n";
    std::cout << "gen text: " << model.tokenizer().decode(gen, false) << "\n" << std::flush;
    if (std::getenv("STRIXWIN_PROF") != nullptr) {
        model.profile_next_token = true;
        model.forward_argmax_next({gen.back()});
    }

    std::cout.flush();
    return 0;
}
