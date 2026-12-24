#include "model.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace strixwin;

int main(int argc, char** argv) {
    std::string model_dir = "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    std::string tok_dir = "C:/Users/hassa/inference/.cyber-frost-stage";
    std::string pack_dir = "C:/Users/hassa/inference/strixWin/pack_cache";

    Model model;
    model.load(model_dir, tok_dir, pack_dir, 4096, 64, -1);
    std::vector<int64_t> ids = model.tokenizer().encode("The capital of France is", true);
    std::cout << "ids: ";
    for (auto id : ids) std::cout << id << " ";
    std::cout << "\n" << std::flush;

    model.reset_state();
    std::vector<uint32_t> rows = model.debug_ngram_rows(ids);  // BEFORE forward
    std::cout << "GPU pre-forward rows pos0: ";
    for (int k = 0; k < 16; ++k) std::cout << rows[k] << " ";
    std::cout << "\npos1: ";
    for (int k = 0; k < 16; ++k) std::cout << rows[16 + k] << " ";
    std::cout << std::endl;

    model.debug_stop_after_block = 0;
    model.debug_stop_after_ple = true;
    model.forward_chunk(ids, false);
    model.debug_stop_after_ple = false;

    uint32_t M = uint32_t(ids.size());
    const char* path = "C:/Users/hassa/inference/strixWin/build/gpu_ple_stages.bin";
    std::ofstream f(path, std::ios::binary);
    // Save: emb (M*2048), key_n (M*8192), val (M*2048), q_n (M*8192), gated (M*8192), nc (M*8192), rows (M*16 uint32)
    auto wr = [&](int which, uint32_t cnt) {
        auto v = model.debug_read_vec(which, cnt);
        f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
    };
    wr(0, M * 2048);
    wr(1, M * 8192);
    wr(2, M * 2048);
    wr(3, M * 8192);
    wr(4, M * 8192);
    wr(5, M * 8192);
    wr(6, M * 8192);
    f.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * 4));
    std::cout << "wrote gpu_ple_stages.bin" << std::endl;
    uint32_t r0 = rows[0];
    uint32_t woff = (r0 % 12500280u) * 64u;
    auto words = model.debug_read_ple_u32(0, woff, 64);
    int nz = 0; for (auto w : words) if (w) ++nz;
    std::cout << "GPU ple buf0 direct download nonzero words of 64: " << nz << " first 4: " << words[0] << " " << words[1] << " " << words[2] << " " << words[3] << std::endl;
    for (uint32_t rr : {5400450u, 11138969u, 20352362u, 32606316u}) {
        uint32_t ch = rr / 12500280u;
        uint64_t wo = uint64_t(rr % 12500280u) * 64ull;
        auto w = model.debug_read_ple_u32(int(ch), wo, 8);
        std::cout << "GPU chunk " << ch << " row " << rr << " first 8 u32: ";
        for (auto x : w) std::cout << x << " ";
        std::cout << std::endl;
    }
    std::fflush(stdout);
    std::_Exit(0);
    return 0;
}
