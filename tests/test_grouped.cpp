#include "model.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace strixwin;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() try {
    Model model;
    model.load("C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6",
               "C:/Users/hassa/inference/.cyber-frost-stage",
               "C:/Users/hassa/inference/strixWin/pack_cache", 8192, 4096, -1);
    _putenv("STRIXWIN_OLD_MOE_WMMA=1");
    std::vector<int64_t> base = model.tokenizer().encode(
        "Explain in detail how transformer neural networks compute attention, mixture-of-experts routing, and speculative decoding. ", true);
    std::vector<int64_t> ids;
    while (ids.size() < 4096) ids.insert(ids.end(), base.begin(), base.end());
    ids.resize(4096);

    model.reset_state();
    model.forward_chunk(std::vector<int64_t>(ids.begin(), ids.begin() + 64), true);

    bool pass = true;
    for (int L : {512, 1024, 2048, 4096}) {
        std::vector<float> ref_logits;
        double best_ms[2] = {1e30, 1e30};
        for (int rep = 0; rep < 2; ++rep) {
            for (int grp = 0; grp < 2; ++grp) {
                _putenv(grp ? "STRIXWIN_MOE_GROUPED=1" : "STRIXWIN_MOE_GROUPED=0");
                model.reset_state();
                double t0 = now_ms();
                model.forward_chunk(std::vector<int64_t>(ids.begin(), ids.begin() + L), true);
                double ms = now_ms() - t0;
                if (rep == 0 && grp == 0) ref_logits = model.last_logits();
                if (rep == 0) {
                    double maxd = 0.0;
                    const auto& lg = model.last_logits();
                    for (size_t i = 0; i < lg.size(); ++i) maxd = std::max(maxd, double(std::abs(lg[i] - ref_logits[i])));
                    std::cout << "GROUPED_CHECK L=" << L << " grouped=" << grp << " max_abs_diff_vs_ungrouped=" << maxd << "\n" << std::flush;
                    if (maxd > 1e-3) pass = false;
                }
                best_ms[grp] = std::min(best_ms[grp], ms);
            }
        }
        for (int grp = 0; grp < 2; ++grp) {
            std::cout << "PREFILL_L" << L << " grouped=" << grp << " best_ms=" << best_ms[grp]
                      << " tok_s=" << (double(L) / (best_ms[grp] / 1000.0)) << "\n" << std::flush;
        }
    }
    std::fflush(stdout);
    std::_Exit(pass ? 0 : 1);
} catch (const std::exception& e) {
    std::fprintf(stderr, "TEST_GROUPED ERR: %s\n", e.what());
    return 1;
}
