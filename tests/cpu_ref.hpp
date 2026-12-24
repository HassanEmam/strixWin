#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace strixwin {

// Independent scalar C++ CPU reference forward of Cyber-Frost / Qwen4-MoE from safetensors.
// Computes logits of the LAST token after forwarding all prompt_ids from position 0.
// Pure CPU, no Vulkan, no ROCm/HIP, no exllamav3 extension.
std::vector<float> compute_cpu_reference_last_logits(
    const std::string& model_dir,
    const std::vector<int64_t>& prompt_ids,
    double* out_layer_sec = nullptr);

} // namespace strixwin
