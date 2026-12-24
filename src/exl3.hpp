#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace strixwin {

class SafeTensorsDir;
struct TensorView;

struct Exl3Matrix {
    int in_features = 0;   // K dimension (trellis dim0 * 16)
    int out_features = 0;  // N dimension (trellis dim1 * 16)
    int bits = 0;          // trellis shape[-1] / 16
    int cb = 1;            // 0 = plain, 1 = mcg, 2 = mul1
    std::vector<uint16_t> trellis;  // raw uint16 words, layout [in/16][out/16][16*bits] uint16 (bit-packed)
    std::vector<float> suh;         // length in_features
    std::vector<float> svh;         // length out_features
};

Exl3Matrix load_exl3_matrix(const SafeTensorsDir& st, const std::string& prefix);

// Codebook decode for a 16-bit trellis window, matching EXL3 codebook semantics.
float exl3_decode_codebook(int cb, uint16_t w);
uint16_t exl3_extract_window(const uint16_t* tile_u16, int bits, int elem_idx);
int exl3_elem_index(int r, int c);

// Decodes W_code of shape [in_features, out_features] (row-major, k outer, n inner),
// WITHOUT suh/svh and WITHOUT Hadamard transforms.
std::vector<float> exl3_decode_wcode(const Exl3Matrix& m);

// Full effective weight W_eff [out_features, in_features] (row-major [n][k]) matching PyTorch
// F.linear(x, W_eff) / LinearEXL3.get_weight_tensor().T:
// W_code (in,out) -> H_k @ W_code -> * suh (rows) -> (that) @ H_n -> * svh (cols).
std::vector<float> exl3_dequantize_weight(const Exl3Matrix& m);
// Fast parallel W_eff packed as half2 uint32 in [N][K] layout (K/2 uint words per row n).
std::vector<uint32_t> exl3_dequantize_weight_half2(const Exl3Matrix& m);

// Hadamard-128 normalized matrix (128*128 floats, symmetric).
const std::vector<float>& hadamard128_normalized();
void hadamard128_vec(const float* in, float* out);

} // namespace strixwin
