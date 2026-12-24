#include "exl3.hpp"
#include "half.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <functional>
#include <thread>

namespace strixwin {

Exl3Matrix load_exl3_matrix(const SafeTensorsDir& st, const std::string& prefix) {
    Exl3Matrix m;
    const TensorView& tr = st.get(prefix + ".trellis");
    if (tr.shape.size() != 3 || tr.dtype != "I16")
        throw std::runtime_error("Unexpected trellis shape/dtype at " + prefix);
    m.bits = int(tr.shape[2]) / 16;
    m.in_features = int(tr.shape[0]) * 16;
    m.out_features = int(tr.shape[1]) * 16;
    m.cb = st.has(prefix + ".mcg") ? 1 : (st.has(prefix + ".mul1") ? 2 : 0);
    m.trellis.resize(tr.numel());
    std::memcpy(m.trellis.data(), tr.data, tr.nbytes);
    m.suh = st.get(prefix + ".suh").to_f32();
    m.svh = st.get(prefix + ".svh").to_f32();
    if (int(m.suh.size()) != m.in_features || int(m.svh.size()) != m.out_features)
        throw std::runtime_error("suh/svh length mismatch at " + prefix);
    return m;
}

static float hadd_exact(float a, float b) {
    return half_to_float(float_to_half(a + b));
}

float exl3_decode_codebook(int cb, uint16_t w) {
    uint32_t x = uint32_t(w);
    if (cb == 1) {
        uint32_t p = x * 0xCBAC1FEDu;
        uint32_t y = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        float lo = half_to_float(uint16_t(y & 0xffffu));
        float hi = half_to_float(uint16_t((y >> 16) & 0xffffu));
        return hadd_exact(lo, hi);
    }
    if (cb == 0) {
        uint32_t p = x * 89226354u + 64248484u;
        uint32_t y = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        float lo = half_to_float(uint16_t(y & 0xffffu));
        float hi = half_to_float(uint16_t((y >> 16) & 0xffffu));
        return hadd_exact(lo, hi);
    }
    if (cb == 2) {
        uint32_t p = x * 0x83DCD12Du;
        uint32_t sum = (p & 0xffu) + ((p >> 8) & 0xffu) + ((p >> 16) & 0xffu) + ((p >> 24) & 0xffu);
        float hval = half_to_float(uint16_t(0x6400u + sum));
        float kinv = half_to_float(0x1eeeu);
        float kbias = half_to_float(0xc931u);
        return half_to_float(float_to_half(hval * kinv + kbias));
    }
    throw std::runtime_error("Unsupported EXL3 codebook id");
}

uint16_t exl3_extract_window(const uint16_t* tile_u16, int bits, int elem_idx) {
    uint32_t words_per_tile = uint32_t(8 * bits);
    uint32_t b0 = uint32_t(elem_idx) * uint32_t(bits) + uint32_t(bits) - 16u + 256u * uint32_t(bits);
    uint32_t i0 = b0 >> 5;
    uint32_t i1 = (b0 + 15u) >> 5;
    uint32_t s0 = (i1 + 1u) * 32u - (b0 + 16u);  // 0..31
    const uint32_t* ptr = reinterpret_cast<const uint32_t*>(tile_u16);
    uint32_t a = ptr[i0 % words_per_tile];
    uint32_t b = ptr[i1 % words_per_tile];
    uint32_t val = (s0 == 0) ? b : ((b >> s0) | (a << (32u - s0)));
    return uint16_t(val & 0xffffu);
}

int exl3_elem_index(int r, int c) {
    int ch2 = c >> 1;
    int h = c & 1;
    int l = 8 * (ch2 & 3) + ((r & 7) >> 1);
    int off = (ch2 >= 4 ? 4 : 0) + (r >= 8 ? 2 : 0) + (r & 1);
    return l * 8 + 32 * h + off;
}

std::vector<float> exl3_decode_wcode(const Exl3Matrix& m) {
    std::vector<float> lut(65536);
    for (int i = 0; i < 65536; ++i) lut[i] = exl3_decode_codebook(m.cb, uint16_t(i));

    const int kt_count = m.in_features / 16;
    const int nt_count = m.out_features / 16;
    const int words_u16 = 16 * m.bits;
    std::vector<float> out(size_t(m.in_features) * size_t(m.out_features), 0.0f);

    // Precompute elem mapping e_of_rc(r, c) once
    int e_map[16][16];
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) e_map[r][c] = exl3_elem_index(r, c);

    int nthreads = int(std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
    nthreads = std::min(nthreads, kt_count);
    std::vector<std::thread> pool;
    auto work = [&](int kt0, int kt1) {
        uint16_t w_words[256];
        for (int kt = kt0; kt < kt1; ++kt) {
            for (int nt = 0; nt < nt_count; ++nt) {
                const uint16_t* tile = m.trellis.data() + (size_t(kt) * nt_count + size_t(nt)) * size_t(words_u16);
                for (int e = 0; e < 256; ++e) w_words[e] = exl3_extract_window(tile, m.bits, e);
                for (int r = 0; r < 16; ++r) {
                    float* dst_row = out.data() + size_t(kt * 16 + r) * size_t(m.out_features) + size_t(nt * 16);
                    for (int c = 0; c < 16; ++c)
                        dst_row[c] = lut[w_words[e_map[r][c]]];
                }
            }
        }
    };
    int per = (kt_count + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
        int kt0 = t * per, kt1 = std::min(kt_count, kt0 + per);
        if (kt0 < kt1) pool.emplace_back(work, kt0, kt1);
    }
    for (auto& th : pool) th.join();
    return out;
}

const std::vector<float>& hadamard128_normalized() {
    static const std::vector<float> mat = [] {
        std::vector<float> h(1, 1.0f);
        int size = 1;
        while (size < 128) {
            std::vector<float> next(size_t(4 * size * size), 0.0f);
            int ns = 2 * size;
            for (int r = 0; r < size; ++r) {
                for (int c = 0; c < size; ++c) {
                    float v = h[r * size + c];
                    next[r * ns + c] = v;
                    next[r * ns + (c + size)] = v;
                    next[(r + size) * ns + c] = v;
                    next[(r + size) * ns + (c + size)] = -v;
                }
            }
            h = std::move(next);
            size *= 2;
        }
        const float s = 1.0f / std::sqrt(128.0f);
        for (float& v : h) v *= s;
        return h;
    }();
    return mat;
}

void hadamard128_vec(const float* in, float* out) {
    // Fast in-place-style butterfly on local buffer, exact Sylvester H order.
    float v[128];
    std::memcpy(v, in, sizeof(v));
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                float a = v[base + j];
                float b = v[base + j + stride];
                v[base + j] = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) out[i] = v[i] * s;
}

std::vector<float> exl3_dequantize_weight(const Exl3Matrix& m) {
    std::vector<float> wc = exl3_decode_wcode(m);
    const int K = m.in_features, N = m.out_features;
    const auto& H = hadamard128_normalized();

    // H_k @ W_code per 128 block of K -> * suh (on K rows)
    std::vector<float> tmp(size_t(K) * size_t(N), 0.0f);
    for (int kb = 0; kb < K; kb += 128) {
        for (int n = 0; n < N; ++n) {
            for (int i = 0; i < 128; ++i) {
                float sum = 0.0f;
                const float* hrow = H.data() + i * 128;
                for (int j = 0; j < 128; ++j) sum += hrow[j] * wc[size_t(kb + j) * N + n];
                tmp[size_t(kb + i) * N + n] = sum * m.suh[kb + i];
            }
        }
    }
    // Right-multiply H_n per 128 block of N, then * svh on N cols, transpose to [N, K]
    std::vector<float> wout(size_t(N) * size_t(K), 0.0f);
    std::vector<float> in_vec(128), out_vec(128);
    for (int k = 0; k < K; ++k) {
        for (int nb = 0; nb < N; nb += 128) {
            for (int i = 0; i < 128; ++i) in_vec[i] = tmp[size_t(k) * N + nb + i];
            hadamard128_vec(in_vec.data(), out_vec.data());
            for (int i = 0; i < 128; ++i)
                wout[size_t(nb + i) * K + k] = out_vec[i] * m.svh[nb + i];
        }
    }
    return wout;
}

std::vector<uint32_t> exl3_dequantize_weight_half2(const Exl3Matrix& m) {
    std::vector<float> wc = exl3_decode_wcode(m);  // [K][N] row-major
    const int K = m.in_features, N = m.out_features;
    std::vector<float> tmp(size_t(K) * size_t(N), 0.0f);
    std::vector<uint32_t> out(size_t(N) * size_t(K / 2));

    int nt = int(std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
    auto par = [&](const std::function<void(int, int)>& fn, int count) {
        int nthreads = std::min(nt, count);
        std::vector<std::thread> pool;
        int per = (count + nthreads - 1) / nthreads;
        for (int t = 0; t < nthreads; ++t) {
            int a = t * per, b = std::min(count, a + per);
            if (a < b) pool.emplace_back([&, a, b]() { fn(a, b); });
        }
        for (auto& th : pool) th.join();
    };

    // 1. transpose wc [K][N] -> tmp [N][K] (tile 32x32 for cache locality)
    par([&](int n0, int n1) {
        for (int nb = n0; nb < n1; nb += 32) {
            int nb_end = std::min(n1, nb + 32);
            for (int kb = 0; kb < K; kb += 32) {
                for (int n = nb; n < nb_end; ++n)
                    for (int k = kb; k < std::min(K, kb + 32); ++k)
                        tmp[size_t(n) * K + k] = wc[size_t(k) * N + n];
            }
        }
    }, N);

    // 2. Hadamard along K per row n, multiply suh[k]
    par([&](int n0, int n1) {
        float outb[128];
        for (int n = n0; n < n1; ++n) {
            float* row = tmp.data() + size_t(n) * K;
            for (int kb = 0; kb < K; kb += 128) {
                hadamard128_vec(row + kb, outb);
                for (int i = 0; i < 128; ++i) row[kb + i] = outb[i] * m.suh[kb + i];
            }
        }
    }, N);

    // 3. transpose tmp [N][K] -> wc [K][N]
    par([&](int k0, int k1) {
        for (int kb = k0; kb < k1; kb += 32) {
            int kb_end = std::min(k1, kb + 32);
            for (int nb = 0; nb < N; nb += 32) {
                for (int k = kb; k < kb_end; ++k)
                    for (int n = nb; n < std::min(N, nb + 32); ++n)
                        wc[size_t(k) * N + n] = tmp[size_t(n) * K + k];
            }
        }
    }, K);

    // 4. Hadamard along N per row k, multiply svh[n], write back to tmp as w2 [K][N]
    par([&](int k0, int k1) {
        float outb[128];
        for (int k = k0; k < k1; ++k) {
            float* row = wc.data() + size_t(k) * N;
            for (int nb = 0; nb < N; nb += 128) {
                hadamard128_vec(row + nb, outb);
                for (int i = 0; i < 128; ++i) row[nb + i] = outb[i] * m.svh[nb + i];
            }
        }
    }, K);

    // 5. transpose to half2 packed [N][K/2]
    par([&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            uint32_t* dst = out.data() + size_t(n) * (K / 2);
            for (int k = 0; k < K; k += 2) {
                uint32_t lo = float_to_half(wc[size_t(k) * N + n]);
                uint32_t hi = float_to_half(wc[size_t(k + 1) * N + n]);
                dst[k >> 1] = lo | (hi << 16);
            }
        }
    }, N);

    return out;
}

} // namespace strixwin
