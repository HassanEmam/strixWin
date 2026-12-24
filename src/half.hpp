#pragma once
#include <cstdint>
#include <cstring>

namespace strixwin {

inline uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline float half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        uint32_t e = 127 - 14;
        uint32_t m = mant;
        while ((m & 0x400u) == 0) { m <<= 1; --e; }
        m &= 0x3FFu;
        return bits_f32(sign | (e << 23) | (m << 13));
    }
    if (exp == 31) return bits_f32(sign | 0x7F800000u | (mant << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t float_to_half(float f) {
    uint32_t u = f32_bits(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant == 0) return uint16_t(sign | 0x7C00u);
        uint16_t qnan = uint16_t(sign | 0x7E00u | (mant >> 13));
        return qnan;
    }
    int32_t e = int32_t(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) ++half_mant;
        return uint16_t(sign | half_mant);
    }
    uint32_t half_exp = uint32_t(e) << 10;
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x400u) { half_mant = 0; half_exp += 0x400u; }
    }
    return uint16_t(sign | half_exp | half_mant);
}

inline float bf16_to_float(uint16_t b) { return bits_f32(uint32_t(b) << 16); }
inline uint16_t float_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu)) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

} // namespace strixwin
