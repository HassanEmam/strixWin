// Common push constants and helpers for strixWin Vulkan compute shaders.
#ifndef STRIXWIN_COMMON_GLSL
#define STRIXWIN_COMMON_GLSL

layout(push_constant) uniform Push {
    uint u0, u1, u2, u3, u4, u5, u6, u7,
         u8, u9, u10, u11, u12, u13, u14, u15;
} p;

#define DECL_RW_BUF(BINDING, NAME) layout(set = 0, binding = BINDING) buffer NAME##_t { uint data[]; } NAME

float bf16_to_f(uint b) { return uintBitsToFloat(b << 16); }

uint float_to_bf16_u(float v) {
    uint u = floatBitsToUint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
float bf16_bits_to_f(uint b16) { return uintBitsToFloat(b16 << 16); }
uint pack_bf16_2(float lo, float hi) {
    return (float_to_bf16_u(lo) & 0xffffu) | ((float_to_bf16_u(hi) & 0xffffu) << 16);
}
uint u16_at(uint w, uint idx) { return (idx == 0u) ? (w & 0xffffu) : (w >> 16); }

float half_bits_f(uint h16) {
    return unpackHalf2x16(h16 & 0xffffu).x;
}

uint f32_to_h16_bits(float f) {
    uint u = floatBitsToUint(f);
    uint sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint mant = u & 0x7fffffu;
    if (exp >= 31) return sign | 0x7C00u;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        uint sh = uint(14 - exp);
        uint hm = mant >> sh;
        uint rem = mant & ((1u << sh) - 1u);
        uint halfway = 1u << (sh - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) hm++;
        return sign | hm;
    }
    uint hm = mant >> 13;
    uint rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
        hm++;
        if (hm == 0x400u) {
            exp += 1;
            hm = 0u;
            if (exp >= 31) return sign | 0x7C00u;
        }
    }
    return sign | (uint(exp) << 10) | hm;
}

float hadd_half_round(float a, float b) {
    uint hb = f32_to_h16_bits(a + b);
    return half_bits_f(hb);
}

float decode_cb(uint w, int cb) {
    if (cb == 1) {
        uint pr = w * 0xCBAC1FEDu;
        uint y = (pr & 0x8fff8fffu) ^ 0x3b603b60u;
        vec2 hv = unpackHalf2x16(y);
        return hadd_half_round(hv.x, hv.y);
    }
    if (cb == 0) {
        uint pr = w * 89226354u + 64248484u;
        uint y = (pr & 0x8fff8fffu) ^ 0x3b603b60u;
        vec2 hv = unpackHalf2x16(y);
        return hadd_half_round(hv.x, hv.y);
    }
    uint pr = w * 0x83DCD12Du;
    uint sum = (pr & 0xffu) + ((pr >> 8) & 0xffu) + ((pr >> 16) & 0xffu) + ((pr >> 24) & 0xffu);
    float hv = half_bits_f(0x6400u + sum);
    float kinv = half_bits_f(0x1eeeu);
    float kbias = half_bits_f(0xc931u);
    return hadd_half_round(hv * kinv, kbias);
}

int e_of_rc(int r, int c) {
    int ch2 = c >> 1;
    int h = c & 1;
    int l = 8 * (ch2 & 3) + ((r & 7) >> 1);
    int off = (ch2 >= 4 ? 4 : 0) + (r >= 8 ? 2 : 0) + (r & 1);
    return l * 8 + 32 * h + off;
}

void exl3_pos(int e, int bits, out uint i0, out uint i1, out uint s0) {
    uint b0 = uint(e) * uint(bits) + uint(bits) - 16u + 256u * uint(bits);
    i0 = b0 >> 5;
    i1 = (b0 + 15u) >> 5;
    s0 = (i1 + 1u) * 32u - (b0 + 16u);
}

float window_decode(uint a, uint b, uint s0, int cb) {
    uint w = (s0 == 0u) ? b : ((b >> s0) | (a << (32u - s0)));
    return decode_cb(w & 0xffffu, cb);
}

float silu_f(float x) { return x / (1.0f + exp(-x)); }
float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

#endif
