#ifndef STRIXWIN_HADAMARD_GLSL
#define STRIXWIN_HADAMARD_GLSL
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

// Exact H128 butterfly (same FP add/sub order as LDS s=1..64 loop) with 1 workgroup barrier instead of 14.
// SH must be `shared float sh[128]`, TID = local invocation id 0..127. All 128 threads must call unconditionally.
#define HAD128_SHUF(TID, VAL, SH) { \
    float hv_ = (VAL); \
    uint ht_ = (TID); \
    for (int s_ = 1; s_ <= 16; s_ <<= 1) { \
        float o_ = subgroupShuffleXor(hv_, s_); \
        hv_ = ((int(ht_) & s_) != 0) ? (o_ - hv_) : (hv_ + o_); \
    } \
    (SH)[ht_] = hv_; \
    barrier(); \
    uint l_ = ht_ & 31u; \
    float v0_ = (SH)[l_], v1_ = (SH)[l_ + 32u], v2_ = (SH)[l_ + 64u], v3_ = (SH)[l_ + 96u]; \
    float u0_ = v0_ + v1_, u1_ = v0_ - v1_, u2_ = v2_ + v3_, u3_ = v2_ - v3_; \
    (VAL) = ((ht_ & 64u) == 0u) ? (((ht_ & 32u) != 0u) ? (u1_ + u3_) : (u0_ + u2_)) \
                                : (((ht_ & 32u) != 0u) ? (u1_ - u3_) : (u0_ - u2_)); \
}
#endif
