#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define QINLINE __host__ __device__ __forceinline__
#else
#define QINLINE inline
#endif
namespace q4 {
#ifdef __CUDA_ARCH__
#define QGRID static __device__ __constant__
#else
#define QGRID static constexpr
#endif
#include "iq_grids.inc"
#undef QGRID
template <class Bytes> QINLINE unsigned word(Bytes b, int i) {
    return unsigned(b[i]) | (unsigned(b[i + 1]) << 8);
}
QINLINE float half_value(unsigned u) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(u));
#else
    uint16_t h = u;
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return float(v);
#endif
}
QINLINE float float_bits(uint32_t bits) {
    float v;
    __builtin_memcpy(&v, &bits, 4);
    return v;
}
template <class Bytes> QINLINE unsigned iq_scale(Bytes b, int g) {
    return ((b[4 + g / 2] >> (4 * (g % 2))) & 15) | (((word(b, 2) >> (2 * g)) & 3) << 4);
}
template <class Bytes> QINLINE unsigned k_scale(Bytes b, int g, bool minimum) {
    int i = g + (minimum ? 4 : 0);
    if (g < 4)
        return b[4 + i] & 63;
    return ((b[8 + g] >> (minimum ? 4 : 0)) & 15) | ((b[i] >> 6) << 4);
}
template <class Bytes> QINLINE unsigned low_nibble(unsigned type, Bytes b, int j) {
    if (type == 23)
        return (b[8 + 16 * (j / 32) + j % 16] >> (4 * (j % 32 / 16))) & 15;
    return (b[(type == 13 ? 48 : 16) + (j / 64) * 32 + j % 32] >> (4 * (j / 32 % 2))) & 15;
}
template <class Bytes> QINLINE float decode(unsigned t, Bytes b, int j) {
    if (t == 0 || t == 26) {
        uint32_t bits = word(b, 0) | (word(b, 2) << 16);
        return t == 0 ? float_bits(bits) : float(int32_t(bits));
    }
    if (t == 24)
        return int8_t(b[0]);
    if (t == 30)
        return float_bits(word(b, 0) << 16);
    float d = half_value(word(b, 0));
    if (t == 1)
        return d;
    if (t == 8)
        return d * int8_t(b[2 + j]);
    if (t == 2 || t == 3 || t == 6) {
        int off = t == 2 ? 2 : t == 3 ? 4 : 6;
        int q = (b[off + (j & 15)] >> (4 * (j >> 4))) & 15;
        if (t == 6)
            q |= ((b[2 + j / 8] >> (j % 8)) & 1) << 4;
        return t == 3 ? d * q + half_value(word(b, 2)) : d * (q - (t == 6 ? 16 : 8));
    }
    if (t == 16 || t == 17 || t == 21) {
        int group = j / 32, lane = j % 32 / 8, index = j / 8, component = j % 8;
        if (t == 21) {
            int half = component / 4;
            int code = b[2 + 2 * index + half] | (((b[66 + group] >> (2 * lane + half)) & 1) << 8);
            int magnitude = 1 + 2 * ((iq3s_grid[code] >> (4 * (component % 4))) & 15);
            int scale = 1 + 2 * ((b[106 + group / 2] >> (4 * (group % 2))) & 15);
            return d * scale * (b[74 + index] & (1 << component) ? -magnitude : magnitude);
        }
        unsigned code, signs, scale;
        if (t == 16) {
            unsigned packed = word(b, 6 + 8 * group) | (word(b, 8 + 8 * group) << 16);
            code = iq2xxs_grid[b[2 + 8 * group + lane]];
            signs = (packed >> (7 * lane)) & 127;
            scale = packed >> 28;
        } else {
            unsigned packed = word(b, 2 + 2 * index);
            code = iq2xs_grid[packed & 511];
            signs = packed >> 9;
            scale = (b[66 + group] >> (4 * (lane / 2))) & 15;
        }
        unsigned parity = signs;
        parity ^= parity >> 4;
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        signs |= (parity & 1) << 7;
        int level = (code >> (2 * component)) & 3;
        int magnitude = level == 0 ? 8 : level == 1 ? 25 : 43;
        return d * (scale + 0.5f) * 0.25f * (signs & (1 << component) ? -magnitude : magnitude);
    }
    if (t == 23) {
        constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        return d * (int(iq_scale(b, j / 32)) - 32) * levels[low_nibble(t, b, j)];
    }
    if (t == 12 || t == 13) {
        int g = j / 32, sc = k_scale(b, g, false), mn = k_scale(b, g, true);
        int q = low_nibble(t, b, j);
        if (t == 13)
            q |= ((b[16 + j % 32] >> g) & 1) << 4;
        return d * sc * q - half_value(word(b, 2)) * mn;
    }
    if (t == 14) {
        int section = j / 128, group = j % 128 / 32, k = j % 32;
        int q = (b[section * 64 + (group % 2) * 32 + k] >> (4 * (group / 2))) & 15;
        q |= ((b[128 + section * 32 + k] >> (2 * group)) & 3) << 4;
        return half_value(word(b, 208)) * int8_t(b[192 + j / 16]) * (q - 32);
    }
    return NAN;
}
} // namespace q4
