#include "gpu.h"
#include <cuda_fp16.h>
#include "unpack.cuh"
namespace q4 {
namespace {
constexpr int threads = 128;
int grid(int n) { return (n + threads - 1) / threads; }
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sig(x); }
__global__ void tile_bytes(const uint8_t *src, uint8_t *dst, int rowbytes, int tile, int bytes, size_t size) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += size_t(blockDim.x) * gridDim.x) {
        size_t row = i / rowbytes;
        size_t col = i % rowbytes;
        dst[(row / tile) * rowbytes * tile + (col / bytes) * bytes * tile + (row % tile) * bytes +
            col % bytes] = src[i];
    }
}
__device__ const uint8_t *start(Matrix m, size_t row, int block) {
    size_t rb = size_t(m.cols / m.block) * m.bytes;
    return m.data + (row / m.tile) * rb * m.tile + (size_t(block) * m.tile + row % m.tile) * m.bytes;
}
// Repack four contiguous input coefficients per lane. A warp consumes 128
// columns in aligned vector loads while scale metadata lives in a separate plane.
__device__ size_t quartet(Matrix m, size_t row, int col) {
    return ((row / 8 * (m.cols / 32) + col / 32) * 8 + row % 8) * 8 + col % 32 / 4;
}
__global__ void repack_quads(Matrix m, const uint8_t *src, size_t first, size_t rows) {
    size_t quads = rows * (m.cols / 4);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < quads;
         idx += size_t(blockDim.x) * gridDim.x) {
        size_t row = idx / (m.cols / 4);
        int col = idx % (m.cols / 4) * 4;
        auto b = src + (row * (m.cols / m.block) + col / m.block) * m.bytes;
        int j = col % m.block, g = j / 32;
        size_t dest = quartet(m, row + first, col);
        if (m.type == 8) {
            unsigned v = word(b, 2 + j) | (word(b, 4 + j) << 16);
            ((uint32_t *)m.data)[dest] = v;
        } else {
            unsigned nibbles = 0, hi = 0;
            for (int i = 0; i < 4; i++) {
                int at = j + i, q;
                if (m.type == 23)
                    q = (b[8 + 16 * g + at % 16] >> (4 * (at % 32 / 16))) & 15;
                else
                    q = (b[(m.type == 13 ? 48 : 16) + at / 64 * 32 + at % 32] >> (4 * (g % 2))) & 15;
                nibbles |= q << (4 * i);
                if (m.type == 13)
                    hi |= ((b[16 + at % 32] >> g) & 1) << i;
            }
            ((uint16_t *)m.data)[dest] = nibbles;
            if (m.type == 13 && !(col % 8)) {
                for (int i = 4; i < 8; i++)
                    hi |= ((b[16 + (j + i) % 32] >> g) & 1) << i;
                ((uint8_t *)m.high)[dest / 2] = hi;
            }
        }
        if (!(col % 32)) {
            size_t block = (row + first) * (m.cols / m.block) + col / m.block;
            uint8_t *meta = (uint8_t *)m.scales + block * (m.type == 8 ? 2 : m.type == 23 ? 10 : 20);
            if (g == 0) {
                meta[0] = b[0];
                meta[1] = b[1];
            }
            if (m.type == 23) {
                int sc = ((b[4 + g / 2] >> (4 * (g % 2))) & 15) | (((word(b, 2) >> (2 * g)) & 3) << 4);
                meta[2 + g] = uint8_t(sc - 32);
            } else if (m.type != 8) {
                if (g == 0) {
                    meta[2] = b[2];
                    meta[3] = b[3];
                }
                meta[4 + g] = g < 4 ? b[4 + g] & 63 : (b[8 + g] & 15) | ((b[g] >> 6) << 4);
                meta[12 + g] = g < 4 ? b[8 + g] & 63 : (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4);
            }
        }
    }
}
__device__ int iq_level(unsigned x) {
    // Four packed groups of four signed 8-bit reconstruction levels.
    unsigned v = x < 4 ? 0xbfad9881u : x < 8 ? 0xf6eaddcfu : x < 12 ? 0x26190d01u : 0x71594535u;
    return int8_t(v >> (8 * (x & 3)));
}
template <int T> __device__ float4 coefficients(Matrix m, size_t row, int col) {
    size_t idx = quartet(m, row, col), sc = row * (m.cols / 32) + col / 32;
    uint32_t bits;
    if constexpr (T == 8)
        bits = ((const uint32_t *)m.data)[idx];
    else
        bits = ((const uint16_t *)m.data)[idx];
    int high = 0;
    if constexpr (T == 13)
        high = (m.high[idx / 2] >> (4 * (idx % 2))) & 15;
    auto meta = m.scales + (T == 8 || T == 2 ? sc * 2 : sc / 8 * (T == 23 ? 10 : 20));
    float scale = half_value(word(meta, 0)), offset = 0;
    if constexpr (T == 12 || T == 13) {
        scale *= meta[4 + sc % 8];
        offset = -half_value(word(meta, 2)) * meta[12 + sc % 8];
    } else if constexpr (T == 23)
        scale *= int8_t(meta[2 + sc % 8]);
    float4 result;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int q;
        if constexpr (T == 8)
            q = int8_t(bits >> (8 * i));
        else {
            q = (bits >> (4 * i)) & 15;
            if constexpr (T == 2)
                q -= 8;
            else if constexpr (T == 23)
                q = iq_level(q);
            else if constexpr (T == 13)
                q |= ((high >> i) & 1) << 4;
        }
        reinterpret_cast<float *>(&result)[i] = scale * q + offset;
    }
    return result;
}
// A warp quantizes one 32-element activation block. The half2 holds the
// Q8_1 multiplier and scaled sum used by affine K-block weight formats.
struct Activation {
    int words[8];
    __half2 ds;
};
__global__ void quantize_activation(const float *x, Activation *out, int width, int groups, size_t stride,
                                    size_t pitch) {
    int lane = threadIdx.x % 32;
    int block = blockIdx.x * 4 + threadIdx.x / 32;
    if (block >= width / 32)
        return;
    x += blockIdx.z * stride + blockIdx.y * width + block * 32;
    auto &a = out[blockIdx.z * pitch + blockIdx.y * (width / 32) + block];
    float value = x[lane], peak = fabsf(value);
    for (int bit = 16; bit; bit /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, bit));
    float d = peak / 127.f;
    int q = peak ? __float2int_rn(value * (127.f / peak)) : 0;
    reinterpret_cast<int8_t *>(a.words)[lane] = q;
    int sum = q;
    for (int bit = 16; bit; bit /= 2)
        sum += __shfl_down_sync(~0u, sum, bit);
    if (!lane)
        a.ds = __floats2half2_rn(d, d * sum);
}
struct ExpertJob {
    int count;
    int slots[16];
};
// First occurrence owns each expert. Other occurrences contribute input and
// output coordinates to that job, without any host readback of the route.
__global__ void expert_jobs(const int *ids, int groups, int count, size_t stride, ExpertJob *jobs) {
    int job = blockIdx.x, expert = ids[job / groups * stride + job % groups];
    __shared__ int by_token[16];
    for (int t = threadIdx.x / 32; t < count; t += 4) {
        int found = -1;
        for (int g = threadIdx.x % 32; g < groups; g += 32)
            if (ids[t * stride + g] == expert)
                found = g;
        for (int bit = 16; bit; bit /= 2)
            found = max(found, __shfl_down_sync(~0u, found, bit));
        if (threadIdx.x % 32 == 0)
            by_token[t] = found;
    }
    __syncthreads();
    if (!threadIdx.x) {
        auto &j = jobs[job];
        int n = 0;
        for (int t = 0; t < count; t++)
            if (by_token[t] >= 0) {
                int slot = t * groups + by_token[t];
                if (slot < job) {
                    j.count = 0;
                    return;
                }
                j.slots[n++] = slot;
            }
        j.count = n;
    }
}
// One warp multiplies sixteen weight rows by eight activation columns.
// Each 32-coefficient block has its own weight and activation multipliers.
__device__ unsigned expand_weights(unsigned nib, int high, int type) {
    unsigned separated = __byte_perm(nib, nib >> 4, 0x5140) & 0x0f0f0f0fu;
    if (type == 2)
        return __vsub4(separated, 0x08080808u);
    if (type == 23) {
        unsigned lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, nib);
        unsigned hi = __byte_perm(0x26190d01u, 0x71594535u, nib);
        unsigned mask = ((separated >> 3) & 0x01010101u) * 255u;
        return (lo & ~mask) | (hi & mask);
    }
    if (type == 13)
        separated |= ((unsigned(high & 15) * 0x00204081u) & 0x01010101u) << 4;
    return separated;
}
template <int T> __device__ unsigned signed_weights(Matrix m, size_t row, int col) {
    size_t i = quartet(m, row, col);
    if constexpr (T == 8)
        return reinterpret_cast<const unsigned *>(m.data)[i];
    unsigned v = reinterpret_cast<const unsigned short *>(m.data)[i];
    int high = T == 13 ? (m.high[i / 2] >> (4 * (i % 2))) : 0;
    return expand_weights(v, high, T);
}
template <int T> __device__ float2 weight_scale(Matrix m, size_t row, int col) {
    size_t sc = row * (m.cols / 32) + col / 32;
    auto meta = m.scales + ((T == 8 || T == 2) ? sc * 2 : sc / 8 * (T == 23 ? 10 : 20));
    float scale = __half2float(*reinterpret_cast<const __half *>(meta)), offset = 0;
    if constexpr (T == 23)
        scale *= int8_t(meta[2 + sc % 8]);
    if constexpr (T == 12 || T == 13) {
        scale *= meta[4 + sc % 8];
        offset = -__half2float(*reinterpret_cast<const __half *>(meta + 2)) * meta[12 + sc % 8];
    }
    return {scale, offset};
}
template <int T, int B, int Group>
__device__ void gate_pair_rows(Matrix gate, Matrix up, const Activation *act, float *out, int width,
                               int groups, bool merged, int expert, int n, size_t stride, size_t pitch,
                               const int *slots, int group, float *partial) {
    constexpr int rows = 64 / Group;
    int half = threadIdx.x / 64, local = threadIdx.x % 64 / Group, r = blockIdx.x * rows + local,
        lane = threadIdx.x % Group;
    Matrix m = half ? up : gate;
    size_t row = size_t(expert) * m.rows + r + int(half && merged) * width;
    int samples[B], outs[B];
#pragma unroll
    for (int b = 0; b < B; b++) {
        int slot = slots && b < n ? slots[b] : b * groups + group;
        samples[b] = slot / groups * int(pitch);
        outs[b] = slot / groups * int(stride) + slot % groups * width;
    }
    float sums[B] = {};
    for (int col = lane * 32; col < m.cols; col += Group * 32) {
        auto ix = quartet(m, row, col);
        auto ptr = reinterpret_cast<const uint4 *>(m.data + (T == 8 ? 4 : 2) * ix);
        uint4 bits = ptr[0], upper;
        if constexpr (T == 8)
            upper = ptr[1];
        int high = T == 13 ? reinterpret_cast<const int *>(m.high)[ix / 8] : 0;
        int values[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (T == 8)
                values[j] =
                    j < 4 ? reinterpret_cast<int *>(&bits)[j] : reinterpret_cast<int *>(&upper)[j - 4];
            else
                values[j] = expand_weights(reinterpret_cast<unsigned *>(&bits)[j / 2] >> (16 * (j % 2)),
                                           high >> (4 * j), T);
        }
        auto scale = weight_scale<T>(m, row, col);
#pragma unroll
        for (int b = 0; b < B; b++)
            if (b < n) {
                auto &x = act[samples[b] + col / 32];
                int dot = 0;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    dot = __dp4a(values[j], x.words[j], dot);
                auto ds = __half22float2(x.ds);
                sums[b] = fmaf(dot, ds.x * scale.x, sums[b]);
                if constexpr (T == 12 || T == 13)
                    sums[b] = fmaf(scale.y, ds.y, sums[b]);
            }
    }
#pragma unroll
    for (int b = 0; b < B; b++)
        if (b < n) {
            float v = sums[b];
            for (int bit = Group / 2; bit; bit /= 2)
                v += __shfl_down_sync(~0u, v, bit, Group);
            if (!lane && !half)
                partial[local * B + b] = silu(v);
            sums[b] = v;
        }
    __syncthreads();
    if (half && !lane) {
#pragma unroll
        for (int b = 0; b < B; b++)
            if (b < n)
                out[outs[b] + r] = partial[local * B + b] * sums[b];
    }
}
template <int T, int Group>
__global__ void gate_pair(Matrix gate, Matrix up, const Activation *act, const int *ids, float *out,
                          int width, int groups, bool merged, int count, size_t stride, size_t pitch,
                          const ExpertJob *jobs) {
    __shared__ float partial[16 * (64 / Group)];
    int job = blockIdx.y;
    int n = (ids && count > 1) ? jobs[job].count : count;
    if (!n)
        return;
    int ex = ids ? ids[job / groups * stride + job % groups] : 0;
    auto slots = ids && count > 1 ? jobs[job].slots : nullptr;
#define ROWS(B)                                                                                              \
    gate_pair_rows<T, B, Group>(gate, up, act, out, width, groups, merged, ex, n, stride, pitch, slots,      \
                                job % groups, partial)
    if (n == 1) {
        ROWS(1);
    } else if (n <= 2) {
        ROWS(2);
    } else if (n <= 4) {
        ROWS(4);
    } else if (n <= 8) {
        ROWS(8);
    } else {
        ROWS(16);
    }
#undef ROWS
}
template <int T, int Tiles>
__global__ void matrix_batch(Matrix m, const Activation *act, float *out, int groups, bool grouped,
                             size_t stride, size_t pitch, int count) {
    int lane = threadIdx.x % 32, g = lane / 4, quad = lane % 4;
    int row = blockIdx.x * 16 + g, warp = threadIdx.x / 32;
    int id = blockIdx.y;
    float accum[Tiles][4] = {};
    for (int col = warp * 32; col < m.cols; col += 128) {
        unsigned a[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            a[j] = signed_weights<T>(m, row + (j % 2) * 8, col + quad * 4 + (j / 2) * 16);
        auto lo = weight_scale<T>(m, row, col), hi = weight_scale<T>(m, row + 8, col);
#pragma unroll
        for (int t = 0; t < Tiles; t++) {
            int sample = t * 8 + g;
            unsigned b0 = 0, b1 = 0;
            float2 ds = {0, 0};
            if (sample < count) {
                auto &x = act[sample * pitch + (grouped ? id * m.cols / 32 : 0) + col / 32];
                b0 = x.words[quad];
                b1 = x.words[quad + 4];
                ds = __half22float2(x.ds);
            }
            int c[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{0,0,0,0};"
                : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int src = (quad * 2 + j % 2) * 4;
                auto w = j < 2 ? lo : hi;
                accum[t][j] = fmaf(c[j], w.x * __shfl_sync(~0u, ds.x, src), accum[t][j]);
                if constexpr (T == 12 || T == 13)
                    accum[t][j] = fmaf(w.y, __shfl_sync(~0u, ds.y, src), accum[t][j]);
            }
        }
    }
    __shared__ float parts[4][32][Tiles][4];
#pragma unroll
    for (int t = 0; t < Tiles; t++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            parts[warp][lane][t][j] = accum[t][j];
    __syncthreads();
    if (!warp)
        for (int t = 0; t < Tiles; t++)
            for (int j = 0; j < 4; j++) {
                int sample = t * 8 + quad * 2 + j % 2;
                if (sample < count) {
                    float sum = (parts[0][lane][t][j] + parts[1][lane][t][j]) +
                                (parts[2][lane][t][j] + parts[3][lane][t][j]);
                    out[sample * stride + id * m.rows + row + (j / 2) * 8] = sum;
                }
            }
}
template <int T, int Batch, int Group>
__global__ void integer_projection(Matrix m, const Activation *act, float *out, int groups, const int *ids,
                                   bool grouped, size_t stride, size_t pitch, int count,
                                   const ExpertJob *jobs) {
    int r = blockIdx.x * (blockDim.x / Group) + threadIdx.x / Group, lane = threadIdx.x % Group,
        job = blockIdx.y;
    if (r >= m.rows)
        return;
    if (ids && count > 1 && jobs[job].count == 0)
        return;
    int expert = ids ? ids[(job / groups) * stride + job % groups] : 0;
    size_t row = size_t(expert) * m.rows + r;
    int n = ids && count > 1 ? jobs[job].count : count;
    float sums[Batch] = {};
    int offsets[Batch];
#pragma unroll
    for (int b = 0; b < Batch; b++) {
        int slot = ids && count > 1 && b < n ? jobs[job].slots[b] : b * groups + job;
        offsets[b] = (ids ? slot / groups : b) * int(pitch) +
                     (grouped ? (ids ? slot % groups : job) * (m.cols / 32) : 0);
    }
    constexpr int width = T == 8 ? 16 : 32;
    constexpr int per_tile = 128 / width;
    for (int col = lane / per_tile * 128 + (lane % per_tile) * width; col < m.cols; col += Group * width) {
        size_t ix = quartet(m, row, col);
        uint4 bits = reinterpret_cast<const uint4 *>(m.data)[ix / (width / 4)];
        uint32_t high = 0;
        if constexpr (T == 13)
            high = reinterpret_cast<const uint32_t *>(m.high)[ix / 8];
        size_t sc = row * (m.cols / 32) + col / 32;
        auto meta = m.scales + ((T == 8 || T == 2) ? sc * 2 : sc / 8 * (T == 23 ? 10 : 20));
        float scale = half_value(word(meta, 0)), offset = 0;
        if constexpr (T == 23)
            scale *= int8_t(meta[2 + sc % 8]);
        if constexpr (T == 12 || T == 13) {
            scale *= meta[4 + sc % 8];
            offset = -half_value(word(meta, 2)) * meta[12 + sc % 8];
        }
        int values[width / 4];
#pragma unroll
        for (int u = 0; u < width / 4; u++) {
            uint32_t v = reinterpret_cast<uint32_t *>(&bits)[T == 8 ? u : u / 2];
            if constexpr (T != 8) {
                v >>= 16 * (u % 2);
                v = expand_weights(v, high >> (u * 4), T);
            }
            values[u] = v;
        }
#pragma unroll
        for (int b = 0; b < Batch; b++)
            if (b < n) {
                auto &x = act[offsets[b] + col / 32];
                int dot = 0;
#pragma unroll
                for (int u = 0; u < width / 4; u++)
                    dot = __dp4a(values[u], x.words[(col % 32) / 4 + u], dot);
                float2 ds = __half22float2(x.ds);
                sums[b] = fmaf(dot, scale * ds.x, sums[b]);
                if constexpr (T == 12 || T == 13)
                    sums[b] = fmaf(offset, ds.y, sums[b]);
            }
    }
#pragma unroll
    for (int b = 0; b < Batch; b++)
        if (b < n) {
            float v = sums[b];
            for (int bit = min(Group, 32) / 2; bit; bit /= 2)
                v += __shfl_down_sync(__activemask(), v, bit, min(Group, 32));
            if constexpr (Group > 32) {
                __shared__ float partial[Group / 32];
                if (!(lane % 32))
                    partial[lane / 32] = v;
                __syncthreads();
                if (!lane)
                    for (int w = 1; w < Group / 32; w++)
                        v += partial[w];
                __syncthreads();
            }
            if (!lane) {
                int slot = ids && count > 1 ? jobs[job].slots[b] : b * groups + job;
                out[(slot / groups) * stride + slot % groups * m.rows + r] = v;
            }
        }
}
template <int T, int Batch>
__global__ void packed_mv(Matrix m, const float *input, float *output, const int *ids, bool grouped,
                          int count, size_t stride) {
    int lane = threadIdx.x % 32, r = blockIdx.x * 8 + threadIdx.x / 32, g = blockIdx.y;
    if (r >= m.rows)
        return;
    size_t sample = blockIdx.z * stride, row = size_t(ids ? ids[sample + g] : 0) * m.rows + r;
    input += sample + (grouped ? g * m.cols : 0);
    output += sample + g * m.rows;
    float accum[Batch] = {};
    for (int col = lane * 4; col < m.cols; col += 128) {
        auto w = coefficients<T>(m, row, col);
#pragma unroll
        for (int t = 0; t < Batch; t++)
            if (t < count) {
                const float *x = input + t * stride + col;
                // Activations can begin at a split projection's unaligned tail.
                accum[t] = fmaf(w.x, x[0], accum[t]);
                accum[t] = fmaf(w.y, x[1], accum[t]);
                accum[t] = fmaf(w.z, x[2], accum[t]);
                accum[t] = fmaf(w.w, x[3], accum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < Batch; t++)
        if (t < count) {
            float v = accum[t];
            for (int s = 16; s; s /= 2)
                v += __shfl_down_sync(0xffffffff, v, s);
            if (!lane)
                output[t * stride + r] = v;
        }
}
template <int Type>
__global__ void expert_inner(Matrix gate, Matrix up, const float *x, const int *ids, float *y, int width,
                             bool merged, size_t stride) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, g = blockIdx.y;
    if (row >= width)
        return;
    size_t sample = blockIdx.z * stride;
    int expert = ids ? ids[sample + g] : 0;
    size_t gr = size_t(expert) * gate.rows + row, ur = size_t(expert) * up.rows + row + (merged ? width : 0);
    float a = 0, b = 0;
    for (int j = lane * 4; j < gate.cols; j += 128) {
        auto ga = coefficients<Type>(gate, gr, j), ub = coefficients<Type>(up, ur, j);
        auto in = x + sample + j;
        a = fmaf(ga.x, in[0], a);
        a = fmaf(ga.y, in[1], a);
        a = fmaf(ga.z, in[2], a);
        a = fmaf(ga.w, in[3], a);
        b = fmaf(ub.x, in[0], b);
        b = fmaf(ub.y, in[1], b);
        b = fmaf(ub.z, in[2], b);
        b = fmaf(ub.w, in[3], b);
    }
    for (int n = 16; n; n /= 2) {
        a += __shfl_down_sync(0xffffffff, a, n);
        b += __shfl_down_sync(0xffffffff, b, n);
    }
    if (!lane)
        y[sample + g * width + row] = silu(a) * b;
}
template <unsigned Type, int Batch>
__global__ void matvec(Matrix m, const float *x, float *out, const int *ids, bool grouped, int count,
                       size_t stride) {
    constexpr int width = Type == 2 || Type == 3 || Type == 6 || Type == 8 ? 32
                          : Type >= 12 && Type <= 23                       ? 256
                                                                           : 1;
    int lane = threadIdx.x % 32, r = blockIdx.x * 8 + threadIdx.x / 32, g = blockIdx.y;
    if (r >= m.rows)
        return;
    size_t sample = blockIdx.z * stride;
    size_t row = size_t(ids ? ids[sample + g] : 0) * m.rows + r;
    x += sample + (grouped ? g * m.cols : 0);
    out += sample + g * m.rows;
    float sums[Batch] = {};
    for (int k = 0; k < m.cols; k += max(32, width)) {
#pragma unroll
        for (int j = 0; j < max(32, width); j += 32) {
            int col = k + j + lane;
            if (width == 1 && col >= m.cols)
                continue;
            float w;
            if constexpr (Type == 0)
                w = ((const float *)m.data)[row * m.cols + col];
            else if constexpr (Type == 1)
                w = half_value(((const uint16_t *)m.data)[row * m.cols + col]);
            else if constexpr (Type == 30)
                w = float_bits(unsigned(((const uint16_t *)m.data)[row * m.cols + col]) << 16);
            else
                w = decode(Type, start(m, row, col / width), col % width);
#pragma unroll
            for (int t = 0; t < Batch; t++)
                if (t < count)
                    sums[t] = fmaf(w, x[t * stride + col], sums[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < Batch; t++)
        if (t < count) {
            float sum = sums[t];
            for (int offset = 16; offset; offset /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (!lane)
                out[t * stride + r] = sum;
        }
}
__global__ void emb(Matrix m, const int *id, float *o, int n, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    o += sample;
    id += blockIdx.z;
    int i = tid();
    if (i >= n)
        return;
    int j = i % m.cols;
    if (m.scales) {
        float4 w;
        if (m.type == 8)
            w = coefficients<8>(m, *id, j & ~3);
        else if (m.type == 12)
            w = coefficients<12>(m, *id, j & ~3);
        else if (m.type == 13)
            w = coefficients<13>(m, *id, j & ~3);
        else
            w = coefficients<23>(m, *id, j & ~3);
        o[i] = reinterpret_cast<float *>(&w)[j % 4];
        return;
    }
    o[i] = decode(m.type, start(m, *id, j / m.block), j % m.block);
}
__device__ float reduce(float v) {
    __shared__ float tmp[128];
    tmp[threadIdx.x] = v;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (threadIdx.x < s)
            tmp[threadIdx.x] += tmp[threadIdx.x + s];
        __syncthreads();
    }
    float total = tmp[0];
    __syncthreads();
    return total;
}
__global__ void rms(const float *x, const float *w, float *y, int d, float eps, bool shared,
                    size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    y += sample;
    int g = blockIdx.x;
    x += g * d;
    y += g * d;
    w += shared ? 0 : g * d;
    float ss = 0;
    for (int i = threadIdx.x; i < d; i += 128)
        ss += x[i] * x[i];
    float scale = rsqrtf(reduce(ss) / d + eps);
    for (int i = threadIdx.x; i < d; i += 128)
        y[i] = x[i] * scale * w[i];
}
__global__ void low(float *x, int n, int hc, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    int i = tid();
    if (i < n)
        x[i] = silu(x[i] / hc);
}
__global__ void collapse(const float *x, const float *z, float *out, int d, int h, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    z += sample;
    out += sample;
    int i = tid();
    if (i >= d)
        return;
    float a = 0;
    for (int s = 0; s < h; s++)
        a += x[s * d + i] * sig(z[s * d + i]);
    out[i] = a / h;
}
__global__ void scatter(float *x, const float *y, const float *g, int d, int h, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    y += sample;
    g += sample;
    int i = tid();
    if (i < h * d)
        x[i] += 2 * sig(g[i / d] / h) * y[i % d];
}
__global__ void top(const float *x, int e, int k, int *ids, float *p, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    ids += sample;
    p += sample;
    // Stable tie break on expert id. One CTA sorts the 256 router logits.
    __shared__ float scores[256];
    __shared__ int indices[256];
    int i = threadIdx.x;
    scores[i] = i < e ? x[i] : -INFINITY;
    indices[i] = i;
    __syncthreads();
    for (int n = 2; n <= 256; n *= 2)
        for (int s = n / 2; s; s /= 2) {
            int j = i ^ s;
            if (i < j) {
                bool after = scores[i] < scores[j] || (scores[i] == scores[j] && indices[i] > indices[j]);
                if (after == ((i & n) == 0)) {
                    float f = scores[i];
                    scores[i] = scores[j];
                    scores[j] = f;
                    int a = indices[i];
                    indices[i] = indices[j];
                    indices[j] = a;
                }
            }
            __syncthreads();
        }
    if (i < k) {
        // Cumulative boundaries on a binary32-exact grid conserve router mass,
        // including when independently rounded 1/k values would not sum to one.
        float denom = 0, before = 0, through = 0;
        for (int j = 0; j < k; j++) {
            float previous = denom;
            denom += expf(scores[j] - scores[0]);
            if (j == i) {
                before = previous;
                through = denom;
            }
        }
        ids[i] = indices[i];
        int lo = __float2int_rn((before / denom) * 0x1p24f);
        int hi = __float2int_rn((through / denom) * 0x1p24f);
        p[i] = (hi - lo) * 0x1p-24f;
    }
}
__global__ void glu(const float *g, const float *u, float *out, int d, int n, int stride,
                    size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    g += sample;
    u += sample;
    out += sample;
    int i = tid();
    if (i < n) {
        int j = i / d * stride + i % d;
        out[i] = silu(g[j]) * u[j];
    }
}
__global__ void weighted(float *y, const float *ex, const float *p, const float *sh, const float *sg, int d,
                         int k, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    y += sample;
    ex += sample;
    p += sample;
    sh += sample;
    sg += sample;
    int i = tid();
    if (i >= d)
        return;
    float a = sh[i] * sig(*sg);
    for (int j = 0; j < k; j++)
        a += ex[j * d + i] * p[j];
    y[i] = a;
}
__global__ void convolution(const float *x, const float *w, float *hist, float *y, int d, int k, int dil,
                            const int *pos, int count, size_t stride, float *trail) {
    int i = tid();
    if (i >= d)
        return;
    for (int token = 0; token < count; ++token) {
        size_t t = pos[token], h = conv_history(k, dil);
        float v = x[i] * w[i * k + k - 1];
        for (int j = 0; j < k - 1; ++j) {
            size_t lag = conv_history(k - j, dil);
            if (lag <= t)
                v += hist[((t - lag) % h) * d + i] * w[i * k + j];
        }
        if (h)
            hist[(t % h) * d + i] = x[i];
        y[i] = silu(v);
        if (trail && token + 1 < count)
            for (size_t j = 0; j < h; ++j)
                trail[(size_t(token) * h + j) * d + i] = hist[j * d + i];
        x += stride;
        y += stride;
    }
}
template <int Max>
__global__ void recurrence(const float *qkv, const float *ba, const float *a, const float *dt,
                           const float *alpha, float *state, float *out, int d, int kh, int vh, float eps,
                           int count, size_t stride, float *initial, bool replay) {
    int h = blockIdx.y, i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= d)
        return;
    size_t row = (size_t(h) * d + i) * d;
    float bank[Max / 32];
#pragma unroll
    for (int u = 0; u < Max / 32; u++) {
        int j = lane + 32 * u;
        if (j < d) {
            bank[u] = (replay ? initial : state)[row + j];
            if (initial && !replay)
                initial[row + j] = bank[u];
        }
    }
    for (int token = 0; token < count; ++token) {
        auto q = qkv + (h % kh) * d, k = q + kh * d, v = qkv + 2 * kh * d + h * d;
        float qs = 0, ks = 0;
        for (int j = lane; j < d; j += 32) {
            qs += q[j] * q[j];
            ks += k[j] * k[j];
        }
        for (int n = 16; n; n /= 2) {
            qs += __shfl_xor_sync(0xffffffff, qs, n);
            ks += __shfl_xor_sync(0xffffffff, ks, n);
        }
        float kn = rsqrtf(ks + eps), qn = rsqrtf(qs + eps) * rsqrtf(float(d));
        float al = alpha[h] + dt[h], decay = expf(a[h] * (fmaxf(al, 0.f) + log1pf(expf(-fabsf(al)))));

        // Preserve strictly positive decay when the binary32 exponential underflows.
        decay = fmaxf(decay, 0x1p-149f);
        float pred = 0;
#pragma unroll
        for (int u = 0; u < Max / 32; u++)
            if (lane + 32 * u < d)
                pred += bank[u] * k[lane + 32 * u];
        for (int n = 16; n; n /= 2)
            pred += __shfl_xor_sync(0xffffffff, pred, n);
        float correction = (v[i] - decay * pred * kn) * sig(ba[h]), res = 0;
#pragma unroll
        for (int u = 0; u < Max / 32; u++) {
            int j = lane + 32 * u;
            if (j < d) {
                bank[u] = bank[u] * decay + correction * k[j] * kn;
                res += bank[u] * q[j];
            }
        }
        for (int n = 16; n; n /= 2)
            res += __shfl_down_sync(0xffffffff, res, n);
        if (!lane && !replay)
            out[h * d + i] = res * qn;
        qkv += stride;
        ba += stride;
        alpha += stride;
        if (!replay)
            out += stride;
    }
#pragma unroll
    for (int u = 0; u < Max / 32; u++)
        if (lane + 32 * u < d)
            state[row + lane + 32 * u] = bank[u];
}
__global__ void product(float *x, const float *g, int n, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    g += sample;
    int i = tid();
    if (i < n)
        x[i] *= sig(g[i]);
}
__global__ void pg(const float *key, const float *query, const float *v, float *out, int d,
                   size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    key += sample;
    query += sample;
    v += sample;
    out += sample;
    int s = blockIdx.x;
    float a = 0;
    for (int j = threadIdx.x; j < d; j += 128)
        a += key[s * d + j] * query[s * d + j];
    a = reduce(a) * rsqrtf(float(d));
    a = sig(a == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(a), 1.e-6f)), a));
    for (int j = threadIdx.x; j < d; j += 128)
        out[s * d + j] = a * v[j];
}
__global__ void pa(float *x, const float *g, const float *c, int n, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    g += sample;
    c += sample;
    int i = tid();
    if (i < n)
        x[i] += g[i] + c[i];
}
__global__ void pair_emb(const float *e, const float *h, float *y, int d, int n, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    e += sample;
    h += sample;
    y += sample;
    int i = tid();
    if (i < n) {
        int s = i / (2 * d), j = i % (2 * d);
        y[i] = j < d ? e[j] : h[s * d + j - d];
    }
}
__global__ void axpy(float *x, const float *y, float scale, int n, size_t batch_stride) {
    size_t sample = blockIdx.z * batch_stride;
    x += sample;
    y += sample;
    int i = tid();
    if (i < n)
        x[i] += scale * y[i];
}
} // namespace
Matrix upload(const Tensor &t, std::vector<std::unique_ptr<Device>> &allocations) {
    require(!t.dims.empty() && t.dims.size() <= 3, "invalid matrix rank");
    auto f = format(t.type);
    int r = t.dims.size() > 1 ? t.dims[1] : 1, e = t.dims.size() > 2 ? t.dims[2] : 1;
    int tile = r % 8 == 0 && t.dims.size() > 1 && f.block > 1 ? 8 : 1;
    if ((tile == 8 || (r >= 8 && e == 1)) && t.dims[0] % 128 == 0 &&
        (t.type == 8 || t.type == 12 || t.type == 13 || t.type == 23)) {
        auto alloc = [&](size_t n) { return allocations.emplace_back(std::make_unique<Device>(n))->p; };
        size_t elements = t.dims[0] * ((t.rows() + 7) / 8 * 8), rb = row_bytes(t.type, t.dims[0]);
        Matrix m{(uint8_t *)alloc(t.type == 8 ? elements : elements / 2),
                 int(t.dims[0]),
                 r,
                 e,
                 int(t.type),
                 int(f.bytes),
                 int(f.block),
                 8,
                 (uint8_t *)alloc(elements / f.block *
                                  (t.type == 8    ? 2
                                   : t.type == 23 ? 10
                                                  : 20)),
                 t.type == 13 ? (uint8_t *)alloc(elements / 8) : nullptr};
        size_t batch = std::min<size_t>(t.rows(), std::max(size_t(1), (8ul << 20) / (rb * 8)) * 8);
        Device temp(batch * rb);
        for (size_t row = 0; row < t.rows(); row += batch) {
            size_t n = std::min(batch, t.rows() - row);
            check(cudaMemcpy(temp.p, t.data.data() + row * rb, n * rb, cudaMemcpyHostToDevice));
            repack_quads<<<512, 256>>>(m, (const uint8_t *)temp.p, row, n);
        }
        check(cudaDeviceSynchronize());
        return m;
    }
    auto &dst = allocations.emplace_back(std::make_unique<Device>(t.data.size()));
    if (tile == 1)
        check(cudaMemcpy(dst->p, t.data.data(), t.data.size(), cudaMemcpyHostToDevice));
    else {
        // One tile-aligned staging segment bounds the transient device allocation.
        size_t rb = row_bytes(t.type, t.dims[0]), stride = rb * tile;
        size_t batch = std::min(t.data.size(), std::max(size_t(1), (8ul << 20) / stride) * stride);
        Device tmp(batch);
        for (size_t at = 0; at < t.data.size(); at += batch) {
            size_t n = std::min(batch, t.data.size() - at);
            check(cudaMemcpy(tmp.p, t.data.data() + at, n, cudaMemcpyHostToDevice));
            tile_bytes<<<512, 256>>>((uint8_t *)tmp.p, (uint8_t *)dst->p + at, rb, tile, f.bytes, n);
        }
        check(cudaDeviceSynchronize());
    }
    return {(uint8_t *)dst->p, int(t.dims[0]), r, e, int(t.type), int(f.bytes), int(f.block), tile};
}
void project(Stream s, Matrix m, const float *x, float *y, int g, const int *ids, bool grouped, bool reuse) {
    dim3 blocks((m.rows + 7) / 8, g, ids || s.count > 16 ? s.count : 1);
    if (m.scales && s.quant) {
        int input_groups = grouped ? g : 1;
        require(size_t(m.cols / 32) * input_groups <= s.quant_pitch, "activation block workspace exceeded");
        auto q = static_cast<Activation *>(s.quant);
        auto jobs = static_cast<ExpertJob *>(s.expert_jobs);
        if (!reuse)
            quantize_activation<<<dim3((m.cols + 127) / 128, input_groups, s.count), 128, 0, s.handle>>>(
                x, q, m.cols, input_groups, s.stride, s.quant_pitch);
        if (!reuse && !s.routes_ready && ids && s.count > 1)
            expert_jobs<<<g * s.count, 128, 0, s.handle>>>(ids, g, s.count, s.stride, jobs);
        auto dispatch = [&]<int T>() {
            if (!ids && m.rows % 16 == 0 && m.rows >= 1024) {
                dim3 work(m.rows / 16, g);
                if (s.count <= 8)
                    matrix_batch<T, 1>
                        <<<work, 128, 0, s.handle>>>(m, q, y, g, grouped, s.stride, s.quant_pitch, s.count);
                else
                    matrix_batch<T, 2>
                        <<<work, 128, 0, s.handle>>>(m, q, y, g, grouped, s.stride, s.quant_pitch, s.count);
                return;
            }
            auto launch = [&]<int B, int Group>() {
                constexpr int threads = Group > 32 ? Group : 128;
                int rows = threads / Group;
                dim3 work((m.rows + rows - 1) / rows, ids ? g * s.count : g);
                integer_projection<T, B, Group><<<work, threads, 0, s.handle>>>(
                    m, q, y, g, ids, grouped, s.stride, s.quant_pitch, s.count, jobs);
            };
            auto batch = [&]<int B>() {
                if (m.cols >= 2048 && m.rows * g <= 2048 && !ids)
                    launch.template operator()<B, 128>();
                else if (m.cols <= 512)
                    launch.template operator()<B, 8>();
                else
                    launch.template operator()<B, 32>();
            };
            if (s.count == 1)
                batch.template operator()<1>();
            else if (s.count <= 8)
                batch.template operator()<8>();
            else
                batch.template operator()<16>();
        };
        switch (m.type) {
        case 2:
            dispatch.template operator()<2>();
            break;
        case 8:
            dispatch.template operator()<8>();
            break;
        case 12:
            dispatch.template operator()<12>();
            break;
        case 13:
            dispatch.template operator()<13>();
            break;
        case 23:
            dispatch.template operator()<23>();
            break;
        }
        return;
    }
    if (m.scales) {
#define PACKED_CASE(T)                                                                                       \
    case T:                                                                                                  \
        if (s.count == 1 || ids || s.count > 16)                                                             \
            packed_mv<T, 1><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, 1, s.stride);               \
        else                                                                                                 \
            packed_mv<T, 16><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, s.count, s.stride);        \
        break
        switch (m.type) {
            PACKED_CASE(2);
            PACKED_CASE(8);
            PACKED_CASE(12);
            PACKED_CASE(13);
            PACKED_CASE(23);
        }
#undef PACKED_CASE
        return;
    }
#define PROJECT_CASE(T)                                                                                      \
    case T:                                                                                                  \
        if (s.count == 1 || ids || s.count > 16)                                                             \
            matvec<T, 1><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, 1, s.stride);                  \
        else                                                                                                 \
            matvec<T, 16><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, s.count, s.stride);           \
        break
    switch (m.type) {
        PROJECT_CASE(0);
        PROJECT_CASE(1);
        PROJECT_CASE(2);
        PROJECT_CASE(3);
        PROJECT_CASE(6);
        PROJECT_CASE(8);
        PROJECT_CASE(12);
        PROJECT_CASE(13);
        PROJECT_CASE(14);
        PROJECT_CASE(16);
        PROJECT_CASE(17);
        PROJECT_CASE(21);
        PROJECT_CASE(23);
        PROJECT_CASE(24);
        PROJECT_CASE(26);
        PROJECT_CASE(30);
    }
#undef PROJECT_CASE
}
// Resolve ties by vocabulary ID, including shortlist permutations.
template <bool Final>
__global__ void maximum_id(const float *x, int n, size_t stride, int *tiles, int *result, const int *map) {
    int t = blockIdx.z;
    x += t * stride;
    int nt = (n + 1023) / 1024;
    int id = -1;
    float peak = -INFINITY;
    for (int i = (Final ? 0 : blockIdx.x * 1024) + threadIdx.x;
         i < (Final ? nt : min(n, int((blockIdx.x + 1) * 1024))); i += blockDim.x) {
        int j = Final ? tiles[t * nt + i] : i;
        if (j < 0)
            continue;
        if (id < 0 || x[j] > peak || (x[j] == peak && (map ? map[j] < map[id] : j < id))) {
            peak = x[j];
            id = j;
        }
    }
    __shared__ int candidates[128];
    candidates[threadIdx.x] = id;
    __syncthreads();
    for (int span = 64; span; span /= 2) {
        if (threadIdx.x < span) {
            int b = candidates[threadIdx.x + span], a = candidates[threadIdx.x];
            if (b >= 0 && (a < 0 || x[b] > x[a] || (x[b] == x[a] && (map ? map[b] < map[a] : b < a))))
                candidates[threadIdx.x] = b;
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        int best = candidates[0];
        if constexpr (Final)
            result[t] = map ? map[best] : best;
        else
            tiles[t * nt + blockIdx.x] = best;
    }
}
__global__ void fill_logits(float *out, int vocab) {
    if (tid() < vocab)
        out[blockIdx.z * size_t(vocab) + tid()] = -INFINITY;
}
__global__ void restore_ids(const float *logits, const int *map, int n, float *out, int vocab,
                            size_t stride) {
    if (tid() < n)
        out[blockIdx.z * size_t(vocab) + map[tid()]] = logits[blockIdx.z * stride + tid()];
}
void scatter_logits(Stream s, const float *x, const int *map, int n, float *out, int vocab) {
    fill_logits<<<dim3(grid(vocab), 1, s.count), 128, 0, s.handle>>>(out, vocab);
    restore_ids<<<dim3(grid(n), 1, s.count), 128, 0, s.handle>>>(x, map, n, out, vocab, s.stride);
}
void argmax(Stream s, const float *logits, int n, int *scratch, int *out, const int *map) {
    maximum_id<false>
        <<<dim3((n + 1023) / 1024, 1, s.count), 128, 0, s.handle>>>(logits, n, s.stride, scratch, out, map);
    maximum_id<true><<<dim3(1, 1, s.count), 128, 0, s.handle>>>(logits, n, s.stride, scratch, out, map);
}
void embedding(Stream s, Matrix m, const int *id, float *y, int h) {
    emb<<<dim3(grid(m.cols * h), 1, s.count), threads, 0, s.handle>>>(m, id, y, m.cols * h, s.stride);
}
void norm(Stream s, const float *x, const float *w, float *y, int d, int h, float e, bool shared) {
    rms<<<dim3(h, 1, s.count), 128, 0, s.handle>>>(x, w, y, d, e, shared, s.stride);
}
void hc_low(Stream s, float *x, int n, int h) {
    low<<<dim3(grid(n), 1, s.count), threads, 0, s.handle>>>(x, n, h, s.stride);
}
void mix(Stream s, const float *x, const float *z, float *y, int d, int h) {
    collapse<<<dim3(grid(d), 1, s.count), threads, 0, s.handle>>>(x, z, y, d, h, s.stride);
}
void combine(Stream s, float *x, const float *y, const float *g, int d, int h) {
    scatter<<<dim3(grid(d * h), 1, s.count), threads, 0, s.handle>>>(x, y, g, d, h, s.stride);
}
void route(Stream s, const float *x, int e, int k, int *ids, float *p) {
    top<<<dim3(1, 1, s.count), 256, 0, s.handle>>>(x, e, k, ids, p, s.stride);
}
bool grouped_swiglu(Stream s, Matrix gate, Matrix up, const float *x, const int *ids, float *y, int width,
                    int groups, bool merged) {
    if (s.quant && gate.scales && up.scales && gate.type == up.type && width % 4 == 0) {
        auto act = static_cast<Activation *>(s.quant);
        auto jobs = static_cast<ExpertJob *>(s.expert_jobs);
        quantize_activation<<<dim3((gate.cols + 127) / 128, 1, s.count), 128, 0, s.handle>>>(
            x, act, gate.cols, 1, s.stride, s.quant_pitch);
        if (ids && s.count > 1)
            expert_jobs<<<groups * s.count, 128, 0, s.handle>>>(ids, groups, s.count, s.stride, jobs);
        auto launch = [&]<int T>() {
            constexpr int group = 16;
            dim3 work(width / (64 / group), ids ? groups * s.count : groups);
            gate_pair<T, group><<<work, 128, 0, s.handle>>>(gate, up, act, ids, y, width, groups, merged,
                                                            s.count, s.stride, s.quant_pitch, jobs);
        };
        switch (gate.type) {
        case 8:
            launch.template operator()<8>();
            break;
        case 12:
            launch.template operator()<12>();
            break;
        case 13:
            launch.template operator()<13>();
            break;
        case 23:
            launch.template operator()<23>();
            break;
        }
        return true;
    }
    if (s.quant || !gate.scales || !up.scales || gate.type != up.type)
        return false;
    dim3 blocks((width + 7) / 8, groups, s.count);
#define INNER(T)                                                                                             \
    case T:                                                                                                  \
        expert_inner<T><<<blocks, 256, 0, s.handle>>>(gate, up, x, ids, y, width, merged, s.stride);         \
        break
    switch (gate.type) {
        INNER(8);
        INNER(12);
        INNER(13);
        INNER(23);
    default:
        return false;
    }
#undef INNER
    return true;
}
void swiglu(Stream s, const float *g, const float *u, float *y, int d, int k, int stride) {
    glu<<<dim3(grid(d * k), 1, s.count), threads, 0, s.handle>>>(g, u, y, d, d * k, stride, s.stride);
}
void experts_sum(Stream s, float *y, const float *x, const float *p, const float *sh, const float *sg, int d,
                 int k) {
    weighted<<<dim3(grid(d), 1, s.count), threads, 0, s.handle>>>(y, x, p, sh, sg, d, k, s.stride);
}
void conv(Stream s, const float *x, const float *w, float *h, float *y, int d, int k, int dil, const int *pos,
          float *trail) {
    convolution<<<grid(d), threads, 0, s.handle>>>(x, w, h, y, d, k, dil, pos, s.count, s.stride,
                                                   s.verify ? trail : nullptr);
}
__global__ void record_delta_inputs(const float *qkv, const float *b, const float *a, float *saved, int width,
                                    int heads, size_t stride) {
    int j = tid(), t = blockIdx.z, pitch = width + 2 * heads;
    if (j < pitch)
        saved[t * pitch + j] = j < width           ? qkv[t * stride + j]
                               : j < width + heads ? b[t * stride + j - width]
                                                   : a[t * stride + j - width - heads];
}
void delta(Stream s, const float *q, const float *b, const float *a, const float *dt, const float *al,
           float *st, float *y, int d, int k, int h, float eps, DeltaJournal journal, bool replay) {
    if (s.verify && s.count > 1) {
        int width = (2 * k + h) * d;
        record_delta_inputs<<<dim3(grid(width + 2 * h), 1, s.count), 128, 0, s.handle>>>(
            q, b, al, journal.inputs, width, h, s.stride);
    }
    auto launch = [&]<int Max>() {
        recurrence<Max><<<dim3((d + 3) / 4, h), threads, 0, s.handle>>>(
            q, b, a, dt, al, st, y, d, k, h, eps, s.count, s.stride,
            replay || (s.verify && s.count > 1) ? journal.initial : nullptr, replay);
    };
    if (d <= 128)
        launch.template operator()<128>();
    else
        launch.template operator()<512>();
}
void sigmoid_product(Stream s, float *x, const float *z, int n) {
    product<<<dim3(grid(n), 1, s.count), threads, 0, s.handle>>>(x, z, n, s.stride);
}
void ple_gate(Stream s, const float *k, const float *q, const float *v, float *o, int d, int h) {
    pg<<<dim3(h, 1, s.count), 128, 0, s.handle>>>(k, q, v, o, d, s.stride);
}
void ple_add(Stream s, float *x, const float *g, const float *c, int n) {
    pa<<<dim3(grid(n), 1, s.count), threads, 0, s.handle>>>(x, g, c, n, s.stride);
}
void copy_embedding_pair(Stream s, const float *e, const float *h, float *y, int d, int n) {
    pair_emb<<<dim3(grid(d * 2 * n), 1, s.count), threads, 0, s.handle>>>(e, h, y, d, d * 2 * n, s.stride);
}
void add_scaled(Stream s, float *x, const float *y, float a, int n) {
    axpy<<<dim3(grid(n), 1, s.count), threads, 0, s.handle>>>(x, y, a, n, s.stride);
}
} // namespace q4
namespace q4 {
namespace {
// Text positions are identical on all IMRoPE axes, so the interleaved axis
// assignment uses the same angle for each pair as split-half rotary.
__device__ void rotate(float *x, int n, int pos, float base) {
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
        float sn, cs;
        sincosf(pos * powf(base, -2.f * i / n), &sn, &cs);
        float a = x[i], b = x[i + n / 2];
        x[i] = a * cs - b * sn;
        x[i + n / 2] = a * sn + b * cs;
    }
}
__global__ void prep(Attention a, const int *pos, AttInputs in, AttState st, size_t stride) {
    auto raw_input = in.ik;
    size_t off = blockIdx.z * stride;
    in.q += off;
    in.k += off;
    if (in.iq)
        in.iq += off;
    if (in.ik)
        in.ik += off;
    in.v += off;
    int t = pos[blockIdx.z], h = blockIdx.x, d = a.dim;
    float *x;
    const float *scale;
    if (h < a.heads) {
        x = in.q + h * 2 * d;
        scale = in.qn;
    } else if ((h -= a.heads) < a.kv) {
        x = in.k + h * d;
        scale = in.kn;
    } else if ((h -= a.kv) < a.index_heads) {
        d = a.index_dim;
        x = in.iq + h * d;
        scale = in.iqn;
    } else {
        d = a.index_dim;
        auto raw = st.raw + size_t(t) * d;
        for (int j = threadIdx.x; j < d; j += 128)
            raw[j] = in.ik[j];
        __syncthreads();
        if ((t + 1) % a.pool)
            return;
        int first = t + 1 - a.pool;
        x = st.pooled + size_t(first / a.pool) * d;
        for (int j = threadIdx.x; j < d; j += 128) {
            float v = 0;
            for (int p = first; p <= t; p++)
                v += p < pos[0] ? st.raw[size_t(p) * d + j] : raw_input[(p - pos[0]) * stride + j];
            x[j] = v / a.pool;
        }
        t = first;
        scale = in.ikn;
        __syncthreads();
    }
    float sum = 0;
    for (int i = threadIdx.x; i < d; i += 128)
        sum += x[i] * x[i];
    float inv = rsqrtf(reduce(sum) / d + a.eps);
    for (int i = threadIdx.x; i < d; i += 128)
        x[i] *= inv * scale[i];
    __syncthreads();
    rotate(x, a.rot, t, a.base);
    __syncthreads();
    if (blockIdx.x >= a.heads && blockIdx.x < a.heads + a.kv) {
        auto off = kv_offset(t, h, a.kv, 1 + (d + 3) / 4);
        __shared__ float kmax[128], vmax[128];
        float ka = 0, va = 0;
        for (int i = threadIdx.x; i < d; i += 128) {
            ka = fmaxf(ka, fabsf(x[i]));
            va = fmaxf(va, fabsf(in.v[h * d + i]));
        }
        kmax[threadIdx.x] = ka;
        vmax[threadIdx.x] = va;
        __syncthreads();
        for (int b = 64; b; b /= 2) {
            if (threadIdx.x < b) {
                kmax[threadIdx.x] = fmaxf(kmax[threadIdx.x], kmax[threadIdx.x + b]);
                vmax[threadIdx.x] = fmaxf(vmax[threadIdx.x], vmax[threadIdx.x + b]);
            }
            __syncthreads();
        }
        float ks = kmax[0] / 127.f, vs = vmax[0] / 127.f;
        if (!threadIdx.x) {
            st.keys[off] = ks;
            st.values[off] = vs;
        }
        auto key = reinterpret_cast<int8_t *>(st.keys + off + 1),
             value = reinterpret_cast<int8_t *>(st.values + off + 1);
        for (int i = threadIdx.x; i < d; i += 128) {
            key[i] = ks ? __float2int_rn(x[i] / ks) : 0;
            value[i] = vs ? __float2int_rn(in.v[h * d + i] / vs) : 0;
        }
    }
}
__global__ void block_scores(Attention a, const int *pos, const float *q, const float *p, float *scores,
                             size_t stride) {
    pos += blockIdx.z;
    q += blockIdx.z * stride;
    scores += blockIdx.z * stride;

    int b = tid();
    if (b >= (*pos + 1) / a.pool)
        return;
    float score = 0;
    for (int h = 0; h < a.index_heads; h++) {
        float dot = 0;
        for (int j = 0; j < a.index_dim; j++)
            dot += q[h * a.index_dim + j] * p[size_t(b) * a.index_dim + j];
        score += fmaxf(0.f, dot);
    }
    scores[b] = score * rsqrtf(float(a.index_dim));
}
__global__ void select_blocks(Attention a, const int *pos, const float *scores, int *selected,
                              size_t stride) {
    pos += blockIdx.z;
    scores += blockIdx.z * stride;
    selected += blockIdx.z * stride;

    int cells = *pos + 1, blocks = cells / a.pool, k = a.top / a.pool;
    if (blocks <= k) {
        for (int i = threadIdx.x; i < cells; i += 128)
            selected[i] = i;
        return;
    }
    // Nonnegative float scores have the same unsigned and numerical ordering.
    // Find the kth score by radix selection, then compact in position order.
    unsigned cutoff = 0, mask = 0;
    int ties = k;
    for (int bit = 30; bit >= 0; bit--) {
        unsigned one = 1u << bit;
        mask |= one;
        int hits = 0;
        for (int b = threadIdx.x; b < blocks; b += 128)
            hits += (__float_as_uint(scores[b]) & mask) == (cutoff | one);
        hits = int(reduce(float(hits)));
        if (hits >= ties)
            cutoff |= one;
        else
            ties -= hits;
    }
    if (!threadIdx.x) {
        int at = 0;
        for (int b = 0; b < blocks; b++) {
            unsigned value = __float_as_uint(scores[b]);
            if (value > cutoff || (value == cutoff && ties-- > 0))
                for (int j = 0; j < a.pool; j++)
                    selected[at++] = b * a.pool + j;
        }
        for (int i = blocks * a.pool; i < cells; i++)
            selected[at++] = i;
    }
}
__device__ int live_cells(Attention a, int pos) {
    return min((pos + 1) / a.pool, a.top / a.pool) * a.pool + (pos + 1) % a.pool;
}
__global__ void attention_tiles(Attention a, const int *pos, const float *q, AttState st, const int *selected,
                                float *partial, size_t stride) {
    pos += blockIdx.z;
    q += blockIdx.z * stride;
    if (selected)
        selected += blockIdx.z * stride;
    partial += blockIdx.z * stride;

    int first = blockIdx.x * 32, n = min(32, live_cells(a, *pos) - first);
    if (n <= 0)
        return;
    int h = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32, kv = h / (a.heads / a.kv),
        row = 1 + (a.dim + 3) / 4;
    q += h * 2 * a.dim;
    partial += (size_t(h) * gridDim.x + blockIdx.x) * (a.dim + 2);
    __shared__ float weights[32];
    __shared__ size_t offsets[32];
    if (threadIdx.x < n)
        offsets[threadIdx.x] =
            kv_offset(selected ? selected[first + threadIdx.x] : int(first + threadIdx.x), kv, a.kv, row);
    __syncthreads();
    for (int i = warp; i < n; i += 4) {
        auto off = offsets[i];
        auto key = reinterpret_cast<const int8_t *>(st.keys + off + 1);
        float score = 0;
        for (int j = lane; j < a.dim; j += 32)
            score += q[j] * key[j];
        for (int z = 16; z; z /= 2)
            score += __shfl_down_sync(0xffffffff, score, z);
        if (!lane)
            weights[i] = score * st.keys[off] * rsqrtf(float(a.dim));
    }
    __syncthreads();
    if (!warp) {
        float v = lane < n ? weights[lane] : -INFINITY, peak = v;
        for (int z = 16; z; z /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, z));
        float w = expf(v - peak);
        if (lane < n)
            weights[lane] = w * st.values[offsets[lane]];
        for (int z = 16; z; z /= 2)
            w += __shfl_down_sync(0xffffffff, w, z);
        if (!lane) {
            partial[a.dim] = peak;
            partial[a.dim + 1] = w;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < a.dim; j += 128) {
        float sum = 0;
        for (int i = 0; i < n; i++)
            sum += weights[i] * reinterpret_cast<const int8_t *>(st.values + offsets[i] + 1)[j];
        partial[j] = sum;
    }
}
__global__ void attention_merge(Attention a, const int *pos, const float *q, const float *partial, float *out,
                                int max_tiles, size_t stride) {
    pos += blockIdx.z;
    q += blockIdx.z * stride;
    partial += blockIdx.z * stride;
    out += blockIdx.z * stride;

    int h = blockIdx.x, tiles = (live_cells(a, *pos) + 31) / 32;
    partial += size_t(h) * max_tiles * (a.dim + 2);
    float peak = -INFINITY, den = 0;
    for (int i = 0; i < tiles; i++)
        peak = fmaxf(peak, partial[i * (a.dim + 2) + a.dim]);
    for (int i = 0; i < tiles; i++) {
        auto p = partial + i * (a.dim + 2);
        den += expf(p[a.dim] - peak) * p[a.dim + 1];
    }
    for (int j = threadIdx.x; j < a.dim; j += 128) {
        float v = 0;
        for (int i = 0; i < tiles; i++) {
            auto p = partial + i * (a.dim + 2);
            v += p[j] * expf(p[a.dim] - peak);
        }
        out[h * a.dim + j] = v / den * sig(q[(2 * h + 1) * a.dim + j]);
    }
}
__global__ void hot_rows(Matrix m, const uint8_t *host, const uint64_t *ids, float *cache, uint64_t *tags,
                         float *out, int heads, int slots, int count, size_t stride) {
    int t = blockIdx.z, h = blockIdx.x, at = t * heads + h;
    uint64_t row = ids[at];
    int slot = row % slots;
    // Only the last occurrence of a slot can touch its tag and cache line.
    // Earlier collisions read the mapped table independently.
    __shared__ bool owner, hit;
    if (!threadIdx.x) {
        owner = true;
        for (int i = at + 1; i < count * heads; i++)
            if (ids[i] % slots == slot) {
                owner = false;
                break;
            }
        hit = owner && tags[slot] == row;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < m.cols; j += blockDim.x) {
        auto &cell = cache[slot * m.cols + j];
        float value =
            hit ? cell
                : decode(m.type, host + (row * (m.cols / m.block) + j / m.block) * m.bytes, j % m.block);
        if (owner && !hit)
            cell = value;
        out[t * stride + h * m.cols + j] = value;
    }
    __syncthreads();
    if (!threadIdx.x && owner && !hit)
        tags[slot] = row;
}
} // namespace
void attend(Stream s, Attention a, const int *pos, AttInputs in, AttState st, float *scores, int *selected,
            float *partial, float *out) {
    int tiles = (std::min(a.capacity, a.top + a.pool - 1) + 31) / 32;
    prep<<<dim3(a.heads + a.kv + a.index_heads + int(in.ik != nullptr), 1, s.count), 128, 0, s.handle>>>(
        a, pos, in, st, s.stride);
    if (a.index_heads) {
        block_scores<<<dim3(grid(a.capacity / a.pool + 1), 1, s.count), 128, 0, s.handle>>>(
            a, pos, in.iq, st.pooled, scores, s.stride);
        select_blocks<<<dim3(1, 1, s.count), 128, 0, s.handle>>>(a, pos, scores, selected, s.stride);
    } else
        selected = nullptr;
    attention_tiles<<<dim3(tiles, a.heads, s.count), 128, 0, s.handle>>>(a, pos, in.q, st, selected, partial,
                                                                         s.stride);
    attention_merge<<<dim3(a.heads, 1, s.count), 128, 0, s.handle>>>(a, pos, in.q, partial, out, tiles,
                                                                     s.stride);
}
void gather_ple(Stream s, Matrix m, const uint8_t *host, const uint64_t *ids, float *cache, uint64_t *tags,
                float *out, int heads, int slots) {
    hot_rows<<<dim3(heads, 1, s.count), 128, 0, s.handle>>>(m, host, ids, cache, tags, out, heads, slots,
                                                            s.count, s.stride);
}
} // namespace q4

namespace q4 {
namespace {
__global__ void feature_mean(const float *wide, float *y, int d, int streams, size_t stride) {
    int j = tid();
    if (j >= d)
        return;
    wide += blockIdx.z * stride;
    float v = 0;
    for (int h = 0; h < streams; h++)
        v += wide[h * d + j];
    y[blockIdx.z * stride + j] = v / streams;
}
__global__ void draft_conv(const float *x, const float *coeff, const float *base, float *out, int d,
                           int group, int taps, int side, size_t stride) {
    int j = tid(), t = blockIdx.z;
    if (j >= d)
        return;
    float v = 0;
    for (int k = 0; k < taps && k <= t; k++) {
        int w = side * taps + k;
        v += x[(t - k) * stride + j] * (base[w * d + j] + coeff[t * stride + w * (d / group) + j / group]);
    }
    out[t * stride + j] = v;
}
__global__ void rotary_batch(float *x, int width, int rot, const int *pos, float base, size_t stride) {
    rotate(x + blockIdx.z * stride + blockIdx.x * width, rot, pos[blockIdx.z], base);
}
__global__ void cache_kv(const float *x, float *rows, const int *pos, int n, size_t stride) {
    if (tid() < n)
        rows[size_t(pos[blockIdx.z]) * n + tid()] = x[blockIdx.z * stride + tid()];
}
__global__ void draft_scores(const float *q, const float *prefix, const float *noise, float *scores,
                             int heads, int kv, int d, const int *pos, int count, int window, size_t stride,
                             int span) {
    int t = blockIdx.z, h = blockIdx.y, j = tid();
    int anchor = pos[0], begin = window ? max(0, pos[t] - window + 1) : 0;
    int p = j + begin;
    if (p >= anchor + count || j >= span)
        return;
    auto key = p < anchor ? prefix + size_t(p) * kv * d : noise + (p - anchor) * stride;
    key += h / (heads / kv) * d;
    q += t * stride + h * d;
    float sum = 0;
    for (int i = 0; i < d; i++)
        sum = fmaf(q[i], key[i], sum);
    scores[t * stride + size_t(h) * span + j] = sum * rsqrtf(float(d));
}
__global__ void draft_values(const float *scores, const float *prefix, const float *noise, float *out,
                             int heads, int kv, int d, const int *pos, int count, int window, size_t stride,
                             int span) {
    int t = blockIdx.z, h = blockIdx.x, anchor = pos[0], begin = window ? max(0, pos[t] - window + 1) : 0;
    int n = anchor + count - begin;
    scores += t * stride + size_t(h) * span;
    extern __shared__ float tmp[];
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 128)
        peak = fmaxf(scores[i], peak);
    tmp[threadIdx.x] = peak;
    __syncthreads();
    for (int a = 64; a; a /= 2) {
        if (threadIdx.x < a)
            tmp[threadIdx.x] = fmaxf(tmp[threadIdx.x], tmp[threadIdx.x + a]);
        __syncthreads();
    }
    peak = tmp[0];
    __syncthreads();
    float den = 0;
    for (int i = threadIdx.x; i < n; i += 128)
        den += expf(scores[i] - peak);
    den = reduce(den);
    for (int j = threadIdx.x; j < d; j += 128) {
        float v = 0;
        for (int i = 0; i < n; i++) {
            int p = i + begin;
            auto val = p < anchor ? prefix + size_t(p) * kv * d : noise + (p - anchor) * stride;
            v += expf(scores[i] - peak) * val[h / (heads / kv) * d + j];
        }
        out[t * stride + h * d + j] = v / den;
    }
}
__device__ float element(Matrix m, int row, int col) {
    if (m.scales) {
        float4 v;
        switch (m.type) {
        case 8:
            v = coefficients<8>(m, row, col & ~3);
            break;
        case 12:
            v = coefficients<12>(m, row, col & ~3);
            break;
        case 13:
            v = coefficients<13>(m, row, col & ~3);
            break;
        default:
            v = coefficients<23>(m, row, col & ~3);
            break;
        }
        return reinterpret_cast<float *>(&v)[col % 4];
    }
    return decode(m.type, start(m, row, col / m.block), col % m.block);
}
// Each warp selects from a disjoint run. Merging the run winners gives
// the exact top-k of the entire row, including ties at the cutoff.
template <bool Merge>
__global__ void best_k(const float *x, int n, int k, size_t stride, int *runs, int *out) {
    int t = blockIdx.z, nt = (n + 255) / 256;
    x += t * stride;
    int length = Merge ? nt * k : min(256, n - int(blockIdx.x) * 256);
    float ceiling = INFINITY;
    int previous = -1;
    __shared__ int best[128];
    for (int a = 0; a < k; a++) {
        int id = -1;
        for (int i = threadIdx.x; i < length; i += 128) {
            int j = Merge ? runs[t * nt * k + i] : blockIdx.x * 256 + i;
            if (j < 0 || x[j] > ceiling || (x[j] == ceiling && j <= previous))
                continue;
            if (id < 0 || x[j] > x[id] || (x[j] == x[id] && j < id))
                id = j;
        }
        best[threadIdx.x] = id;
        __syncthreads();
        for (int b = 64; b; b /= 2) {
            if (threadIdx.x < b) {
                int j = best[threadIdx.x + b], i = best[threadIdx.x];
                if (j >= 0 && (i < 0 || x[j] > x[i] || (x[i] == x[j] && j < i)))
                    best[threadIdx.x] = j;
            }
            __syncthreads();
        }
        previous = best[0];
        ceiling = previous < 0 ? -INFINITY : x[previous];
        if (!threadIdx.x) {
            if constexpr (Merge)
                out[t * k + a] = previous;
            else
                runs[(t * nt + blockIdx.x) * k + a] = previous;
        }
        __syncthreads();
    }
}
__global__ void selector_walk(const float *logits, const int *candidates, const int *map, const float *gate,
                              Matrix pred, Matrix succ, int k, int count, size_t stride, const int *anchor,
                              int *out) {
    __shared__ int prev;
    __shared__ float scores[32];
    if (!threadIdx.x)
        prev = *anchor;
    __syncthreads();
    int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int t = 1; t < count; t++) {
        int idx = candidates[t * k + c], token = map ? map[idx] : idx;
        float v = 0;
        for (int i = lane; i < pred.cols; i += 32)
            v += gate[t * stride + i] * element(pred, prev, i) * element(succ, token, i);
        for (int b = 16; b; b /= 2)
            v += __shfl_down_sync(~0u, v, b);
        if (!lane)
            scores[c] = v + logits[t * stride + idx];
        __syncthreads();
        if (!threadIdx.x) {
            int best = 0;
            for (int j = 1; j < k; j++)
                if (scores[j] > scores[best])
                    best = j;
            int id = candidates[t * k + best];
            out[t] = prev = map ? map[id] : id;
        }
        __syncthreads();
    }
}
} // namespace
void mean_features(Stream s, const float *wide, float *y, int d, int h) {
    feature_mean<<<dim3(grid(d), 1, s.count), 128, 0, s.handle>>>(wide, y, d, h, s.stride);
}
void diffusion_conv(Stream s, const float *x, const float *coef, const float *base, float *y, int d,
                    int group, int taps, int side) {
    draft_conv<<<dim3(grid(d), 1, s.count), 128, 0, s.handle>>>(x, coef, base, y, d, group, taps, side,
                                                                s.stride);
}
void flash_rope(Stream s, float *x, int heads, int width, int rot, const int *pos, float base) {
    rotary_batch<<<dim3(heads, 1, s.count), 128, 0, s.handle>>>(x, width, rot, pos, base, s.stride);
}
void inject_kv(Stream s, const float *x, float *cache, const int *pos, int n) {
    cache_kv<<<dim3(grid(n), 1, s.count), 128, 0, s.handle>>>(x, cache, pos, n, s.stride);
}
void diffusion_attention(Stream s, const float *q, const float *k, const float *v, const float *ck,
                         const float *cv, float *scores, float *out, int heads, int kv, int d, const int *pos,
                         int window, int span) {
    draft_scores<<<dim3(grid(span), heads, s.count), 128, 0, s.handle>>>(q, ck, k, scores, heads, kv, d, pos,
                                                                         s.count, window, s.stride, span);
    draft_values<<<dim3(heads, 1, s.count), 128, 128 * sizeof(float), s.handle>>>(
        scores, cv, v, out, heads, kv, d, pos, s.count, window, s.stride, span);
}
void top_candidates(Stream s, const float *x, int n, int k, int *runs, int *out) {
    best_k<false><<<dim3((n + 255) / 256, 1, s.count), 128, 0, s.handle>>>(x, n, k, s.stride, runs, out);
    best_k<true><<<dim3(1, 1, s.count), 128, 0, s.handle>>>(x, n, k, s.stride, runs, out);
}
void select_chain(Stream s, const float *x, const int *cand, const int *map, const float *gate, Matrix pred,
                  Matrix succ, int k, const int *anchor, int *out) {
    selector_walk<<<1, k * 32, 0, s.handle>>>(x, cand, map, gate, pred, succ, k, s.count, s.stride, anchor,
                                              out);
}
} // namespace q4
namespace q4 {
__global__ void pick_distribution(const float *logits, const int *top, int k, const double *params, int *ids,
                                  size_t stride) {
    if (threadIdx.x)
        return;
    int t = blockIdx.x;
    logits += t * stride;
    top += t * k;
    double sum = 0, retained = 0;
    for (int j = 0; j < k; j++)
        sum += exp((double(logits[top[j]]) - logits[top[0]]) / params[0]);
    int n = 0;
    do {
        retained += exp((double(logits[top[n++]]) - logits[top[0]]) / params[0]);
    } while (n < k && retained < params[1] * sum);
    double u = params[t + 2] * retained, cdf = 0;
    for (int j = 0; j < n; j++) {
        cdf += exp((double(logits[top[j]]) - logits[top[0]]) / params[0]);
        if (cdf > u || j + 1 == n) {
            ids[t] = top[j];
            break;
        }
    }
}
__global__ void verified_prefix(const int *input, int *next, int count) {
    int keep = 1;
    while (keep < count && input[keep] == next[keep - 1])
        ++keep;
    next[0] = (keep << 24) | next[keep - 1];
}
void sample_k(Stream s, const float *logits, const int *top, int k, const double *params, int *ids) {
    pick_distribution<<<s.count, 1, 0, s.handle>>>(logits, top, k, params, ids, s.stride);
}
void verify_ids(Stream s, const int *input, int *next) {
    verified_prefix<<<1, 1, 0, s.handle>>>(input, next, s.count);
}
} // namespace q4
namespace q4 {
__global__ void kept_logits(const int *decision, const float *scores, float *saved, int n, size_t stride) {
    if (tid() < n)
        saved[tid()] = scores[((*decision >> 24) - 1) * stride + tid()];
}
void retain_logits(Stream s, const int *decision, const float *x, float *dst, int n) {
    kept_logits<<<grid(n), 128, 0, s.handle>>>(decision, x, dst, n, s.stride);
}
} // namespace q4

#include "lilicorr.h"
namespace q4 {
namespace {
__global__ void node_inputs(Stream source, Stream nodes, Lattice l, const float *logits, int vocab,
                            const int *cand, const int *map, Matrix emb, const float *hidden, const int *pos,
                            const float *gain, const float *bias, float *features, float *tokens,
                            float *passes, float *anchor, int d) {
    int t = blockIdx.x / l.top + 1, r = blockIdx.x % l.top, idx = cand[t * l.top + r];
    logits += t * source.stride;
    float peak = logits[cand[t * l.top]], sum = 0;
    for (int i = threadIdx.x; i < vocab; i += 128)
        sum += expf(logits[i] - peak);
    float lp = logits[idx] - peak - logf(reduce(sum));
    float f[] = {lp, expf(lp), logits[idx] - peak, l.top > 1 ? float(r) / (l.top - 1) : 0.f, float(r == 0)};
    size_t off = blockIdx.x * nodes.stride;
    if (threadIdx.x < 5) {
        float mean = (f[0] + f[1] + f[2] + f[3] + f[4]) * .2f, var = 0;
        for (float a : f)
            var += (a - mean) * (a - mean) * .2f;
        features[off + threadIdx.x] =
            (f[threadIdx.x] - mean) * rsqrtf(var + 1.e-5f) * gain[threadIdx.x] + bias[threadIdx.x];
    }
    int token = map ? map[idx] : idx;
    for (int j = threadIdx.x; j < d; j += 128) {
        tokens[off + j] = element(emb, token, j);
        passes[off + j] = hidden[t * source.stride + j];
        anchor[off + j] = l.context[size_t(pos[0] - 1) * d + j];
    }
}
__global__ void node_pos(size_t stride, Lattice l, Matrix slots, Matrix ranks, const float *token,
                         const float *pass, float *x) {
    int t = blockIdx.z, i = tid();
    if (i < l.width) {
        auto off = t * stride + i;
        x[off] += token[off] + pass[off] + element(slots, t / l.top, i) + element(ranks, t % l.top, i);
    }
}
__global__ void bias_silu(float *x, const float *b, int n, bool act, size_t stride) {
    if (tid() < n) {
        auto &v = x[blockIdx.z * stride + tid()];
        v += b[tid()];
        if (act)
            v = silu(v);
    }
}
__global__ void node_attn(size_t stride, Lattice l, const float *qkv, const float *bias, float *out, int n) {
    int t = blockIdx.z, h = blockIdx.x, d = l.width / l.heads;
    extern __shared__ float scores[];
    auto q = qkv + t * stride + h * d;
    for (int i = threadIdx.x; i < n; i += 128) {
        auto k = qkv + i * stride + l.width + h * d;
        float sum = 0;
        for (int j = 0; j < d; j++)
            sum += q[j] * k[j];
        scores[i] = sum * rsqrtf(float(d)) + bias[(h * n + t) * n + i];
    }
    __syncthreads();
    if (!threadIdx.x) {
        float peak = scores[0], sum = 0;
        for (int i = 1; i < n; i++)
            peak = fmaxf(peak, scores[i]);
        for (int i = 0; i < n; i++) {
            scores[i] = expf(scores[i] - peak);
            sum += scores[i];
        }
        for (int i = 0; i < n; i++)
            scores[i] /= sum;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < d; j += 128) {
        float v = 0;
        for (int i = 0; i < n; i++)
            v += scores[i] * qkv[i * stride + 2 * l.width + h * d + j];
        out[t * stride + h * d + j] = v;
    }
}
__global__ void node_factors(size_t stride, const float *x, const float *anchor, float *out, int d) {
    int i = tid();
    if (i < d) {
        size_t off = blockIdx.z * stride + i;
        out[off] = x[off];
        out[off + d] = anchor[off];
        out[off + 2 * d] = x[off] * anchor[off];
    }
}
__global__ void node_walk(size_t stride, Lattice l, const float *from, const float *to, const float *anchor,
                          const int *cand, const int *map, int *out, int slots) {
    __shared__ int prev;
    __shared__ float scores[32];
    int r = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x)
        prev = 0;
    __syncthreads();
    for (int t = 0; t < slots; t++) {
        auto a = t ? from + ((t - 1) * l.top + prev) * stride : anchor;
        auto b = to + (t * l.top + r) * stride;
        float dot = 0, aa = 0, bb = 0;
        for (int j = lane; j < l.factors; j += 32) {
            dot += a[j] * b[j];
            aa += a[j] * a[j];
            bb += b[j] * b[j];
        }
        for (int bit = 16; bit; bit /= 2) {
            dot += __shfl_down_sync(~0u, dot, bit);
            aa += __shfl_down_sync(~0u, aa, bit);
            bb += __shfl_down_sync(~0u, bb, bit);
        }
        if (!lane)
            scores[r] = l.scale * dot / (fmaxf(sqrtf(aa), l.epsilon) * fmaxf(sqrtf(bb), l.epsilon));
        __syncthreads();
        if (!threadIdx.x) {
            prev = 0;
            for (int i = 1; i < l.top; i++)
                if (scores[i] > scores[prev])
                    prev = i;
            int idx = cand[(t + 1) * l.top + prev];
            out[t + 1] = map ? map[idx] : idx;
        }
        __syncthreads();
    }
}
} // namespace
void lattice_inputs(Stream s, Stream nodes, Lattice l, const float *logits, int vocab, const int *cand,
                    const int *map, Matrix emb, const float *hidden, const int *pos, const float *gain,
                    const float *bias, float *features, float *tokens, float *passes, float *anchor, int d) {
    node_inputs<<<nodes.count, 128, 0, s.handle>>>(s, nodes, l, logits, vocab, cand, map, emb, hidden, pos,
                                                   gain, bias, features, tokens, passes, anchor, d);
}
void lattice_positions(Stream s, Lattice l, Matrix slots, Matrix ranks, const float *a, const float *b,
                       float *x) {
    node_pos<<<dim3(grid(l.width), 1, s.count), 128, 0, s.handle>>>(s.stride, l, slots, ranks, a, b, x);
}
void bias_activation(Stream s, float *x, const float *b, int n, bool act) {
    bias_silu<<<dim3(grid(n), 1, s.count), 128, 0, s.handle>>>(x, b, n, act, s.stride);
}
void lattice_attention(Stream s, Lattice l, const float *qkv, const float *bias, float *out) {
    node_attn<<<dim3(l.heads, 1, s.count), 128, 4 * s.count, s.handle>>>(s.stride, l, qkv, bias, out,
                                                                         s.count);
}
void lattice_factors(Stream s, const float *x, const float *anchor, float *out, int d) {
    node_factors<<<dim3(grid(d), 1, s.count), 128, 0, s.handle>>>(s.stride, x, anchor, out, d);
}
void lattice_walk(Stream s, Lattice l, const float *from, const float *to, const float *anchor,
                  const int *cand, const int *map, int *out) {
    node_walk<<<1, 32 * l.top, 0, s.handle>>>(s.stride, l, from, to, anchor, cand, map, out, s.count / l.top);
}
} // namespace q4
namespace q4 {
__global__ void next_chain_id(const int *forced, int *ids, int *winners, int i, int count) {
    int t = forced[i] >= 0 ? forced[i] : winners[i];
    winners[i] = t;
    if (i + 1 < count)
        ids[i + 1] = t;
}
void advance_chain(Stream s, const int *forced, int *ids, int *winners, int i, int count) {
    next_chain_id<<<1, 1, 0, s.handle>>>(forced, ids, winners, i, count);
}
} // namespace q4
namespace q4 {
namespace {
__device__ bool precedes(const float *x, int a, int b) {
    return a >= 0 && (b < 0 || x[a] > x[b] || (x[a] == x[b] && a < b));
}
__global__ void sorted_runs(const float *x, int *order, int n, size_t stride) {
    __shared__ int ids[256];
    int lane = threadIdx.x, i = blockIdx.x * 256 + lane;
    x += blockIdx.z * stride;
    ids[lane] = i < n ? i : -1;
    __syncthreads();
    for (int run = 2; run <= 256; run *= 2)
        for (int gap = run / 2; gap; gap /= 2) {
            int peer = lane ^ gap, a = ids[lane], b = ids[peer];
            bool first = ((lane & run) == 0) == (lane < peer);
            __syncthreads();
            ids[lane] = (first ? precedes(x, b, a) : precedes(x, a, b)) ? b : a;
            __syncthreads();
        }
    if (i < n)
        order[blockIdx.z * size_t(n) + i] = ids[lane];
}
__global__ void merge_runs(const float *x, const int *src, int *dst, int n, int width, size_t stride) {
    int i = tid();
    if (i >= n)
        return;
    x += blockIdx.z * stride;
    src += blockIdx.z * size_t(n);
    dst += blockIdx.z * size_t(n);
    int start = i & ~(width - 1), other = start ^ width, id = src[i], lo = other, hi = min(other + width, n);
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (precedes(x, src[mid], id))
            lo = mid + 1;
        else
            hi = mid;
    }
    dst[min(start, other) + (i - start) + (lo - other)] = id;
}
__global__ void mass_runs(const float *x, const int *order, int n, const double *params, double *cdf,
                          double *totals, size_t stride) {
    int t = blockIdx.z, i = blockIdx.x * 256 + threadIdx.x;
    order += size_t(t) * n;
    x += t * stride;
    __shared__ double scan[256];
    scan[threadIdx.x] = i < int(params[18]) ? exp((double(x[order[i]]) - x[order[0]]) / params[0]) : 0.;
    __syncthreads();
    for (int offset = 1; offset < 256; offset *= 2) {
        double v = threadIdx.x >= offset ? scan[threadIdx.x - offset] : 0.;
        __syncthreads();
        scan[threadIdx.x] += v;
        __syncthreads();
    }
    if (i < n)
        cdf[t * size_t(n) + i] = scan[threadIdx.x];
    if (threadIdx.x == 255)
        totals[t * gridDim.x + blockIdx.x] = scan[255];
}
__device__ int mass_cut(const double *cdf, const double *totals, int n, double u, bool strict) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        double sum = cdf[mid] + (mid >= 256 ? totals[mid / 256 - 1] : 0.);
        if (strict ? sum <= u : sum < u)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
__global__ void draw_sorted(const int *order, int n, const double *params, const double *cdf, double *totals,
                            int *out) {
    int t = blockIdx.x, nt = (n + 255) / 256, k = params[18];
    cdf += size_t(t) * n;
    totals += t * nt;
    double sum = 0;
    for (int b = 0; b < (k + 255) / 256; b++) {
        sum += totals[b];
        totals[b] = sum;
    }
    int cut = mass_cut(cdf, totals, k, params[1] * sum, false);
    double retained = cdf[cut] + (cut >= 256 ? totals[cut / 256 - 1] : 0.);
    int idx = mass_cut(cdf, totals, cut + 1, params[2 + t] * retained, true);
    out[t] = order[t * size_t(n) + idx];
}
} // namespace
void sample_sorted(Stream s, const float *x, int n, const double *params, int *a, int *b, double *cdf,
                   double *totals, int *out) {
    dim3 grid((n + 255) / 256, 1, s.count);
    sorted_runs<<<grid, 256, 0, s.handle>>>(x, a, n, s.stride);
    for (int width = 256; width < n; width *= 2) {
        merge_runs<<<grid, 256, 0, s.handle>>>(x, a, b, n, width, s.stride);
        std::swap(a, b);
    }
    mass_runs<<<grid, 256, 0, s.handle>>>(x, a, n, params, cdf, totals, s.stride);
    draw_sorted<<<s.count, 1, 0, s.handle>>>(a, n, params, cdf, totals, out);
}
} // namespace q4
namespace q4 {
namespace {
__global__ void pack_proposals(Matrix source, Matrix target, const int2 *changes, int *map) {
    int2 change = changes[blockIdx.y];
    int lane = threadIdx.x, i = blockIdx.x * 32 + lane;
    float x = element(source, change.y, i), peak = fabsf(x);
    for (int bit = 16; bit; bit /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, bit));
    int first = __ffs(__ballot_sync(~0u, fabsf(x) == peak)) - 1;
    float scale = __half2float(__float2half_rn(__shfl_sync(~0u, x, first) / -8.f));
    int q = min(15, max(0, (scale == 0 ? 0 : __float2int_rn(x / scale)) + 8));
    if (target.scales) {
        int q1 = __shfl_down_sync(~0u, q, 1), q2 = __shfl_down_sync(~0u, q, 2),
            q3 = __shfl_down_sync(~0u, q, 3);
        if (lane % 4 == 0)
            reinterpret_cast<uint16_t *>(const_cast<uint8_t *>(target.data))[quartet(target, change.x, i)] =
                q | (q1 << 4) | (q2 << 8) | (q3 << 12);
        if (!lane)
            reinterpret_cast<__half *>(const_cast<uint8_t *>(
                target.scales))[size_t(change.x) * (target.cols / 32) + blockIdx.x] = __float2half_rn(scale);
    } else {
        auto p =
            const_cast<uint8_t *>(target.data) + (size_t(change.x) * (target.cols / 32) + blockIdx.x) * 18;
        if (!lane)
            *reinterpret_cast<__half *>(p) = __float2half_rn(scale);
        int high = __shfl_xor_sync(~0u, q, 16);
        if (lane < 16)
            p[2 + lane] = q | (high << 4);
    }
    if (!lane && !blockIdx.x)
        map[change.x] = change.y;
}
} // namespace
void pack_proposal_rows(Stream s, Matrix source, Matrix target, const int2 *changes, int n, int *map) {
    pack_proposals<<<dim3(source.cols / 32, n), 32, 0, s.handle>>>(source, target, changes, map);
}
} // namespace q4
