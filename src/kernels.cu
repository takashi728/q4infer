#include "gpu.h"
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
    return ((row / 8 * (m.cols / 128) + col / 128) * 8 + row % 8) * 32 + col % 128 / 4;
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
    auto meta = m.scales + (T == 8 ? sc * 2 : sc / 8 * (T == 23 ? 10 : 20));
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
            if constexpr (T == 23)
                q = iq_level(q);
            else if constexpr (T == 13)
                q |= ((high >> i) & 1) << 4;
        }
        reinterpret_cast<float *>(&result)[i] = scale * q + offset;
    }
    return result;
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
        float denom = 0;
        for (int j = 0; j < k; j++)
            denom += expf(scores[j] - scores[0]);
        ids[i] = indices[i];
        p[i] = expf(scores[i] - scores[0]) / denom;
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
                            const int *pos) {
    int i = tid();
    if (i >= d)
        return;
    int t = *pos, h = (k - 1) * dil;
    float v = x[i] * w[i * k + k - 1];
    for (int j = 0; j < k - 1; ++j) {
        int p = t - (k - 1 - j) * dil;
        if (p >= 0)
            v += hist[(p % h) * d + i] * w[i * k + j];
    }
    if (h)
        hist[(t % h) * d + i] = x[i];
    y[i] = silu(v);
}
__global__ void recurrence(const float *qkv, const float *ba, const float *a, const float *dt,
                           const float *alpha, float *state, float *out, int d, int kh, int vh, float eps) {
    int h = blockIdx.y, i = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= d)
        return;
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
    float *s = state + (size_t(h) * d + i) * d;
    float pred = 0;
    for (int j = lane; j < d; j += 32)
        pred += s[j] * k[j];
    for (int n = 16; n; n /= 2)
        pred += __shfl_xor_sync(0xffffffff, pred, n);
    float correction = (v[i] - decay * pred * kn) * sig(ba[h]), res = 0;
    for (int j = lane; j < d; j += 32) {
        float z = s[j] * decay + correction * k[j] * kn;
        s[j] = z;
        res += z * q[j];
    }
    for (int n = 16; n; n /= 2)
        res += __shfl_down_sync(0xffffffff, res, n);
    if (!lane)
        out[h * d + i] = res * qn;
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
void project(Stream s, Matrix m, const float *x, float *y, int g, const int *ids, bool grouped) {
    dim3 blocks((m.rows + 7) / 8, g, ids ? s.count : 1);
    if (m.scales) {
#define PACKED_CASE(T)                                                                                       \
    case T:                                                                                                  \
        if (s.count == 1 || ids)                                                                             \
            packed_mv<T, 1><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, 1, s.stride);               \
        else                                                                                                 \
            packed_mv<T, 7><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, s.count, s.stride);         \
        break
        switch (m.type) {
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
        if (s.count == 1 || ids)                                                                             \
            matvec<T, 1><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, 1, s.stride);                  \
        else                                                                                                 \
            matvec<T, 7><<<blocks, 256, 0, s.handle>>>(m, x, y, ids, grouped, s.count, s.stride);            \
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
    if (!gate.scales || !up.scales || gate.type != up.type)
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
void save_lane(Stream s, int lane, float *trail, float *state, size_t words) {
    if (s.verify && lane + 1 < s.count && words)
        check(cudaMemcpyAsync(trail + lane * words, state, words * 4, cudaMemcpyDeviceToDevice, s));
}
void conv(Stream s, const float *x, const float *w, float *h, float *y, int d, int k, int dil, const int *pos,
          float *trail) {
    for (int lane = 0; lane < s.count; lane++) {
        convolution<<<grid(d), threads, 0, s.handle>>>(x + lane * s.stride, w, h, y + lane * s.stride, d, k,
                                                       dil, pos + lane);
        save_lane(s, lane, trail, h, size_t(k - 1) * dil * d);
    }
}
void delta(Stream s, const float *q, const float *b, const float *a, const float *dt, const float *al,
           float *st, float *y, int d, int k, int h, float eps, float *trail) {
    for (int lane = 0; lane < s.count; lane++) {
        recurrence<<<dim3((d + 3) / 4, h), threads, 0, s.handle>>>(q + lane * s.stride, b + lane * s.stride,
                                                                   a, dt, al + lane * s.stride, st,
                                                                   y + lane * s.stride, d, k, h, eps);
        save_lane(s, lane, trail, st, size_t(h) * d * d);
    }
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
__global__ void prep(Attention a, const int *pos, AttInputs in, AttState st) {
    int t = *pos, h = blockIdx.x, d = a.dim;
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
        auto raw = st.raw + t * d;
        for (int j = threadIdx.x; j < d; j += 128)
            raw[j] = in.ik[j];
        __syncthreads();
        if ((t + 1) % a.pool)
            return;
        int first = t + 1 - a.pool;
        x = st.pooled + (first / a.pool) * d;
        for (int j = threadIdx.x; j < d; j += 128) {
            float v = 0;
            for (int p = first; p <= t; p++)
                v += st.raw[p * d + j];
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
        int off = (t * a.kv + h) * (1 + (d + 3) / 4);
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
__global__ void block_scores(Attention a, const int *pos, const float *q, const float *p, float *scores) {
    int b = tid();
    if (b >= (*pos + 1) / a.pool)
        return;
    float score = 0;
    for (int h = 0; h < a.index_heads; h++) {
        float dot = 0;
        for (int j = 0; j < a.index_dim; j++)
            dot += q[h * a.index_dim + j] * p[b * a.index_dim + j];
        score += fmaxf(0.f, dot);
    }
    scores[b] = score * rsqrtf(float(a.index_dim));
}
__global__ void select_blocks(Attention a, const int *pos, const float *scores, int *selected) {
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
                                float *partial) {
    int first = blockIdx.x * 32, n = min(32, live_cells(a, *pos) - first);
    if (n <= 0)
        return;
    int h = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32, kv = h / (a.heads / a.kv),
        row = 1 + (a.dim + 3) / 4;
    q += h * 2 * a.dim;
    partial += (h * gridDim.x + blockIdx.x) * (a.dim + 2);
    __shared__ float weights[32];
    __shared__ int offsets[32];
    if (threadIdx.x < n)
        offsets[threadIdx.x] = (selected[first + threadIdx.x] * a.kv + kv) * row;
    __syncthreads();
    for (int i = warp; i < n; i += 4) {
        int off = offsets[i];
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
                                int max_tiles) {
    int h = blockIdx.x, tiles = (live_cells(a, *pos) + 31) / 32;
    partial += h * max_tiles * (a.dim + 2);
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
                         float *out, int heads, int slots) {
    // A single block services the small gather in request order. This also
    // orders direct-map collisions between distinct heads in the same token.
    for (int h = 0; h < heads; h++) {
        uint64_t id = ids[h];
        int slot = id % slots;
        bool miss = tags[slot] != id;
        __syncthreads();
        for (int j = threadIdx.x; j < m.cols; j += 128) {
            auto &cell = cache[slot * m.cols + j];
            if (miss)
                cell = decode(m.type, host + (id * (m.cols / m.block) + j / m.block) * m.bytes, j % m.block);
            out[h * m.cols + j] = cell;
        }
        __syncthreads();
        if (!threadIdx.x)
            tags[slot] = id;
        __syncthreads();
    }
}
} // namespace
void attend(Stream s, Attention a, const int *pos, AttInputs in, AttState st, float *scores, int *selected,
            float *partial, float *out) {
    int tiles = (std::min(a.capacity, a.top + a.pool - 1) + 31) / 32;
    for (int lane = 0; lane < s.count; lane++) {
        size_t off = lane * s.stride;
        AttInputs inputs{in.q + off, in.k + off, in.iq + off, in.v + off, in.ik + off,
                         in.qn,      in.kn,      in.iqn,      in.ikn};
        prep<<<a.heads + a.kv + a.index_heads + 1, 128, 0, s.handle>>>(a, pos + lane, inputs, st);
        block_scores<<<grid(a.capacity / a.pool + 1), 128, 0, s.handle>>>(a, pos + lane, inputs.iq, st.pooled,
                                                                          scores + off);
        select_blocks<<<1, 128, 0, s.handle>>>(a, pos + lane, scores + off, selected + off);
        attention_tiles<<<dim3(tiles, a.heads), 128, 0, s.handle>>>(a, pos + lane, inputs.q, st,
                                                                    selected + off, partial + off);
        attention_merge<<<a.heads, 128, 0, s.handle>>>(a, pos + lane, inputs.q, partial + off, out + off,
                                                       tiles);
    }
}
void gather_ple(Stream s, Matrix m, const uint8_t *host, const uint64_t *ids, float *cache, uint64_t *tags,
                float *out, int heads, int slots) {
    for (int lane = 0; lane < s.count; lane++)
        hot_rows<<<1, 128, 0, s.handle>>>(m, host, ids + lane * heads, cache, tags, out + lane * s.stride,
                                          heads, slots);
}
} // namespace q4
