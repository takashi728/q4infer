#pragma once
#include "gguf.h"
#include <cuda_runtime.h>
namespace q4 {
inline void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
struct Device {
    void *p = nullptr;
    explicit Device(size_t bytes) { check(cudaMalloc(&p, bytes)); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    float *floats() const { return static_cast<float *>(p); }
};
struct Matrix {
    const uint8_t *data;
    int cols, rows, experts, type, bytes, block, tile;
    const uint8_t *scales = nullptr;
    const uint8_t *high = nullptr;
};
struct Stream {
    cudaStream_t handle = nullptr;
    int count = 1;
    size_t stride = 0;
    bool verify = false;
    operator cudaStream_t() const { return handle; }
};
Matrix upload(const Tensor &, std::vector<std::unique_ptr<Device>> &);
void project(Stream, Matrix, const float *, float *, int groups = 1, const int *ids = nullptr,
             bool grouped_input = false);
void embedding(Stream, Matrix, const int *id, float *, int streams);
void norm(Stream, const float *, const float *, float *, int width, int groups, float eps,
          bool shared = false);
void hc_low(Stream, float *, int, int);
void mix(Stream, const float *, const float *, float *, int, int);
void combine(Stream, float *, const float *, const float *, int, int);
void route(Stream, const float *, int, int, int *, float *);
bool grouped_swiglu(Stream, Matrix gate, Matrix up, const float *, const int *ids, float *, int width,
                    int groups, bool merged);
void swiglu(Stream, const float *, const float *, float *, int, int, int);
void experts_sum(Stream, float *, const float *, const float *, const float *, const float *, int, int);
void conv(Stream, const float *, const float *, float *, float *, int, int, int, const int *, float *trail);
void delta(Stream, const float *, const float *, const float *, const float *, const float *, float *,
           float *, int, int, int, float, float *trail);
void sigmoid_product(Stream, float *, const float *, int);
void ple_gate(Stream, const float *, const float *, const float *, float *, int, int);
void ple_add(Stream, float *, const float *, const float *, int);
void copy_embedding_pair(Stream, const float *, const float *, float *, int, int);
struct Attention {
    int dim, heads, kv, index_dim, index_heads, pool, top, rot, capacity;
    float base, eps;
};
struct AttInputs {
    float *q, *k, *iq;
    const float *v, *ik, *qn, *kn, *iqn, *ikn;
};
struct AttState {
    float *keys, *values, *raw, *pooled;
};
void attend(Stream, Attention, const int *, AttInputs, AttState, float *scores, int *selected, float *partial,
            float *out);
void add_scaled(Stream, float *, const float *, float, int);
void gather_ple(Stream, Matrix, const uint8_t *, const uint64_t *, float *, uint64_t *, float *, int, int);
} // namespace q4
