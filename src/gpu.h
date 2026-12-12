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
    void *quant = nullptr, *expert_jobs = nullptr;
    size_t quant_pitch = 0;
    bool routes_ready = false;
    operator cudaStream_t() const { return handle; }
};
void scatter_logits(Stream, const float *, const int *, int, float *, int);
void argmax(Stream, const float *, int, int *, int *, const int *mapping = nullptr);
Matrix upload(const Tensor &, std::vector<std::unique_ptr<Device>> &);
void project(Stream, Matrix, const float *, float *, int groups = 1, const int *ids = nullptr,
             bool grouped_input = false, bool reuse = false);
void embedding(Stream, Matrix, const int *id, float *, int streams);
void norm(Stream, const float *, const float *, float *, int width, int groups, float eps,
          bool shared = false, const float *gate = nullptr);
void hc_low(Stream, float *, int, int);
void mix(Stream, const float *, const float *, float *, int, int);
void combine(Stream, float *, const float *, const float *, int, int);
void route(Stream, const float *, int, int, int *, float *);
bool grouped_swiglu(Stream, Matrix gate, Matrix up, const float *, const int *ids, float *, int width,
                    int groups, bool merged);
void swiglu(Stream, const float *, const float *, float *, int, int, int);
void experts_sum(Stream, float *, const float *, const float *, const float *, const float *, int, int);
#ifdef __CUDACC__
__host__ __device__
#endif
    inline constexpr size_t conv_history(int kernel, int dilation) {
    return size_t(kernel - 1) * dilation;
}
void conv(Stream, const float *, const float *, float *, float *, int, int, int, const int *, float *trail);
struct DeltaJournal {
    float *initial = nullptr, *inputs = nullptr;
};
void delta(Stream, const float *, const float *, const float *, const float *, const float *, float *,
           float *, int, int, int, float, DeltaJournal journal = {}, bool replay = false);
void ple_gate(Stream, const float *, const float *, const float *, float *, int, int);
void ple_add(Stream, float *, const float *, const float *, int);
void copy_embedding_pair(Stream, const float *, const float *, float *, int, int);
struct Attention {
    int dim, heads, kv, index_dim, index_heads, pool, top, rot, capacity;
    float base, eps;
};
#ifdef __CUDACC__
__host__ __device__
#endif
    inline size_t kv_offset(int cell, int head, int kv_heads, int row_words) {
    return (size_t(cell) * kv_heads + head) * row_words;
}
struct AttInputs {
    float *q, *k, *iq;
    const float *v;
    float *ik;
    const float *qn, *kn, *iqn, *ikn;
};
struct AttState {
    float *keys, *values, *raw;
    uint16_t *pooled;
};
void attend(Stream, Attention, const int *, AttInputs, AttState, float *scores, int *selected, float *partial,
            float *out);
void add_scaled(Stream, float *, const float *, float, int);
void gather_ple(Stream, Matrix, const uint8_t *, const uint64_t *, float *, uint64_t *, float *, int, int);

void mean_features(Stream, const float *, float *, int, int);
void diffusion_conv(Stream, const float *, const float *, const float *, float *, int, int, int, int);
void flash_rope(Stream, float *, int, int, int, const int *, float);
struct FlashKV {
    uint16_t *keys, *values;
    int rows;
};
void inject_kv(Stream, const float *, uint16_t *, const int *, int width, int rows);
void inject_context(Stream, const float *, float *, const int *, int width);
void diffusion_attention(Stream, const float *, const float *, const float *, FlashKV, float *, float *, int,
                         int, int, const int *, int, int);
void top_candidates(Stream, const float *, int, int, int *, int *);
void select_chain(Stream, const float *, const int *, const int *, const float *, Matrix, Matrix, int,
                  const int *, int *);

void sample_k(Stream, const float *, const int *, int, const double *, int *);
void verify_ids(Stream, const int *, int *);

void retain_logits(Stream, const int *, const float *, float *, int);

void advance_chain(Stream, const int *, int *, int *, int, int);

void sample_sorted(Stream, const float *, int, const double *, int *, int *, double *, double *, int *);

void pack_proposal_rows(Stream, Matrix, Matrix, const int2 *, int, int *);
struct Lattice {
    static constexpr int context_rows = 32;
    int width = 0, top = 0, heads = 0, layers = 0, mlp = 0, factors = 0;
    float epsilon = 0, scale = 0;
    size_t pitch = 0;
    float *workspace = nullptr, *context = nullptr;
};
void lattice_inputs(Stream source, Stream nodes, Lattice, const float *logits, int vocab, const int *cand,
                    const int *map, Matrix emb, const float *hidden, const int *pos, const float *gain,
                    const float *bias, float *features, float *tokens, float *passes, float *anchor, int d);
void lattice_positions(Stream, Lattice, Matrix slots, Matrix ranks, const float *a, const float *b, float *x);
void bias_activation(Stream, float *, const float *, int, bool);
void lattice_attention(Stream, Lattice, const float *, const float *, float *);
void lattice_factors(Stream, const float *, const float *, float *, int);
void lattice_walk(Stream, Lattice, const float *, const float *, const float *, const int *, const int *,
                  int *);
} // namespace q4
