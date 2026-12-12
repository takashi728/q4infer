#pragma once
#include "gpu.h"
namespace q4 {
struct Lattice {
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
