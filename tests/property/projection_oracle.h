#pragma once
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
namespace q4::testing {
inline void batched(unsigned type, bool routed, int rows, int cols = 512, int tokens = 16,
                    unsigned seed = 1995) {
    constexpr int groups = 2;
    int experts = routed ? 5 : 1, slots = routed ? groups : 1;
    size_t stride = std::max(rows, cols) * slots + 3;
    std::mt19937 rng(seed);
    auto fmt = format(type);
    size_t rb = row_bytes(type, cols);
    std::vector<uint8_t> raw(experts * rows * rb);
    for (size_t i = 0; i < raw.size(); i += fmt.bytes) {
        for (int j = 0; j < fmt.bytes; j++)
            raw[i + j] = rng();
        _Float16 d = static_cast<_Float16>(.002f);
        std::memcpy(raw.data() + i, &d, 2);
        if (type == 12 || type == 13)
            std::memcpy(raw.data() + i + 2, &d, 2);
    }
    Tensor t{type, {unsigned(cols), unsigned(rows), unsigned(experts)}, raw};
    std::vector<std::unique_ptr<Device>> owned;
    auto m = upload(t, owned);
    Device x(tokens * stride * 4), out(tokens * stride * 4), ix(tokens * stride * 4),
        q(tokens * (cols / 32) * slots * 36), jobs(tokens * slots * 17 * 4);
    std::vector<float> act(tokens * stride), observed(tokens * stride);
    std::vector<int> ids(tokens * stride);
    for (int n = 0; n < tokens; n++) {
        int first = rng() % experts;
        for (int g = 0; g < slots; g++) {
            ids[n * stride + g] = (first + g) % experts;
            for (int j = 0; j < cols; j++)
                act[n * stride + g * cols + j] = n == 0 ? 0 : std::sin((n * 3 + g * 7 + j) * .147) * 2;
        }
    }
    check(cudaMemcpy(x.p, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
    check(cudaMemcpy(ix.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    Stream s{nullptr, tokens, stride, false, q.p, jobs.p, size_t(cols / 32) * slots};
    project(s, m, x.floats(), out.floats(), slots, routed ? (int *)ix.p : nullptr, routed);
    check(cudaMemcpy(observed.data(), out.p, observed.size() * 4, cudaMemcpyDeviceToHost));
    for (int n = 0; n < tokens; n++)
        for (int g = 0; g < slots; g++) {
            auto v = act.data() + n * stride + g * cols;
            for (int r : {0, 7, rows - 1}) {
                size_t row = size_t(ids[n * stride + g]) * rows + r;
                auto w = t.row(row);
                double sum = 0;
                for (int j = 0; j < cols; j += 32) {
                    float peak = 0;
                    for (int i = 0; i < 32; i++)
                        peak = std::max(peak, std::abs(v[j + i]));
                    float scale = peak / 127.f, d = float((_Float16)scale);
                    int isum = 0;
                    for (int i = 0; i < 32; i++) {
                        int z = peak ? std::nearbyint(v[j + i] * (127.f / peak)) : 0;
                        isum += z;
                        sum += d * z * w[j + i];
                    }
                    if (type == 12 || type == 13) {
                        auto b = raw.data() + row * rb + (j / 256) * fmt.bytes;
                        int group = j % 256 / 32;
                        int min = group < 4 ? (b[8 + group] & 63)
                                            : (b[8 + group] >> 4) | ((b[4 + group] >> 6) << 4);
                        _Float16 dm;
                        std::memcpy(&dm, b + 2, 2);
                        sum -= float(dm) * min * (float((_Float16)(scale * isum)) - d * isum);
                    }
                }
                float actual = observed[n * stride + g * rows + r];
                require(std::abs(sum - actual) < .0006 * (1 + std::abs(sum)),
                        "Q8_1 batch/route mismatch type " + std::to_string(type));
            }
            Stream single = s;
            single.count = 1;
            project(single, m, x.floats() + n * stride, out.floats(), slots,
                    routed ? (int *)ix.p + n * stride : nullptr, routed);
            std::vector<float> one(rows * slots);
            check(cudaMemcpy(one.data(), out.p, one.size() * 4, cudaMemcpyDeviceToHost));
            require(std::equal(one.begin(), one.end(), observed.begin() + n * stride), "T=1 and T=16 differ");
        }
    if (routed) {
        // Independent gate/up projections in this fixture share weights. Their
        // fused SwiGLU result must therefore be silu(y)*y for every route.
        for (int n = 0; n < tokens; n++)
            std::copy_n(act.data() + n * stride, cols, act.data() + n * stride + cols);
        check(cudaMemcpy(x.p, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
        project(s, m, x.floats(), out.floats(), slots, (int *)ix.p, false);
        check(cudaMemcpy(observed.data(), out.p, observed.size() * 4, cudaMemcpyDeviceToHost));
        require(grouped_swiglu(s, m, m, x.floats(), (int *)ix.p, out.floats(), rows, slots, false),
                "missing quantized expert kernel");
        std::vector<float> gated(tokens * stride);
        check(cudaMemcpy(gated.data(), out.p, gated.size() * 4, cudaMemcpyDeviceToHost));
        for (int n = 0; n < tokens; n++)
            for (int r = 0; r < rows * slots; r++) {
                float v = observed[n * stride + r], ref = v * v / (1.f + std::exp(-v));
                require(std::abs(gated[n * stride + r] - ref) < .0001f * (1 + ref),
                        "fused expert decode mismatch");
            }
    }
}
} // namespace q4::testing
