#include "speculate.h"
#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
using namespace q4;
namespace {
void batched(unsigned type, bool routed, int rows) {
    constexpr int cols = 512, tokens = 16, groups = 2;
    int experts = routed ? 5 : 1, slots = routed ? groups : 1;
    size_t stride = std::max(rows, cols) * slots + 3;
    std::mt19937 rng(1995);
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
    Tensor t{type, {cols, unsigned(rows), unsigned(experts)}, raw};
    std::vector<std::unique_ptr<Device>> owned;
    auto m = upload(t, owned);
    Device x(tokens * stride * 4), out(tokens * stride * 4), ix(tokens * stride * 4),
        q(tokens * (cols / 32) * slots * 36), jobs(tokens * slots * 17 * 4);
    std::vector<float> act(tokens * stride), observed(tokens * stride);
    std::vector<int> ids(tokens * stride);
    for (int n = 0; n < tokens; n++) {
        for (int g = 0; g < slots; g++) {
            ids[n * stride + g] = (n / 2 + g) % experts;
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
void sample_rows() {
    constexpr int n = 1029, tokens = 4, pitch = n + 7;
    Device x(tokens * pitch * 4), a(tokens * n * 4), b(tokens * n * 4), cdf(tokens * n * 8),
        mass(tokens * 5 * 8), params(19 * 8), out(tokens * 4);
    std::vector<float> scores(tokens * pitch);
    for (int t = 0; t < tokens; t++)
        for (int i = 0; i < n; i++)
            scores[t * pitch + i] = int((i * (31 + t)) % 23) - 13;
    check(cudaMemcpy(x.p, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice));
    Stream s{nullptr, tokens, pitch};
    for (int k : {1, 7, 64, 65, 255, 512, n}) {
        std::vector<double> input(19);
        input[0] = .63;
        input[1] = .912;
        input[18] = k;
        for (int t = 0; t < tokens; t++)
            input[2 + t] = .117 + .18 * t;
        check(cudaMemcpy(params.p, input.data(), input.size() * 8, cudaMemcpyHostToDevice));
        if (k <= 64) {
            top_candidates(s, x.floats(), n, k, (int *)a.p, (int *)b.p);
            sample_k(s, x.floats(), (int *)b.p, k, (double *)params.p, (int *)out.p);
        } else
            sample_sorted(s, x.floats(), n, (double *)params.p, (int *)a.p, (int *)b.p, (double *)cdf.p,
                          (double *)mass.p, (int *)out.p);
        int actual[tokens];
        check(cudaMemcpy(actual, out.p, sizeof(actual), cudaMemcpyDeviceToHost));
        for (int t = 0; t < tokens; t++) {
            auto first = scores.begin() + t * pitch;
            std::vector<float> row(first, first + n);
            auto dist = distribution(row, {input[0], input[1], k});
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return row[i] > row[j]; });
            double u = input[2 + t];
            int expected = -1;
            for (int i : order)
                if ((u -= dist[i]) < 0) {
                    expected = i;
                    break;
                }
            require(actual[t] == expected, "GPU top-k/nucleus draw mismatch at k=" + std::to_string(k));
        }
    }
}
} // namespace
int main() try {
    NamedToolBoundary boundary;
    boundary.consume(R"(<tool_call>{"arguments":{"value":"brace } and quote \)");
    boundary.consume(R"(" }")");
    require(!boundary.complete, "quoted braces closed a named tool");
    require(boundary.consume("}} trailing markup") == 2 && boundary.complete && boundary.consume("more") == 0,
            "named tool did not stop at its JSON boundary");
    for (auto type : {8, 12, 13, 23}) {
        batched(type, true, 16);
        batched(type, false, 1024);
    }
    sample_rows();
    ContextIndex index;
    std::vector<int> history(65536);
    std::iota(history.begin(), history.end(), 10);
    history.insert(history.end(), {184, 185});
    index.extend(history);
    auto result = index.propose(history, 186, 15);
    require(result.size() == 15 && result.front() == 187 && result.back() == 201,
            "indexed continuation mismatch");
    std::cout << "Batched integer projections match the independent Q8_1 dot products and T=1 rows\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
