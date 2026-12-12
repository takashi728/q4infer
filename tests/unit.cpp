#include "speculate.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
using namespace q4;
int main() try {
    for (unsigned t : {0, 1, 2, 3, 6, 8, 12, 13, 14, 16, 17, 21, 23, 24, 26, 30}) {
        auto f = format(t);
        std::vector<uint8_t> b(f.bytes);
        auto x = unpack(t, b, f.block);
        require(std::all_of(x.begin(), x.end(), [](float v) { return v == 0; }), "nonzero zero block");
    }
    for (unsigned t : {2, 3, 6, 8, 12, 13, 14, 16, 17, 21, 23}) {
        auto f = format(t);
        std::vector<uint8_t> b(f.bytes);
        b[1] = 0x3c;
        if (t == 14) {
            b[209] = 0x3c;
            b[192] = 2;
        }
        if (t == 12 || t == 13)
            b[4] = 1;
        auto x = unpack(t, b, f.block);
        float expected = t == 2               ? -8
                         : t == 6             ? -16
                         : t == 14            ? -64
                         : t == 16 || t == 17 ? 1
                         : t == 21            ? 1
                         : t == 23            ? 4064
                                              : 0;
        require(x[0] == expected, "quant block mismatch " + std::to_string(t));
    }
    std::vector<uint8_t> q(20);
    q[1] = 0x3c;
    q[3] = 0xc0;
    q[4] = 0xa5;
    auto row = unpack(3, q, 32);
    require(row[0] == 3 && row[16] == 8, "Q4_1 half-block nibble order");
    require(lookup(std::vector<int>{1, 2, 3, 4, 1, 2}, 2) == std::vector<int>{3, 4}, "suffix lookup");
    auto p = distribution({0, 1, 1}, {1, 1, 2});
    require(p == Prob{0, .5, .5}, "top-k tie");
    require(distribution({0, 1, 2}, {0}) == Prob{0, 0, 1}, "greedy distribution");
    // Exercise both the single-row fallback and the production warp-tiled
    // layout, including non-tile-aligned output counts and expert offsets.
    std::mt19937 bytes(135);
    for (unsigned t : {0, 1, 2, 3, 6, 8, 12, 13, 14, 16, 17, 21, 23, 24, 26, 30}) {
        int rows = t == 8 ? 260 : 16, experts = t == 8 ? 1 : 3, cols = 256;
        auto f = format(t);
        size_t rb = row_bytes(t, cols);
        std::vector<uint8_t> raw(rb * rows * experts);
        for (size_t i = 0; i < raw.size(); i += f.bytes) {
            for (size_t j = 0; j < f.bytes; j++)
                raw[i + j] = bytes();
            if (t == 0) {
                float v = (int(bytes() % 400) - 200) * .01f;
                std::memcpy(&raw[i], &v, 4);
            } else if (t == 26) {
                int v = int(bytes() % 400) - 200;
                std::memcpy(&raw[i], &v, 4);
            } else if (t == 30) {
                raw[i + 1] = 0x3f;
            } else if (t != 24) {
                auto half = [&](int off) {
                    raw[i + off] = bytes() % 16;
                    raw[i + off + 1] = 0x22;
                };
                half(t == 14 ? 208 : 0);
                if (t == 3 || t == 12 || t == 13)
                    half(2);
            }
        }
        Tensor tensor{t, {uint64_t(cols), uint64_t(rows), uint64_t(experts)}, raw};
        std::vector<std::unique_ptr<Device>> memory;
        auto m = upload(tensor, memory);
        Device input(cols * 4), out(rows * 4), ix(4);
        std::vector<float> x(cols);
        for (int j = 0; j < cols; j++)
            x[j] = std::sin(j * .11);
        int selected = experts - 1;
        check(cudaMemcpy(input.p, x.data(), cols * 4, cudaMemcpyHostToDevice));
        check(cudaMemcpy(ix.p, &selected, 4, cudaMemcpyHostToDevice));
        project({}, m, input.floats(), out.floats(), 1, (int *)ix.p);
        std::vector<float> y(rows);
        check(cudaMemcpy(y.data(), out.p, rows * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; r++) {
            auto w = tensor.row(selected * rows + r);
            double ref = std::inner_product(w.begin(), w.end(), x.begin(), 0.0), mag = 0;
            for (int j = 0; j < cols; j++)
                mag += std::abs(w[j] * x[j]);
            require(std::abs(ref - y[r]) <= 1.e-6 * (1 + mag), "GPU quant dot mismatch " + std::to_string(t));
        }
    }
    // For tiny, nonzero Q/K the additive epsilon dominates their squared norm.
    Device small(8 * sizeof(float));
    float values[] = {0.0001f, 0.0001f, 1, 0, 0, 0, 0, 0};
    check(cudaMemcpy(small.p, values, sizeof(values), cudaMemcpyHostToDevice));
    float *f = small.floats();
    delta({}, f, f + 3, f + 3, f + 3, f + 3, f + 4, f + 5, 1, 1, 1, 1.e-6f, nullptr);
    float y;
    check(cudaMemcpy(&y, f + 5, sizeof(float), cudaMemcpyDeviceToHost));
    require(std::abs(y - 0.5e-8f / 1.01e-6f) < 1.e-7f, "small-head DeltaNet normalization");
    Prob target{.2, .35, .45, 0}, proposal{.55, .45, 0, 0};
    std::mt19937_64 rng(771);
    std::vector<int> observed(4);
    for (int i = 0; i < 200000; i++) {
        int candidate = sample(proposal, rng);
        observed[verify_token(candidate, target, proposal, rng)]++;
    }
    for (int i = 0; i < 4; i++)
        require(std::abs(observed[i] / 200000. - target[i]) < .006, "rejection sampling distribution");
    std::cout << "quantization, suffix lookup and sampling passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
