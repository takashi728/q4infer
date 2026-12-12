#include "property/projection_oracle.h"
#include "speculate.h"
#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
using namespace q4;
namespace {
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
        q4::testing::batched(type, true, 16);
        q4::testing::batched(type, false, 1024);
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
