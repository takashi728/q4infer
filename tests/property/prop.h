#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace prop {
// The input tape contains actual choices, not a PRNG seed. Missing choices
// default to zero, so deleting a suffix or reducing one choice yields a new case.
using Tape = std::vector<uint32_t>;
struct Input {
    const Tape &data;
    size_t cursor = 0;
    uint32_t next() { return cursor < data.size() ? data[cursor++] : 0; }
    int between(int lo, int hi) { return lo + next() % (hi - lo + 1); }
    bool bit() { return between(0, 1); }
    std::vector<int> tokens(int count, int vocab) {
        std::vector<int> ids(count);
        for (auto &id : ids)
            id = between(0, vocab - 1);
        return ids;
    }
};
template <class Check> void run(const std::string &name, int trials, Check check) {
    uint64_t seed = 14695981039346656037ull;
    for (unsigned char c : name)
        seed = (seed ^ c) * 1099511628211ull;
    std::mt19937_64 rng(seed);
    auto failure = [&](const Tape &tape) -> std::string {
        try {
            Input in{tape};
            check(in);
        } catch (const std::exception &e) {
            return e.what();
        }
        return {};
    };
    for (int trial = 0; trial < trials; ++trial) {
        Tape tape(96);
        for (auto &word : tape)
            word = rng() % 65536;
        auto reason = failure(tape);
        if (reason.empty())
            continue;
        auto reduce = [&](Tape smaller) {
            if (failure(smaller) != reason)
                return false;
            tape = std::move(smaller);
            return true;
        };
        for (size_t block = tape.size(); block; block /= 2) {
            for (size_t i = 0; i + block <= tape.size();) {
                auto candidate = tape;
                candidate.erase(candidate.begin() + i, candidate.begin() + i + block);
                if (!reduce(std::move(candidate)))
                    ++i;
            }
        }
        for (size_t i = 0; i < tape.size(); ++i) {
            for (uint32_t n = 0; n < tape[i]; n = n ? n * 2 : 1) {
                auto candidate = tape;
                candidate[i] = n;
                if (reduce(std::move(candidate)))
                    break;
            }
        }
        std::cerr << name << " seed=" << seed << " trial=" << trial << " shrunk choices=[";
        for (auto choice : tape)
            std::cerr << choice << ',';
        std::cerr << "]\n";
        throw std::runtime_error(reason);
    }
    std::cout << name << " passed " << trials << " generated cases\n";
}
} // namespace prop
