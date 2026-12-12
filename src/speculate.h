#pragma once
#include "model.h"
#include <random>
namespace q4 {
struct Sampling {
    double temperature = 1, top_p = 1;
    int top_k = 0;
};
using Prob = std::vector<double>;
Prob distribution(const std::vector<float> &, Sampling);
int sample(const Prob &, std::mt19937_64 &);
int verify_token(int candidate, const Prob &target, const Prob &draft, std::mt19937_64 &);
std::vector<int> lookup(std::span<const int> prefix, int limit);
struct Generation {
    int verified = 0, accepted = 0, lookup_drafts = 0, steps = 0;
};
void prefill(Model &, std::span<const int>, bool with_mtp = true);
std::vector<int> generate_step(Model &, Sampling, std::mt19937_64 &, int drafts, bool hybrid, Generation &,
                               bool keep_draft = false);
struct PrefixCache {
    struct Entry {
        Snapshot trunk, draft;
        size_t bytes;
        uint64_t stamp;
    };
    struct Node {
        std::vector<int> edge;
        std::map<int, std::unique_ptr<Node>> children;
        std::unique_ptr<Entry> entry;
    };
    explicit PrefixCache(size_t budget = 128ul << 30) : budget(budget) {}
    size_t restore(Model &, const std::string &, std::span<const int>);
    void store(Model &, const std::string &);

  private:
    size_t budget, used = 0;
    uint64_t clock = 0;
    std::map<std::string, Node> sessions;
};
} // namespace q4
