#pragma once
#include "model.h"
#include <random>
#include <optional>
#include <unordered_map>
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
class ContextIndex {
  public:
    // A request owns the index. Only committed target tokens enter its history.
    void extend(std::span<const int> history);
    std::vector<int> propose(std::span<const int> history, int anchor, int limit);
    std::vector<int> match(std::span<const int> query, int anchor, std::span<const int> source, int limit,
                           int &order, bool overlap = false) const;

  private:
    std::unordered_map<uint64_t, int> end_positions;
    size_t indexed = 0;
};
struct Generation {
    ContextIndex index, edits;
    std::vector<int> source_tokens;
    size_t shortlist_seen = 0;
    void add_sources(std::vector<int> source) {
        source_tokens = std::move(source);
        edits.extend(source_tokens);
    }
    void set_literals(const std::vector<std::vector<int>> &);
    std::vector<int> literal(std::span<const int>, int anchor, int limit) const;
    std::unordered_map<uint64_t, std::vector<int>> literal_tails;
    int pending = -1;
    int verified = 0, accepted = 0, lookup_drafts = 0, steps = 0;
};
void prefill(Model &, std::span<const int>, bool with_mtp = true);
std::vector<int> generate_step(Model &, Sampling, std::mt19937_64 &, int drafts, bool hybrid, Generation &,
                               bool keep_draft = false);
// Emit committed tokens until the consumer stops or the budget runs out.
template <class Emit>
int generate(Model &m, Sampling opt, std::mt19937_64 &rng, int limit, int drafts, bool lookup,
             Generation &stats, bool keep_draft, std::span<const int> fixed, Emit emit) {
    int count = 0;
    auto literal = fixed.first(std::min<size_t>(fixed.size(), limit));
    if (!literal.empty())
        prefill(m, literal, drafts > 0);
    for (int token : literal) {
        ++count;
        if (!emit(token))
            return count;
    }
    while (count < limit) {
        auto batch =
            generate_step(m, opt, rng, std::min(drafts, limit - count - 1), lookup, stats, keep_draft);
        for (int token : batch) {
            ++count;
            if (!emit(token))
                return count;
        }
    }
    return count;
}
struct PrefixCache {
  private:
    struct Entry {
        Snapshot trunk, draft;
        size_t bytes, &used;
        Entry(Model &m, size_t charge, size_t &account)
            : trunk(m.trunk.save()), draft(m.draft.save()), bytes(charge), used(account) { used += bytes; }
        ~Entry() { used -= bytes; }
    };
    struct Node {
        std::vector<int> edge;
        std::map<int, std::unique_ptr<Node>> children;
        std::shared_ptr<Entry> entry;
    };
  public:
    PrefixCache(const PrefixCache &) = delete;
    explicit PrefixCache(size_t budget = 128ul << 30) : budget(budget) {}
    size_t bytes() const { return used; }
    static bool fits(size_t used, size_t bytes, size_t budget) { return bytes <= budget - used; }
    size_t restore(Model &, const std::string &, std::span<const int>, const std::string &parent = {},
                   const std::string &owner_id = {});
    size_t clear(std::optional<std::string> owner = std::nullopt);
    void store(Model &, const std::string &, const std::string &owner_id = {},
               const std::string &parent = {});

  private:
    void link(const std::string &, const std::string &, std::shared_ptr<Entry>);
    Node *find(const std::string &, std::span<const int>);
    size_t budget, used = 0;
    uint64_t clock = 0;
    struct Session {
        std::string owner_id;
        Node root;
        uint64_t stamp = 0;
    };
    std::map<std::string, Session> sessions;
};
} // namespace q4
