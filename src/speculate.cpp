#include "speculate.h"
#include <algorithm>
#include <cmath>
#include <numeric>
namespace q4 {
Prob distribution(const std::vector<float> &logits, Sampling opt) {
    require(!logits.empty() && opt.temperature >= 0 && opt.top_p > 0 && opt.top_p <= 1 && opt.top_k >= 0,
            "invalid sampling settings");
    Prob p(logits.size());
    auto best = std::max_element(logits.begin(), logits.end());
    require(std::isfinite(*best), "non-finite logits");
    if (opt.temperature == 0) {
        p[best - logits.begin()] = 1;
        return p;
    }
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    size_t k = opt.top_k ? std::min<size_t>(order.size(), opt.top_k) : order.size();
    if (k < order.size() || opt.top_p < 1) {
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int i, int j) {
            return logits[i] == logits[j] ? i < j : logits[i] > logits[j];
        });
    }
    order.resize(k);
    double sum = 0;
    for (int i : order) {
        p[i] = std::exp((double(logits[i]) - *best) / opt.temperature);
        sum += p[i];
    }
    double cum = 0;
    for (int i : order) {
        if (cum >= opt.top_p * sum)
            p[i] = 0;
        else
            cum += p[i];
    }
    for (double &v : p)
        v /= cum;
    return p;
}
int sample(const Prob &p, std::mt19937_64 &rng) {
    double u = std::generate_canonical<double, 53>(rng), c = 0;
    int last = 0;
    for (size_t i = 0; i < p.size(); i++) {
        if (p[i] > 0)
            last = i;
        c += p[i];
        if (u < c)
            return int(i);
    }
    return last;
}
int verify_token(int id, const Prob &p, const Prob &q, std::mt19937_64 &rng) {
    require(q.size() == p.size() && id >= 0 && id < q.size() && q[id] > 0, "invalid proposed token");
    if (std::generate_canonical<double, 53>(rng) * q[id] < p[id])
        return id;
    Prob residual(p.size());
    double mass = 0;
    for (size_t j = 0; j < p.size(); j++) {
        residual[j] = std::max(0., p[j] - q[j]);
        mass += residual[j];
    }
    require(mass > 0, "empty rejection residual");
    for (auto &v : residual)
        v /= mass;
    return sample(residual, rng);
}
static int greedy(const std::vector<float> &logits) {
    require(!logits.empty(), "missing next-token prediction");
    auto it = std::max_element(logits.begin(), logits.end());
    require(std::isfinite(*it), "non-finite prediction");
    return it - logits.begin();
}
std::vector<int> lookup(std::span<const int> prefix, int limit) {
    for (int n = std::min<int>(16, prefix.size() / 2); n >= 2; --n) {
        for (int j = int(prefix.size()) - n - 1; j >= 0; --j) {
            if (std::equal(prefix.end() - n, prefix.end(), prefix.begin() + j)) {
                auto first = prefix.begin() + j + n;
                return {first, first + std::min<ptrdiff_t>(limit, prefix.end() - first)};
            }
        }
    }
    return {};
}
void prefill(Model &m, std::span<const int> tokens, bool with_mtp) {
    while (!tokens.empty()) {
        auto batch = tokens.first(std::min<size_t>(7, tokens.size()));
        m.forward(batch);
        if (with_mtp)
            m.forward(batch, Pass::Align);
        tokens = tokens.subspan(batch.size());
    }
}
std::vector<int> generate_step(Model &m, Sampling options, std::mt19937_64 &rng, int k, bool hybrid,
                               Generation &stats, bool keep_draft) {
    require(k >= 0 && k <= 6, "draft count must be 0..6");
    k = std::min(k, m.capacity - int(m.trunk.tokens.size()) - 1);
    require(k >= 0, "context full");
    stats.steps++;
    bool deterministic = options.temperature == 0;
    std::vector<int> tokens{deterministic ? greedy(m.trunk.logits)
                                          : sample(distribution(m.trunk.logits, options), rng)};
    if (!k) {
        m.forward(tokens);
        if (keep_draft)
            m.forward(tokens, Pass::Align);
        return tokens;
    }
    require(m.trunk.tokens.size() == m.draft.tokens.size(), "unaligned MTP history");
    auto history = m.trunk.tokens;
    history.push_back(tokens[0]);
    auto suffix = hybrid ? lookup(history, k) : std::vector<int>{};
    bool need_mtp = suffix.size() < k;
    if (need_mtp) {
        m.draft.checkpoint();
        m.seed_draft();
    }
    std::vector<Prob> proposal;
    for (int i = 0; i < k; i++) {
        // A suffix covering the entire proposal needs no draft-model passes.
        std::vector<std::vector<float>> next;
        if (need_mtp)
            next = m.forward(std::span(tokens).last(1), Pass::Draft);
        if (i < suffix.size()) {
            if (!deterministic) {
                Prob q(m.vocab);
                q[suffix[i]] = 1;
                proposal.push_back(std::move(q));
            }
            tokens.push_back(suffix[i]);
            stats.lookup_drafts++;
        } else if (deterministic) {
            tokens.push_back(greedy(next[0]));
        } else {
            auto q = distribution(next[0], options);
            tokens.push_back(sample(q, rng));
            proposal.push_back(std::move(q));
        }
    }
    if (need_mtp)
        m.draft.rewind();
    auto target = m.forward(tokens, Pass::Verify);
    for (int i = 0; i < k; i++) {
        int token = tokens[i + 1];
        stats.verified++;
        int verified = deterministic
                           ? greedy(target[i])
                           : verify_token(token, distribution(target[i], options), proposal[i], rng);
        if (verified == token) {
            stats.accepted++;
            continue;
        }
        m.accept_prefix(tokens.size(), i + 1, target[i]);
        m.forward(std::span(tokens).first(i + 1), Pass::Align);
        tokens.resize(i + 2);
        tokens.back() = verified;
        auto replacement = std::span(tokens).last(1);
        m.forward(replacement);
        m.forward(replacement, Pass::Align);
        return tokens;
    }
    m.forward(tokens, Pass::Align);
    return tokens;
}
size_t PrefixCache::restore(Model &m, const std::string &session, std::span<const int> tokens) {
    const auto it = sessions.find(session);
    Entry *hit = nullptr;
    if (it != sessions.end()) {
        auto *n = &it->second;
        size_t at = 0;
        while (at < tokens.size()) {
            auto child = n->children.find(tokens[at]);
            if (child == n->children.end())
                break;
            n = child->second.get();
            if (n->edge.size() > tokens.size() - at ||
                !std::equal(n->edge.begin(), n->edge.end(), tokens.begin() + at))
                break;
            at += n->edge.size();
            if (n->entry)
                hit = n->entry.get();
        }
    }
    if (!hit) {
        m.reset();
        return 0;
    }
    hit->stamp = ++clock;
    m.trunk.restore(hit->trunk);
    m.draft.restore(hit->draft);
    return hit->trunk.tokens.size();
}
void PrefixCache::store(Model &m, const std::string &session) {
    if (m.trunk.tokens.empty())
        return;
    auto entry = std::make_unique<Entry>(Entry{m.trunk.save(), m.draft.save(), 0, ++clock});
    for (auto s : {&entry->trunk, &entry->draft})
        entry->bytes += 4 * (s->tokens.size() + s->data.size() + s->logits.size());
    if (entry->bytes > budget)
        return;
    // Evict whole session trees, including compressed edge storage.
    while (used + entry->bytes > budget && !sessions.empty()) {
        auto oldest = sessions.end();
        uint64_t minimum = UINT64_MAX;
        size_t removed = 0;
        for (auto it = sessions.begin(); it != sessions.end(); ++it) {
            uint64_t latest = 0;
            size_t bytes = 0;
            auto walk = [&](auto &&self, Node &n) -> void {
                if (n.entry) {
                    latest = std::max(latest, n.entry->stamp);
                    bytes += n.entry->bytes;
                }
                for (auto &[key, child] : n.children)
                    self(self, *child);
            };
            walk(walk, it->second);
            if (latest < minimum) {
                minimum = latest;
                oldest = it;
                removed = bytes;
            }
        }
        sessions.erase(oldest);
        used -= removed;
    }
    auto *n = &sessions[session];
    std::span<const int> tail = m.trunk.tokens;
    while (!tail.empty()) {
        auto &link = n->children[tail[0]];
        if (!link) {
            link = std::make_unique<Node>();
            link->edge.assign(tail.begin(), tail.end());
            n = link.get();
            break;
        }
        size_t same = 0;
        while (same < tail.size() && same < link->edge.size() && tail[same] == link->edge[same])
            same++;
        if (same < link->edge.size()) {
            auto old = std::move(link);
            link = std::make_unique<Node>();
            link->edge.assign(tail.begin(), tail.begin() + same);
            old->edge.erase(old->edge.begin(), old->edge.begin() + same);
            int id = old->edge[0];
            link->children[id] = std::move(old);
        }
        n = link.get();
        tail = tail.subspan(same);
    }
    if (n->entry)
        used -= n->entry->bytes;
    used += entry->bytes;
    n->entry = std::move(entry);
}
} // namespace q4
