#include "speculate.h"
#include <set>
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
static uint64_t extend_hash(uint64_t hash, int token) {
    return hash * 11400714819323198485ull + uint32_t(token) + 1;
}
// Enumerate suffixes ending at the anchor, shortest first, in index hash order.
static void suffixes(std::span<const int> history, int anchor, auto visit) {
    uint64_t hash = extend_hash(1, anchor);
    for (int length = 1;; ++length) {
        visit(length, hash);
        if (length >= 16 || length > history.size())
            return;
        hash = extend_hash(hash, history[history.size() - length]);
    }
}
void Generation::set_literals(const std::vector<std::vector<int>> &patterns) {
    for (auto &ids : patterns)
        for (size_t end = 1; end < ids.size(); end++) {
            uint64_t hash = 1;
            for (size_t n = 0; n < std::min<size_t>(16, end); n++)
                hash = extend_hash(hash, ids[end - 1 - n]);
            literal_tails.try_emplace(hash, ids.begin() + end, ids.begin() + std::min(ids.size(), end + 15));
        }
}
std::vector<int> Generation::literal(std::span<const int> history, int anchor, int limit) const {
    const std::vector<int> *best = nullptr;
    suffixes(history, anchor, [&](int, uint64_t hash) {
        if (auto it = literal_tails.find(hash); it != literal_tails.end())
            best = &it->second;
    });
    if (!best)
        return {};
    return {best->begin(), best->begin() + std::min<size_t>(limit, best->size())};
}
void ContextIndex::extend(std::span<const int> history) {
    for (; indexed < history.size(); ++indexed)
        suffixes(history.first(indexed), history[indexed], [&](int length, uint64_t hash) {
            if (length > 1)
                end_positions[hash] = indexed;
        });
}
std::vector<int> ContextIndex::propose(std::span<const int> history, int anchor, int limit) {
    extend(history);
    int order;
    return match(history, anchor, history, limit, order, true);
}
std::vector<int> ContextIndex::match(std::span<const int> history, int anchor, std::span<const int> source,
                                     int limit, int &order, bool overlap) const {
    order = 0;
    int end = -1;
    suffixes(history, anchor, [&](int length, uint64_t hash) {
        if (length == 1)
            return;
        auto it = end_positions.find(hash);
        if (it != end_positions.end() &&
            (overlap || (it->second + 1 < source.size() && source[it->second + 1] >= 0))) {
            end = it->second;
            order = length;
        }
    });
    if (end < 0)
        return {};
    // Overlapping matches continue periodically through the new anchor.
    std::vector<int> result;
    for (int i = 0; i < limit; ++i) {
        size_t pos = end + 1 + i;
        if (pos < source.size()) {
            if (source[pos] < 0)
                break;
            result.push_back(source[pos]);
        } else if (!overlap)
            break;
        else if (pos == history.size())
            result.push_back(anchor);
        else
            result.push_back(result[pos - history.size() - 1]);
    }
    return result;
}
void prefill(Model &m, std::span<const int> tokens, bool with_mtp) {
    m.update_shortlist(tokens);
    while (!tokens.empty()) {
        auto batch = tokens.first(std::min<size_t>(16, tokens.size()));
        m.predict(batch, Pass::Prefill);
        if (with_mtp && !m.use_flash)
            m.forward(batch, Pass::Align);
        tokens = tokens.subspan(batch.size());
    }
}
std::vector<int> generate_step(Model &m, Sampling options, std::mt19937_64 &rng, int k, bool hybrid,
                               Generation &stats, bool keep_draft) {
    require(k >= 0 && k <= 15, "draft count must be 0..15");
    k = std::min(k, m.capacity - int(m.trunk.tokens.size()) - 1);
    require(k >= 0, "context full");
    require(std::isfinite(options.temperature) && options.temperature >= 0 && options.top_k >= 0 &&
                options.top_p > 0 && options.top_p <= 1,
            "invalid sampling settings");
    stats.steps++;
    bool deterministic = options.temperature == 0;
    int sample_k = deterministic ? 0 : options.top_k ? std::min(options.top_k, m.vocab) : m.vocab;
    auto decide = [&](std::span<const int> input, bool verify) {
        std::vector<double> params;
        if (!deterministic) {
            params = {options.temperature, options.top_p};
            for (size_t j = 0; j < input.size(); j++)
                params.push_back(std::generate_canonical<double, 53>(rng));
        }
        auto decision = m.decide(input, verify, sample_k, params);
        if (!deterministic)
            stats.pending = decision.second;
        return decision;
    };
    auto initial = [&]() {
        if (stats.pending >= 0)
            return stats.pending;
        double params[] = {options.temperature, options.top_p, std::generate_canonical<double, 53>(rng)};
        return m.draw(sample_k, params);
    };
    std::vector<int> tokens{
        deterministic ? (m.trunk.next_id >= 0 ? m.trunk.next_id : greedy(m.current_logits())) : initial()};
    stats.pending = -1;
    if (!k) {
        decide(tokens, false);
        if (keep_draft && !m.use_flash)
            m.forward(tokens, Pass::Align);
        return tokens;
    }
    require(m.use_flash || m.trunk.tokens.size() == m.draft.tokens.size(), "unaligned MTP history");
    if (stats.shortlist_seen < m.trunk.tokens.size()) {
        m.update_shortlist(std::span(m.trunk.tokens).subspan(stats.shortlist_seen));
        stats.shortlist_seen = m.trunk.tokens.size();
    }
    int order = 0, requested = k;
    auto continuation = [&](std::span<const int> query, int anchor, int limit, int &matched, bool repeated) {
        auto result = stats.index.match(query, anchor, m.trunk.tokens, limit, matched, repeated);
        if (!stats.source_tokens.empty()) {
            int edit_order = 0;
            auto edit = stats.edits.match(query, anchor, stats.source_tokens, limit, edit_order);
            if (edit_order >= matched && !edit.empty()) {
                result = std::move(edit);
                matched = edit_order;
            }
        }
        return result;
    };
    std::vector<int> suffix;
    if (hybrid) {
        stats.index.extend(m.trunk.tokens);
        suffix = continuation(m.trunk.tokens, tokens.front(), k, order, true);
        if (order < 4 && m.use_flash)
            suffix.clear();
        if (order < 4 && !m.use_flash && k > 4) {
            k = 4;
            if (suffix.size() > 4)
                suffix.resize(4);
        }
        if (!stats.literal_tails.empty()) {
            auto fixed = stats.literal(m.trunk.tokens, tokens.front(), k);
            if (!fixed.empty())
                suffix = std::move(fixed);
        }
    }
    bool from_lookup = !suffix.empty();
    if (m.use_flash && !suffix.empty())
        k = std::min<int>(k, suffix.size());
    if (m.use_flash && suffix.empty()) {
        suffix = m.diffuse(tokens.front(), k);
        k = suffix.size();
        from_lookup = false;
    }
    if (!m.use_flash && suffix.size() < k) {
        stats.lookup_drafts += suffix.size();
        from_lookup = false;
        suffix = m.chain(tokens.front(), k, suffix);
    }
    if (from_lookup)
        stats.lookup_drafts += suffix.size();
    if (hybrid && !from_lookup && requested > k) {
        // Complete a neural draft once it rejoins an indexed code span.
        // Only the suffix of the hypothetical branch is needed for matching.
        auto history = std::span(m.trunk.tokens);
        auto tail = history.last(std::min<size_t>(16, history.size()));
        std::vector<int> query(tail.begin(), tail.end());
        query.push_back(tokens.front());
        query.insert(query.end(), suffix.begin(), suffix.end() - 1);
        int matched = 0;
        auto extra = continuation(query, suffix.back(), requested - k, matched, false);
        if (matched >= 3) {
            suffix.insert(suffix.end(), extra.begin(), extra.end());
            stats.lookup_drafts += extra.size();
            k = suffix.size();
        }
    }
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
    // With a point proposal, matching a target draw accepts with probability
    // p(candidate). On mismatch the draw already has the residual distribution.
    std::mt19937_64 before;
    if (!deterministic)
        before = rng;
    auto [keep, replacement_id] = decide(tokens, true);
    stats.accepted += keep - 1;
    stats.verified += std::min(keep, k);
    if (keep < tokens.size()) {
        if (!deterministic) {
            rng = before;
            for (int j = 0; j < keep; j++)
                std::generate_canonical<double, 53>(rng);
        }
        int i = keep - 1;
        m.accept_prefix(tokens.size(), keep, {});
        if (!m.use_flash)
            m.forward(std::span(tokens).first(i + 1), Pass::Align);
        // Keep the correction as the next anchor. Its target forward then
        // shares the next verify batch instead of requiring a second pass.
        tokens.resize(keep);
        if (deterministic)
            m.trunk.next_id = replacement_id;
        else
            stats.pending = replacement_id;
        return tokens;
    }
    if (!m.use_flash)
        m.forward(tokens, Pass::Align);
    return tokens;
}
PrefixCache::Node *PrefixCache::find(const std::string &session, std::span<const int> tokens) {
    const auto it = sessions.find(session);
    Node *hit = nullptr;
    if (it != sessions.end()) {
        auto *n = &it->second.root;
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
                hit = n;
        }
    }
    return hit;
}
size_t PrefixCache::restore(Model &m, const std::string &session, std::span<const int> tokens,
                            const std::string &parent, const std::string &owner_id) {
    auto *hit = find(session, tokens);
    auto key = session;
    if (!parent.empty()) {
        for (auto &[name, tree] : sessions) {
            if (tree.owner_id != parent)
                continue;
            auto *candidate = find(name, tokens);
            if (candidate && (!hit || candidate->entry->trunk.tokens.size() > hit->entry->trunk.tokens.size())) {
                hit = candidate;
                key = name;
            }
        }
    }
    if (!hit) {
        m.reset();
        return 0;
    }
    sessions.at(key).stamp = ++clock;
    auto entry = hit->entry;
    m.trunk.restore(entry->trunk);
    m.draft.restore(entry->draft);
    if (key != session)
        link(session, owner_id, entry);
    return entry->trunk.tokens.size();
}
size_t PrefixCache::clear(std::optional<std::string> owner) {
    return std::erase_if(sessions, [&](const auto &it) { return !owner || it.second.owner_id == *owner; });
}
void PrefixCache::store(Model &m, const std::string &session, const std::string &owner_id,
                        const std::string &parent) {
    if (m.trunk.tokens.empty())
        return;
    size_t bytes = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
    if (bytes > budget)
        return;
    auto *existing = find(session, m.trunk.tokens);
    size_t replaced = 0;
    if (existing && existing->entry->trunk.tokens.size() == m.trunk.tokens.size()) {
        if (existing->entry.use_count() > 1)
            return; // Both branches already point to this exact checkpoint.
        replaced = existing->entry->bytes;
    }
    if (!parent.empty()) {
        size_t protected_bytes = 0;
        std::set<const Entry *> seen;
        auto charge = [&](auto &self, const Node &n) -> void {
            if (n.entry && seen.insert(n.entry.get()).second)
                protected_bytes += n.entry->bytes;
            for (auto &[id, child] : n.children)
                self(self, *child);
        };
        for (auto &[name, tree] : sessions)
            if (tree.owner_id == parent)
                charge(charge, tree.root);
        if (!fits(protected_bytes, bytes, budget))
            return;
    }
    // Charge the net replacement before evicting other sessions.
    while (!fits(used - replaced, bytes, budget) && !sessions.empty()) {
        // Evict inactive sessions first, in order of last successful access.
        auto oldest = std::min_element(sessions.begin(), sessions.end(), [&](const auto &a, const auto &b) {
            auto priority = [&](const auto &s) {
                return std::tuple{!parent.empty() && s.second.owner_id == parent, s.first == session,
                                  s.second.stamp};
            };
            return priority(a) < priority(b);
        });
        if (oldest->first == session)
            replaced = 0;
        sessions.erase(oldest);
    }
    link(session, owner_id, std::make_shared<Entry>(m, bytes, used));
}
void PrefixCache::link(const std::string &session, const std::string &owner_id, std::shared_ptr<Entry> entry) {
    auto &owner = sessions[session];
    owner.owner_id = owner_id;
    auto *n = &owner.root;
    std::span<const int> tail = entry->trunk.tokens;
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
    owner.stamp = ++clock;
    n->entry = std::move(entry);
}
} // namespace q4
