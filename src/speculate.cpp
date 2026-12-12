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
static uint64_t extend_hash(uint64_t hash, int token) {
    return hash * 11400714819323198485ull + uint32_t(token) + 1;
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
    uint64_t hash = extend_hash(1, anchor);
    const std::vector<int> *best = nullptr;
    for (int n = 0;; n++) {
        auto it = literal_tails.find(hash);
        if (it != literal_tails.end())
            best = &it->second;
        if (n == 15 || n == history.size())
            break;
        hash = extend_hash(hash, history[history.size() - n - 1]);
    }
    if (!best)
        return {};
    return {best->begin(), best->begin() + std::min<size_t>(limit, best->size())};
}
void ContextIndex::extend(std::span<const int> history) {
    for (; indexed < history.size(); ++indexed) {
        uint64_t hash = 1;
        for (int n = 0; n < 16 && size_t(n) <= indexed; ++n) {
            hash = extend_hash(hash, history[indexed - n]);
            if (n >= 1)
                end_positions[hash] = indexed;
        }
    }
}
std::vector<int> ContextIndex::propose(std::span<const int> history, int anchor, int limit) {
    extend(history);
    int order;
    return match(history, anchor, history, limit, order, true);
}
std::vector<int> ContextIndex::match(std::span<const int> history, int anchor, std::span<const int> source,
                                     int limit, int &order, bool overlap) const {
    order = 0;
    uint64_t hash = extend_hash(1, anchor);
    int end = -1;
    for (int n = 1; n < 16 && n <= history.size(); ++n) {
        hash = extend_hash(hash, history[history.size() - n]);
        auto it = end_positions.find(hash);
        if (it != end_positions.end() &&
            (overlap || (it->second + 1 < source.size() && source[it->second + 1] >= 0))) {
            end = it->second;
            order = n + 1;
        }
    }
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
PrefixCache::Entry *PrefixCache::find(const std::string &session, std::span<const int> tokens) {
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
    return hit;
}
size_t PrefixCache::restore(Model &m, const std::string &session, std::span<const int> tokens) {
    auto *hit = find(session, tokens);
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
    size_t bytes = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
    if (bytes > budget)
        return;
    auto *existing = find(session, m.trunk.tokens);
    size_t replaced =
        existing && existing->trunk.tokens.size() == m.trunk.tokens.size() ? existing->bytes : 0;
    // Charge the net replacement before evicting other sessions.
    while (!fits(used - replaced, bytes, budget) && !sessions.empty()) {
        auto oldest = sessions.end();
        uint64_t minimum = UINT64_MAX;
        size_t removed = 0;
        for (auto it = sessions.begin(); it != sessions.end(); ++it) {
            if (it->first == session && sessions.size() > 1)
                continue;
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
        if (oldest->first == session)
            replaced = 0;
        sessions.erase(oldest);
        used -= removed;
    }
    auto entry = std::make_unique<Entry>(Entry{m.trunk.save(), m.draft.save(), bytes, ++clock});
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
