#include "state.h"
namespace q4 {
float *State::alloc(size_t n, size_t row, unsigned period) {
    return regions.emplace_back(std::make_unique<Region>(std::max(n, size_t(1)), row, period))->data.floats();
}
float *State::ring(size_t rows, size_t stride, size_t history, bool incomplete) {
    require(history && history <= rows && stride, "invalid history ring");
    auto *data = alloc(rows * stride, stride);
    regions.back()->history = history;
    regions.back()->incomplete = incomplete;
    return data;
}
namespace {
size_t visit(const State &state, size_t pos, bool transaction, auto transfer) {
    size_t offset = 0;
    for (const auto &r : state.regions) {
        auto copy = [&](size_t first, size_t n) {
            if (n)
                transfer(r->data.floats() + first, offset, n);
            offset += n;
        };
        if (r->history) {
            size_t rows = r->words / r->stride;
            size_t live = r->incomplete ? pos % r->history : std::min(pos, r->history);
            size_t start = (pos - live) % rows, first = std::min(live, rows - start);
            copy(start * r->stride, first * r->stride);
            copy(0, (live - first) * r->stride);
        } else if (!transaction || !r->stride)
            copy(0, r->live(pos));
    }
    return offset;
}
size_t words(const State &state, size_t pos, bool transaction = false) {
    return visit(state, pos, transaction, [](float *, size_t, size_t) {});
}
void save_words(const State &state, size_t pos, float *dst, bool transaction = false) {
    visit(state, pos, transaction, [&](const float *src, size_t off, size_t n) {
        check(cudaMemcpyAsync(dst + off, src, n * sizeof(float), cudaMemcpyDefault));
    });
    check(cudaStreamSynchronize(nullptr));
}
void restore_words(State &state, size_t pos, const float *src, bool transaction = false) {
    visit(state, pos, transaction, [&](float *dst, size_t off, size_t n) {
        check(cudaMemcpyAsync(dst, src + off, n * sizeof(float), cudaMemcpyDefault));
    });
    check(cudaStreamSynchronize(nullptr));
}
} // namespace
size_t State::snapshot_bytes() const {
    return 4 * (tokens.size() + logits.size() + words(*this, tokens.size()));
}
Snapshot State::save() const {
    Snapshot snap{next_id, tokens, {}, logits};
    snap.data.resize(words(*this, tokens.size()));
    save_words(*this, tokens.size(), snap.data.data());
    return snap;
}
void State::restore(const Snapshot &snap) {
    require(words(*this, snap.tokens.size()) == snap.data.size(), "snapshot shape mismatch");
    verified_count = 0;
    restore_words(*this, snap.tokens.size(), snap.data.data());
    next_id = snap.next_id;
    logits = snap.logits;
    tokens = snap.tokens;
}
void State::reset() {
    verified_count = 0;
    for (auto &r : regions)
        if (!r->stride)
            check(cudaMemset(r->data.p, 0, r->words * 4));
    next_id = -1;
    tokens.clear();
    logits.clear();
}
void State::checkpoint() {
    auto n = words(*this, tokens.size(), true);
    if (!backup || n > backup_words) {
        backup_words = std::max(size_t(1), n);
        backup = std::make_unique<Device>(backup_words * 4);
    }
    save_words(*this, tokens.size(), backup->floats(), true);
    saved_next = next_id;
    saved_length = tokens.size();
    saved_logits = logits;
}
void State::rewind() {
    require(backup && saved_length <= tokens.size(), "missing transaction checkpoint");
    verified_count = 0;
    restore_words(*this, saved_length, backup->floats(), true);
    next_id = saved_next;
    tokens.resize(saved_length);
    logits = saved_logits;
}
} // namespace q4
