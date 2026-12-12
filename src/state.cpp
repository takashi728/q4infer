#include "state.h"
namespace q4 {
float *State::alloc(size_t n, size_t row, unsigned period) {
    return regions.emplace_back(std::make_unique<Region>(std::max(n, size_t(1)), row, period))->data.floats();
}
namespace {
// A zero-length prefix visits just the dense recurrent state. Checkpoints
// use that same layout on the device while prefix snapshots include live KV.
size_t visit(const State &state, size_t pos, auto transfer) {
    size_t offset = 0;
    for (const auto &r : state.regions) {
        auto n = r->live(pos);
        if (n)
            transfer(r->data.floats(), offset, n);
        offset += n;
    }
    return offset;
}
size_t words(const State &state, size_t pos) {
    return visit(state, pos, [](float *, size_t, size_t) {});
}
void save_words(const State &state, size_t pos, float *dst) {
    visit(state, pos, [&](const float *src, size_t off, size_t n) {
        check(cudaMemcpyAsync(dst + off, src, n * sizeof(float), cudaMemcpyDefault));
    });
    check(cudaStreamSynchronize(nullptr));
}
void restore_words(State &state, size_t pos, const float *src) {
    visit(state, pos, [&](float *dst, size_t off, size_t n) {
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
    if (!backup)
        backup = std::make_unique<Device>(words(*this, 0) * 4);
    save_words(*this, 0, backup->floats());
    saved_next = next_id;
    saved_length = tokens.size();
    saved_logits = logits;
}
void State::rewind() {
    require(backup && saved_length <= tokens.size(), "missing transaction checkpoint");
    verified_count = 0;
    restore_words(*this, 0, backup->floats());
    next_id = saved_next;
    tokens.resize(saved_length);
    logits = saved_logits;
}
} // namespace q4
