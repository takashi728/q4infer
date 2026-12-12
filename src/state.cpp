#include "state.h"
namespace q4 {
float *State::alloc(size_t n, size_t row, unsigned period) {
    return regions.emplace_back(std::make_unique<Region>(std::max(n, size_t(1)), row, period))->data.floats();
}
size_t State::snapshot_bytes() const {
    size_t words = tokens.size() + logits.size();
    for (auto &r : regions)
        words += r->live(tokens.size());
    return words * 4;
}
Snapshot State::save() const {
    Snapshot snap{next_id, tokens, {}, logits};
    size_t size = 0;
    for (auto &r : regions)
        size += r->live(tokens.size());
    snap.data.resize(size);
    size_t at = 0;
    for (auto &r : regions) {
        auto n = r->live(tokens.size());
        if (n)
            check(cudaMemcpyAsync(snap.data.data() + at, r->data.p, 4 * n, cudaMemcpyDeviceToHost));
        at += n;
    }
    check(cudaStreamSynchronize(nullptr));
    return snap;
}
void State::restore(const Snapshot &snap) {
    size_t n = 0;
    for (auto &r : regions)
        n += r->live(snap.tokens.size());
    require(n == snap.data.size(), "snapshot shape mismatch");
    verified_count = 0;
    size_t at = 0;
    for (auto &r : regions) {
        auto len = r->live(snap.tokens.size());
        if (len)
            check(cudaMemcpyAsync(r->data.p, snap.data.data() + at, 4 * len, cudaMemcpyHostToDevice));
        at += len;
    }
    check(cudaStreamSynchronize(nullptr));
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
    size_t words = 0;
    for (auto &r : regions)
        if (!r->stride)
            words += r->words;
    if (!backup)
        backup = std::make_unique<Device>(words * 4);
    size_t at = 0;
    for (auto &r : regions)
        if (!r->stride) {
            check(cudaMemcpy(backup->floats() + at, r->data.p, r->words * 4, cudaMemcpyDeviceToDevice));
            at += r->words;
        }
    saved_next = next_id;
    saved_length = tokens.size();
    saved_logits = logits;
}
void State::rewind() {
    require(backup && saved_length <= tokens.size(), "missing transaction checkpoint");
    verified_count = 0;
    size_t at = 0;
    for (auto &r : regions)
        if (!r->stride) {
            check(cudaMemcpy(r->data.p, backup->floats() + at, r->words * 4, cudaMemcpyDeviceToDevice));
            at += r->words;
        }
    next_id = saved_next;
    tokens.resize(saved_length);
    logits = saved_logits;
}
} // namespace q4
