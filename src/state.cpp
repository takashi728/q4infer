#include "state.h"
namespace q4 {
float *State::alloc(size_t n, size_t row, unsigned period) {
    return regions.emplace_back(std::make_unique<Region>(std::max(n, size_t(1)), row, period))->data.floats();
}
Snapshot State::save() const {
    Snapshot snap{tokens, {}, logits};
    size_t size = 0;
    for (auto &r : regions)
        size += r->live(tokens.size());
    snap.data.resize(size);
    size_t at = 0;
    for (auto &r : regions) {
        auto n = r->live(tokens.size());
        if (n)
            check(cudaMemcpy(snap.data.data() + at, r->data.p, 4 * n, cudaMemcpyDeviceToHost));
        at += n;
    }
    return snap;
}
void State::restore(const Snapshot &snap) {
    size_t n = 0;
    for (auto &r : regions)
        n += r->live(snap.tokens.size());
    require(n == snap.data.size(), "snapshot shape mismatch");
    size_t at = 0;
    for (auto &r : regions) {
        auto len = r->live(snap.tokens.size());
        if (len)
            check(cudaMemcpy(r->data.p, snap.data.data() + at, 4 * len, cudaMemcpyHostToDevice));
        at += len;
    }
    logits = snap.logits;
    tokens = snap.tokens;
}
void State::reset() {
    for (auto &r : regions)
        if (!r->stride)
            check(cudaMemset(r->data.p, 0, r->words * 4));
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
    saved_length = tokens.size();
    saved_logits = logits;
}
void State::rewind() {
    require(backup && saved_length <= tokens.size(), "missing transaction checkpoint");
    size_t at = 0;
    for (auto &r : regions)
        if (!r->stride) {
            check(cudaMemcpy(r->data.p, backup->floats() + at, r->words * 4, cudaMemcpyDeviceToDevice));
            at += r->words;
        }
    tokens.resize(saved_length);
    logits = saved_logits;
}
} // namespace q4
