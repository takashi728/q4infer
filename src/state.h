#pragma once
#include "gpu.h"
namespace q4 {
// Strided append-only arrays snapshot just their live prefix. Ring histories
// and recurrent state use stride zero and are always saved in full.
struct Region {
    Device data;
    size_t words, stride;
    unsigned period;
    Region(size_t n, size_t row = 0, unsigned tokens = 1)
        : data(4 * n), words(n), stride(row), period(tokens) {
        check(cudaMemset(data.p, 0, 4 * n));
    }
    size_t live(size_t pos) const { return stride ? std::min(words, (pos / period) * stride) : words; }
};
struct Snapshot {
    std::vector<int> tokens;
    std::vector<float> data, logits;
};
struct State {
    std::vector<int> tokens;
    std::vector<float> logits;
    std::vector<std::unique_ptr<Region>> regions;
    float *alloc(size_t words, size_t stride = 0, unsigned period = 1);
    Snapshot save() const;
    void restore(const Snapshot &);
    void reset();
    void checkpoint();
    void rewind();

  private:
    std::unique_ptr<Device> backup;
    size_t saved_length = 0;
    std::vector<float> saved_logits;
};
} // namespace q4
