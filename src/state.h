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
struct PinnedWords {
    struct Release {
        void operator()(float *p) const {
            if (p)
                cudaFreeHost(p);
        }
    };
    std::unique_ptr<float, Release> storage;
    size_t words = 0;
    void resize(size_t n) {
        float *p = nullptr;
        if (n)
            check(cudaMallocHost(&p, n * sizeof(float)));
        storage.reset(p);
        words = n;
    }
    size_t size() const { return words; }
    float *data() { return storage.get(); }
    const float *data() const { return storage.get(); }
};
struct Snapshot {
    int next_id;
    std::vector<int> tokens;
    PinnedWords data;
    std::vector<float> logits;
};
struct State {
    int next_id = -1;
    std::vector<int> tokens;
    std::vector<float> logits;
    std::vector<std::unique_ptr<Region>> regions;
    float *alloc(size_t words, size_t stride = 0, unsigned period = 1);
    size_t snapshot_bytes() const;
    Snapshot save() const;
    void restore(const Snapshot &);
    void reset();
    void checkpoint();
    void rewind();

  private:
    friend class Model;
    // Borrowed from the current verification graph until its workspace is reused.
    int verified_count = 0, retained_count = 0;
    const float *verified_rows = nullptr;
    std::unique_ptr<Device> backup;
    int saved_next = -1;
    size_t saved_length = 0;
    std::vector<float> saved_logits;
};
} // namespace q4
