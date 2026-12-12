#pragma once
#include "gpu.h"
namespace q4 {
struct Ple {
    explicit Ple(const Gguf &);
    static size_t cache_slots(size_t rows, uint32_t cols) {
        return std::min(rows, (256ul << 20) / (sizeof(float) * size_t(cols)));
    }
    ~Ple();
    void gather(Stream, const uint64_t *ids, float *out) const;
    std::vector<uint64_t> hash(std::span<const int> tokens) const;
    Matrix matrix{};
    int heads_per, eos, slots;
    std::vector<uint64_t> multipliers, offsets, sizes;
    const uint8_t *mapped = nullptr;
    void *registration = nullptr;
    std::unique_ptr<Device> cache, tags;
};
} // namespace q4
