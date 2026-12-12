#include "ple.h"
#include <algorithm>
#include <unistd.h>
namespace q4 {
Ple::Ple(const Gguf &g)
    : heads_per(g.integer("qwen4exp.ple.heads_per_ngram")), eos(g.integer("qwen4exp.ple.eos_token_id")),
      multipliers(g.array("qwen4exp.ple.layer_multipliers")), offsets(g.array("qwen4exp.ple.head_offsets")),
      sizes(g.array("qwen4exp.ple.head_vocab_sizes")) {
    auto &t = g.tensors.at("per_layer_token_embd.weight");
    auto f = format(t.type);
    require(t.dims.size() == 2 && (t.type == 2 || t.type == 3 || t.type == 6 || t.type == 8 || t.type <= 1),
            "invalid PLE table");
    require(heads_per > 0 && multipliers.size() >= 2 &&
                sizes.size() == (multipliers.size() - 1) * heads_per && sizes.size() == offsets.size(),
            "invalid PLE metadata");
    for (size_t h = 0; h < sizes.size(); h++)
        require(sizes[h] && offsets[h] < t.rows() && sizes[h] <= t.rows() - offsets[h],
                "invalid PLE head range");
    matrix = {nullptr, int(t.dims[0]), int(t.rows()), 1, int(t.type), int(f.bytes), int(f.block), 1};
    slots = std::min<size_t>(t.rows(), (256ul << 20) / (4 * matrix.cols));
    require(slots > 0, "PLE row too wide");
    cache = std::make_unique<Device>(size_t(slots) * matrix.cols * 4);
    tags = std::make_unique<Device>(size_t(slots) * 8);
    check(cudaMemset(tags->p, 255, size_t(slots) * 8));
    auto addr = reinterpret_cast<uintptr_t>(t.data.data()),
         start = addr & ~(uintptr_t(sysconf(_SC_PAGESIZE)) - 1);
    check(cudaHostRegister(reinterpret_cast<void *>(start), addr - start + t.data.size(),
                           cudaHostRegisterMapped));
    registration = reinterpret_cast<void *>(start);
    void *device;
    auto err = cudaHostGetDevicePointer(&device, registration, 0);
    if (err != cudaSuccess) {
        cudaHostUnregister(registration);
        check(err);
    }
    mapped = static_cast<uint8_t *>(device) + (addr - start);
}
Ple::~Ple() {
    if (registration)
        cudaHostUnregister(registration);
}
std::vector<uint64_t> Ple::hash(std::span<const int> tokens) const {
    require(!tokens.empty(), "empty PLE context");
    uint64_t v = uint64_t(tokens.back()) * multipliers[0];
    bool cut = false;
    std::vector<uint64_t> rows;
    for (size_t i = 1; i < multipliers.size(); i++) {
        int prev = i < tokens.size() ? tokens[tokens.size() - 1 - i] : eos;
        cut |= prev == eos;
        v ^= uint64_t(cut ? eos : prev) * multipliers[i];
        for (int j = 0; j < heads_per; j++) {
            auto h = rows.size();
            rows.push_back(offsets[h] + v % sizes[h]);
        }
    }
    return rows;
}
void Ple::gather(Stream s, const uint64_t *ids, float *out) const {
    gather_ple(s, matrix, mapped, ids, cache->floats(), (uint64_t *)tags->p, out, sizes.size(), slots);
}
} // namespace q4
