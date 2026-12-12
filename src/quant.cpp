#include "gguf.h"
#include "unpack.cuh"
#include <stdexcept>
namespace q4 {
Format format(unsigned t) {
    // GGUF v3 type IDs are sparse. Zero marks unsupported encodings.
    static constexpr unsigned bytes[] = {4,  2,  18, 20, 0, 0,   22, 0,   34, 0, 0, 0, 144, 176, 210, 0,
                                         66, 74, 0,  0,  0, 110, 0,  136, 1,  0, 4, 0, 0,   0,   2};
    if (t >= std::size(bytes) || !bytes[t])
        throw std::runtime_error("unknown GGUF tensor encoding " + std::to_string(t));
    unsigned block = t < 2 || t >= 24 ? 1 : t < 12 ? 32 : 256;
    return {block, bytes[t]};
}
size_t row_bytes(unsigned t, uint64_t n) {
    auto [block, bytes] = format(t);
    if (!n || n % block || n / block > SIZE_MAX / bytes)
        throw std::runtime_error("invalid quantized row width");
    return n / block * bytes;
}
std::vector<float> unpack(unsigned t, std::span<const uint8_t> row, size_t n) {
    if (row.size() != row_bytes(t, n))
        throw std::runtime_error("quant row length mismatch");
    auto f = format(t);
    std::vector<float> v(n);
    for (size_t j = 0; j < n; ++j)
        v[j] = decode(t, row.data() + j / f.block * f.bytes, j % f.block);
    return v;
}
} // namespace q4
