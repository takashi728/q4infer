#include "quant.h"
#include "unpack.cuh"
#include <stdexcept>
namespace q4 {
Format format(unsigned t) {
    switch (t) {
    case 0:
    case 26:
        return {1, 4};
    case 1:
    case 30:
        return {1, 2};
    case 24:
        return {1, 1};
    case 2:
        return {32, 18};
    case 3:
        return {32, 20};
    case 6:
        return {32, 22};
    case 8:
        return {32, 34};
    case 12:
        return {256, 144};
    case 13:
        return {256, 176};
    case 14:
        return {256, 210};
    case 16:
        return {256, 66};
    case 17:
        return {256, 74};
    case 21:
        return {256, 110};
    case 23:
        return {256, 136};
    default:
        throw std::runtime_error("unknown GGUF tensor encoding " + std::to_string(t));
    }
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
