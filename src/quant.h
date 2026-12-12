#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
namespace q4 {
struct Format {
    unsigned block, bytes;
};
Format format(unsigned type);
size_t row_bytes(unsigned type, uint64_t columns);
std::vector<float> unpack(unsigned type, std::span<const uint8_t> row, size_t columns);
} // namespace q4
