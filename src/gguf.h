#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <map>
#include <memory>
#include <string>
#include <variant>
namespace q4 {
struct Format {
    unsigned block, bytes;
};
Format format(unsigned type);
size_t row_bytes(unsigned type, uint64_t columns);
std::vector<float> unpack(unsigned type, std::span<const uint8_t> row, size_t columns);
using Meta = std::variant<uint64_t, double, std::string, std::vector<uint64_t>, std::vector<double>,
                          std::vector<std::string>>;
struct Tensor {
    unsigned type;
    std::vector<uint64_t> dims;
    std::span<const uint8_t> data;
    uint64_t rows() const { return data.size() / row_bytes(type, dims.at(0)); }
    std::vector<float> row(size_t i) const;
};
struct Gguf {
    Gguf() = default;
    explicit Gguf(const std::string &path);
    std::map<std::string, Meta> metadata;
    std::map<std::string, Tensor> tensors;
    uint64_t integer(const std::string &key) const;
    double number(const std::string &key) const;
    const std::vector<uint64_t> &array(const std::string &key) const;

  private:
    std::vector<std::shared_ptr<void>> maps;
};
void require(bool condition, const std::string &message);
} // namespace q4
