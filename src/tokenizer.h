#pragma once
#include "json.h"
#include <unordered_map>
namespace q4 {
std::string reasoning_effort(const Json &);
class Tokenizer {
  public:
    explicit Tokenizer(const Gguf &);
    std::vector<int> chat(const Json &) const;
    std::vector<int> encode(std::string_view) const;
    const std::string &decode(int i) const { return decoded.at(i); }
    int eos;

  private:
    std::vector<std::string> decoded;
    std::unordered_map<std::string, int> pieces, special;
    std::unordered_map<uint64_t, int> ranks;
};
} // namespace q4
