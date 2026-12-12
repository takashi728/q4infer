#pragma once
#include "json.h"
#include <unordered_map>
namespace q4 {
std::string reasoning_effort(const Json &);
struct QuotedString {
    bool quoted = false, escaped = false;
    void consume(char c) {
        if (escaped)
            escaped = false;
        else if (quoted && c == '\\')
            escaped = true;
        else if (c == '"')
            quoted = !quoted;
    }
};
// A named call ends at the outer JSON object, even when a token includes trailing text.
class NamedToolBoundary {
  public:
    size_t consume(std::string_view piece) {
        if (complete)
            return 0;
        for (size_t i = 0; i < piece.size(); ++i) {
            char c = piece[i];
            if (string.quoted || (depth && c == '"'))
                string.consume(c);
            else if (c == '{')
                ++depth;
            else if (depth && c == '}' && --depth == 0) {
                complete = true;
                return i + 1;
            }
        }
        return piece.size();
    }
    bool complete{};

  private:
    int depth{};
    QuotedString string;
};

class Tokenizer {
  public:
    explicit Tokenizer(const Gguf &);
    std::vector<int> chat(const Json &, size_t *schema_end = nullptr) const;
    std::vector<int> edit_sources(const Json &, size_t budget) const;
    std::vector<int> forced_tool_prefix(const Json &) const;
    std::vector<std::vector<int>> tool_literals(const Json &) const;
    std::vector<int> encode(std::string_view) const;
    const std::string &decode(int i) const { return decoded.at(i); }
    int eos;

  private:
    void append(std::vector<int> &, std::string_view, bool marker = false) const;
    std::vector<std::string> decoded;
    std::unordered_map<std::string, int> pieces, special;
    std::unordered_map<uint64_t, int> ranks;
};
} // namespace q4
