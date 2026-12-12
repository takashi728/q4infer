#pragma once
#include "speculate.h"
#include "tokenizer.h"
#include <algorithm>
namespace q4 {
// Keep input order while checking options, including the benchmark's legacy draft alias.
struct Options : std::map<std::string, std::string> {
    Options(int argc, char **argv, std::initializer_list<std::string_view> allowed = {},
            std::pair<std::string_view, std::string_view> alias = {}) {
        for (int i = 1; i < argc; i += 2) {
            std::string key = argv[i];
            if (allowed.size() == 0 && key == "--help") {
                emplace(key, "");
                break;
            }
            require(key.starts_with("--") && i + 1 < argc, "expected --option value");
            if (allowed.size())
                require(std::find(allowed.begin(), allowed.end(), key) != allowed.end(),
                        "unknown option " + key);
            (*this)[key == alias.first ? std::string(alias.second) : key] = argv[i + 1];
        }
    }
    std::string value(const std::string &key, std::string fallback = {}) const {
        auto it = find(key);
        return it == end() ? fallback : it->second;
    }
    int integer(const std::string &key, int fallback) const {
        return contains(key) ? std::stoi(at(key)) : fallback;
    }
    std::unique_ptr<Gguf> file(const std::string &key) const {
        return contains(key) ? std::make_unique<Gguf>(at(key)) : nullptr;
    }
};
inline void index_prompt(Generation &g, Model &m, const Tokenizer &tok, const Json &req, size_t prompt_size) {
    g.index.extend(m.trunk.tokens);
    g.set_literals(tok.tool_literals(req));
    auto sources = tok.edit_sources(req, prompt_size * 12);
    if (req.has("speculate_sources")) {
        for (auto &value : req.at("speculate_sources").array()) {
            auto ids = tok.encode(value.str());
            sources.push_back(-1);
            sources.insert(sources.end(), ids.begin(), ids.end());
        }
    }
    g.add_sources(std::move(sources));
}
void serve(Model &, const Tokenizer &, std::string address, int port, int drafts, bool lookup);
} // namespace q4
