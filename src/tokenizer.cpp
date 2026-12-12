#include "tokenizer.h"
#include <array>
#include <regex>
#include <algorithm>
#include <queue>
namespace q4 {
namespace {
Utf8Scalar rune(std::string_view s) {
    require(!s.empty(), "truncated UTF-8");
    auto scalar = read_scalar(s);
    require(scalar.valid, "invalid UTF-8 scalar");
    return scalar;
}
struct Range {
    uint32_t start, end;
    char category;
};
// Unicode general categories L, M, N and White_Space, independent of locale.
constexpr std::string_view encoded_ranges =
#include "unicode_ranges.inc"
    ;
constexpr auto ranges = [] {
    std::array<Range, 1152> result{};
    size_t offset = 0;
    auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    auto integer = [&] {
        unsigned value = 0, byte;
        for (int shift = 0;; shift += 7) {
            byte = nibble(encoded_ranges.at(offset)) * 16 + nibble(encoded_ranges.at(offset + 1));
            offset += 2;
            value |= (byte & 127) << shift;
            if (byte < 128)
                return value;
        }
    };
    unsigned next = 0;
    for (auto &range : result) {
        unsigned first = next + integer(), packed = integer();
        range = {first, first + (packed >> 2), "LMNS"[packed & 3]};
        next = range.end + 1;
    }
    if (offset != encoded_ranges.size())
        throw "invalid Unicode range table";
    return result;
}();
char category(unsigned c) {
    auto it = std::lower_bound(std::begin(ranges), std::end(ranges), c,
                               [](Range r, unsigned key) { return r.end < key; });
    return it != std::end(ranges) && it->start <= c ? it->category : 'P';
}
size_t piece_length(std::string_view s) {
    if (s[0] == '\'')
        for (std::string_view end : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
            if (s.size() >= end.size() &&
                std::equal(end.begin(), end.end(), s.begin(),
                           [](char l, unsigned char r) { return l == std::tolower(r); }))
                return end.size();
        }
    auto first = rune(s);
    char cat = category(first.value);
    size_t at = 0;
    auto group = [&](std::string_view cats) {
        while (at < s.size()) {
            auto r = rune(s.substr(at));
            if (cats.find(category(r.value)) == cats.npos)
                break;
            at += r.bytes;
        }
    };
    if (cat != 'L' && cat != 'N' && first.value != '\r' && first.value != '\n' && s.size() > first.bytes) {
        auto next = category(rune(s.substr(first.bytes)).value);
        if (next == 'L' || next == 'M')
            at = first.bytes;
    }
    group("LM");
    if (at)
        return at;
    if (cat == 'N')
        return first.bytes;
    if (first.value == ' ' && s.size() > 1 && category(rune(s.substr(1)).value) == 'P')
        at = 1;
    group("P");
    if (at) {
        while (at < s.size() && (s[at] == '\r' || s[at] == '\n'))
            at++;
        return at;
    }
    size_t last_newline = 0, previous = 0;
    while (at < s.size()) {
        auto r = rune(s.substr(at));
        if (category(r.value) != 'S')
            break;
        previous = at;
        at += r.bytes;
        if (r.value == '\n' || r.value == '\r')
            last_newline = at;
    }
    return last_newline ? last_newline : at < s.size() && previous ? previous : at;
}
uint64_t pair_id(int a, int b) { return uint64_t(unsigned(a)) << 32 | unsigned(b); }
std::string content(const Json &message) {
    if (!message.has("content") || message.at("content").value.index() == 0)
        return {};
    auto &v = message.at("content");
    if (v.value.index() == 3)
        return v.str();
    std::string s;
    for (auto &item : v.array()) {
        if (item.value.index() == 3)
            s += item.str();
        else {
            require(item.text("type") == "text", "text content required");
            s += item.text("text");
        }
    }
    return s;
}
} // namespace
Tokenizer::Tokenizer(const Gguf &g) : eos(g.integer("tokenizer.ggml.eos_token_id")) {
    auto &vocab = std::get<std::vector<std::string>>(g.metadata.at("tokenizer.ggml.tokens"));
    auto &types = g.array("tokenizer.ggml.token_type");
    require(vocab.size() == types.size(), "token type count mismatch");
    std::unordered_map<unsigned, char> byte;
    int next = 256;
    for (int c = 0; c < 256; c++) {
        int code = c >= 33 && c <= 126 || c >= 161 && c <= 172 || c >= 174 ? c : next++;
        byte[code] = char(c);
    }
    std::unordered_map<std::string, int> symbols;
    for (size_t i = 0; i < vocab.size(); i++) {
        symbols.emplace(vocab[i], i);
        if (types[i] == 3 || types[i] == 4) {
            special[vocab[i]] = i;
            decoded.push_back(vocab[i]);
            continue;
        }
        std::string raw;
        std::string_view v = vocab[i];
        while (!v.empty()) {
            auto r = rune(v);
            v.remove_prefix(r.bytes);
            if (!byte.contains(r.value)) {
                raw.clear();
                break;
            }
            raw += byte.at(r.value);
        }
        decoded.push_back(raw);
        if (!raw.empty())
            pieces.emplace(raw, i);
    }
    int rank = 0;
    for (auto &merge : std::get<std::vector<std::string>>(g.metadata.at("tokenizer.ggml.merges"))) {
        auto pos = merge.find(' ');
        require(pos != merge.npos, "invalid BPE merge");
        ranks[pair_id(symbols.at(merge.substr(0, pos)), symbols.at(merge.substr(pos + 1)))] = rank++;
    }
}
std::vector<int> Tokenizer::encode(std::string_view s) const {
    std::vector<int> result;
    while (!s.empty()) {
        size_t len = piece_length(s);
        require(len > 0, "tokenization failure");
        std::string part(s.substr(0, len));
        s.remove_prefix(len);
        if (auto it = pieces.find(part); it != pieces.end()) {
            result.push_back(it->second);
            continue;
        }
        struct Link {
            int id, prev, next;
        };
        std::vector<Link> links;
        for (char c : part) {
            int i = links.size();
            links.push_back({pieces.at(std::string(1, c)), i - 1, i + 1});
        }
        using Item = std::tuple<int, int, int, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> heap;
        auto enqueue = [&](int i) {
            if (i < 0 || links[i].next >= links.size())
                return;
            int j = links[i].next, a = links[i].id, b = links[j].id;
            if (auto it = ranks.find(pair_id(a, b)); it != ranks.end())
                heap.emplace(it->second, i, a, b);
        };
        for (int i = 0; i < links.size(); i++)
            enqueue(i);
        while (!heap.empty()) {
            auto [r, i, a, b] = heap.top();
            heap.pop();
            auto &l = links[i];
            if (l.id != a || l.next >= links.size() || links[l.next].id != b)
                continue;
            auto &right = links[l.next];
            l.id = pieces.at(decoded[a] + decoded[b]);
            right.id = -1;
            l.next = right.next;
            if (l.next < links.size())
                links[l.next].prev = i;
            enqueue(l.prev);
            enqueue(i);
        }
        for (int i = 0; i < links.size(); i = links[i].next)
            result.push_back(links[i].id);
    }
    return result;
}
std::string reasoning_effort(const Json &req) {
    auto &controls = req.has("chat_template_kwargs") ? req.at("chat_template_kwargs") : req;
    auto effort = controls.text("reasoning_effort", req.text("reasoning_effort"));
    if (effort == "none")
        effort = "off";
    else if (effort == "minimal")
        effort = "low";
    else if (effort == "medium")
        effort = "high";
    else if (effort == "max")
        effort = "xhigh";
    if (controls.has("enable_thinking")) {
        bool enabled = controls.flag("enable_thinking");
        require(effort.empty() || enabled == (effort != "off"), "conflicting reasoning controls");
        if (!enabled)
            effort = "off";
    }
    if (effort.empty())
        effort = "high";
    require(effort == "off" || effort == "low" || effort == "high" || effort == "xhigh",
            "invalid reasoning effort");
    return effort;
}
std::vector<int> Tokenizer::edit_sources(const Json &req, size_t budget) const {
    std::vector<std::pair<std::string, std::string>> edits;
    std::vector<std::string> bodies;
    static const std::regex rename(R"(\brename\s+([A-Za-z_][A-Za-z_0-9]*)\s+to\s+([A-Za-z_][A-Za-z_0-9]*))",
                                   std::regex::icase);
    static const std::regex replace(
        R"rx(['"`]([^'"`\n]{1,128})['"`]\s+(?:to|with)\s+['"`]([^'"`\n]{1,128})['"`])rx", std::regex::icase);
    for (auto &msg : req.at("messages").array()) {
        std::string body = content(msg);
        if (msg.text("role") == "user") {
            auto instruction = body.substr(0, body.find('\n'));
            for (auto pat : {&rename, &replace}) {
                std::smatch m;
                if (std::regex_search(instruction, m, *pat))
                    edits.emplace_back(m[1], m[2]);
            }
        }
        if (msg.has("tool_calls"))
            for (auto &call : msg.at("tool_calls").array()) {
                auto &f = call.at("function");
                if (!f.has("arguments"))
                    continue;
                auto args = f.at("arguments");
                if (args.value.index() == 3) {
                    try {
                        args = Json::parse(args.str());
                    } catch (const std::exception &) {
                        continue;
                    }
                }
                if (args.has("oldText") && args.has("newText"))
                    edits.emplace_back(args.text("oldText"), args.text("newText"));
            }
        if (body.find('\n') != body.npos)
            bodies.push_back(std::move(body));
    }
    std::vector<int> tokens;
    // Keep source boundaries explicit so an edit cannot propose across files.
    for (auto &[old, new_text] : edits) {
        if (old.empty() || old == new_text || new_text.size() > budget)
            continue;
        for (auto &body : bodies) {
            auto start = body.find(old);
            if (start == body.npos || body.size() > budget)
                continue;
            auto changed = body;
            for (size_t i = start; i != changed.npos && changed.size() <= budget;
                 i = changed.find(old, i + new_text.size()))
                changed.replace(i, old.size(), new_text);
            if (changed.size() > budget)
                continue;
            budget -= changed.size();
            auto ids = encode(changed);
            tokens.insert(tokens.end(), ids.begin(), ids.end());
            tokens.push_back(-1);
        }
    }
    return tokens;
}
void Tokenizer::append(std::vector<int> &out, std::string_view text, bool marker) const {
    if (marker) {
        auto it = special.find(std::string(text));
        if (it != special.end()) {
            out.push_back(it->second);
            return;
        }
    }
    auto ids = encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
}
std::vector<int> Tokenizer::forced_tool_prefix(const Json &req) const {
    if (!req.has("tool_choice") || !req.has("tools"))
        return {};
    auto &choice = req.at("tool_choice");
    std::string name;
    if (choice.has("function"))
        name = choice.at("function").text("name");
    else if (choice.value.index() == 3 && choice.str() == "required" && req.at("tools").array().size() == 1)
        name = req.at("tools").array()[0].at("function").text("name");
    else
        return {};
    const Json *function = nullptr;
    for (auto &tool : req.at("tools").array())
        if (tool.has("function") && tool.at("function").text("name") == name)
            function = &tool.at("function");
    require(function && !name.empty(), "unknown required tool");
    std::vector<int> result;
    if (reasoning_effort(req) != "off")
        append(result, "</think>", true);
    append(result, "<tool_call>", true);
    std::string literal = "\n{\"name\": " + Json(name).dump() + ", \"arguments\": {";
    if (function->has("parameters")) {
        auto &schema = function->at("parameters");
        if (schema.has("required") && !schema.at("required").array().empty() && schema.has("properties")) {
            auto key = schema.at("required").array().front().str();
            if (schema.at("properties").has(key)) {
                auto &property = schema.at("properties").at(key);
                literal += Json(key).dump() + ": ";
                if (property.has("type") && property.at("type").value.index() == 3 &&
                    property.text("type") == "string")
                    literal += "\"";
            }
        }
    }
    append(result, literal);
    return result;
}
std::vector<std::vector<int>> Tokenizer::tool_literals(const Json &req) const {
    std::vector<std::vector<int>> literals;
    if (!req.has("tools"))
        return literals;
    std::vector<int> start;
    append(start, "<tool_call>", true);
    for (auto &tool : req.at("tools").array()) {
        auto &f = tool.has("function") ? tool.at("function") : tool;
        auto name = f.text("name");
        if (name.empty())
            continue;
        for (auto text : {"\n<function=" + name + ">\n<parameter=",
                          "\n{\"name\": " + Json(name).dump() + ", \"arguments\": {",
                          "\n{\"name\":" + Json(name).dump() + ",\"arguments\":{"}) {
            auto &ids = literals.emplace_back(start);
            append(ids, text);
        }
    }
    return literals;
}
std::vector<int> Tokenizer::chat(const Json &req, size_t *schema_end) const {
    std::vector<int> out;
    auto plain = [&](std::string_view text) { append(out, text); };
    auto tag = [&](std::string_view text) { append(out, text, true); };
    auto begin = [&](std::string role) {
        tag("<|im_start|>");
        plain(role + "\n");
    };
    auto end = [&]() {
        tag("<|im_end|>");
        plain("\n");
    };
    auto effort = reasoning_effort(req);
    begin("system");
    plain("Reasoning effort is set to " + effort + ".");
    if (req.has("tools") && !req.at("tools").array().empty()) {
        plain("\n\n");
        plain("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are "
              "provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (auto tool : req.at("tools").array()) {
            if (tool.text("type") != "function") {
                Json wrapped = Json::Object{{"type", "function"},
                                            {"function", tool.has("function") ? tool.at("function") : tool}};
                wrapped.key_order = {"type", "function"};
                tool = std::move(wrapped);
            }
            plain(tool.dump(true));
            plain("\n");
        }
        plain("</tools>\n\n");
        if (schema_end)
            *schema_end = out.size();
        if (!forced_tool_prefix(req).empty()) {
            plain("Call the selected function using a JSON object inside ");
            tag("<tool_call>");
            plain(" and ");
            tag("</tool_call>");
            plain(". Put the function name in name and the requested parameter values in arguments. Supply "
                  "every required property.");
        } else {
            plain("If you choose to call a function, use exactly this format:\n");
            tag("<tool_call>");
            plain("\n");
            plain("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</"
                  "parameter>\n</"
                  "function>\n");
            tag("</tool_call>");
        }
    }
    end();
    if (schema_end && (!req.has("tools") || req.at("tools").array().empty()))
        *schema_end = out.size();
    auto strip = [](std::string v) {
        auto start = v.find_first_not_of(" \t\n\r");
        return start == v.npos ? std::string() : v.substr(start, v.find_last_not_of(" \t\n\r") - start + 1);
    };
    auto messages = req.at("messages").array();
    bool preserve =
        !req.has("chat_template_kwargs") || req.at("chat_template_kwargs").flag("preserve_thinking", true);
    size_t last_user = 0;
    for (size_t j = 0; j < messages.size(); j++)
        if (messages[j].text("role") == "user")
            last_user = j;
    std::map<std::string, size_t> order;
    for (size_t i = 0; i < messages.size(); i++) {
        auto &m = messages[i];
        if (m.text("role") == "assistant") {
            order.clear();
            if (m.has("tool_calls"))
                for (auto &call : m.at("tool_calls").array())
                    if (call.has("id"))
                        order.emplace(call.text("id"), order.size());
        }
        if (m.text("role") == "tool" && (i == 0 || messages[i - 1].text("role") != "tool")) {
            auto first = messages.begin() + i, last = first;
            while (last != messages.end() && last->text("role") == "tool")
                ++last;
            if (std::all_of(first, last, [&](auto &r) { return order.contains(r.text("tool_call_id")); }))
                std::stable_sort(first, last, [&](auto &a, auto &b) {
                    return order.at(a.text("tool_call_id")) < order.at(b.text("tool_call_id"));
                });
        }
        auto role = m.text("role");
        if (role == "developer")
            role = "system";
        require(role == "assistant" || role == "user" || role == "system" || role == "tool",
                "invalid message role");
        begin(role);
        if (role == "assistant") {
            tag("<think>");
            if (preserve || i >= last_user)
                plain(strip(m.text("reasoning_content", m.text("reasoning"))));
            tag("</think>");
        }
        plain(role == "assistant" ? strip(content(m)) : content(m));
        if (role == "tool")
            plain("\n");
        if (m.has("tool_calls"))
            for (auto &call : m.at("tool_calls").array()) {
                auto &f = call.at("function");
                tag("<tool_call>");
                plain("\n<function=" + f.text("name") + ">\n");
                auto args = f.at("arguments");
                if (args.value.index() == 3)
                    args = Json::parse(args.str());
                for (auto &name : args.key_order) {
                    auto &v = args.at(name);
                    plain("<parameter=" + name + ">\n" + (v.value.index() == 3 ? v.str() : v.dump(true)) +
                          "\n</parameter>\n");
                }
                plain("</function>\n");
                tag("</tool_call>");
            }
        end();
    }
    begin("assistant");
    tag("<think>");
    if (effort == "off")
        tag("</think>");
    return out;
}
} // namespace q4
