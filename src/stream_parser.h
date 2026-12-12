#pragma once
#include "json.h"
#include <functional>
namespace q4::streaming {
using O = Json::Object;
using A = Json::Array;
// A token can end inside a scalar or contain bytes that never form UTF-8.
inline void append_utf8(std::string &out, std::string &tail, std::string_view input, bool end) {
    tail.append(input);
    size_t i = 0;
    while (i < tail.size()) {
        unsigned char lead = tail[i];
        int width = lead < 0x80    ? 1
                    : lead < 0xc2  ? 0
                    : lead <= 0xdf ? 2
                    : lead <= 0xef ? 3
                    : lead <= 0xf4 ? 4
                                   : 0;
        int n = 1;
        while (n < width && i + n < tail.size()) {
            unsigned char c = tail[i + n];
            if ((c & 0xc0) != 0x80 || (n == 1 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0) ||
                                                  (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90))))
                break;
            ++n;
        }
        if (n == width)
            out.append(tail, i, n);
        else if (n < width && i + n == tail.size() && !end)
            break;
        else
            out += "\xef\xbf\xbd";
        i += n;
    }
    tail.erase(0, i);
}
// Carry lexical quote/escape state over arbitrary BPE fragmentation.
struct QuoteState {
    bool quoted = false, escaped = false;
    void consume(char c) {
        if (escaped)
            escaped = false;
        else if (quoted && c == '\\')
            escaped = true;
        else if (c == '"')
            quoted = !quoted;
    }
    size_t find(std::string_view s, std::string_view tag) const {
        QuoteState state = *this;
        for (size_t i = 0; i < s.size(); ++i) {
            if (!state.quoted && s[i] == '<' && s.substr(i).starts_with(tag))
                return i;
            state.consume(s[i]);
        }
        return s.npos;
    }
};
struct Parser {
    std::function<void(O)> emit;
    const Json &request;
    std::string id;
    bool thinking, named_json, tool = false;
    std::string pending, body, name;
    size_t sent = 0;
    int index = 0;
    std::string content, reasoning;
    A calls;
    size_t xml_pos = 0;
    bool xml_closed = false, invalid = false;
    O xml_values;
    QuoteState quotes;
    std::string utf8_tail;
    Json parameter(const std::string &key, const std::string &value) const {
        if (request.has("tools"))
            for (auto &spec : request.at("tools").array()) {
                auto &f = spec.has("function") ? spec.at("function") : spec;
                if (f.text("name") == name && f.has("parameters") && f.at("parameters").has("properties")) {
                    auto &props = f.at("parameters").at("properties");
                    if (props.has(key) && props.at(key).has("type") &&
                        props.at(key).at("type").value.index() == 3 &&
                        props.at(key).text("type") != "string") {
                        try {
                            return Json::parse(value);
                        } catch (const std::exception &) {
                        }
                    }
                }
            }
        return value;
    }
    void xml(bool terminal = false) {
        if (xml_closed)
            return;
        if (name.empty()) {
            auto start = body.find("<function="), end = body.find('>', start);
            if (end == body.npos)
                return;
            name = body.substr(start + 10, end - start - 10);
            xml_pos = end + 1;
            delta("", true);
            delta("{", false);
        }
        while (true) {
            auto pos = body.find("<parameter=", xml_pos), close_fn = body.find("</function>", xml_pos);
            if (close_fn < pos) {
                delta("}", false);
                xml_closed = true;
                return;
            }
            if (pos == body.npos)
                return;
            auto tag = body.find('>', pos);
            if (tag == body.npos)
                return;
            auto value_tail = std::string_view(body).substr(tag + 1);
            auto close = QuoteState{}.find(value_tail, "</parameter>");
            if (terminal && close == body.npos) {
                // Raw XML parameter text may contain an unmatched quotation mark
                // (for example an inch measurement). At EOF the remaining markup
                // is available, so only accept a delimiter followed by a sibling or parent.
                for (auto pos = value_tail.find("</parameter>"); pos != value_tail.npos;
                     pos = value_tail.find("</parameter>", pos + 12)) {
                    auto rest = value_tail.substr(pos + 12);
                    auto first = rest.find_first_not_of(" \r\n\t");
                    if (first != rest.npos && (rest.substr(first).starts_with("<parameter=") ||
                                               rest.substr(first).starts_with("</function>"))) {
                        close = pos;
                        break;
                    }
                }
            }
            if (close == body.npos)
                return;
            close += tag + 1;
            auto key = body.substr(pos + 11, tag - pos - 11), value = body.substr(tag + 1, close - tag - 1);
            if (value.starts_with('\n'))
                value.erase(0, 1);
            if (value.ends_with('\n'))
                value.pop_back();
            auto typed = parameter(key, value);
            delta((xml_values.empty() ? "" : ",") + Json(key).dump() + ":" + typed.dump(), false);
            xml_values[key] = typed;
            xml_pos = close + 12;
        }
    }
    void text(std::string s) {
        if (s.empty())
            return;
        (thinking ? reasoning : content) += s;
        emit({{thinking ? "reasoning_content" : "content", s}});
    }
    void delta(std::string arg, bool first) {
        O f{{"arguments", arg}}, call{{"index", index}};
        if (first) {
            f["name"] = name;
            call["id"] = id + "-" + std::to_string(index);
            call["type"] = "function";
        }
        call["function"] = f;
        emit({{"tool_calls", A{call}}});
    }
    void incremental() {
        // JSON object arguments are delimited by balanced braces; quoted braces
        // and escapes must survive across token boundaries.
        auto first = body.find_first_not_of(" \t\n\r");
        if (first != body.npos && body[first] == '<') {
            xml();
            return;
        }
        auto a = body.find("\"arguments\"");
        if (a == body.npos)
            return;
        auto colon = body.find(':', a + 11);
        if (colon == body.npos)
            return;
        auto begin = body.find_first_not_of(" \r\n\t", colon + 1);
        if (begin == body.npos || body[begin] != '{')
            return;
        if (name.empty()) {
            auto n = body.find("\"name\"");
            if (n == body.npos || n >= a)
                return;
            auto cut = body.rfind(',', a);
            if (cut == body.npos)
                return;
            try {
                name = Json::parse(body.substr(0, cut) + "}").text("name");
            } catch (const std::exception &) {
                return;
            }
            if (name.empty())
                return;
            delta("", true);
        }
        bool quoted = false, escaped = false;
        int depth = 0;
        size_t end = begin;
        for (; end < body.size(); end++) {
            char c = body[end];
            if (escaped) {
                escaped = false;
                continue;
            }
            if (quoted && c == '\\') {
                escaped = true;
                continue;
            }
            if (c == '"')
                quoted = !quoted;
            else if (!quoted && c == '{')
                depth++;
            else if (!quoted && c == '}' && --depth == 0) {
                end++;
                break;
            }
        }
        size_t len = end - begin;
        if (len > sent) {
            delta(body.substr(begin + sent, len - sent), false);
            sent = len;
        }
    }
    void finish_tool() {
        std::string args;
        if (auto start = body.find_first_not_of(" \t\r\n");
            start != body.npos && std::string_view(body).substr(start).starts_with("<function=")) {
            xml();
            require(xml_closed, "incomplete XML tool call");
            args = Json(xml_values).dump();
        } else {
            auto v = Json::parse(body);
            auto &arg = v.at("arguments");
            args = arg.value.index() == 3 ? arg.str() : arg.dump();
            if (name.empty()) {
                name = v.at("name").str();
                delta("", true);
                delta(args, false);
            } else
                incremental();
        }
        calls.emplace_back(O{{"id", id + "-" + std::to_string(index)},
                             {"type", "function"},
                             {"function", O{{"name", name}, {"arguments", args}}}});
        index++;
        body.clear();
        name.clear();
        sent = xml_pos = 0;
        xml_closed = false;
        xml_values.clear();
        tool = false;
    }
    void push(std::string_view fragment, bool end = false) {
        append_utf8(pending, utf8_tail, fragment, end);
        while (!pending.empty()) {
            std::vector<std::string_view> tags =
                tool ? std::vector<std::string_view>{"</tool_call>"}
                     : std::vector<std::string_view>{"<think>", "</think>", "<tool_call>"};
            if (tool && named_json)
                tags.clear();
            size_t at = pending.size();
            std::string_view found;
            for (auto t : tags) {
                auto p = tool ? quotes.find(pending, t) : pending.find(t);
                if (p < at) {
                    at = p;
                    found = t;
                }
            }
            if (found.empty() && !end) {
                for (auto t : tags)
                    for (size_t n = 1; n < t.size() && n <= pending.size(); n++)
                        if (pending.ends_with(t.substr(0, n)))
                            at = std::min(at, pending.size() - n);
            }
            auto chunk = pending.substr(0, at);
            if (tool) {
                for (char c : chunk)
                    quotes.consume(c);
                body += chunk;
                incremental();
            } else
                text(chunk);
            pending.erase(0, at + found.size());
            if (found.empty())
                break;
            if (found == "</tool_call>") {
                try {
                    finish_tool();
                } catch (const std::exception &) {
                    invalid = true;
                    if (name.empty())
                        text("<tool_call>" + body + "</tool_call>");
                    tool = false;
                    body.clear();
                    name.clear();
                    sent = xml_pos = 0;
                    xml_values.clear();
                    xml_closed = false;
                }
            } else if (found == "<tool_call>") {
                quotes = {};
                tool = true;
                thinking = false;
            } else
                thinking = found == "<think>";
        }
        if (end && tool && !named_json && !name.empty()) {
            auto first = body.find_first_not_of(" \r\n\t");
            if (first != body.npos && std::string_view(body).substr(first).starts_with("<function=")) {
                auto close = body.rfind("</tool_call>");
                if (close != body.npos) {
                    auto suffix = body.substr(close + 12);
                    body.resize(close);
                    xml(true);
                    if (xml_closed) {
                        finish_tool();
                        if (!suffix.empty())
                            push(suffix, true);
                    }
                }
            }
        }
    }
};
inline std::string finish_reason(bool done, const Parser &parser) {
    if (done && !parser.invalid && !parser.tool)
        return parser.calls.empty() ? "stop" : "tool_calls";
    return "length";
}
} // namespace q4::streaming
