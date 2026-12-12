#pragma once
#include "gguf.h"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>
namespace q4 {
// Decode one scalar or report how much of a well-formed prefix was consumed.
struct Utf8Scalar {
    unsigned value;
    int bytes;
    bool valid, incomplete;
};
inline Utf8Scalar read_scalar(std::string_view input) {
    unsigned lead = uint8_t(input.front());
    if (lead < 128)
        return {lead, 1, true, false};
    if (lead < 0xc2 || lead > 0xf4)
        return {0, 1, false, false};
    int width = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    unsigned value = lead & ((1u << (7 - width)) - 1);
    for (int i = 1; i < width; ++i) {
        if (i == input.size())
            return {0, i, false, true};
        unsigned c = uint8_t(input[i]);
        if ((c & 0xc0) != 0x80 || (i == 1 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0) ||
                                              (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90))))
            return {0, i, false, false};
        value = (value << 6) | (c & 63);
    }
    return {value, width, true, false};
}
inline std::string utf8(unsigned c) {
    require(c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff), "invalid Unicode scalar");
    if (c < 128)
        return std::string(1, char(c));
    std::string s;
    for (unsigned limit = c <= 0x7ff ? 1 : c <= 0xffff ? 2 : 3; limit > 0; limit--) {
        s.insert(s.begin(), char(128 + (c & 63)));
        c >>= 6;
    }
    s.insert(s.begin(), char((s.size() == 1 ? 192 : s.size() == 2 ? 224 : 240) + c));
    return s;
}
struct Json {
    using Object = std::map<std::string, Json>;
    using Array = std::vector<Json>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> value;
    std::vector<std::string> key_order;
    Json() : value(nullptr) {}
    Json(std::nullptr_t) : value(nullptr) {}
    Json(int x) : value(double(x)) {}
    Json(double x) : value(x) {}
    Json(bool b) : value(b) {}
    Json(std::string s) : value(std::move(s)) {}
    Json(const char *s) : value(std::string(s)) {}
    Json(Array a) : value(std::move(a)) {}
    Json(Object o) : value(std::move(o)) {}
    bool has(const std::string &k) const {
        return std::holds_alternative<Object>(value) && std::get<Object>(value).contains(k);
    }
    const Json &at(const std::string &k) const { return std::get<Object>(value).at(k); }
    const Array &array() const { return std::get<Array>(value); }
    const std::string &str() const { return std::get<std::string>(value); }
    std::string text(std::string k, std::string fallback = {}) const {
        return has(k) && at(k).value.index() != 0 ? at(k).str() : fallback;
    }
    double number(std::string k, double fallback) const {
        return has(k) ? std::get<double>(at(k).value) : fallback;
    }
    bool flag(std::string k, bool fallback = false) const {
        return has(k) ? std::get<bool>(at(k).value) : fallback;
    }
    std::string dump(bool spaced = false) const;
    static Json parse(std::string_view);
};
inline std::string Json::dump(bool spaced) const {
    if (value.index() == 0)
        return "null";
    if (value.index() == 1)
        return std::get<bool>(value) ? "true" : "false";
    if (value.index() == 2) {
        char b[64];
        auto [end, err] = std::to_chars(b, b + 64, std::get<double>(value));
        require(err == std::errc{}, "invalid JSON number");
        return {b, end};
    }
    if (value.index() == 3) {
        std::string s = "\"";
        const char *hex = "0123456789abcdef";
        auto &input = str();
        for (size_t i = 0; i < input.size(); i++) {
            unsigned char c = input[i];
            if (c == '"' || c == '\\') {
                s += '\\';
                s += char(c);
            } else if (c < 32) {
                std::string_view short_codes = "\b\f\n\r\t";
                auto n = short_codes.find(char(c));
                if (n != short_codes.npos) {
                    s += '\\';
                    s += "bfnrt"[n];
                } else {
                    s += "\\u00";
                    s += hex[c >> 4];
                    s += hex[c & 15];
                }
            } else if (c < 128)
                s += char(c);
            else {
                auto scalar = read_scalar(std::string_view(input).substr(i));
                if (scalar.valid) {
                    s.append(input, i, scalar.bytes);
                    i += scalar.bytes - 1;
                } else
                    s += "\xef\xbf\xbd";
            }
        }
        return s + '"';
    }
    std::string s = value.index() == 4 ? "[" : "{";
    bool first = true;
    auto append = [&](std::string v) {
        if (!first)
            s += spaced ? ", " : ",";
        first = false;
        s += v;
    };
    if (value.index() == 4) {
        for (auto &v : array())
            append(v.dump(spaced));
        return s + ']';
    }
    auto &object = std::get<Object>(value);
    auto field = [&](const std::string &k) {
        append(Json(k).dump() + (spaced ? ": " : ":") + object.at(k).dump(spaced));
    };
    if (key_order.size() == object.size()) {
        for (auto &key : key_order)
            field(key);
    } else
        for (auto &[key, v] : object)
            field(key);
    return s + '}';
}
inline Json Json::parse(std::string_view input) {
    struct Parser {
        std::string_view s;
        void ws() {
            while (!s.empty() && std::string_view(" \t\r\n").find(s.front()) != s.npos)
                s.remove_prefix(1);
        }
        bool eat(char c) {
            if (s.empty() || s.front() != c)
                return false;
            s.remove_prefix(1);
            return true;
        }
        unsigned hex() {
            require(s.size() >= 4, "truncated Unicode escape");
            unsigned u;
            auto [p, e] = std::from_chars(s.data(), s.data() + 4, u, 16);
            require(e == std::errc{} && p == s.data() + 4, "bad Unicode escape");
            s.remove_prefix(4);
            return u;
        }
        std::string string() {
            require(eat('"'), "expected JSON string");
            std::string out;
            while (!eat('"')) {
                require(!s.empty() && (unsigned char)s.front() >= 32, "invalid JSON string");
                char c = s.front();
                s.remove_prefix(1);
                if (c != '\\') {
                    out += c;
                    continue;
                }
                require(!s.empty(), "truncated JSON escape");
                c = s.front();
                s.remove_prefix(1);
                if (c == 'u') {
                    unsigned u = hex();
                    if (u >= 0xd800 && u <= 0xdbff) {
                        require(eat('\\') && eat('u'), "missing low surrogate");
                        auto v = hex();
                        require(v >= 0xdc00 && v <= 0xdfff, "bad low surrogate");
                        u = 0x10000 + ((u - 0xd800) << 10) + v - 0xdc00;
                    }
                    out += utf8(u);
                } else {
                    std::string_view names = "\"\\/bfnrt", values = "\"\\/\b\f\n\r\t";
                    auto i = names.find(c);
                    require(i != names.npos, "bad escape");
                    out += values[i];
                }
            }
            return out;
        }
        Json read(int depth) {
            require(depth < 96, "JSON nesting too deep");
            ws();
            require(!s.empty(), "missing JSON value");
            if (s.front() == '"')
                return string();
            bool object = s.front() == '{';
            if (object || s.front() == '[') {
                s.remove_prefix(1);
                char close = object ? '}' : ']';
                Json result = object ? Json(Object{}) : Json(Array{});
                ws();
                if (eat(close))
                    return result;
                do {
                    if (object) {
                        ws();
                        auto key = string();
                        ws();
                        require(eat(':'), "expected colon");
                        auto &fields = std::get<Object>(result.value);
                        require(fields.emplace(key, read(depth + 1)).second, "duplicate JSON key");
                        result.key_order.push_back(std::move(key));
                    } else
                        std::get<Array>(result.value).push_back(read(depth + 1));
                    ws();
                } while (eat(','));
                require(eat(close), "unterminated JSON container");
                return result;
            }
            for (auto [name, v] :
                 {std::pair<std::string_view, Json>{"true", true}, {"false", false}, {"null", nullptr}})
                if (s.starts_with(name)) {
                    s.remove_prefix(name.size());
                    return v;
                }
            double number;
            auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), number);
            require(e == std::errc{} && std::isfinite(number), "invalid JSON number");
            s.remove_prefix(p - s.data());
            return number;
        }
    };
    Parser p{input};
    auto v = p.read(0);
    p.ws();
    require(p.s.empty(), "trailing JSON data");
    return v;
}
} // namespace q4
