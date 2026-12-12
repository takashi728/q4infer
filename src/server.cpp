#include "server.h"
#include <arpa/inet.h>
#include <chrono>
#include <functional>
#include <iostream>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
namespace q4 {
namespace {
using O = Json::Object;
using A = Json::Array;
const std::string model_id = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF";
void send_all(int fd, std::string_view v) {
    while (!v.empty()) {
        auto n = send(fd, v.data(), v.size(), MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR)
            continue;
        require(n > 0, "client disconnected");
        v.remove_prefix(n);
    }
}
void response(int fd, int code, std::string_view status, Json body) {
    auto v = body.dump();
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + std::string(status) +
                     "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                     std::to_string(v.size()) + "\r\n\r\n" + v);
}
std::string trim(std::string s) {
    auto start = s.find_first_not_of(" \t\r\n");
    return start == s.npos ? "" : s.substr(start, s.find_last_not_of(" \t\r\n") - start + 1);
}
struct Request {
    std::string method, path;
    std::map<std::string, std::string> headers;
    Json body;
};
Request read_request(int fd) {
    std::string data;
    auto more = [&]() {
        char b[8192];
        auto n = recv(fd, b, sizeof b, 0);
        require(n > 0, "incomplete HTTP request");
        data.append(b, n);
    };
    size_t sep;
    while ((sep = data.find("\r\n\r\n")) == data.npos) {
        require(data.size() < 65536, "headers too large");
        more();
    }
    std::istringstream headers(data.substr(0, sep));
    Request r;
    std::string line;
    std::getline(headers, line);
    std::istringstream first(line);
    first >> r.method >> r.path;
    while (std::getline(headers, line)) {
        auto c = line.find(':');
        require(c != line.npos, "invalid header");
        auto name = line.substr(0, c);
        for (char &ch : name)
            ch = std::tolower((unsigned char)ch);
        require(r.headers.emplace(name, trim(line.substr(c + 1))).second, "duplicate HTTP header");
    }
    if (r.method == "POST") {
        require(!r.headers.contains("transfer-encoding"), "Content-Length required");
        auto value = r.headers.at("content-length");
        size_t length;
        auto [p, e] = std::from_chars(value.data(), value.data() + value.size(), length);
        require(e == std::errc{} && p == value.data() + value.size() && length <= 16ul << 20,
                "invalid Content-Length");
        while (data.size() - sep - 4 < length)
            more();
        r.body = Json::parse(std::string_view(data).substr(sep + 4, length));
    }
    return r;
}
// Hold back a partial UTF-8 scalar when a BPE token splits a character.
size_t complete_bytes(std::string_view s) {
    size_t n = s.size();
    if (!n)
        return 0;
    size_t p = n - 1;
    while (p && (s[p] & 0xc0) == 0x80)
        --p;
    unsigned char lead = s[p];
    int need = lead < 128 ? 1 : lead < 224 ? 2 : lead < 240 ? 3 : 4;
    return n - p < size_t(need) ? p : n;
}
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
    void xml() {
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
            auto tag = body.find('>', pos), close = body.find("</parameter>", tag);
            if (close == body.npos)
                return;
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
        size_t len = complete_bytes(std::string_view(body).substr(begin, end - begin));
        if (len > sent) {
            delta(body.substr(begin + sent, len - sent), false);
            sent = len;
        }
    }
    void finish_tool() {
        std::string args;
        if (trim(body).starts_with("<function=")) {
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
        pending += fragment;
        while (!pending.empty()) {
            std::vector<std::string_view> tags =
                tool ? std::vector<std::string_view>{"</tool_call>"}
                     : std::vector<std::string_view>{"<think>", "</think>", "<tool_call>"};
            if (tool && named_json)
                tags.clear();
            size_t at = pending.size();
            std::string_view found;
            for (auto t : tags) {
                auto p = pending.find(t);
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
                at = complete_bytes(std::string_view(pending).substr(0, at));
            }
            auto chunk = pending.substr(0, at);
            if (tool) {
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
                tool = true;
                thinking = false;
            } else
                thinking = found == "<think>";
        }
    }
};
void complete(int fd, Model &model, const Tokenizer &tok, PrefixCache &cache, Request &r, int drafts,
              bool lookup, uint64_t seq, bool &streaming) {
    auto &req = r.body;
    auto fixed = tok.forced_tool_prefix(req);
    size_t schema = 0;
    auto tokens = tok.chat(req, &schema);
    require(tokens.size() < model.capacity, "prompt exceeds context capacity");
    int limit = req.number("max_completion_tokens", req.number("max_tokens", 256));
    require(limit > 0, "invalid token limit");
    limit = std::min(limit, model.capacity - int(tokens.size()));
    Sampling opt{req.number("temperature", 1), req.number("top_p", .95), int(req.number("top_k", 20))};
    require(opt.temperature >= 0 && opt.top_p > 0 && opt.top_p <= 1 && opt.top_k >= 0,
            "invalid sampling options");
    std::vector<std::string> stops;
    if (req.has("stop") && req.at("stop").value.index() != 0) {
        auto &v = req.at("stop");
        if (v.value.index() == 3)
            stops.push_back(v.str());
        else
            for (auto &item : v.array())
                stops.push_back(item.str());
        require(stops.size() <= 4 &&
                    std::all_of(stops.begin(), stops.end(), [](auto &s) { return !s.empty(); }),
                "invalid stop sequence");
    }
    auto session =
        Json(A{r.headers["x-session-id"], r.headers["x-session-affinity"], req.text("prompt_cache_key")})
            .dump();
    size_t cached = cache.restore(model, session, tokens);
    size_t pos = cached;
    while (pos < tokens.size()) {
        constexpr size_t checkpoint = 1024;
        size_t n = std::min(tokens.size() - pos, checkpoint - pos % checkpoint);
        if (req.has("tools") && pos < schema)
            n = std::min(n, schema - pos);
        prefill(model, std::span(tokens).subspan(pos, n), drafts > 0);
        pos += n;
        cache.store(model, session);
    }
    std::string id = "chatcmpl-" + std::to_string(seq);
    long now = std::time(nullptr);
    bool stream = req.flag("stream");
    auto envelope = [&](A choices) {
        return O{{"id", id},
                 {"object", stream ? "chat.completion.chunk" : "chat.completion"},
                 {"created", double(now)},
                 {"model", model_id},
                 {"choices", choices}};
    };
    auto event = [&](O o) { send_all(fd, "data: " + Json(o).dump() + "\n\n"); };
    if (stream) {
        streaming = true;
        send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                     "no-cache\r\nConnection: close\r\n\r\n");
    }
    auto emit = [&](O d) {
        if (stream)
            event(envelope(A{O{{"delta", d}, {"index", 0}, {"finish_reason", nullptr}}}));
    };
    Parser parser{emit, req, id, reasoning_effort(req) != "off", !fixed.empty()};
    emit({{"role", "assistant"}});
    std::mt19937_64 rng(req.has("seed") ? uint64_t(req.number("seed", 0)) : std::random_device{}());
    Generation stat;
    if (lookup) {
        stat.index.extend(model.trunk.tokens);
        stat.set_literals(tok.tool_literals(req));
        stat.add_sources(tok.edit_sources(req, tokens.size() * 12));
    }
    model.update_shortlist(tokens);
    int count = 0;
    std::string finish = "length";
    NamedToolBoundary boundary;
    bool done = false;
    std::string held;
    while (count < limit && !done) {
        int k = std::min(drafts, limit - count - 1);
        std::vector<int> generated;
        if (size_t(count) < fixed.size()) {
            auto literal =
                std::span(fixed).subspan(count, std::min<size_t>(fixed.size() - count, limit - count));
            prefill(model, literal, drafts > 0);
            generated.assign(literal.begin(), literal.end());
        } else
            generated = generate_step(model, opt, rng, k, lookup, stat, drafts > 0);
        for (int token : generated) {
            count++;
            if (token == tok.eos) {
                done = true;
                break;
            }
            const auto &piece = tok.decode(token);
            held.append(piece, 0, fixed.empty() ? piece.size() : boundary.consume(piece));
            size_t cut = held.npos;
            for (auto &stop : stops)
                cut = std::min(cut, held.find(stop));
            if (cut != held.npos) {
                parser.push(held.substr(0, cut));
                held.clear();
                done = true;
                break;
            }
            if (boundary.complete) {
                parser.push(held);
                held.clear();
                if (parser.tool) {
                    try {
                        parser.finish_tool();
                    } catch (const std::exception &) {
                        parser.invalid = true;
                    }
                }
                done = true;
                break;
            }
            size_t keep = 0;
            for (auto &stop : stops)
                for (size_t j = std::min(held.size(), stop.size() - 1); j > keep; j--)
                    if (held.ends_with(std::string_view(stop).substr(0, j))) {
                        keep = j;
                        break;
                    }
            parser.push(std::string_view(held).substr(0, held.size() - keep));
            held.erase(0, held.size() - keep);
        }
    }
    parser.push(held, true);
    if (done && !parser.invalid && !parser.tool)
        finish = parser.calls.empty() ? "stop" : "tool_calls";
    if (model.trunk.tokens.size() == tokens.size() + count)
        cache.store(model, session);
    O usage{{"prompt_tokens", int(tokens.size())},
            {"completion_tokens", count},
            {"total_tokens", int(tokens.size()) + count},
            {"prompt_tokens_details", O{{"cached_tokens", int(cached)}}}};
    if (stream) {
        auto last = envelope(A{O{{"index", 0}, {"delta", O{}}, {"finish_reason", finish}}});
        last["usage"] = usage;
        event(last);
        send_all(fd, "data: [DONE]\n\n");
    } else {
        O message{{"role", "assistant"}, {"content", parser.content}};
        if (!parser.reasoning.empty())
            message["reasoning_content"] = parser.reasoning;
        if (!parser.calls.empty())
            message["tool_calls"] = parser.calls;
        auto o = envelope(A{O{{"index", 0}, {"message", message}, {"finish_reason", finish}}});
        o["usage"] = usage;
        response(fd, 200, "OK", o);
    }
}
} // namespace
void serve(Model &m, const Tokenizer &tok, std::string address, int port, int drafts, bool lookup) {
    int sock = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    require(sock >= 0, "socket creation failed");
    int yes = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    require(inet_pton(AF_INET, address.c_str(), &addr.sin_addr) == 1 &&
                bind(sock, (sockaddr *)&addr, sizeof addr) == 0 && listen(sock, 32) == 0,
            "cannot listen on " + address);
    socklen_t addr_len = sizeof addr;
    require(getsockname(sock, (sockaddr *)&addr, &addr_len) == 0, "cannot read listening address");
    std::cout << "Listening on http://" << address << ":" << ntohs(addr.sin_port) << std::endl;
    PrefixCache cache;
    uint64_t seq = 0;
    for (;;) {
        int fd = accept4(sock, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0 && errno == EINTR)
            continue;
        require(fd >= 0, "accept failed");
        timeval timeout{60, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
        bool streaming = false;
        try {
            auto r = read_request(fd);
            if (r.method == "GET" && r.path == "/health")
                response(fd, 200, "OK", O{{"status", "ok"}});
            else if (r.method == "GET" && r.path == "/v1/models")
                response(fd, 200, "OK",
                         O{{"object", "list"},
                           {"data", A{O{{"object", "model"}, {"id", model_id}, {"owned_by", "local"}}}}});
            else if (r.method == "POST" && r.path == "/v1/chat/completions")
                complete(fd, m, tok, cache, r, drafts, lookup, ++seq, streaming);
            else
                response(fd, 404, "Not Found", O{{"error", "unknown endpoint"}});
        } catch (const std::exception &e) {
            std::cerr << "request: " << e.what() << "\n";
            if (!streaming)
                try {
                    response(fd, 400, "Bad Request", O{{"error", O{{"message", e.what()}}}});
                } catch (const std::exception &) {
                }
        }
        close(fd);
    }
}
} // namespace q4
