#include "chat.h"
#include "stream_parser.h"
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
        if (r.path == "/v1/sessions/clear" && !r.headers.contains("content-length"))
            r.headers["content-length"] = "0";
        auto value = r.headers.at("content-length");
        size_t length;
        auto [p, e] = std::from_chars(value.data(), value.data() + value.size(), length);
        require(e == std::errc{} && p == value.data() + value.size() && length <= 16ul << 20,
                "invalid Content-Length");
        while (data.size() - sep - 4 < length)
            more();
        if (!length && r.path == "/v1/sessions/clear")
            r.body = O{};
        else
            r.body = Json::parse(std::string_view(data).substr(sep + 4, length));
    }
    return r;
}
using streaming::Parser;
void complete(int fd, Model &model, const Tokenizer &tok, PrefixCache &cache, Request &r, int drafts,
              bool lookup, uint64_t seq, bool &streaming) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto &req = r.body;
    if (req.has("speculate_sources"))
        for (auto &value : req.at("speculate_sources").array())
            (void)value.str();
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
    auto &owner = r.headers["x-session-id"];
    std::string parent =
        r.headers.contains("x-branch-from") ? r.headers.at("x-branch-from") : req.text("branch_from");
    require(parent.empty() || (!owner.empty() && owner != parent), "branch requires a distinct x-session-id");
    size_t cached = cache.restore(model, session, tokens, parent, owner);
    auto store = [&] { cache.store(model, session, owner, parent); };
    size_t pos = cached;
    while (pos < tokens.size()) {
        constexpr size_t checkpoint = 1024;
        size_t n = std::min(tokens.size() - pos, checkpoint - pos % checkpoint);
        if (req.has("tools") && pos < schema)
            n = std::min(n, schema - pos);
        prefill(model, std::span(tokens).subspan(pos, n), drafts > 0);
        pos += n;
        store();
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
    if (lookup || req.has("speculate_sources"))
        index_prompt(stat, model, tok, req, tokens.size());
    model.update_shortlist(tokens, true);
    model.update_shortlist(stat.source_tokens);
    stat.shortlist_seen = tokens.size();
    auto decode_start = Clock::now();
    NamedToolBoundary boundary;
    bool done = false;
    std::string held;
    int count = generate(model, opt, rng, limit, drafts, lookup, stat, drafts > 0, fixed, [&](int token) {
        if (token == tok.eos) {
            done = true;
            return false;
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
            return false;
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
            return false;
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
        return true;
    });
    auto decode_end = Clock::now();
    parser.push(held, true);
    auto finish = streaming::finish_reason(done, parser);
    if (model.trunk.tokens.size() == tokens.size() + count)
        store();
    O usage{{"prompt_tokens", int(tokens.size())},
            {"completion_tokens", count},
            {"total_tokens", int(tokens.size()) + count},
            {"prompt_tokens_details", O{{"cached_tokens", int(cached)}}}};
    using Millis = std::chrono::duration<double, std::milli>;
    double decode_ms = Millis(decode_end - decode_start).count();
    O telemetry{{"tok_per_sec", decode_ms > 0 ? 1000 * count / decode_ms : 0},
                {"accepted", stat.accepted},
                {"verified", stat.verified},
                {"suffix_drafts", stat.lookup_drafts},
                {"cached_tokens", int(cached)},
                {"prefill_ms", Millis(decode_start - start).count()},
                {"decode_ms", decode_ms},
                {"context_used", int(tokens.size()) + count},
                {"context_capacity", model.capacity}};
    if (stream) {
        auto last = envelope(A{O{{"index", 0}, {"delta", O{}}, {"finish_reason", finish}}});
        last["usage"] = usage;
        last["q4infer_stats"] = telemetry;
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
        o["q4infer_stats"] = telemetry;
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
            else if (r.method == "POST" && r.path == "/v1/sessions/clear") {
                auto &fields = std::get<O>(r.body.value);
                require(fields.empty() || (fields.size() == 1 && fields.contains("session_id")),
                        "expected optional session_id");
                std::optional<std::string> owner;
                if (r.body.has("session_id"))
                    owner = r.body.at("session_id").str();
                response(fd, 200, "OK", O{{"cleared", double(cache.clear(owner))}});
            } else if (r.method == "POST" && r.path == "/v1/chat/completions")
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
