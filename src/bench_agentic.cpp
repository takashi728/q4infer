#include "bench_agentic.h"
#include <chrono>
#include <algorithm>
#include <iostream>
namespace q4 {
void agentic_benchmark(Model &m, const Tokenizer &tok, int drafts, int limit, int rounds) {
    using Clock = std::chrono::steady_clock;
    using A = Json::Array;
    using O = Json::Object;
    auto sec = [](auto start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    Json req = Json::parse(
        R"({"reasoning_effort":"off","tools":[{"type":"function","function":{"name":"edit","description":"Replace one exact string in a workspace file","parameters":{"type":"object","required":["path","oldText","newText"],"properties":{"path":{"type":"string"},"oldText":{"type":"string"},"newText":{"type":"string"}}}}}],"messages":[]})");
    A messages{
        O{{"role", "system"}, {"content", "You are a coding assistant working in a local repository."}}};
    const std::string module =
        "export function normalizeName(s: string) {\n  return s.trim().toLowerCase();\n}\n\n"
        "export function displayName(s: string) {\n  return normalizeName(s) || 'anonymous';\n}\n";
    std::vector<std::pair<std::string, std::string>> tasks{
        {"file edit", "In src/names.ts change the fallback from 'anonymous' to 'guest'. Return the complete "
                      "updated file only.\n" +
                          module},
        {"multi-hunk refactor", "Rename normalizeName to canonicalName at its declaration and call sites in "
                                "src/names.ts. Return a unified diff including both hunks."},
        {"JSON tool call", "Call edit to change 'guest' to 'visitor' in src/names.ts. Emit a single "
                           "<tool_call> with a JSON object containing name and arguments."}};
    tasks.emplace_back(
        "shell helper edit",
        R"SOURCE(Change the default destination from 'models' to 'weights'. Return the complete script. Keep the quoted filenames, variable names and all other lines identical.

#!/usr/bin/env bash
set -euo pipefail
dest=${1:-models}
quant=${2:-AD-IQ4_XS}
name=Qwen4-35B-A3B-Uncensored
repo=AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
hf download "$repo" "$name-$quant-00001-of-00002.gguf" "$name-$quant-00002-of-00002.gguf" "$name-Repair-LoRA.gguf" --local-dir "$dest"
)SOURCE");
    tasks.emplace_back("shell helper, raw file response",
                       "The response will be written directly to the file. Emit only the file contents, "
                       "starting with the shebang. "
                       "Do not add Markdown or commentary. " +
                           tasks.back().second);
    PrefixCache cache;
    size_t total_tokens = 0;
    double total_time = 0;
    std::mt19937_64 rng(12);
    for (auto &[label, task] : tasks) {
        bool fresh = label == "shell helper, raw file response";
        if (fresh) {
            messages = A{messages.front()};
            std::get<O>(req.value).erase("tools");
        }
        std::string session = fresh ? "pi/fresh" : "pi/session";
        messages.emplace_back(O{{"role", "user"}, {"content", task}});
        std::get<O>(req.value)["messages"] = messages;
        if (label == "JSON tool call")
            std::get<O>(req.value)["tool_choice"] =
                O{{"type", "function"}, {"function", O{{"name", "edit"}}}};
        else
            std::get<O>(req.value).erase("tool_choice");
        auto fixed = tok.forced_tool_prefix(req);
        size_t schema = 0;
        auto ids = tok.chat(req, &schema);
        require(ids.size() + limit <= m.capacity, "agentic benchmark context too small");
        auto start = Clock::now();
        size_t hit = cache.restore(m, session, ids), pos = hit;
        if (pos < schema) {
            prefill(m, std::span(ids).subspan(pos, schema - pos));
            pos = schema;
            cache.store(m, session);
        }
        prefill(m, std::span(ids).subspan(pos));
        cache.store(m, session);
        double prepare = sec(start);
        int steps = 0, accepted = 0;
        auto run = [&](bool spec) {
            Generation stats;
            stats.index.extend(m.trunk.tokens);
            stats.set_literals(tok.tool_literals(req));
            stats.add_sources(tok.edit_sources(req, ids.size() * 12));
            std::vector<int> tokens;
            NamedToolBoundary boundary;
            if (!fixed.empty()) {
                tokens.assign(fixed.begin(), fixed.begin() + std::min<size_t>(limit, fixed.size()));
                prefill(m, tokens, spec);
                for (int id : tokens)
                    boundary.consume(tok.decode(id));
            }
            while (tokens.size() < limit) {
                int k = spec ? std::min(drafts, limit - int(tokens.size()) - 1) : 0;
                auto next = generate_step(m, {0}, rng, k, spec, stats);
                for (int id : next) {
                    tokens.push_back(id);
                    if (!fixed.empty())
                        boundary.consume(tok.decode(id));
                    if (id == tok.eos || boundary.complete) {
                        steps = stats.steps;
                        accepted = stats.accepted;
                        return tokens;
                    }
                }
            }
            steps = stats.steps;
            accepted = stats.accepted;
            return tokens;
        };
        auto baseline = run(false);
        std::vector<double> samples;
        for (int i = 0; i <= rounds; i++) {
            cache.restore(m, session, ids);
            start = Clock::now();
            auto output = run(true);
            auto elapsed = sec(start);
            require(output == baseline, "Pi trace token mismatch: " + label);
            if (i)
                samples.push_back(elapsed);
            if (i == rounds) {
                std::sort(samples.begin(), samples.end());
                elapsed = samples[rounds / 2];
                std::cout << "Pi " << label << " output " << output.size() << " tok/s "
                          << output.size() / elapsed << " forced " << std::min<size_t>(limit, fixed.size())
                          << " steps " << steps << " accepted " << accepted << " cached_tokens " << hit << "/"
                          << ids.size() << " restore+prefill+checkpoint ms " << prepare * 1000 << "\n";
                if (!fresh) {
                    total_time += elapsed;
                    total_tokens += output.size();
                }
            }
        }
        std::string content;
        for (int id : baseline)
            if (id != tok.eos)
                content += tok.decode(id);
        if (fresh) {
            auto expected = task.substr(task.find("#!/usr/bin/env bash"));
            expected.replace(expected.find(":-models"), 8, ":-weights");
            std::cout << "Raw shell response matches edited file "
                      << (content == expected          ? "exactly"
                          : content + "\n" == expected ? "except final LF"
                                                       : "no")
                      << "\n";
        }
        if (label == "JSON tool call") {
            size_t open = content.find("<tool_call>"), close = content.find("</tool_call>", open);
            NamedToolBoundary boundary;
            size_t grammar_end = boundary.consume(content);
            if (!fixed.empty() && boundary.complete)
                close = grammar_end;
            bool json_call = false, xml_call = false;
            Json args;
            if (open != content.npos && close != content.npos) {
                auto body = content.substr(open + 11, close - open - 11);
                try {
                    auto call = Json::parse(body);
                    json_call = call.text("name") == "edit" && call.has("arguments");
                    if (json_call)
                        args = call.at("arguments");
                } catch (const std::exception &) {
                    xml_call = body.find("<function=edit>") != body.npos;
                }
            }
            std::cout << "Tool call emitted "
                      << (json_call  ? "JSON"
                          : xml_call ? "XML"
                                     : "incomplete or absent")
                      << "\n";
            if (!json_call && !xml_call)
                std::cout << "Tool response " << Json(content).dump() << "\n";
            if (json_call) {
                auto field = [&](std::string key) {
                    return args.has(key) && args.at(key).value.index() == 3 ? args.text(key) : std::string{};
                };
                bool valid = field("path") == "src/names.ts" &&
                             field("oldText").find("guest") != std::string::npos &&
                             field("newText").find("visitor") != std::string::npos;
                std::cout << "Requested edit arguments " << (valid ? "matched" : "differed") << "\n";
                messages.emplace_back(
                    O{{"role", "assistant"},
                      {"content", ""},
                      {"tool_calls", A{O{{"id", "edit-1"},
                                         {"type", "function"},
                                         {"function", O{{"name", "edit"}, {"arguments", args.dump()}}}}}}});
                messages.emplace_back(O{
                    {"role", "tool"},
                    {"tool_call_id", "edit-1"},
                    {"content", valid ? "Applied the requested replacement in src/names.ts."
                                      : "Edit failed: the path or replacement did not match the request."}});
                continue;
            }
        }
        messages.emplace_back(O{{"role", "assistant"}, {"content", content}});
    }
    std::cout << "Pi multi-turn committed tok/s " << total_tokens / total_time << " cache snapshot MiB "
              << cache.bytes() / (1024. * 1024.) << "\n";
}
} // namespace q4
