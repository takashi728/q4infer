#include "chat.h"
#include <chrono>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
using namespace q4;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
static double median_decode(int rounds, auto restore, auto run, auto check_output) {
    std::vector<double> samples;
    for (int trial = 0; trial <= rounds; ++trial) {
        restore();
        auto start = Clock::now();
        auto output = run();
        double elapsed = seconds(start);
        check_output(output, trial);
        if (trial)
            samples.push_back(elapsed);
    }
    std::sort(samples.begin(), samples.end());
    return samples[rounds / 2];
}
struct Synthetic {
    std::vector<std::shared_ptr<void>> maps;
    Gguf g;
    std::mt19937 rng{701};
    void add(std::string name, std::vector<uint64_t> shape, unsigned type) {
        size_t n = row_bytes(type, shape[0]);
        for (size_t i = 1; i < shape.size(); i++)
            n *= shape[i];
        auto *ptr = static_cast<uint8_t *>(
            mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        require(ptr != MAP_FAILED, "synthetic mmap failed");
        maps.emplace_back(ptr, [n](void *p) { munmap(p, n); });
        auto [block, bytes] = format(type);
        // A prime number of blocks prevents the repeated payload from aligning
        // with expert, embedding, and vocabulary row boundaries.
        size_t pattern = std::min(n, size_t(8191) * bytes);
        for (size_t i = 0; i < pattern; i += bytes) {
            auto p = ptr + i;
            for (int j = 0; j < bytes; j++)
                p[j] = rng();
            auto half = [&](int off, float v) {
                _Float16 a = static_cast<_Float16>(v);
                std::memcpy(p + off, &a, 2);
            };
            if (type == 0) {
                float x = (int(rng() % 2001) - 1000) * .00002f;
                if (name.find("norm") != name.npos)
                    x += 1;
                if (name.ends_with(".ssm_a"))
                    x = -1;
                if (name.find("conv1d") != name.npos)
                    x *= 10;
                memcpy(p, &x, 4);
            } else if (type == 30) {
                float x = (int(rng() % 2001) - 1000) * .00002f;
                uint32_t b;
                memcpy(&b, &x, 4);
                uint16_t high = b >> 16;
                memcpy(p, &high, 2);
            } else if (type == 23)
                half(0, 0.000008f);
            else if (type == 13 || type == 12) {
                half(0, 0.00004f);
                half(2, 0.0003f);
            } else if (type == 3) {
                half(0, 0.01f);
                half(2, -0.075f);
            } else
                half(0, 0.0002f);
        }
        for (size_t at = pattern; at < n;) {
            size_t length = std::min(n - at, at);
            memcpy(ptr + at, ptr, length);
            at += length;
        }
        g.tensors.emplace(name, Tensor{type, std::move(shape), {ptr, n}});
    }
    explicit Synthetic(bool diffusion = false) {
        if (diffusion) {
            auto &m = g.metadata;
            m["general.architecture"] = std::string("dflash");
            m["tokenizer.ggml.mask_token_id"] = uint64_t(248077);
            for (auto [k, v] : std::map<std::string, int>{{"embedding_length", 2048},
                                                          {"block_count", 5},
                                                          {"block_size", 8},
                                                          {"attention.head_count", 16},
                                                          {"attention.head_count_kv", 2},
                                                          {"attention.key_length", 128},
                                                          {"rope.dimension_count", 128},
                                                          {"feed_forward_length", 6144},
                                                          {"conv_kernel_size", 2},
                                                          {"conv_group_size", 16},
                                                          {"selector_top_k", 16},
                                                          {"selector_rank", 256},
                                                          {"attention.sliding_window", 2048}})
                m["dflash." + k] = uint64_t(v);
            m["dflash.rope.freq_base"] = 1.e7;
            m["dflash.attention.layer_norm_rms_epsilon"] = 1.e-6;
            m["dflash.target_layers"] = std::vector<uint64_t>{20, 24, 28, 32, 36};
            add("fc.weight", {10240, 2048}, 8);
            add("enc.output_norm.weight", {2048}, 0);
            add("output_norm.weight", {2048}, 0);
            for (auto key : {"selector_successor.weight", "selector_predecessor.weight"})
                add(key, {256, 248320}, 8);
            add("selector_hidden.weight", {2048, 256}, 8);
            for (int i = 0; i < 5; i++) {
                auto p = "blk." + std::to_string(i) + ".";
                for (auto kind : {"attn", "ffn"}) {
                    add(p + kind + "_norm.weight", {2048}, 0);
                    add(p + kind + "_conv_base", {2048, 2, 2}, 0);
                    add(p + kind + "_conv_proj.weight", {2048, 512}, 8);
                }
                for (auto kind : {"q", "k"})
                    add(p + "attn_" + kind + "_norm.weight", {128}, 0);
                add(p + "attn_q.weight", {2048, 2048}, 8);
                add(p + "attn_k.weight", {2048, 256}, 8);
                add(p + "attn_v.weight", {2048, 256}, 8);
                add(p + "attn_output.weight", {2048, 2048}, 8);
                for (auto kind : {"gate", "up"})
                    add(p + "ffn_" + kind + ".weight", {2048, 6144}, 8);
                add(p + "ffn_down.weight", {6144, 2048}, 8);
            }
            return;
        }
#include "bench_profile.inc"
        require(g.tensors.size() == 912, "benchmark manifest mismatch");
    }
};
static void agentic_benchmark(Model &m, const Tokenizer &tok, int drafts, int limit, int rounds) {
    using A = Json::Array;
    using O = Json::Object;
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
        double prepare = seconds(start);
        int steps = 0, accepted = 0;
        auto run = [&](bool spec) {
            Generation stats;
            index_prompt(stats, m, tok, req, ids.size());
            std::vector<int> tokens;
            NamedToolBoundary boundary;
            generate(m, {0}, rng, limit, spec ? drafts : 0, spec, stats, false, fixed, [&](int id) {
                tokens.push_back(id);
                if (!fixed.empty())
                    boundary.consume(tok.decode(id));
                return id != tok.eos && !boundary.complete;
            });
            steps = stats.steps;
            accepted = stats.accepted;
            return tokens;
        };
        auto baseline = run(false);
        auto restore = [&] { cache.restore(m, session, ids); };
        double elapsed = median_decode(
            rounds, restore, [&] { return run(true); },
            [&](const auto &output, int) {
                require(output == baseline, "Pi trace token mismatch: " + label);
            });
        std::cout << "Pi " << label << " output " << baseline.size() << " tok/s " << baseline.size() / elapsed
                  << " forced " << std::min<size_t>(limit, fixed.size()) << " steps " << steps << " accepted "
                  << accepted << " cached_tokens " << hit << "/" << ids.size()
                  << " restore+prefill+checkpoint ms " << prepare * 1000 << "\n";
        if (!fresh) {
            total_time += elapsed;
            total_tokens += baseline.size();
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
int main(int argc, char **argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout
            << "q4infer_bench [--model SHARD --lora ADAPTER] [--dflash COMPANION] [--draft-tokens 1..15] "
               "[--proposal-head full|optimized] [--tokens 1..256] [--rounds 1..31] [--agentic 0|1] "
               "[--profile 0|1]\n";
        return 0;
    }
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 0, "benchmark requires CC 12.0");
    Options args(argc, argv,
                 {"--model", "--lora", "--dflash", "--proposal-head", "--drafts", "--draft-tokens", "--ctx",
                  "--prefill-tokens", "--tokens", "--rounds", "--agentic", "--profile"},
                 {"--drafts", "--draft-tokens"});
    auto head = args.value("--proposal-head", "optimized");
    int length = args.integer("--tokens", 48), drafts = args.integer("--draft-tokens", 3),
        rounds = args.integer("--rounds", 3);
    bool profile = args.integer("--profile", 0), agentic = args.integer("--agentic", 1);
    auto path = args.value("--model");
    require(rounds > 0 && rounds <= 31, "benchmark rounds must be 1..31");
    require(drafts >= 1 && drafts <= 15, "draft count must be 1..15");
    require(length > 0 && length <= 256, "benchmark generates 1..256 tokens");
    std::cout << std::unitbuf << prop.name << " | " << (path.empty() ? "synthetic" : "published")
              << " trunk + MTP, host PLE\n";
    std::unique_ptr<Synthetic> synth;
    std::unique_ptr<Gguf> real;
    auto lora = args.value("--lora").empty() ? nullptr : args.file("--lora");
    std::unique_ptr<Tokenizer> tok;
    if (path.empty())
        synth = std::make_unique<Synthetic>();
    else {
        real = std::make_unique<Gguf>(path);
        tok = std::make_unique<Tokenizer>(*real);
    }
    auto &gg = real ? *real : synth->g;
    std::vector<int> prompt = {82, 596, 9001, 764, 82, 596, 9001, 764};
    if (tok) {
        Json req = Json::Object{
            {"reasoning_effort", "off"},
            {"messages",
             Json::Array{
                 Json::Object{{"role", "system"},
                              {"content", "You are a coding agent editing a Python module."}},
                 Json::Object{{"role", "user"},
                              {"content",
                               "Return the updated function in a code block. Change only the exception to "
                               "ValueError and keep the rest identical.\n\ndef normalize_path(path: str) "
                               "-> str:\n    if not path.strip():\n        raise RuntimeError('empty "
                               "path')\n    return path.strip().replace('\\\\', '/')"}}}}};
        prompt = tok->chat(req);
    }
    size_t free0, total;
    check(cudaMemGetInfo(&free0, &total));
    require(head == "optimized" || head == "full", "invalid proposal head");
    auto companion = args.value("--dflash").empty() ? nullptr : args.file("--dflash");
    std::unique_ptr<Synthetic> synthetic_flash;
    if (synth && !companion)
        synthetic_flash = std::make_unique<Synthetic>(true);
    auto flash = companion ? companion.get() : synthetic_flash ? &synthetic_flash->g : nullptr;
    int cap = args.integer("--ctx", std::max<size_t>(2048, prompt.size() + length + 16));
    Model m(gg, lora.get(), cap, head == "optimized", flash);
    m.use_flash = false;
    size_t free1;
    check(cudaMemGetInfo(&free1, &total));
    std::cout << "GPU engine allocation MiB " << (free0 - free1) / 1048576. << " | PLE pinned bytes "
              << gg.tensors.at("per_layer_token_embd.weight").data.size() << "\n";
    if (args.contains("--prefill-tokens")) {
        int n = args.integer("--prefill-tokens", 0);
        require(flash && n > 64 && n <= cap - std::max(length, m.flash_block), "invalid native-context run");
        m.use_flash = true;
        std::vector<int> ids(n);
        for (int i = 0; i < n; ++i)
            ids[i] = prompt[i % prompt.size()];
        auto start = Clock::now();
        prefill(m, std::span(ids).first(n - 49));
        auto snap = m.trunk.save();
        auto tail = std::span(ids).last(49);
        prefill(m, tail);
        auto before = m.current_logits();
        auto proposals = m.diffuse(m.trunk.next_id, drafts);
        auto decode = [&](int k) {
            Generation stats;
            std::mt19937_64 rng(12);
            std::vector<int> out;
            generate(m, {0}, rng, length, k, k > 0, stats, false, {}, [&](int token) {
                out.push_back(token);
                return true;
            });
            return out;
        };
        std::cout << "context " << cap << " prefilled " << n << " prefill/checkpoint seconds "
                  << seconds(start) << "\n";
        auto expected = decode(0);
        auto restore = [&] {
            m.trunk.restore(snap);
            prefill(m, tail);
            require(before == m.current_logits() && proposals == m.diffuse(m.trunk.next_id, drafts),
                    "cache wrap/restore changed target logits or draft proposals");
        };
        auto rate = [&](int k) {
            auto elapsed = median_decode(
                rounds, restore, [&] { return decode(k); },
                [&](const auto &ids, int) {
                    require(ids == expected, "long-context greedy parity failure");
                });
            return length / elapsed;
        };
        double single = rate(0), hybrid = rate(drafts);
        check(cudaMemGetInfo(&free1, &total));
        std::cout << "context " << cap << " active " << m.trunk.tokens.size() << " generated " << length
                  << " T=1 tok/s " << single << " hybrid tok/s " << hybrid
                  << " engine allocation delta bytes " << free0 - free1 << " device free bytes " << free1
                  << " device total bytes " << total << " snapshot/replay matched\n";
        return 0;
    }
    std::cout << "Median of " << rounds << " warmed runs; draft head " << head << "\n";
    std::mt19937_64 rng(12);
    auto start = Clock::now();
    prefill(m, prompt);
    Generation stats;
    generate_step(m, {0}, rng, 0, false, stats);
    std::cout << "cold prefill + first token ms (includes graph instantiation) " << seconds(start) * 1000
              << "\n";
    m.reset();
    prefill(m, prompt);
    PrefixCache cache;
    cache.store(m, "bench");
    start = Clock::now();
    size_t hit = cache.restore(m, "bench", prompt);
    generate_step(m, {0}, rng, 0, false, stats);
    std::cout << "DDR5 restore + first token ms " << seconds(start) * 1000 << " cached_tokens " << hit
              << "\n";
    std::vector<int> baseline;
    for (int mode = 0; mode < (flash ? 5 : 3); mode++) {
        if (mode == 3) {
            m.use_flash = true;
            m.reset();
            prefill(m, prompt, false);
            cache.store(m, "flash");
        }
        auto run = [&]() {
            std::vector<int> output;
            stats = {};
            generate(m, {0}, rng, length, mode ? drafts : 0, mode == 2 || mode == 4, stats, false, {},
                     [&](int id) {
                         output.push_back(id);
                         return !tok || id != tok->eos;
                     });
            return output;
        };
        auto restore = [&] { cache.restore(m, m.use_flash ? "flash" : "bench", prompt); };
        double elapsed = median_decode(rounds, restore, run, [&](const auto &output, int trial) {
            if (mode == 0 && trial == 0)
                baseline = output;
            else
                require(output == baseline, "greedy token mismatch on timed repetition");
        });
        static constexpr const char *labels[] = {"T=1", "MTP", "suffix + MTP", "DFlash2", "suffix + DFlash2"};
        std::cout << labels[mode] << (mode ? " K=" + std::to_string(drafts) : "") << " tokens "
                  << baseline.size() << " seconds " << elapsed << " tok/s " << baseline.size() / elapsed
                  << " steps " << stats.steps << " accepted " << stats.accepted << " checked "
                  << stats.verified << " suffix drafts " << stats.lookup_drafts << "\n";
        if (profile) {
            cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
            m.profile = true;
            m.timings_ms.clear();
            run();
            std::cout << "CUDA event ms/output token";
            for (auto &[name, ms] : m.timings_ms)
                std::cout << " | " << name << " " << ms / baseline.size();
            std::cout << "\n";
            m.profile = false;
        }
    }
    // Replay already-known token IDs to isolate the cost of target verification.
    // This upper bound excludes drafting and cannot be counted as decode throughput.
    cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
    auto replay_verify = [&]() {
        for (size_t i = 0; i < baseline.size(); i += drafts + 1)
            m.decide(std::span(baseline).subspan(i, std::min<size_t>(drafts + 1, baseline.size() - i)), true,
                     0, {});
    };
    replay_verify();
    cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
    start = Clock::now();
    replay_verify();
    std::cout << "target-only replay, known continuation at T=" << drafts + 1 << " positions/s "
              << baseline.size() / seconds(start) << "\n";
    ContextIndex index;
    index.extend(prompt);
    std::vector<double> probes;
    probes.reserve(4096);
    for (int i = 0; i < 4096; i++) {
        start = Clock::now();
        auto proposal = index.propose(prompt, prompt[i % prompt.size()], 15);
        probes.push_back(seconds(start) * 1e6);
    }
    std::sort(probes.begin(), probes.end());
    std::cout << "CPU indexed lookup microseconds p50 " << probes[2048] << " p99 " << probes[4055] << "\n";
    if (tok) {
        std::cout << "completion ";
        for (int token : baseline)
            if (token != tok->eos)
                std::cout << tok->decode(token);
        std::cout << "\n";
    }
    if (tok && agentic)
        agentic_benchmark(m, *tok, drafts, length, rounds);
    check(cudaMemGetInfo(&free1, &total));
    std::cout << "final VRAM used/free MiB " << (total - free1) / 1048576. << "/" << free1 / 1048576. << "\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
