#include "bench_agentic.h"
#include "tokenizer.h"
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
    std::string path, adapter, companion_path, head = "optimized";
    int length = 48, drafts = 3, rounds = 3;
    bool profile = false, agentic = true;
    for (int i = 1; i < argc; i++) {
        std::string key = argv[i];
        require(i + 1 < argc, "missing benchmark option value");
        std::string val = argv[++i];
        if (key == "--rounds")
            rounds = std::stoi(val);
        else if (key == "--agentic")
            agentic = std::stoi(val) != 0;
        else if (key == "--profile")
            profile = std::stoi(val) != 0;
        else if (key == "--model")
            path = val;
        else if (key == "--lora")
            adapter = val;
        else if (key == "--dflash")
            companion_path = val;
        else if (key == "--proposal-head")
            head = val;
        else if (key == "--drafts" || key == "--draft-tokens")
            drafts = std::stoi(val);
        else if (key == "--tokens")
            length = std::stoi(val);
        else
            throw std::runtime_error("unknown option " + key);
    }
    require(rounds > 0 && rounds <= 31, "benchmark rounds must be 1..31");
    require(drafts >= 1 && drafts <= 15, "draft count must be 1..15");
    require(length > 0 && length <= 256, "benchmark generates 1..256 tokens");
    std::cout << std::unitbuf << prop.name << " | " << (path.empty() ? "synthetic" : "published")
              << " trunk + MTP, host PLE\n";
    std::unique_ptr<Synthetic> synth;
    std::unique_ptr<Gguf> real, lora;
    std::unique_ptr<Tokenizer> tok;
    if (path.empty())
        synth = std::make_unique<Synthetic>();
    else {
        real = std::make_unique<Gguf>(path);
        tok = std::make_unique<Tokenizer>(*real);
    }
    if (!adapter.empty())
        lora = std::make_unique<Gguf>(adapter);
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
    std::unique_ptr<Gguf> companion;
    if (!companion_path.empty())
        companion = std::make_unique<Gguf>(companion_path);
    std::unique_ptr<Synthetic> synthetic_flash;
    if (synth && !companion)
        synthetic_flash = std::make_unique<Synthetic>(true);
    auto flash = companion ? companion.get() : synthetic_flash ? &synthetic_flash->g : nullptr;
    Model m(gg, lora.get(), std::max<size_t>(2048, prompt.size() + length + 16), head == "optimized", flash);
    m.use_flash = false;
    size_t free1;
    check(cudaMemGetInfo(&free1, &total));
    std::cout << "GPU engine allocation MiB " << (free0 - free1) / 1048576. << " | PLE pinned bytes "
              << gg.tensors.at("per_layer_token_embd.weight").data.size() << "\n";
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
            while (output.size() < length) {
                int k = std::min(mode ? drafts : 0, length - 1 - int(output.size()));
                auto next = generate_step(m, {0}, rng, k, mode == 2 || mode == 4, stats);
                for (int t : next) {
                    output.push_back(t);
                    if (tok && t == tok->eos)
                        return output;
                }
            }
            return output;
        };
        cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
        run();
        std::vector<double> samples;
        std::vector<int> output;
        for (int trial = 0; trial < rounds; trial++) {
            cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
            start = Clock::now();
            output = run();
            samples.push_back(seconds(start));
            if (mode == 0 && trial == 0)
                baseline = output;
            else
                require(output == baseline, "greedy token mismatch on timed repetition");
        }
        std::sort(samples.begin(), samples.end());
        double elapsed = samples[rounds / 2];
        std::cout << (mode == 0   ? "T=1"
                      : mode == 1 ? "MTP K=" + std::to_string(drafts)
                                  : (mode == 2   ? "suffix + MTP K="
                                     : mode == 3 ? "DFlash2 K="
                                                 : "suffix + DFlash2 K=") +
                                        std::to_string(drafts))
                  << " tokens " << output.size() << " seconds " << elapsed << " tok/s "
                  << output.size() / elapsed << " steps " << stats.steps << " accepted " << stats.accepted
                  << " checked " << stats.verified << " suffix drafts " << stats.lookup_drafts << "\n";
        if (profile) {
            cache.restore(m, m.use_flash ? "flash" : "bench", prompt);
            m.profile = true;
            m.timings_ms.clear();
            run();
            std::cout << "CUDA event ms/output token";
            for (auto &[name, ms] : m.timings_ms)
                std::cout << " | " << name << " " << ms / output.size();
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
