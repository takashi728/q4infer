#include "speculate.h"
#include "tokenizer.h"
#include <chrono>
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
    Synthetic() {
#include "bench_profile.inc"
        require(g.tensors.size() == 912, "benchmark manifest mismatch");
    }
};
int main(int argc, char **argv) try {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 0, "benchmark requires CC 12.0");
    std::string path, adapter;
    int length = 48, drafts = 3;
    for (int i = 1; i < argc; i++) {
        std::string key = argv[i];
        require(i + 1 < argc, "missing benchmark option value");
        std::string val = argv[++i];
        if (key == "--model")
            path = val;
        else if (key == "--lora")
            adapter = val;
        else if (key == "--drafts")
            drafts = std::stoi(val);
        else if (key == "--tokens")
            length = std::stoi(val);
        else
            throw std::runtime_error("unknown option " + key);
    }
    require(drafts >= 1 && drafts <= 6, "draft count must be 1..6");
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
                 Json::Object{
                     {"role", "user"},
                     {"content", "Return the updated function in a code block. Change only the exception to "
                                 "ValueError and keep the rest identical.\n\ndef normalize_path(path: str) "
                                 "-> str:\n    if not path.strip():\n        raise RuntimeError('empty "
                                 "path')\n    return path.strip().replace('\\\\', '/')"}}}}};
        prompt = tok->chat(req);
    }
    size_t free0, total;
    check(cudaMemGetInfo(&free0, &total));
    Model m(gg, lora.get(), prompt.size() + length + 8);
    size_t free1;
    check(cudaMemGetInfo(&free1, &total));
    std::cout << "GPU engine allocation MiB " << (free0 - free1) / 1048576. << " | PLE pinned bytes "
              << gg.tensors.at("per_layer_token_embd.weight").data.size() << "\n";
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
    for (int mode = 0; mode < 3; mode++) {
        auto run = [&]() {
            std::vector<int> output;
            stats = {};
            while (output.size() < length) {
                int k = std::min(mode ? drafts : 0, length - 1 - int(output.size()));
                auto next = generate_step(m, {0}, rng, k, mode == 2, stats);
                for (int t : next) {
                    output.push_back(t);
                    if (tok && t == tok->eos)
                        return output;
                }
            }
            return output;
        };
        cache.restore(m, "bench", prompt);
        run();
        cache.restore(m, "bench", prompt);
        start = Clock::now();
        auto output = run();
        double elapsed = seconds(start);
        if (mode == 0)
            baseline = output;
        else
            require(output == baseline, "greedy speculative token mismatch");
        std::cout << (mode == 0   ? "T=1"
                      : mode == 1 ? "MTP K=" + std::to_string(drafts)
                                  : "suffix + MTP K=" + std::to_string(drafts))
                  << " tokens " << output.size() << " seconds " << elapsed << " tok/s "
                  << output.size() / elapsed << " steps " << stats.steps << " accepted " << stats.accepted
                  << " checked " << stats.verified << " suffix drafts " << stats.lookup_drafts << "\n";
    }
    if (tok) {
        std::cout << "completion ";
        for (int token : baseline)
            if (token != tok->eos)
                std::cout << tok->decode(token);
        std::cout << "\n";
    }
    check(cudaMemGetInfo(&free1, &total));
    std::cout << "final VRAM used/free MiB " << (total - free1) / 1048576. << "/" << free1 / 1048576. << "\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
