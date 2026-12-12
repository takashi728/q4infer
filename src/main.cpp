#include "server.h"
#include <fstream>
#include <iostream>
using namespace q4;
int main(int argc, char **argv) try {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; i++) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "q4infer --model SHARD [--lora FILE] [--host 127.0.0.1] [--port 8080] [--ctx 4096] "
                         "[--drafts 0..6]\n"
                      << "q4infer --model SHARD --tokens ID,ID --logits FILE [--chunk 1..7] [--mtp-logits "
                         "FILE]\nq4infer --model SHARD --tokens ID,ID --generate COUNT [--drafts 0..6] "
                         "[--lookup 0|1]\n";
            return 0;
        }
        require(key.starts_with("--") && i + 1 < argc, "expected --option value");
        args[key] = argv[++i];
    }
    auto integer = [&](std::string key, int fallback) {
        return args.contains(key) ? std::stoi(args[key]) : fallback;
    };
    Gguf g(args.at("--model"));
    std::unique_ptr<Gguf> lora;
    if (args.contains("--lora"))
        lora = std::make_unique<Gguf>(args["--lora"]);
    Model model(g, lora.get(), integer("--ctx", 4096));
    if (args.contains("--tokens")) {
        std::vector<int> tokens;
        std::string_view csv = args["--tokens"];
        while (!csv.empty()) {
            auto pos = csv.find(',');
            int id;
            auto field = csv.substr(0, pos);
            auto [p, e] = std::from_chars(field.data(), field.data() + field.size(), id);
            require(e == std::errc{} && p == field.end(), "invalid token list");
            tokens.push_back(id);
            if (pos == csv.npos)
                break;
            csv.remove_prefix(pos + 1);
        }
        if (args.contains("--generate")) {
            int limit = integer("--generate", 0), drafts = integer("--drafts", 3);
            require(limit > 0 && tokens.size() + limit <= model.capacity, "invalid generation length");
            prefill(model, tokens, drafts > 0);
            Generation stats;
            std::mt19937_64 rng(integer("--seed", 1));
            int written = 0;
            while (written < limit) {
                auto generated = generate_step(model, {0}, rng, std::min(drafts, limit - written - 1),
                                               integer("--lookup", 1), stats);
                for (int id : generated) {
                    if (written++)
                        std::cout << ',';
                    std::cout << id;
                }
            }
            std::cout << "\n";
            return 0;
        }
        int chunk = integer("--chunk", 7);
        require(chunk > 0 && chunk <= 7, "chunk must be 1..7");
        std::ofstream logits(args.at("--logits"), std::ios::binary);
        logits.exceptions(std::ios::failbit | std::ios::badbit);
        std::ofstream draft;
        if (args.contains("--mtp-logits")) {
            draft.open(args["--mtp-logits"], std::ios::binary);
            draft.exceptions(std::ios::failbit | std::ios::badbit);
        }
        for (size_t at = 0; at < tokens.size(); at += chunk) {
            auto batch = std::span(tokens).subspan(at, std::min<size_t>(chunk, tokens.size() - at));
            model.seed_draft();
            auto out = model.forward(batch);
            for (auto &v : out)
                logits.write((char *)v.data(), 4 * model.vocab);
            if (draft.is_open()) {
                auto teacher = model.forward(batch, Pass::Teacher);
                for (auto &v : teacher)
                    draft.write((char *)v.data(), 4 * model.vocab);
            }
        }
    } else {
        int drafts = integer("--drafts", 3), port = integer("--port", 8080);
        require(drafts >= 0 && drafts <= 6 && port >= 0 && port <= 65535, "invalid server options");
        serve(model, Tokenizer(g), args.contains("--host") ? args["--host"] : "127.0.0.1", port, drafts);
    }
} catch (const std::exception &e) {
    std::cerr << "q4infer: " << e.what() << "\n";
    return 1;
}
