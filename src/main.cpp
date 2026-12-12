#include "chat.h"
#include <fstream>
#include <iostream>
using namespace q4;
static std::ofstream binary_file(const std::string &path) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    return file;
}
static void write_rows(std::ofstream &file, const std::vector<std::vector<float>> &rows) {
    for (const auto &row : rows)
        file.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
}
int main(int argc, char **argv) try {
    Options args(argc, argv);
    if (args.contains("--help")) {
        std::cout << "q4infer --model SHARD [--lora FILE] [--host 127.0.0.1] [--port 8080] [--ctx 65536] "
                     "[--spec none|mtp|dflash|dflash2|hybrid] [--draft-tokens 1..15] [--dflash FILE] "
                     "[--proposal-head full|optimized]\n"
                  << "q4infer --model SHARD --tokens ID,ID --logits FILE [--chunk 1..16] [--mtp-logits "
                     "FILE]\nq4infer --model SHARD --tokens ID,ID --generate COUNT [--drafts 0..15] "
                     "[--lookup 0|1]\n";
        return 0;
    }
    Gguf g(args.at("--model"));
    auto lora = args.file("--lora");
    auto spec = args.value("--spec", "hybrid");
    require(spec == "none" || spec == "mtp" || spec == "hybrid" || spec == "dflash" || spec == "dflash2",
            "invalid --spec");
    bool lookup = spec == "hybrid" && args.integer("--lookup", 1);
    int drafts = args.integer("--draft-tokens", args.integer("--drafts", 3));
    require(drafts >= int(args.contains("--draft-tokens")) && drafts <= 15, "invalid draft count");
    if (spec == "none")
        drafts = 0;
    auto head = args.value("--proposal-head", "full");
    require(head == "full" || head == "optimized", "invalid --proposal-head");
    auto companion = args.file("--dflash");
    require((spec != "dflash" && spec != "dflash2") || companion, "--dflash companion required for " + spec);
    Model model(g, lora.get(),
                args.integer("--ctx", std::min<uint64_t>(65536, g.integer("qwen4exp.context_length"))),
                head == "optimized", companion.get());
    model.use_flash = companion && spec != "mtp" && spec != "none";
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
            int limit = args.integer("--generate", 0);
            require(limit > 0 && tokens.size() + limit <= model.capacity, "invalid generation length");
            prefill(model, tokens, drafts > 0);
            Generation stats;
            std::mt19937_64 rng(args.integer("--seed", 1));
            Sampling sampling{args.contains("--temperature") ? std::stod(args["--temperature"]) : 0.,
                              args.contains("--top-p") ? std::stod(args["--top-p"]) : 1.,
                              args.integer("--top-k", 0)};
            require(sampling.temperature >= 0 && sampling.top_p > 0 && sampling.top_p <= 1 &&
                        sampling.top_k >= 0,
                    "invalid sampling settings");
            int written = 0;
            generate(model, sampling, rng, limit, drafts, lookup, stats, false, {}, [&](int id) {
                if (written++)
                    std::cout << ',';
                std::cout << id;
                return true;
            });
            std::cout << "\n";
            return 0;
        }
        if (args.contains("--dflash-logits")) {
            require(model.use_flash && tokens.size() > 1, "DFlash logits require prefix and anchor");
            prefill(model, std::span(tokens).first(tokens.size() - 1), false);
            std::vector<int> noise(std::min(drafts + 1, model.flash_block), model.mask_token);
            noise[0] = tokens.back();
            auto file = binary_file(args["--dflash-logits"]);
            write_rows(file, model.forward(noise, Pass::Diffuse));
            for (int t : model.diffuse(tokens.back(), drafts))
                std::cout << t << ' ';
            return 0;
        }
        int chunk = args.integer("--chunk", 7);
        require(chunk > 0 && chunk <= 16, "chunk must be 1..16");
        auto logits = binary_file(args.at("--logits"));
        std::ofstream draft;
        if (args.contains("--mtp-logits"))
            draft = binary_file(args["--mtp-logits"]);
        for (size_t at = 0; at < tokens.size(); at += chunk) {
            auto batch = std::span(tokens).subspan(at, std::min<size_t>(chunk, tokens.size() - at));
            model.seed_draft();
            write_rows(logits, model.forward(batch));
            if (draft.is_open())
                write_rows(draft, model.forward(batch, Pass::Teacher));
        }
    } else {
        int port = args.integer("--port", 8080);
        require(drafts >= 0 && drafts <= 15 && port >= 0 && port <= 155535, "invalid server options");
        serve(model, Tokenizer(g), args.value("--host", "127.0.0.1"), port, drafts, lookup);
    }
} catch (const std::exception &e) {
    std::cerr << "q4infer: " << e.what() << "\n";
    return 1;
}
