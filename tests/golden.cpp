#include "speculate.h"
#include <filesystem>
#include <fstream>
#include <iostream>
namespace fs = std::filesystem;
using namespace q4;
int main(int argc, char **argv) try {
    require(argc == 2, "fixture directory required");
    fs::path root = argv[1];
    Gguf weights(root / "mini-00001-of-00002.gguf"), repair(root / "repair.gguf");
    Model model(weights, &repair, 128);
    std::vector<int> ids = {42, 1, 9, 4, 19, 4, 7, 11, 13, 5};
    auto read = [&](fs::path path) {
        std::ifstream f(path, std::ios::binary);
        std::vector<float> v(size_t(model.vocab) * ids.size());
        require(bool(f.read((char *)v.data(), v.size() * 4)) && f.peek() == EOF, "bad NumPy fixture");
        return v;
    };
    auto trunk = read(root / "trunk.f32"), draft = read(root / "chain.f32");
    auto compare = [&](auto &ref, int at, const auto &actual) {
        for (int i = 0; i < model.vocab; i++) {
            float expected = ref[at * model.vocab + i];
            require(std::abs(actual[i] - expected) <= 0.0008 * (1 + std::abs(expected)),
                    "NumPy mismatch at token " + std::to_string(at));
        }
    };
    auto seq = std::span(ids);
    auto prefix = seq.first(6);
    auto y = model.forward(prefix), d = model.forward(prefix, Pass::Teacher);
    for (int i = 0; i < 6; i++) {
        compare(trunk, i, y[i]);
        compare(draft, i, d[i]);
    }
    PrefixCache cache;
    cache.store(model, "pi");
    model.seed_draft();
    for (int i = 6; i < 10; i++) {
        auto pred = model.forward(seq.subspan(i, 1), Pass::Draft);
        compare(draft, i, pred[0]);
    }
    auto verified = model.forward(seq.subspan(6), Pass::Verify);
    for (int i = 6; i < 10; i++)
        compare(trunk, i, verified[i - 6]);
    model.accept_prefix(4, 2, verified[1]);
    auto replay = model.forward(seq.last(2));
    compare(trunk, 8, replay[0]);
    compare(trunk, 9, replay[1]);
    model.reset();
    require(cache.restore(model, "pi", seq) == 6, "prefix restore mismatch");
    replay = model.forward(seq.subspan(6));
    for (int i = 6; i < 10; i++)
        compare(trunk, i, replay[i - 6]);
    std::cout << "NumPy trunk, chained draft, rollback and prefix replay passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
