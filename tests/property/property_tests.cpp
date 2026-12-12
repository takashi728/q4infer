#include "prop.h"
#include "chat.h"
#include "stream_parser.h"
#include "tokenizer.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
using namespace q4;
using prop::Input;
using fs_path = std::filesystem::path;
using V = std::vector<int>;
using Logits = std::vector<std::vector<float>>;
using O = Json::Object;
using A = Json::Array;
void gpu_properties();
namespace {
void near(const Logits &a, const Logits &b) {
    require(a.size() == b.size(), "different sequence lengths");
    for (size_t i = 0; i < a.size(); ++i) {
        require(a[i].size() == b[i].size(), "different vocabulary sizes");
        for (size_t j = 0; j < a[i].size(); ++j)
            require(std::abs(a[i][j] - b[i][j]) < .00012f * (1 + std::abs(a[i][j])),
                    "different continuation logits");
    }
}
void snapshot_equal(const Snapshot &a, const Snapshot &b) {
    require(a.tokens == b.tokens && a.next_id == b.next_id && a.logits == b.logits &&
                a.data.size() == b.data.size() &&
                (!a.data.size() || !std::memcmp(a.data.data(), b.data.data(), a.data.size() * 4)),
            "restored snapshot differs");
}
V generate(Model &m, const V &prefix, Sampling opt, int k, bool lookup, int length, unsigned seed,
           bool profile = false) {
    m.reset();
    m.profile = profile;
    prefill(m, prefix, k > 0);
    std::mt19937_64 rng(seed);
    Generation stats;
    V result;
    while (result.size() < length) {
        auto ids = generate_step(m, opt, rng, std::min(k, length - int(result.size()) - 1), lookup, stats);
        result.insert(result.end(), ids.begin(), ids.end());
    }
    m.profile = false;
    return result;
}
void rollback(Model &m, Input &in, bool compare_state) {
    int len = in.between(2, 16), keep = in.between(1, len - 1);
    auto prefix = in.tokens(in.between(1, 12), m.vocab), candidates = in.tokens(len, m.vocab),
         tail = in.tokens(in.between(1, 6), m.vocab);
    m.reset();
    m.forward(prefix);
    auto y = m.forward(candidates, Pass::Verify);
    m.accept_prefix(len, keep, y[keep - 1]);
    auto replay = m.forward(tail);
    m.reset();
    m.forward(prefix);
    m.forward(std::span(candidates).first(keep));
    auto clean = m.forward(tail);
    near(clean, replay);
    if (compare_state) {
        PrefixCache cache;
        cache.store(m, "clean");
        auto full = m.trunk.tokens;
        auto saved = m.trunk.save();
        m.forward(candidates);
        require(cache.restore(m, "clean", full) == full.size(), "wrong checkpoint");
        snapshot_equal(saved, m.trunk.save());
    }
}
void teacher(Model &m, Input &in, bool previous) {
    auto prefix = in.tokens(previous ? in.between(1, 9) : 1, m.vocab),
         ids = in.tokens(in.between(2, 16), m.vocab);
    m.reset();
    prefill(m, prefix);
    m.forward(ids);
    auto batch = m.forward(ids, Pass::Teacher);
    m.reset();
    prefill(m, prefix);
    Logits scalar;
    for (int id : ids) {
        m.forward(V{id});
        scalar.push_back(m.forward(V{id}, Pass::Teacher)[0]);
    }
    near(batch, scalar);
}
void model_properties(const fs_path &root) {
    auto path = root / "mini-00001-of-00002.gguf";
    Gguf g(path), repair(root / "repair.gguf");
    Model m(g, &repair, 128, true);
    {
        Gguf alias(path);
        for (auto it = alias.tensors.begin(); it != alias.tensors.end();) {
            if (!it->first.starts_with("output_hc_")) {
                ++it;
                continue;
            }
            auto node = alias.tensors.extract(it++);
            node.key().replace(0, 10, "hc_head_");
            alias.tensors.insert(std::move(node));
        }
        Model alternate(alias, &repair, 128, true);
        prop::run("hc_alias_logits", 12, [&](Input &in) {
            auto ids = in.tokens(in.between(1, 16), m.vocab);
            m.reset();
            alternate.reset();
            near(m.forward(ids), alternate.forward(ids));
            near(m.forward(ids, Pass::Teacher), alternate.forward(ids, Pass::Teacher));
        });
    }
    prop::run("branch_stream_restore", 12, [&](Input &in) {
        auto prefix = in.tokens(in.between(1, 12), m.vocab), branch = in.tokens(in.between(1, 12), m.vocab);
        m.reset();
        prefill(m, prefix);
        PrefixCache cache;
        cache.store(m, "pi");
        auto before = m.trunk.save(), draft = m.draft.save();
        m.chain(branch.front(), in.between(1, 15));
        m.forward(branch, Pass::Verify);
        require(cache.restore(m, "pi", prefix) == prefix.size(), "missing branch");
        snapshot_equal(before, m.trunk.save());
        snapshot_equal(draft, m.draft.save());
    });
    prop::run("journal_lifetime", 24, [&](Input &in) {
        int n = in.between(2, 16), keep = in.between(1, n - 1);
        auto ids = in.tokens(n, m.vocab);
        m.reset();
        m.forward(V{1});
        auto logits = m.forward(ids, Pass::Verify);
        auto invalid = [&](int width, const std::vector<float> &row) {
            try {
                m.accept_prefix(width, keep, row);
            } catch (const std::runtime_error &e) {
                require(std::string_view(e.what()) == "invalid verification prefix", "unexpected rejection");
                return;
            }
            throw std::runtime_error("stale or mismatched journal accepted");
        };
        invalid(n, std::vector<float>(in.between(1, 16)));
        invalid(n + 1, {});
        switch (in.between(0, 3)) {
        case 0: {
            auto saved = m.trunk.save();
            m.trunk.restore(saved);
            break;
        }
        case 1:
            m.forward(V{1});
            break;
        case 2:
            m.reset();
            break;
        default:
            m.accept_prefix(n, keep, logits[keep - 1]);
            break;
        }
        invalid(n, {});
    });
    prop::run("rollback_exact_readout", 24, [&](Input &in) {
        int n = in.between(2, 16), keep = in.between(1, n - 1);
        auto ids = in.tokens(n, m.vocab), prefix = in.tokens(in.between(1, 6), m.vocab);
        m.reset();
        m.forward(prefix);
        auto expected = m.forward(std::span(ids).first(keep)).back();
        m.reset();
        m.forward(prefix);
        if (in.bit())
            m.predict(ids, Pass::Verify);
        else
            m.forward(ids, Pass::Verify);
        m.accept_prefix(n, keep, {});
        near({expected}, {m.current_logits()});
    });
    prop::run("batch_admission", 48, [&](Input &in) {
        size_t cap = in.between(1, 128), history = in.between(0, 128), width = in.between(0, 32);
        if (in.bit())
            width += 1ull << 32;
        require(Model::fits_batch(history, width, cap) ==
                    (width >= 1 && width <= 16 && __uint128_t(history) + width <= cap),
                "batch narrowed before admission");
        m.reset();
        try {
            m.forward(V(in.between(17, 32), 1));
        } catch (const std::runtime_error &e) {
            require(std::string_view(e.what()) == "context capacity exceeded or invalid batch",
                    "unexpected rejection");
            return;
        }
        throw std::runtime_error("oversized batch accepted");
    });
    prop::run("accepted_prefix_logits", 18, [&](Input &i) { rollback(m, i, false); });
    prop::run("draft_realign", 12, [&](Input &in) {
        auto ids = in.tokens(in.between(1, 8), m.vocab);
        m.reset();
        prefill(m, ids);
        Generation stats;
        std::mt19937_64 rng(in.next());
        auto generated = generate_step(m, {0}, rng, in.between(2, 10), in.bit(), stats);
        int anchor = in.between(0, m.vocab - 1), count = in.between(1, 12);
        auto first = m.chain(anchor, count);
        ids.insert(ids.end(), generated.begin(), generated.end());
        m.reset();
        prefill(m, ids);
        require(first == m.chain(anchor, count), "wrong MTP state after verification");
    });
    prop::run("lookup_target_parity", 12, [&](Input &in) {
        auto motif = in.tokens(in.between(2, 5), m.vocab);
        V repeat = motif;
        for (int i = 0; i < 4; i++)
            repeat.insert(repeat.end(), motif.begin(), motif.end());
        ContextIndex index;
        index.extend(repeat);
        auto proposal = index.propose(repeat, motif.front(), in.between(3, 15));
        for (size_t j = 0; j < proposal.size(); ++j)
            require(proposal[j] == motif[(j + 1) % motif.size()], "wrong suffix");
        require(!proposal.empty(), "missed repeated suffix");
        auto target = generate(m, repeat, {0}, 0, false, 20, 4);
        require(target == generate(m, repeat, {0}, in.between(3, 15), true, 20, 4), "suffix changed output");
    });
    prop::run("profile_readout", 8, [&](Input &in) {
        auto prefix = in.tokens(in.between(1, 8), m.vocab);
        int n = in.between(3, 10);
        auto base = generate(m, prefix, {0}, 0, false, n, 1);
        for (bool lookup : {false, true})
            require(base == generate(m, prefix, {0}, 4, lookup, n, 1, true), "profile changed output");
        require(!m.timings_ms.empty(), "missing CUDA events");
    });
    prop::run("verify_batch_width", 24, [&](Input &in) {
        auto ids = in.tokens(in.between(1, 16), m.vocab);
        m.reset();
        auto batch = m.forward(ids, Pass::Verify);
        m.reset();
        Logits single;
        for (int id : ids)
            single.push_back(m.forward(V{id})[0]);
        near(batch, single);
    });
    prop::run("teacher_predecessor", 16, [&](Input &in) { teacher(m, in, true); });
    {
        Gguf placed(path);
        placed.metadata["qwen4exp.ple.layers"] = std::vector<uint64_t>{0, 1};
        for (auto &[key, t] : placed.tensors)
            if (key.starts_with("blk.0.ple_"))
                placed.tensors["blk.1." + key.substr(6)] = t;
        Model attention_ple(placed, &repair, 128);
        prop::run("attention_ple_reject", 12, [&](Input &in) { rollback(attention_ple, in, false); });
    }
    prop::run("compact_recurrence_journal", 16, [&](Input &in) { rollback(m, in, true); });
    {
        // Expand a tiny head past 18,432 so the actual dynamic GPU row map is active.
        Gguf large(path), large_repair(root / "repair.gguf");
        constexpr int vocab = 21000, base = 16384, dynamic = 18432 - base - 256;
        std::vector<std::vector<uint8_t>> backing;
        auto extend = [&](Tensor &t) {
            auto old = t.data;
            size_t bytes = row_bytes(t.type, t.dims[0]);
            auto &data = backing.emplace_back(size_t(vocab) * bytes);
            for (int i = 0; i < vocab; i++)
                std::memcpy(data.data() + i * bytes, old.data() + (i % t.dims[1]) * bytes, bytes);
            t.dims[1] = vocab;
            t.data = data;
        };
        extend(large.tensors.at("token_embd.weight"));
        extend(large.tensors.at("output.weight"));
        extend(large_repair.tensors.at("output.weight.lora_b"));
        Model large_model(large, &large_repair, 48, true);
        prop::run("request_shortlist_isolation", 12, [&](Input &in) {
            auto prefix = in.tokens(in.between(1, 6), base);
            int slot = base + in.between(0, dynamic - 1), hint = slot + dynamic;
            large_model.reset();
            prefill(large_model, prefix);
            auto draft_logits = [&] {
                large_model.seed_draft();
                return large_model.forward(V{prefix.back()}, Pass::Draft).front();
            };
            large_model.update_shortlist(V{hint});
            require(std::isfinite(draft_logits()[hint]), "source row missing from draft head");
            large_model.update_shortlist(prefix, true);
            auto fresh = draft_logits();
            require(std::isfinite(fresh[slot]) && std::isinf(fresh[hint]), "source row leaked across requests");
        });
        prop::run("draft_shortlist_ids", 16, [&](Input &in) {
            int slot = base + in.between(0, dynamic - 1), replacement = slot + dynamic;
            V prefix = in.tokens(in.between(1, 5), base);
            large_model.reset();
            prefill(large_model, prefix);
            auto next = V{in.between(0, base - 1)};
            auto target = large_model.forward(next, Pass::Verify);
            large_model.reset();
            prefill(large_model, prefix);
            large_model.update_shortlist(V{slot, replacement, replacement});
            large_model.seed_draft();
            auto draft = large_model.forward(next, Pass::Draft).at(0);
            require(std::isfinite(draft[replacement]) && std::isinf(draft[slot]) &&
                        std::count_if(draft.begin(), draft.end(), [](float f) { return std::isfinite(f); }) ==
                            18432,
                    "duplicate or missing dynamic head row");
            near(target, large_model.forward(next, Pass::Verify));
        });
    }
    Tokenizer tokenizer(g);
    prop::run("out_of_band_suffix", 24, [&](Input &in) {
        Json req(O{{"messages", A{O{{"role", "user"}, {"content", "Read another file."}}}}});
        auto prompt = tokenizer.chat(req);
        std::string text = "abcdefghijklmnop";
        std::rotate(text.begin(), text.begin() + in.between(0, 15), text.end());
        auto ids = tokenizer.encode(text);
        int cut = in.between(2, ids.size() - 1);
        std::get<O>(req.value)["speculate_sources"] = A{text, "XYZ"};
        Generation stat;
        m.reset();
        prefill(m, prompt);
        index_prompt(stat, m, tokenizer, req, prompt.size());
        int order;
        auto result = stat.edits.match(std::span(ids).first(cut - 1), ids[cut - 1],
                                       stat.source_tokens, 15, order);
        require(result == V(ids.begin() + cut, ids.end()), "source lost or crossed its boundary");
        require(m.trunk.tokens == prompt && tokenizer.chat(req) == prompt, "source altered target context");
    });
    prop::run("branch_budget", 16, [&](Input &in) {
        auto ids = in.tokens(in.between(2, 12), m.vocab);
        m.reset();
        prefill(m, ids);
        size_t bytes = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
        PrefixCache c(bytes + in.between(0, 32));
        c.store(m, "parent-key", "parent");
        require(c.restore(m, "child-key", ids, "parent", "child") == ids.size(), "branch missed parent");
        auto extended = in.tokens(in.between(1, 4), m.vocab);
        prefill(m, extended);
        c.store(m, "child-key", "child", "parent");
        require(c.restore(m, "parent-key", ids) == ids.size() && c.bytes() == bytes, "branch evicted parent");
        require(c.clear("parent") == 1 && c.bytes() == bytes, "clearing parent freed shared pages");
        require(c.restore(m, "child-key", ids) == ids.size(), "child lost inherited checkpoint");
        require(c.clear() == 1 && !c.bytes(), "clear leaked cache charge");
    });
    prop::run("snapshot_sampler", 12, [&](Input &in) {
        auto ids = in.tokens(in.between(1, 10), m.vocab);
        m.reset();
        prefill(m, ids);
        PrefixCache c;
        c.store(m, "s");
        double params[] = {.8, 1., in.between(0, 1023) / 1024.};
        int k = in.between(1, 75), expected = m.draw(k, params);
        m.forward(in.tokens(in.between(1, 5), m.vocab));
        require(c.restore(m, "s", ids) == ids.size() && m.draw(k, params) == expected,
                "restore changed sampling");
    });
    prop::run("rng_rewind", 24, [&](Input &in) {
        auto ids = in.tokens(in.between(1, 10), m.vocab);
        auto seed = in.next();
        int k = in.between(1, 15);
        Sampling opt{in.between(1, 20) * .1, in.between(1, 20) * .05, in.bit() ? in.between(1, 100) : 0};
        auto a = generate(m, ids, opt, 0, false, 24, seed), b = generate(m, ids, opt, k, in.bit(), 24, seed);
        require(a == b, "discarded draws changed output");
    });
    prop::run("replacement_keeps_sessions", 16, [&](Input &in) {
        int len = in.between(1, 8);
        auto ids = in.tokens(len, m.vocab);
        m.reset();
        prefill(m, ids);
        auto bytes = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
        PrefixCache cache(2 * bytes);
        cache.store(m, "first");
        auto other = in.tokens(len, m.vocab);
        m.reset();
        prefill(m, other);
        cache.store(m, "second");
        cache.store(m, "second");
        require(cache.bytes() == 2 * bytes && cache.restore(m, "first", ids) == ids.size(),
                "replacement evicted another session");
    });
    prop::run("radix_sessions", 16, [&](Input &in) {
        m.reset();
        V common = in.tokens(in.between(1, 4), m.vocab);
        prefill(m, common);
        size_t charge = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
        auto budget = charge * in.between(2, 5);
        PrefixCache cache(budget);
        // Flat independent oracle: enumerate candidate prefixes, and track the
        // last use of each session. No trie or compressed edge is shared.
        struct Entry {
            Snapshot snapshot;
            size_t bytes;
        };
        std::map<std::pair<int, V>, Entry> live;
        std::map<int, int> last_use;
        for (int step = 1; step <= 20; ++step) {
            int session = in.between(0, 3);
            V prefix = common;
            auto suffix = in.tokens(in.between(0, 4), 4);
            prefix.insert(prefix.end(), suffix.begin(), suffix.end());
            size_t expected = 0;
            for (auto &[key, entry] : live) {
                auto &[owner, seq] = key;
                if (owner == session && seq.size() <= prefix.size() &&
                    std::equal(seq.begin(), seq.end(), prefix.begin()))
                    expected = std::max(expected, seq.size());
            }
            auto label = std::to_string(session);
            size_t hit = cache.restore(m, label, prefix);
            require(hit == expected, "longest eligible session prefix differs");
            if (hit)
                snapshot_equal(live.at({session, V(prefix.begin(), prefix.begin() + hit)}).snapshot,
                               m.trunk.save());
            prefill(m, std::span(prefix).subspan(hit));
            size_t incoming = m.trunk.snapshot_bytes() + m.draft.snapshot_bytes();
            auto key = std::make_pair(session, prefix);
            live.erase(key);
            auto bytes = [&]() {
                size_t total = 0;
                for (auto &[_, entry] : live)
                    total += entry.bytes;
                return total;
            };
            while (bytes() + incoming > budget) {
                int victim = session, oldest = step + 1;
                for (auto &[key, entry] : live)
                    if (key.first != session && last_use[key.first] < oldest) {
                        victim = key.first;
                        oldest = last_use[victim];
                    }
                std::erase_if(live, [&](auto &item) { return item.first.first == victim; });
            }
            live.emplace(key, Entry{m.trunk.save(), incoming});
            last_use[session] = step;
            cache.store(m, label);
            require(cache.bytes() == bytes() && cache.bytes() <= budget, "session eviction charge differs");
            require(cache.restore(m, label, prefix) == prefix.size(), "lost just-stored edge");
        }
    });
}
void data_properties(const fs_path &root) {
    auto path = root / "mini-00002-of-00002.gguf";
    prop::run("separate_eos", 24, [&](Input &in) {
        Gguf g(path);
        int eos = in.between(1, 100), stop = eos + in.between(1, 100);
        g.metadata["qwen4exp.ple.eos_token_id"] = uint64_t(eos);
        g.metadata["tokenizer.ggml.eos_token_id"] = uint64_t(stop);
        int orders = in.between(2, 8);
        std::vector<uint64_t> multipliers(orders), offsets(orders - 1), sizes(orders - 1);
        for (auto &v : multipliers)
            v = (uint64_t(in.next()) << 51) | in.next() | 1;
        for (int i = 0; i < orders - 1; i++) {
            offsets[i] = i * 6;
            sizes[i] = in.between(1, 6);
        }
        g.metadata["qwen4exp.ple.layer_multipliers"] = multipliers;
        g.metadata["qwen4exp.ple.head_offsets"] = offsets;
        g.metadata["qwen4exp.ple.head_vocab_sizes"] = sizes;
        Ple ple(g);
        Tokenizer tok(g);
        auto ids = in.tokens(in.between(1, 12), 170);
        ids[in.between(0, ids.size() - 1)] = eos;
        auto rows = ple.hash(ids);
        uint64_t hash = uint64_t(ids.back()) * multipliers[0];
        bool live = true;
        for (int i = 1; i < orders; i++) {
            int id = i < ids.size() ? ids[ids.size() - i - 1] : eos;
            live = live && id != eos;
            hash ^= uint64_t(live ? id : eos) * multipliers[i];
            require(rows[i - 1] == offsets[i - 1] + hash % sizes[i - 1], "EOS hash differs");
        }
        require(tok.eos == stop, "tokenizer reused PLE EOS");
    });
    prop::run("pinned_rows_readonly", 16, [&](Input &in) {
        Gguf g(path);
        auto &t = g.tensors.at("per_layer_token_embd.weight");
        auto skip = unsigned(in.between(1, 15));
        auto offset = skip * row_bytes(t.type, t.dims[0]);
        t.data = t.data.subspan(offset);
        t.dims[1] -= skip;
        g.metadata["qwen4exp.ple.head_offsets"] = std::vector<uint64_t>{0, 12};
        g.metadata["qwen4exp.ple.head_vocab_sizes"] = std::vector<uint64_t>{12, 12};
        auto bytes = std::vector<uint8_t>(t.data.begin(), t.data.end());
        Ple ple(g);
        uint64_t id = in.between(0, t.rows() - 1);
        std::vector<uint64_t> ids(ple.sizes.size(), id);
        Device ix(ids.size() * 8), out(ids.size() * t.dims[0] * 4);
        check(cudaMemcpy(ix.p, ids.data(), ids.size() * 8, cudaMemcpyHostToDevice));
        ple.gather({}, (uint64_t *)ix.p, out.floats());
        std::vector<float> got(t.dims[0]);
        check(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost));
        require(got == t.row(id), "mapped pinned row differs");
        Gguf disk(path);
        auto raw = disk.tensors.at("per_layer_token_embd.weight").data;
        require(std::equal(bytes.begin(), bytes.end(), raw.begin() + offset), "pinning changed file");
    });
    prop::run("qsa_ratio_guard", 12, [&](Input &in) {
        Gguf g(path);
        int pool = in.between(2, 7);
        int top = pool * in.between(1, 4) + (in.bit() ? 1 : 0);
        std::vector<uint64_t> ratios = {0, unsigned(pool), unsigned(pool)};
        if (in.bit())
            ratios[1] += 1ull << 32;
        g.metadata["qwen4exp.attention.indexer.top_k"] = uint64_t(top);
        g.metadata["qwen4exp.attention.compress_ratios"] = ratios;
        bool allowed = ratios[1] <= top && top % pool == 0;
        try {
            Model m(g, nullptr, 32);
            require(allowed, "invalid QSA ratio accepted");
        } catch (const std::runtime_error &e) {
            if (allowed || std::string(e.what()) != "invalid QSA compression ratio")
                throw;
        }
    });
}
std::string decoded(const Tokenizer &tok, const V &ids) {
    std::string text;
    for (int id : ids)
        text += tok.decode(id);
    return text;
}
Json tool_request(std::string name, std::string key) {
    O fn{{"name", name},
         {"parameters",
          O{{"type", "object"}, {"properties", O{{key, O{{"type", "string"}}}}}, {"required", A{key}}}}};
    return O{{"reasoning_effort", "off"},
             {"tools", A{O{{"type", "function"}, {"function", fn}}}},
             {"tool_choice", O{{"type", "function"}, {"function", O{{"name", name}}}}},
             {"messages", A{O{{"role", "user"}, {"content", "call it"}}}}};
}
void stream_properties(const fs_path &root) {
    Gguf g(root / "mini-00001-of-00002.gguf");
    Tokenizer tok(g);
    prop::run("named_schema_prefix", 36, [&](Input &in) {
        auto name = "tool_" + std::to_string(in.next()), key = "key_" + std::to_string(in.next());
        auto req = tool_request(name, key);
        auto fixed = decoded(tok, tok.forced_tool_prefix(req));
        size_t checkpoint = 0;
        auto chat = tok.chat(req, &checkpoint);
        require(fixed.find(Json(name).dump()) != fixed.npos && fixed.ends_with(Json(key).dump() + ": \""),
                "wrong forced property");
        require(checkpoint > 0 && checkpoint < chat.size() && decoded(tok, chat).find(name) != fixed.npos,
                "missing named schema");
    });
    prop::run("named_json_boundary", 96, [&](Input &in) {
        std::string value = "} \\ \" " + std::to_string(in.next()) + " { 🌊";
        std::string text = Json(O{{"name", "x"}, {"arguments", O{{"x", value}}}}).dump();
        NamedToolBoundary b;
        size_t accepted = 0;
        auto extended = text + "\n```";
        size_t at = 0;
        while (at < extended.size()) {
            auto n = in.between(1, 12);
            auto piece = std::string_view(extended).substr(at, n);
            accepted += b.consume(piece);
            at += piece.size();
        }
        require(b.complete && accepted == text.size(), "wrong outer JSON boundary");
    });
    auto stream = [&](Input &in, bool quoted_tag) {
        bool xml = in.bit();
        auto name = "fn" + std::to_string(in.next()), key = "key" + std::to_string(in.next());
        std::string val = quoted_tag ? "\"quoted </tool_call> </parameter> }\"" : "value 漢🌊 ";
        val += std::to_string(in.next());
        std::string body;
        if (xml)
            body = "<function=" + name + "><parameter=" + key + ">" + val + "</parameter></function>";
        else
            body = "{\"name\":" + Json(name).dump() + ",\"arguments\":" + Json(O{{key, val}}).dump() + "}";
        std::string full = "é🌊<tool_call>" + body + "</tool_call>";
        Json request = tool_request(name, key);
        std::string args;
        streaming::Parser p{[&](O delta) {
                                Json d(delta);
                                if (d.has("tool_calls"))
                                    args += d.at("tool_calls").array()[0].at("function").text("arguments");
                            },
                            request, "id", false, false};
        for (size_t at = 0; at < full.size();) {
            auto n = in.between(1, 15);
            auto part = std::string_view(full).substr(at, n);
            p.push(part);
            at += part.size();
        }
        p.push("", true);
        require(!p.invalid && p.calls.size() == 1 && Json::parse(args).text(key) == val &&
                    p.content == "é🌊" && p.calls[0].at("function").text("name") == name,
                "streamed tool differs");
    };
    prop::run("chunked_tool_deltas", 64, [&](Input &in) { stream(in, false); });
    prop::run("quoted_tool_delimiters", 96, [&](Input &in) { stream(in, true); });
    prop::run("raw_xml_quotes", 48, [&](Input &in) {
        Json request = tool_request("measure", "size");
        std::string value = std::to_string(in.between(1, 100)) + "\" pipe";
        auto text =
            "<tool_call><function=measure><parameter=size>" + value + "</parameter></function></tool_call>\n";
        streaming::Parser p{[](O) {}, request, "id", false, false};
        for (size_t at = 0; at < text.size();) {
            auto part = std::string_view(text).substr(at, in.between(1, 24));
            p.push(part);
            at += part.size();
        }
        p.push("", true);
        require(streaming::finish_reason(true, p) == "tool_calls" && p.calls.size() == 1 &&
                    Json::parse(p.calls[0].at("function").text("arguments")).text("size") == value,
                "raw quote hid XML terminator");
    });
    prop::run("invalid_utf8_fragmentation", 128, [&](Input &in) {
        std::string bytes = "🌊";
        int count = in.between(1, 24);
        for (int i = 0; i < count; ++i)
            bytes.push_back(char(in.between(0, 255)));
        std::string whole, chunked, tail;
        streaming::append_utf8(whole, tail, bytes, true);
        for (size_t at = 0; at < bytes.size();) {
            auto part = std::string_view(bytes).substr(at, in.between(1, 4));
            streaming::append_utf8(chunked, tail, part, false);
            at += part.size();
        }
        streaming::append_utf8(chunked, tail, "", true);
        require(tail.empty() && whole == chunked && decoded(tok, tok.encode(whole)) == whole,
                "invalid UTF-8 escaped sanitation");
    });
    prop::run("terminal_utf8", 128, [&](Input &in) {
        unsigned base[] = {0x80, 0x800, 0x10000};
        auto scalar = utf8(base[in.between(0, 2)] + in.between(0, 100));
        auto part = scalar.substr(0, in.between(1, scalar.size()));
        Json request(O{});
        std::string emitted;
        streaming::Parser p{[&](O d) { emitted += Json(d).text("content"); }, request, "id", false, false};
        for (char c : part)
            p.push(std::string_view(&c, 1));
        p.push("", true);
        require(emitted == (part == scalar ? scalar : utf8(0xfffd)), "partial UTF-8 emitted");
    });
}
} // namespace
int main(int argc, char **argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--gguf") {
        Gguf g(argv[2]);
        O directory;
        for (auto &[name, t] : g.tensors)
            directory[name] = double(t.row(0).at(0));
        std::cout << Json(directory).dump() << "\n";
        return 0;
    }
    require(argc == 2, "missing fixture root");
    fs_path root = argv[1];
    data_properties(root);
    stream_properties(root);
    gpu_properties();
    model_properties(root);
    prop::run("row_extent_arithmetic", 128, [](Input &in) {
        unsigned types[] = {0, 1, 2, 3, 6, 8, 12, 13, 14, 16, 17, 21, 23, 24, 26, 30};
        auto type = types[in.between(0, 15)];
        auto f = format(type);
        uint64_t n = in.bit() ? UINT64_MAX - in.next() : in.next() * uint64_t(f.block) + in.between(0, 1);
        auto bytes = __uint128_t(n / f.block) * f.bytes;
        bool ok = n && n % f.block == 0 && bytes <= SIZE_MAX;
        try {
            auto actual = row_bytes(type, n);
            require(ok && actual == bytes, "wrong row extent");
        } catch (const std::runtime_error &e) {
            if (ok || std::string(e.what()) != "invalid quantized row width")
                throw;
        }
    });
    prop::run("rejection_distribution", 24, [](Input &in) {
        int n = in.between(2, 10);
        Prob p(n), q(n);
        for (int i = 0; i < n; ++i) {
            p[i] = in.between(1, 8);
            q[i] = in.between(0, 8);
        }
        if (in.bit())
            std::fill(q.begin(), q.end(), 0.);
        q[0] += 1;
        for (auto v : {&p, &q}) {
            double sum = std::accumulate(v->begin(), v->end(), 0.);
            for (auto &x : *v)
                x /= sum;
        }
        std::vector<int> bins(n);
        std::mt19937_64 rng(in.next());
        constexpr int trials = 40000;
        for (int i = 0; i < trials; ++i)
            ++bins[verify_token(sample(q, rng), p, q, rng)];
        for (int j = 0; j < n; ++j)
            require(std::abs(bins[j] - trials * p[j]) <= 8 * std::sqrt(trials * p[j] * (1 - p[j])) + 1,
                    "empirical rejection law differs");
    });
    prop::run("cache_charge_arithmetic", 128, [](Input &in) {
        size_t high = SIZE_MAX - in.next(), used = in.bit() ? high - in.next() : in.next(),
               incoming = in.bit() ? high - in.next() : in.next();
        require(PrefixCache::fits(used, incoming, high) == (__uint128_t(used) + incoming <= high),
                "overflowing cache charge");
    });
    prop::run("ple_wide_cache", 128, [](Input &in) {
        uint32_t cols = in.bit() ? (1u << 30) + in.next() : in.between(1, 65536);
        size_t rows = in.next() + 1;
        auto slots = Ple::cache_slots(rows, cols);
        require(slots == std::min<uint64_t>(rows, (256ull << 20) / (4ull * cols)),
                "PLE cache width overflow");
    });
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
