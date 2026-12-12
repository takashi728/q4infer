#include "runtime.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <cstring>
#include <numeric>
namespace q4 {
Model::~Model() { cudaStreamSynchronize(rt->s); }
Model::Model(const Gguf &g, const Gguf *adapter, int cap, bool optimized_head, const Gguf *companion)
    : capacity(cap), gg(g), rt(std::make_unique<Runtime>()) {
    require(std::get<std::string>(g.metadata.at("general.architecture")) == "qwen4exp", "expected qwen4exp");
    auto param = [&](std::string k) {
        auto n = g.integer("qwen4exp." + k);
        require(n > 0 && n <= 1048576, "invalid " + k);
        return int(n);
    };
    require(cap > 0 && cap <= param("context_length"), "invalid context capacity");
    d = param("embedding_length");
    h = param("hyper_connection.count");
    rank = param("hyper_connection.low_rank");
    experts = param("expert_count");
    k = param("expert_used_count");
    ff = param("expert_feed_forward_length");
    sd = param("ssm.state_size");
    kh = param("ssm.group_count");
    vh = param("ssm.time_step_rank");
    kernel = param("ssm.conv_kernel");
    require(param("nextn_predict_layers") == 1, "expected single MTP layer");
    trunk_count = param("block_count") - 1;
    att = {param("attention.key_length"),
           param("attention.head_count"),
           param("attention.head_count_kv"),
           param("attention.indexer.key_length"),
           param("attention.indexer.head_count"),
           0,
           param("attention.indexer.top_k"),
           param("rope.dimension_count"),
           cap,
           float(g.number("qwen4exp.rope.freq_base")),
           float(g.number("qwen4exp.attention.layer_norm_rms_epsilon"))};
    require(d <= 16384 && h <= 16 && rank <= d * h && k <= experts && experts <= 256 && sd <= 512 &&
                kh <= 256 && vh <= 256 && vh % kh == 0 && att.heads <= 256 && att.heads % att.kv == 0 &&
                att.dim <= 512 && att.rot % 2 == 0 && att.rot <= std::min(att.dim, att.index_dim) &&
                att.eps > 0 && att.base > 0 && trunk_count > 0,
            "invalid model geometry");
    auto &sections = g.array("qwen4exp.rope.dimension_sections");
    require(sections.size() == 4 &&
                std::accumulate(sections.begin(), sections.end(), uint64_t{}) == att.rot / 2,
            "invalid IMRoPE sections");
    require(param("ssm.inner_size") == sd * vh && param("attention.value_length") == att.dim,
            "inconsistent attention geometry");
    vocab = g.tensors.at("token_embd.weight").dims.at(1);
    require(g.tensors.at("token_embd.weight").dims[0] == d, "bad embedding dimensions");
    std::vector<uint64_t> ple_layers;
    if (g.metadata.contains("qwen4exp.ple.layers")) {
        ple_layers = g.array("qwen4exp.ple.layers");
        ple_kernel = param("ple.conv_kernel");
        ple = std::make_unique<Ple>(g);
        require(param("ple.ngram_size") == ple->multipliers.size() &&
                    param("embedding_length_per_layer_input") == ple->matrix.cols,
                "inconsistent PLE geometry");
        require(ple->sizes.size() * ple->matrix.cols == d, "PLE feature width mismatch");
    }
    load_weights(g);
    if (adapter) {
        require(adapter->tensors.size() == 2 && adapter->tensors.contains("output.weight.lora_a") &&
                    adapter->tensors.contains("output.weight.lora_b"),
                "expected output repair adapter");
        load_weights(*adapter);
        alpha = adapter->number("adapter.lora.alpha") / weights.at("output.weight.lora_a").rows;
    }
    if (optimized_head && d % 32 == 0) {
        int rows = std::min(vocab, 18432);
        shortlist_base = std::min(16384, rows);
        shortlist_tokens.resize(rows);
        std::iota(shortlist_tokens.begin(), shortlist_tokens.end(), 0);
        if (rows < vocab)
            for (int i = 0; i < 256; i++)
                shortlist_tokens[rows - 1 - i] = vocab - 1 - i;
        size_t padded = size_t((rows + 7) / 8) * 8;
        bool packed = d % 128 == 0;
        auto size = packed ? padded * d / 2 : size_t(rows) * row_bytes(2, d);
        shortlist = {allocate<uint8_t>(size),
                     d,
                     rows,
                     1,
                     2,
                     18,
                     32,
                     packed ? 8 : 1,
                     packed ? allocate<uint8_t>(padded * d / 16) : nullptr};
        short_ids = allocate<int>(rows);
        row_updates = allocate<int2>(rows);
        std::vector<int2> changes;
        for (int i = 0; i < rows; i++)
            changes.push_back({i, shortlist_tokens[i]});
        pack_rows(std::move(changes));
        check(cudaStreamSynchronize(rt->s));
        pending_updates.clear();
    }
    if (companion) {
        setup_flash(*companion);
        use_flash = true;
    }
    auto ratios = g.array("qwen4exp.attention.compress_ratios");
    require(ratios.size() == trunk_count + 1, "invalid attention schedule");
    std::vector<uint64_t> recurrent;
    if (g.metadata.contains("qwen4exp.attention.recurrent_layers"))
        recurrent = g.array("qwen4exp.attention.recurrent_layers");
    int interval =
        g.metadata.contains("qwen4exp.full_attention_interval") ? param("full_attention_interval") : 4;
    int max_blocks = 0;
    for (int i = 0; i <= trunk_count; i++) {
        State &st = i == trunk_count ? draft : trunk;
        Layer l;
        l.recurrent = recurrent.empty() ? i < trunk_count && (i + 1) % interval != 0 : recurrent.at(i);
        if (l.recurrent) {
            l.conv = st.alloc(size_t(kernel - 1) * sd * (2 * kh + vh));
            l.delta = st.alloc(size_t(sd) * sd * vh);
        } else {
            auto ratio = ratios.at(i);
            require(ratio > 0 && ratio <= att.top && att.top % ratio == 0, "invalid QSA compression ratio");
            l.pool = int(ratio);
            size_t kv = (1 + (att.dim + 3) / 4) * att.kv;
            max_blocks = std::max(max_blocks, cap / l.pool + 1);
            auto half_words = (att.index_dim + 1) / 2;
            l.att = {st.alloc(cap * kv, kv), st.alloc(cap * kv, kv),
                     st.ring(std::max(32, l.pool + 16), att.index_dim, l.pool, true),
                     reinterpret_cast<uint16_t *>(
                         st.alloc(size_t(cap / l.pool) * half_words, half_words, l.pool))};
        }
        if (std::find(ple_layers.begin(), ple_layers.end(), i) != ple_layers.end()) {
            l.has_ple = true;
            l.ple = st.alloc(conv_history(ple_kernel, ple->multipliers.size()) * d * h);
        }
        layers.push_back(l);
    }
    last_logits = trunk.alloc(vocab);
    hidden = trunk.alloc(d * h);
    draft_hidden = draft.alloc(d * h);
    available = size_t(96) * (d * h + sd * vh + ff * k) + max_blocks + 2 * vocab + 65536;
    available += size_t((std::min(cap, att.top * 2) + 31) / 32) * att.heads * (att.dim + 2) +
                 2 * std::min(cap, att.top * 2);
    auto &stream = rt->s;
    stream.quant_pitch = (std::max({2 * d * h, ff * k, sd * vh, att.heads * att.dim, d * 16}) + 31) / 32;
    stream.quant = allocate(16 * stream.quant_pitch * 9);
    stream.expert_jobs = allocate(16 * k * 17);
    if (flash_block) {
        available += size_t(tap_layers.size()) * d;
        int max_span = 0;
        for (int w : windows)
            max_span = std::max(max_span, w ? std::min(cap, w) : cap);
        flash_scores = allocate(size_t(flash_block) * fheads * (max_span + flash_block));
    }
    workspace = allocate(16 * available);
    predictions = allocate(size_t(16) * vocab);
    previous_hidden = allocate(17 * d * h);
    saved_draft = allocate(d * h);
    wide_outputs = previous_hidden + d * h;
    sampling_params = allocate<double>(19);
    forced_ids = allocate<int>(16);
    ids = allocate<int>(16);
    positions = allocate<int>(16);
    winners = allocate<int>(16);
    arg_scratch = allocate<int>(16 * ((vocab + 1023) / 1024));
    row_ids = allocate<uint64_t>(16 * (ple ? ple->sizes.size() : 1));
}
void Model::load_weights(const Gguf &file, bool flash) {
    for (auto &[name, t] : file.tensors) {
        if (!flash && name == "per_layer_token_embd.weight")
            continue;
        auto key = flash ? "flash." + name : name;
        bool vector = flash ? name.find("norm.weight") != name.npos || name.ends_with("_conv_base") ||
                                  name.ends_with(".bias")
                            : name.find("norm") != name.npos || name.ends_with(".ssm_a") ||
                                  name.ends_with(".ssm_dt.bias") || name.ends_with("conv1d.weight");
        if (!vector) {
            require(!weights.contains(key), "duplicate parameter " + key);
            weights[key] = upload(t, allocations);
            continue;
        }
        std::vector<float> data;
        for (size_t row = 0; row < t.rows(); ++row) {
            auto v = t.row(row);
            data.insert(data.end(), v.begin(), v.end());
        }
        auto ptr = allocate(data.size());
        check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
        vectors.emplace(key, std::pair{ptr, data.size()});
    }
}
void Model::pack_rows(std::vector<int2> changes) {
    if (changes.empty())
        return;
    auto &update = pending_updates.emplace_back(std::move(changes));
    check(cudaMemcpyAsync(row_updates, update.data(), update.size() * sizeof(int2), cudaMemcpyHostToDevice,
                          rt->s));
    auto source = weights.at(weights.contains("output.weight") ? "output.weight" : "token_embd.weight");
    pack_proposal_rows(rt->s, source, shortlist, row_updates, update.size(), short_ids);
}
void Model::update_shortlist(std::span<const int> tokens, bool new_request) {
    if (!short_ids || vocab == shortlist.rows)
        return;
    int dynamic = shortlist.rows - shortlist_base - 256;
    std::map<int, int> changes;
    std::map<int, int> frequencies;
    for (int t : tokens)
        if (t >= shortlist_base && t < vocab - 256) {
            auto slot = shortlist_base + (t - shortlist_base) % dynamic;
            int n = ++frequencies[t];
            auto it = changes.find(slot);
            if (it == changes.end() || n >= frequencies[it->second])
                changes[slot] = t;
        }
    if (new_request)
        for (int slot = shortlist_base; slot < shortlist_base + dynamic; ++slot)
            if (shortlist_tokens[slot] != slot)
                changes.try_emplace(slot, slot);
    std::vector<int2> updates;
    for (auto [slot, token] : changes)
        if (shortlist_tokens[slot] != token) {
            updates.push_back({slot, token});
            shortlist_tokens[slot] = token;
        }
    pack_rows(std::move(updates));
}
float *Model::buffer(size_t n) {
    require(n <= available - used, "activation workspace exhausted");
    float *p = workspace + used;
    used += n;
    return p;
}
const float *Model::vec(const std::string &name, size_t n) {
    auto it = vectors.find(name);
    require(it != vectors.end() && it->second.second == n, "invalid vector " + name);
    return it->second.first;
}
float *Model::linear(const std::string &name, const float *x, int in, int out, int groups,
                     const int *selected, bool grouped, bool reuse) {
    auto it = weights.find(name);
    require(it != weights.end(), "missing matrix " + name);
    auto m = it->second;
    require(m.cols == in && m.rows == out && m.experts == (selected ? experts : 1),
            "invalid matrix geometry " + name);
    float *y = buffer(size_t(out) * groups);
    project(rt->s, m, x, y, groups, selected, grouped, reuse);
    return y;
}
std::pair<float *, float *> Model::paired(const std::string &p, const std::string &merged,
                                          const std::string &first, const std::string &second, const float *x,
                                          int in, int a, int b) {
    if (weights.contains(p + merged + ".weight")) {
        auto y = linear(p + merged + ".weight", x, in, a + b);
        return {y, y + a};
    }
    return {linear(p + first + ".weight", x, in, a), linear(p + second + ".weight", x, in, b)};
}
std::pair<float *, float *> Model::hc(const std::string &p, float *wide, bool final) {
    auto s = rt->s;
    int n = d * h;
    auto x = buffer(n);
    norm(s, wide, vec(p + "norm.weight", n), x, d, h, att.eps);
    float *lo, *gate = nullptr;
    if (final)
        lo = linear(p + "down.weight", x, n, rank);
    else
        std::tie(lo, gate) = paired(p, "down_inject", "down", "inject", x, n, rank, h);
    hc_low(s, lo, rank, h);
    auto z = linear(p + "up.weight", lo, rank, n);
    auto y = buffer(d);
    mix(s, x, z, y, d, h);
    return {y, gate};
}
float *Model::moe(const std::string &p, const float *x) {
    auto s = rt->s;
    auto scores = linear(p + "ffn_gate_inp.weight", x, d, experts);
    auto ix = (int *)buffer(k);
    auto prob = buffer(k);
    route(s, scores, experts, k, ix, prob);
    auto gated = [&](std::string gate, std::string up, int width, int groups, const int *ids, bool merged) {
        auto g = weights.at(gate), u = weights.at(up);
        int nr = merged ? 2 * width : width;
        require(g.cols == d && u.cols == d && g.rows == nr && u.rows == nr &&
                    g.experts == (ids ? experts : 1) && g.experts == u.experts,
                "invalid expert shape " + gate);
        auto out = buffer(width * groups);
        if (!grouped_swiglu(s, g, u, x, ids, out, width, groups, merged)) {
            auto a = linear(gate, x, d, nr, groups, ids);
            auto b = merged ? a + width : linear(up, x, d, nr, groups, ids, false, g.scales && u.scales);
            swiglu(s, a, b, out, width, groups, nr);
        }
        return out;
    };
    bool merged = weights.contains(p + "ffn_gate_up_exps.weight");
    auto gate = p + (merged ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight");
    auto inner = gated(gate, merged ? gate : p + "ffn_up_exps.weight", ff, k, ix, merged);
    rt->s.routes_ready = weights.at(gate).scales || (!merged && weights.at(p + "ffn_up_exps.weight").scales);
    auto ex = linear(p + "ffn_down_exps.weight", inner, ff, d, k, ix, true);
    rt->s.routes_ready = false;
    int shared = weights.at(p + "ffn_up_shexp.weight").rows;
    auto act = gated(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", shared, 1, nullptr, false);
    auto sh = linear(p + "ffn_down_shexp.weight", act, shared, d);
    auto sg = linear(p + "ffn_gate_inp_shexp.weight", x, d, 1);
    auto y = buffer(d);
    experts_sum(s, y, ex, prob, sh, sg, d, k);
    return y;
}
void Model::layer(int i, float *wide, int slot) {
    auto s = rt->s;
    auto pos = positions + slot;
    auto &l = layers[i];
    std::string p = "blk." + std::to_string(i) + ".";
    int n = d * h;
    if (l.has_ple) {
        rt->mark("PLE");
        auto e = buffer(d);
        ple->gather(s, row_ids + slot * ple->sizes.size(), e);
        auto key = linear(p + "ple_key.weight", e, d, n), v = linear(p + "ple_value.weight", e, d, d);
        norm(s, key, vec(p + "ple_norm_key.weight", n), key, d, h, att.eps);
        auto q = buffer(n);
        norm(s, wide, vec(p + "ple_norm_query.weight", n), q, d, h, att.eps);
        auto g = buffer(n);
        ple_gate(s, key, q, v, g, d, h);
        auto x = buffer(n);
        norm(s, g, vec(p + "ple_norm_conv.weight", n), x, d, h, att.eps);
        auto y = buffer(n);
        conv(s, x, vec(p + "ple_conv1d.weight", size_t(ple_kernel) * n), l.ple, y, n, ple_kernel,
             ple->multipliers.size(), pos, l.ple_trail);
        ple_add(s, wide, g, y, n);
    }
    rt->mark("HC");
    auto [x, inj] = hc(p + "hc_attn_", wide, false);
    float *output;
    rt->mark(l.recurrent ? "DeltaNet" : "QSA");
    if (l.recurrent) {
        int inner = vh * sd, channels = (2 * kh + vh) * sd;
        auto [qkv, z] = paired(p, "attn_qkv_gate", "attn_qkv", "attn_gate", x, d, channels, inner);
        auto [b, a] = paired(p, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", x, d, vh, vh);
        auto c = buffer(channels);
        conv(s, qkv, vec(p + "ssm_conv1d.weight", size_t(kernel) * channels), l.conv, c, channels, kernel, 1,
             pos, l.conv_trail);
        auto y = buffer(inner);
        delta(s, c, b, vec(p + "ssm_a", vh), vec(p + "ssm_dt.bias", vh), a, l.delta, y, sd, kh, vh, att.eps,
              l.journal);
        norm(s, y, vec(p + "ssm_norm.weight", sd), y, sd, vh, att.eps, true, z);
        output = linear(p + "ssm_out.weight", y, inner, d);
    } else {
        auto a = att;
        a.pool = l.pool;
        a.capacity = graph_context;
        bool sparse = graph_context / a.pool > a.top / a.pool;
        if (!sparse)
            a.index_heads = 0;
        auto q = linear(p + "attn_q.weight", x, d, 2 * a.dim * a.heads),
             key = linear(p + "attn_k.weight", x, d, a.dim * a.kv);
        auto v = linear(p + "attn_v.weight", x, d, a.dim * a.kv),
             iq = sparse ? linear(p + "indexer.q_proj.weight", x, d, a.index_dim * a.index_heads) : nullptr;
        auto ik = capacity / a.pool > a.top / a.pool ? linear(p + "indexer.k_proj.weight", x, d, a.index_dim)
                                                     : nullptr;
        auto y = buffer(a.dim * a.heads);
        AttInputs inputs{q,
                         key,
                         iq,
                         v,
                         ik,
                         vec(p + "attn_q_norm.weight", a.dim),
                         vec(p + "attn_k_norm.weight", a.dim),
                         vec(p + "indexer.q_norm.weight", a.index_dim),
                         vec(p + "indexer.k_norm.weight", a.index_dim)};
        int blocks = capacity / l.pool + 1, selected = std::min(capacity, a.top + a.pool - 1);
        auto scores = buffer(blocks);
        auto indices = (int *)buffer(selected);
        auto partial = buffer(size_t((selected + 31) / 32) * a.heads * (a.dim + 2));
        attend(s, a, pos, inputs, l.att, scores, indices, partial, y);
        output = linear(p + "attn_output.weight", y, a.dim * a.heads, d);
    }
    rt->mark("HC");
    combine(s, wide, output, inj, d, h);
    auto [f, fi] = hc(p + "hc_ffn_", wide, false);
    rt->mark("MoE");
    combine(s, wide, moe(p, f), fi, d, h);
}
void Model::build(int count, Pass pass, bool compact) {
    if (pass == Pass::Diffuse) {
        build_diffusion(count, compact);
        return;
    }
    bool mtp = pass == Pass::Chain || pass == Pass::Draft || pass == Pass::Teacher || pass == Pass::Align,
         teacher = pass == Pass::Teacher || pass == Pass::Align;
    auto s = rt->s;
    auto emb = weights.at("token_embd.weight");
    auto wide = mtp ? draft_hidden : hidden;
    int n = d * h;
    if (!mtp || teacher) {
        s.count = count;
        s.stride = available;
        wide = workspace;
    }
    s.verify = pass == Pass::Verify;
    Runtime::RestoreStream reset{rt->s};
    rt->s = s;
    if (pass == Pass::Chain) {
        check(cudaMemcpyAsync(saved_draft, draft_hidden, n * 4, cudaMemcpyDeviceToDevice, s));
        check(cudaMemcpyAsync(draft_hidden, hidden, n * 4, cudaMemcpyDeviceToDevice, s));
    }
    const int reserved = mtp && !teacher ? 0 : n + (!mtp && use_flash ? int(tap_layers.size()) * d : 0);
    if (!mtp)
        check(cudaMemcpyAsync(previous_hidden, hidden, n * 4, cudaMemcpyDeviceToDevice, s));
    if (teacher)
        check(cudaMemcpy2DAsync(wide, s.stride * 4, previous_hidden, n * 4, n * 4, count,
                                cudaMemcpyDeviceToDevice, s));
    for (int j = 0; j < (mtp && !teacher ? count : 1); j++) {
        used = reserved;
        std::string next = "blk." + std::to_string(trunk_count) + ".nextn.";
        if (mtp) {
            auto e = buffer(d);
            embedding(s, emb, ids + j, e, 1);
            norm(s, e, vec(next + "enorm.weight", d), e, d, 1, att.eps);
            auto hn = buffer(n);
            norm(s, wide, vec(next + "hnorm.weight", n), hn, d, h, att.eps);
            auto pair = buffer(2 * n);
            copy_embedding_pair(s, e, hn, pair, d, h);
            auto proj = linear(next + "eh_proj.weight", pair, 2 * d, d, h, nullptr, true);
            size_t pitch = s.count > 1 ? s.stride * 4 : n * 4;
            check(cudaMemcpy2DAsync(wide, pitch, proj, pitch, n * 4, s.count, cudaMemcpyDeviceToDevice, s));
        } else
            embedding(s, emb, ids + j, wide, h);
        for (int i = mtp ? trunk_count : 0; i < (mtp ? trunk_count + 1 : trunk_count); i++) {
            used = reserved;
            if (!mtp && use_flash) {
                auto tap = std::find(tap_layers.begin(), tap_layers.end(), i);
                if (tap != tap_layers.end())
                    mean_features(s, wide, wide + n + (tap - tap_layers.begin()) * d, d, h);
            }
            layer(i, wide, j);
        }
        if (!mtp) {
            if (use_flash) {
                rt->mark("DFlash conditioning");
                used = reserved;
                encode_flash(wide + n);
            }
            check(cudaMemcpy2DAsync(wide_outputs, n * 4, wide, available * 4, n * 4, count,
                                    cudaMemcpyDeviceToDevice, s));
            check(
                cudaMemcpyAsync(hidden, wide + (count - 1) * available, n * 4, cudaMemcpyDeviceToDevice, s));
        }
        if (teacher)
            check(cudaMemcpyAsync(draft_hidden, wide + (count - 1) * available, n * 4,
                                  cudaMemcpyDeviceToDevice, s));
        if (pass == Pass::Align)
            continue;
        used = reserved;
        if (pass == Pass::Prefill) {
            wide += (count - 1) * available;
            s.count = 1;
            rt->s = s;
        }
        auto p = mtp                                         ? next + "hc_head_"
                 : weights.contains("output_hc_down.weight") ? "output_hc_"
                                                             : "hc_head_";
        auto [mixed, unused] = hc(p, wide, true);
        rt->mark("LM head");
        auto scores = readout(pass, mixed);
        auto logits = scores.data;
        if (pass == Pass::Verify)
            rt->verify_rows[rt->capture_key] = logits;
        if (!mtp && !compare_ids)
            check(cudaMemcpyAsync(last_logits, logits + (s.count - 1) * s.stride, vocab * 4,
                                  cudaMemcpyDeviceToDevice, s));
        if (compact) {
            if (sample_count) {
                sample_scores(s, logits);
            } else
                argmax(s, logits, scores.rows, arg_scratch, winners + j, scores.map);
            if (compare_ids) {
                verify_ids(s, ids, winners);
                retain_logits(s, winners, logits, last_logits, vocab);
            }
        } else
            copy_logits(s, scores, j);
        if (pass == Pass::Chain)
            advance_chain(s, forced_ids, ids, winners, j, count);
    }
    if (pass == Pass::Chain)
        check(cudaMemcpyAsync(draft_hidden, saved_draft, n * 4, cudaMemcpyDeviceToDevice, s));
}
Model::Scores Model::readout(Pass pass, const float *x) {
    bool flash = pass == Pass::Diffuse;
    bool reduced = short_ids && (flash || pass == Pass::Draft || pass == Pass::Chain);
    auto m = shortlist;
    if (!reduced) {
        const char *name = flash && weights.contains("flash.output.weight") ? "flash.output.weight"
                           : flash || weights.contains("output.weight")     ? "output.weight"
                                                                            : "token_embd.weight";
        m = weights.at(name);
        require(m.rows == vocab && m.cols == d && (flash || m.experts == 1),
                "invalid output matrix geometry");
    }
    auto logits = buffer(m.rows);
    project(rt->s, m, x, logits);
    if (alpha && !flash && !reduced) {
        int r = weights.at("output.weight.lora_a").rows;
        auto a = linear("output.weight.lora_a", x, d, r);
        auto b = linear("output.weight.lora_b", a, r, vocab);
        add_scaled(rt->s, logits, b, alpha, vocab);
    }
    return {logits, m.rows, reduced ? short_ids : nullptr};
}
void Model::copy_logits(Stream s, Scores scores, int row) {
    auto dest = predictions + size_t(row) * vocab;
    if (scores.map)
        scatter_logits(s, scores.data, scores.map, scores.rows, dest, vocab);
    else
        check(cudaMemcpy2DAsync(dest, vocab * 4, scores.data, (s.count > 1 ? s.stride : vocab) * 4, vocab * 4,
                                s.count, cudaMemcpyDeviceToDevice, s));
}
const std::vector<float> &Model::current_logits() {
    require(!trunk.tokens.empty(), "empty target history");
    if (trunk.logits.empty()) {
        trunk.logits.resize(vocab);
        check(cudaMemcpy(trunk.logits.data(), last_logits, vocab * 4, cudaMemcpyDeviceToHost));
    }
    return trunk.logits;
}
void Model::seed_draft(int slot) {
    require(slot >= -1 && slot < 16, "invalid hidden slot");
    check(cudaMemcpy(draft_hidden, slot < 0 ? hidden : wide_outputs + slot * d * h, size_t(d) * h * 4,
                     cudaMemcpyDeviceToDevice));
}
std::vector<std::vector<float>> Model::forward(std::span<const int> input, Pass pass) {
    return run(input, pass, nullptr);
}
std::pair<int, int> Model::decide(std::span<const int> input, bool verify, int top_k,
                                  std::span<const double> params) {
    require(top_k >= 0 && vocab < (1 << 24), "invalid compact sampler");
    struct Reset {
        Model &m;
        ~Reset() {
            m.sample_count = 0;
            m.compare_ids = false;
        }
    } reset{*this};
    require(!top_k || params.size() == input.size() + 2, "invalid batch sampling parameters");
    compare_ids = verify;
    prepare_sampling(top_k, params);
    int packed = predict(input, verify ? Pass::Verify : Pass::Trunk)[0];
    return {verify ? packed >> 24 : 1, packed & 0xffffff};
}
void Model::prepare_sampling(int top_k, std::span<const double> params) {
    int k = std::min(top_k, vocab);
    sample_count = std::min(k, 65);
    if (sample_count == 65 && !sort_a) {
        size_t n = size_t(vocab) * 16;
        sort_a = allocate<int>(n);
        sort_b = allocate<int>(n);
        cdf = allocate<double>(n);
        mass = allocate<double>(size_t((vocab + 255) / 256) * 16);
    }
    if (sample_count) {
        if (sample_count < 65 && !sampling_runs) {
            size_t n = size_t(16) * 64 * ((vocab + 255) / 256);
            sampling_runs = allocate<int>(n);
            sampling_ids = allocate<int>(16 * 64);
        }
        require(params.size() >= 3 && params.size() <= 18, "missing sampling parameters");
        std::copy(params.begin(), params.end(), rt->sampler.begin());
        rt->sampler[18] = k;
        check(cudaMemcpyAsync(sampling_params, rt->sampler.data(), sizeof(rt->sampler),
                              cudaMemcpyHostToDevice, rt->s));
    }
}
void Model::sample_scores(Stream s, const float *x) {
    if (sample_count == 65)
        sample_sorted(s, x, vocab, sampling_params, sort_a, sort_b, cdf, mass, winners);
    else {
        top_candidates(s, x, vocab, sample_count, sampling_runs, sampling_ids);
        sample_k(s, x, sampling_ids, sample_count, sampling_params, winners);
    }
}
int Model::draw(int top_k, std::span<const double> params) {
    require(!trunk.tokens.empty() && top_k > 0 && params.size() == 3, "invalid initial sampling state");
    prepare_sampling(top_k, params);
    auto s = rt->s;
    sample_scores(s, last_logits);
    int id;
    check(cudaMemcpyAsync(&id, winners, 4, cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    sample_count = 0;
    return id;
}
std::vector<int> Model::chain(int anchor, int count, std::span<const int> forced) {
    require(count >= 1 && count <= 15 && forced.size() <= count, "invalid chain length");
    std::vector<int> given(count, -1);
    std::copy(forced.begin(), forced.end(), given.begin());
    check(cudaMemcpyAsync(forced_ids, given.data(), count * 4, cudaMemcpyHostToDevice, rt->s));
    return predict(std::vector<int>(count, anchor), Pass::Chain);
}
std::vector<int> Model::predict(std::span<const int> input, Pass pass) {
    std::vector<int> ids;
    run(input, pass, &ids);
    return ids;
}
std::vector<std::vector<float>> Model::run(std::span<const int> input, Pass pass, std::vector<int> *next) {
    bool mtp = pass == Pass::Chain || pass == Pass::Draft || pass == Pass::Teacher || pass == Pass::Align;
    if (pass == Pass::Diffuse)
        require(!trunk.tokens.empty(), "DFlash requires target context");
    auto &st = mtp ? draft : trunk;
    require(fits_batch(st.tokens.size(), input.size(), capacity),
            "context capacity exceeded or invalid batch");
    int count = int(input.size());
    for (int t : input)
        require(t >= 0 && t < vocab, "token id outside vocabulary");
    trunk.verified_count = 0;
    if (pass == Pass::Verify) {
        auto trail = [&](size_t n) { return allocate(std::max<size_t>(1, n) * 15); };
        for (auto &l : layers)
            if (l.recurrent && !l.journal.initial) {
                l.conv_trail = trail(size_t(kernel - 1) * sd * (2 * kh + vh));
                l.journal.initial = allocate(size_t(sd) * sd * vh);
                l.journal.inputs = allocate(size_t(16) * ((2 * kh + vh) * sd + 2 * vh));
            }
        for (auto &l : layers)
            if (l.has_ple && !l.ple_trail)
                l.ple_trail = trail(conv_history(ple_kernel, ple->multipliers.size()) * d * h);
    }
    int key = ((((int(pass) * 2 + bool(next)) * 2 + use_flash) * 2 + profile) * 17) + count;
    key = (key * 2 + compare_ids) * 66 + sample_count;
    // Only full pools participate in selection. Keep raw keys when later
    // graph replays can enter the sparse regime.
    auto bucket = std::bit_width(std::max(64u, unsigned(st.tokens.size() + count)) - 1);
    graph_context = std::min(capacity, int(1u << bucket));
    key = key * 32 + bucket;
    if (!rt->graphs.contains(key)) {
        check(cudaStreamBeginCapture(rt->s, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph = nullptr;
        try {
            rt->tracing = profile;
            rt->capture_key = key;
            rt->group = pass == Pass::Diffuse ? "DFlash draft" : pass == Pass::Chain ? "MTP draft" : "";
            rt->mark(rt->group.empty() ? "embedding" : rt->group);
            build(count, pass, next);
            rt->mark("end");
            rt->tracing = false;
        } catch (...) {
            cudaStreamEndCapture(rt->s, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(rt->s, &graph));
        cudaGraphExec_t executable;
        auto err = cudaGraphInstantiate(&executable, graph, 0);
        cudaGraphDestroy(graph);
        check(err);
        rt->graphs[key] = executable;
    }
    std::vector<int> pos;
    std::vector<uint64_t> rows;
    auto window = std::min<size_t>(st.tokens.size(), ple ? ple->multipliers.size() : 0);
    std::vector<int> recent(st.tokens.end() - window, st.tokens.end());
    for (int t : input) {
        pos.push_back(st.tokens.size() + pos.size());
        recent.push_back(t);
        if (!mtp && ple) {
            auto v = ple->hash(recent);
            rows.insert(rows.end(), v.begin(), v.end());
        }
    }
    auto s = rt->s;
    check(cudaMemcpyAsync(ids, input.data(), count * 4, cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(positions, pos.data(), count * 4, cudaMemcpyHostToDevice, s));
    if (!rows.empty())
        check(cudaMemcpyAsync(row_ids, rows.data(), rows.size() * 8, cudaMemcpyHostToDevice, s));
    check(cudaGraphLaunch(rt->graphs.at(key), s));
    std::vector<std::vector<float>> out;
    if (next) {
        next->resize(compare_ids || pass == Pass::Prefill ? 1 : count);
        check(cudaMemcpyAsync(next->data(), winners, next->size() * 4, cudaMemcpyDeviceToHost, s));
    } else if (pass != Pass::Align)
        out.resize(pass == Pass::Prefill ? 1 : count, std::vector<float>(vocab));
    for (int j = 0; j < out.size(); j++)
        check(cudaMemcpyAsync(out[j].data(), predictions + size_t(j) * vocab, vocab * 4,
                              cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    pending_updates.clear();
    if (profile)
        rt->collect(key, timings_ms);
    if (pass == Pass::Diffuse || pass == Pass::Chain)
        return out;
    if (pass == Pass::Verify) {
        trunk.verified_rows = rt->verify_rows.at(key);
        trunk.verified_count = count;
        trunk.retained_count = compare_ids ? next->front() >> 24 : count;
    }
    st.tokens.insert(st.tokens.end(), input.begin(), input.end());
    st.next_id = next && !sample_count ? next->back() & 0xffffff : -1;
    if (out.empty())
        st.logits.clear();
    else
        st.logits = out.back();
    return out;
}
void Model::accept_prefix(int count, int keep, const std::vector<float> &logits) {
    require(keep > 0 && keep < count && count == trunk.verified_count &&
                (logits.empty() || logits.size() == vocab),
            "invalid verification prefix");
    trunk.verified_count = 0;
    if (logits.empty() && keep != trunk.retained_count)
        check(cudaMemcpyAsync(last_logits, trunk.verified_rows + size_t(keep - 1) * available, vocab * 4,
                              cudaMemcpyDeviceToDevice, rt->s));
    auto restore = [&](float *state, const float *trail, size_t words) {
        if (words)
            check(cudaMemcpyAsync(state, trail + (keep - 1) * words, words * 4, cudaMemcpyDeviceToDevice,
                                  rt->s));
    };
    for (size_t i = 0; i < layers.size(); i++) {
        auto &l = layers[i];
        if (!l.recurrent)
            continue;
        restore(l.conv, l.conv_trail, size_t(kernel - 1) * sd * (2 * kh + vh));
        int width = sd * (2 * kh + vh);
        Stream replay{rt->s.handle, keep, size_t(width + 2 * vh)};
        auto p = "blk." + std::to_string(i) + ".";
        auto rows = l.journal.inputs;
        delta(replay, rows, rows + width, vec(p + "ssm_a", vh), vec(p + "ssm_dt.bias", vh), rows + width + vh,
              l.delta, nullptr, sd, kh, vh, att.eps, l.journal, true);
    }
    for (auto &l : layers)
        if (l.has_ple)
            restore(l.ple, l.ple_trail, conv_history(ple_kernel, ple->multipliers.size()) * d * h);
    check(cudaMemcpyAsync(hidden, wide_outputs + (keep - 1) * d * h, d * h * 4, cudaMemcpyDeviceToDevice,
                          rt->s));
    trunk.tokens.resize(trunk.tokens.size() - count + keep);
    trunk.logits = logits;
    trunk.next_id = -1;
    if (!logits.empty())
        check(cudaMemcpy(last_logits, logits.data(), vocab * 4, cudaMemcpyHostToDevice));
}
} // namespace q4
