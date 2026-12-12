#include "model.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
namespace q4 {
struct Model::Runtime {
    Stream s;
    std::map<int, cudaGraphExec_t> graphs;
    Runtime() { check(cudaStreamCreateWithFlags(&s.handle, cudaStreamDefault)); }
    ~Runtime() {
        for (auto [k, g] : graphs)
            cudaGraphExecDestroy(g);
        cudaStreamDestroy(s);
    }
};
Model::~Model() = default;
Model::Model(const Gguf &g, const Gguf *adapter, int cap)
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
    auto weights_from = [&](const Gguf &file) {
        for (auto &[name, t] : file.tensors) {
            if (name == "per_layer_token_embd.weight")
                continue;
            bool small = name.find("norm") != std::string::npos || name.ends_with(".ssm_a") ||
                         name.ends_with(".ssm_dt.bias") || name.ends_with("conv1d.weight");
            if (small) {
                std::vector<float> v;
                for (size_t row = 0; row < t.rows(); row++) {
                    auto a = t.row(row);
                    v.insert(v.end(), a.begin(), a.end());
                }
                auto *ptr = allocations.emplace_back(std::make_unique<Device>(v.size() * 4))->floats();
                check(cudaMemcpy(ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
                vectors.emplace(name, std::pair{ptr, v.size()});
            } else {
                require(!weights.contains(name), "duplicate parameter " + name);
                weights[name] = upload(t, allocations);
            }
        }
    };
    weights_from(g);
    if (adapter) {
        require(adapter->tensors.size() == 2 && adapter->tensors.contains("output.weight.lora_a") &&
                    adapter->tensors.contains("output.weight.lora_b"),
                "expected output repair adapter");
        weights_from(*adapter);
        alpha = adapter->number("adapter.lora.alpha") / weights.at("output.weight.lora_a").rows;
    }
    auto ratios = g.array("qwen4exp.attention.compress_ratios");
    require(ratios.size() == trunk_count + 1, "invalid attention schedule");
    std::vector<uint64_t> recurrent;
    if (g.metadata.contains("qwen4exp.attention.recurrent_layers"))
        recurrent = g.array("qwen4exp.attention.recurrent_layers");
    int interval =
        g.metadata.contains("qwen4exp.full_attention_interval") ? param("full_attention_interval") : 4;
    for (int i = 0; i <= trunk_count; i++) {
        State &st = i == trunk_count ? draft : trunk;
        Layer l;
        l.recurrent = recurrent.empty() ? i < trunk_count && (i + 1) % interval != 0 : recurrent.at(i);
        if (l.recurrent) {
            l.conv = st.alloc(size_t(kernel - 1) * sd * (2 * kh + vh));
            l.delta = st.alloc(size_t(sd) * sd * vh);
        } else {
            l.pool = ratios.at(i);
            require(l.pool > 0 && l.pool <= att.top, "invalid QSA compression ratio");
            size_t kv = (1 + (att.dim + 3) / 4) * att.kv;
            l.att = {st.alloc(cap * kv, kv), st.alloc(cap * kv, kv),
                     st.alloc(size_t(cap) * att.index_dim, att.index_dim),
                     st.alloc(size_t(cap / l.pool) * att.index_dim, att.index_dim, l.pool)};
        }
        if (std::find(ple_layers.begin(), ple_layers.end(), i) != ple_layers.end()) {
            l.has_ple = true;
            l.ple = st.alloc(size_t(ple_kernel - 1) * ple->multipliers.size() * d * h);
        }
        layers.push_back(l);
    }
    hidden = trunk.alloc(d * h);
    draft_hidden = draft.alloc(d * h);
    auto alloc = [&](size_t n) {
        return allocations.emplace_back(std::make_unique<Device>(n * 4))->floats();
    };
    available = size_t(96) * (d * h + sd * vh + ff * k) + size_t(cap) * 2 + 2 * vocab + 65536;
    available += size_t((std::min(cap, att.top * 2) + 31) / 32) * att.heads * (att.dim + 2) +
                 2 * std::min(cap, att.top * 2);
    workspace = alloc(7 * available);
    predictions = alloc(size_t(7) * vocab);
    wide_outputs = alloc(7 * d * h);
    previous_hidden = alloc(d * h);
    ids = (int *)alloc(7);
    positions = (int *)alloc(7);
    row_ids = (uint64_t *)alloc(14 * (ple ? ple->sizes.size() : 1));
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
                     const int *selected, bool grouped) {
    auto it = weights.find(name);
    require(it != weights.end(), "missing matrix " + name);
    auto m = it->second;
    require(m.cols == in && m.rows == out && m.experts == (selected ? experts : 1),
            "invalid matrix geometry " + name);
    float *y = buffer(size_t(out) * groups);
    project(rt->s, m, x, y, groups, selected, grouped);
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
            auto b = merged ? a + width : linear(up, x, d, nr, groups, ids);
            swiglu(s, a, b, out, width, groups, nr);
        }
        return out;
    };
    bool merged = weights.contains(p + "ffn_gate_up_exps.weight");
    auto gate = p + (merged ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight");
    auto inner = gated(gate, merged ? gate : p + "ffn_up_exps.weight", ff, k, ix, merged);
    auto ex = linear(p + "ffn_down_exps.weight", inner, ff, d, k, ix, true);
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
    auto [x, inj] = hc(p + "hc_attn_", wide, false);
    float *output;
    if (l.recurrent) {
        int inner = vh * sd, channels = (2 * kh + vh) * sd;
        auto [qkv, z] = paired(p, "attn_qkv_gate", "attn_qkv", "attn_gate", x, d, channels, inner);
        auto [b, a] = paired(p, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", x, d, vh, vh);
        auto c = buffer(channels);
        conv(s, qkv, vec(p + "ssm_conv1d.weight", size_t(kernel) * channels), l.conv, c, channels, kernel, 1,
             pos, l.conv_trail);
        auto y = buffer(inner);
        delta(s, c, b, vec(p + "ssm_a", vh), vec(p + "ssm_dt.bias", vh), a, l.delta, y, sd, kh, vh, att.eps,
              l.delta_trail);
        norm(s, y, vec(p + "ssm_norm.weight", sd), y, sd, vh, att.eps, true);
        sigmoid_product(s, y, z, inner);
        output = linear(p + "ssm_out.weight", y, inner, d);
    } else {
        auto a = att;
        a.pool = l.pool;
        auto q = linear(p + "attn_q.weight", x, d, 2 * a.dim * a.heads),
             key = linear(p + "attn_k.weight", x, d, a.dim * a.kv);
        auto v = linear(p + "attn_v.weight", x, d, a.dim * a.kv),
             iq = linear(p + "indexer.q_proj.weight", x, d, a.index_dim * a.index_heads);
        auto ik = linear(p + "indexer.k_proj.weight", x, d, a.index_dim);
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
    combine(s, wide, output, inj, d, h);
    auto [f, fi] = hc(p + "hc_ffn_", wide, false);
    combine(s, wide, moe(p, f), fi, d, h);
}
void Model::build(int count, Pass pass) {
    bool mtp = pass == Pass::Draft || pass == Pass::Teacher || pass == Pass::Align,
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
    rt->s = s;
    struct RestoreStream {
        Stream &stream;
        ~RestoreStream() {
            stream.count = 1;
            stream.stride = 0;
            stream.verify = false;
        }
    } reset{rt->s};
    const int reserved = mtp && !teacher ? 0 : n;
    if (!mtp)
        check(cudaMemcpyAsync(previous_hidden, hidden, n * 4, cudaMemcpyDeviceToDevice, s));
    if (teacher)
        for (int lane = 0; lane < count; lane++)
            check(cudaMemcpyAsync(wide + lane * s.stride,
                                  lane ? wide_outputs + (lane - 1) * n : previous_hidden, n * 4,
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
            for (int lane = 0; lane < s.count; lane++)
                check(cudaMemcpyAsync(wide + lane * s.stride, proj + lane * s.stride, n * 4,
                                      cudaMemcpyDeviceToDevice, s));
        } else
            embedding(s, emb, ids + j, wide, h);
        for (int i = mtp ? trunk_count : 0; i < (mtp ? trunk_count + 1 : trunk_count); i++) {
            used = reserved;
            layer(i, wide, j);
        }
        if (!mtp) {
            for (int lane = 0; lane < count; lane++)
                check(cudaMemcpyAsync(wide_outputs + lane * n, wide + lane * available, n * 4,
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
        auto p = mtp                                         ? next + "hc_head_"
                 : weights.contains("output_hc_down.weight") ? "output_hc_"
                                                             : "hc_head_";
        auto [mixed, unused] = hc(p, wide, true);
        auto logits = linear(weights.contains("output.weight") ? "output.weight" : "token_embd.weight", mixed,
                             d, vocab);
        if (alpha) {
            int r = weights.at("output.weight.lora_a").rows;
            auto a = linear("output.weight.lora_a", mixed, d, r);
            auto b = linear("output.weight.lora_b", a, r, vocab);
            add_scaled(s, logits, b, alpha, vocab);
        }
        for (int lane = 0; lane < s.count; lane++)
            check(cudaMemcpyAsync(predictions + size_t(j + lane) * vocab, logits + lane * s.stride,
                                  size_t(vocab) * 4, cudaMemcpyDeviceToDevice, s));
    }
}
void Model::seed_draft(int slot) {
    require(slot >= -1 && slot < 7, "invalid hidden slot");
    check(cudaMemcpy(draft_hidden, slot < 0 ? hidden : wide_outputs + slot * d * h, size_t(d) * h * 4,
                     cudaMemcpyDeviceToDevice));
}
std::vector<std::vector<float>> Model::forward(std::span<const int> input, Pass pass) {
    bool mtp = pass == Pass::Draft || pass == Pass::Teacher || pass == Pass::Align;
    if (pass == Pass::Verify) {
        auto trail = [&](size_t n) {
            return allocations.emplace_back(std::make_unique<Device>(std::max<size_t>(1, n) * 6 * 4))
                ->floats();
        };
        for (auto &l : layers)
            if (l.recurrent && !l.delta_trail) {
                l.conv_trail = trail(size_t(kernel - 1) * sd * (2 * kh + vh));
                l.delta_trail = trail(size_t(sd) * sd * vh);
                if (l.has_ple)
                    l.ple_trail = trail(size_t(ple_kernel - 1) * ple->multipliers.size() * d * h);
            }
    }
    auto &st = mtp ? draft : trunk;
    int count = input.size();
    require(count > 0 && count <= 7 && st.tokens.size() + count <= capacity,
            "context capacity exceeded or invalid batch");
    for (int t : input)
        require(t >= 0 && t < vocab, "token id outside vocabulary");
    int key = int(pass) * 8 + count;
    if (!rt->graphs.contains(key)) {
        check(cudaStreamBeginCapture(rt->s, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph = nullptr;
        try {
            build(count, pass);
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
    std::vector<std::vector<float>> out(pass == Pass::Align ? 0 : count, std::vector<float>(vocab));
    for (int j = 0; j < out.size(); j++)
        check(cudaMemcpyAsync(out[j].data(), predictions + size_t(j) * vocab, vocab * 4,
                              cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    st.tokens.insert(st.tokens.end(), input.begin(), input.end());
    if (out.empty())
        st.logits.clear();
    else
        st.logits = out.back();
    return out;
}
void Model::accept_prefix(int count, int keep, const std::vector<float> &logits) {
    require(keep > 0 && keep < count && count <= 7 && count <= trunk.tokens.size(),
            "invalid verification prefix");
    auto restore = [&](float *state, const float *trail, size_t words) {
        if (words)
            check(cudaMemcpy(state, trail + (keep - 1) * words, words * 4, cudaMemcpyDeviceToDevice));
    };
    for (auto &l : layers)
        if (l.recurrent) {
            restore(l.conv, l.conv_trail, size_t(kernel - 1) * sd * (2 * kh + vh));
            restore(l.delta, l.delta_trail, size_t(sd) * sd * vh);
            if (l.has_ple)
                restore(l.ple, l.ple_trail, size_t(ple_kernel - 1) * ple->multipliers.size() * d * h);
        }
    check(cudaMemcpy(hidden, wide_outputs + (keep - 1) * d * h, d * h * 4, cudaMemcpyDeviceToDevice));
    trunk.tokens.resize(trunk.tokens.size() - count + keep);
    trunk.logits = logits;
}
} // namespace q4
