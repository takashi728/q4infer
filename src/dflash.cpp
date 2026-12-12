#include "runtime.h"
#include <algorithm>
#include <set>
namespace q4 {
void Model::setup_flash(const Gguf &g) {
    require(std::get<std::string>(g.metadata.at("general.architecture")) == "dflash",
            "expected DFlash companion");
    auto num = [&](std::string key, int fallback = 0) {
        key = "dflash." + key;
        if (!g.metadata.contains(key))
            return fallback;
        auto value = g.integer(key);
        require(value <= 1048576, "invalid " + key);
        return int(value);
    };
    flash_block = num("block_size");
    mask_token = g.integer("tokenizer.ggml.mask_token_id");
    fheads = num("attention.head_count");
    fkv = num("attention.head_count_kv");
    fdim = num("attention.key_length");
    fff = num("feed_forward_length");
    frot = num("rope.dimension_count");
    fbase = g.number("dflash.rope.freq_base");
    feps = g.number("dflash.attention.layer_norm_rms_epsilon");
    ftaps = num("conv_kernel_size");
    fgroup = num("conv_group_size");
    frank = num("selector_rank");
    fselect = num("selector_top_k");
    int layers = num("block_count");
    require(num("embedding_length") == d && mask_token >= 0 && mask_token < vocab && flash_block >= 2 &&
                flash_block <= 16 && fheads > 0 && fkv > 0 && fheads % fkv == 0 && fdim > 0 && fdim <= 512 &&
                frot <= fdim && !(frot % 2) && num("attention.value_length", fdim) == fdim && fbase > 0 &&
                feps > 0 && fff > 0 && layers > 0 && layers <= 256 &&
                (!ftaps || (ftaps <= 16 && fgroup > 0 && d % fgroup == 0)) &&
                fselect <= std::min(32, vocab) && (fselect == 0 || frank > 0),
            "incompatible DFlash geometry");
    require(!g.tensors.contains("d2t"), "unsupported companion candidate head");
    if (g.metadata.contains("lilicorr.hidden_size")) {
        auto &l = lattice;
        auto dim = [&](std::string key, int max = 16384) {
            auto n = g.integer("lilicorr." + key);
            require(n > 0 && n <= max, "bad LiLiCorr " + key);
            return int(n);
        };
        l.width = dim("hidden_size");
        l.top = dim("candidate_topk", std::min(32, vocab));
        l.heads = dim("num_heads", l.width);
        l.layers = dim("num_layers", 64);
        l.mlp = dim("mlp_hidden_size");
        l.factors = dim("factor_dim");
        l.scale = g.number("lilicorr.logit_scale");
        l.epsilon = g.number("lilicorr.vector_eps");
        require(!fselect && l.width % l.heads == 0 && l.top * (l.top + 1) <= d && l.epsilon > 0,
                "invalid LiLiCorr geometry");
        l.context = trunk.alloc(size_t(capacity) * d, d);
        l.pitch = 3 * d + 20 * l.width + 2 * l.mlp + 3 * l.factors + 32;
        l.workspace =
            allocations.emplace_back(std::make_unique<Device>(4 * l.pitch * (flash_block - 1) * l.top))
                ->floats();
    }
    for (auto tap : g.array("dflash.target_layers")) {
        require(tap < trunk_count &&
                    std::find(tap_layers.begin(), tap_layers.end(), int(tap)) == tap_layers.end(),
                "invalid DFlash target layer");
        tap_layers.push_back(tap);
    }
    require(!tap_layers.empty(), "missing target layers");
    for (auto &[name, t] : g.tensors) {
        auto key = "flash." + name;
        if (name.find("norm.weight") != name.npos || name.ends_with("_conv_base") ||
            name.ends_with(".bias")) {
            std::vector<float> data;
            for (size_t i = 0; i < t.rows(); i++) {
                auto row = t.row(i);
                data.insert(data.end(), row.begin(), row.end());
            }
            auto ptr = allocations.emplace_back(std::make_unique<Device>(data.size() * 4))->floats();
            check(cudaMemcpy(ptr, data.data(), data.size() * 4, cudaMemcpyHostToDevice));
            vectors[key] = {ptr, data.size()};
        } else
            weights[key] = upload(t, allocations);
    }
    for (int i = 0; i < layers; i++) {
        int kv = fkv * fdim;
        flash_cache.emplace_back(trunk.alloc(size_t(capacity) * kv, kv),
                                 trunk.alloc(size_t(capacity) * kv, kv));
        bool swa = !g.metadata.contains("dflash.attention.sliding_window_pattern") ||
                   g.array("dflash.attention.sliding_window_pattern").at(i);
        windows.push_back(swa ? num("attention.sliding_window") : 0);
    }
    if (int top = std::max(fselect, lattice.top)) {
        sel_ids = (int *)allocations.emplace_back(std::make_unique<Device>(16 * top * 4))->p;
        sel_runs = (int *)allocations
                       .emplace_back(std::make_unique<Device>(size_t(16) * top * ((vocab + 255) / 256) * 4))
                       ->p;
        if (fselect)
            for (auto key : {"flash.selector_predecessor.weight", "flash.selector_successor.weight"}) {
                auto m = weights.at(key);
                require(m.cols == frank && m.rows == vocab && m.experts == 1, "bad selector table");
            }
    }
}
void Model::encode_flash(float *features) {
    auto s = rt->s;
    auto x = linear("flash.fc.weight", features, tap_layers.size() * d, d);
    norm(s, x, vec("flash.enc.output_norm.weight", d), x, d, 1, feps);
    if (lattice.width)
        inject_kv(s, x, lattice.context, positions, d);
    auto base = used;
    for (int i = 0; i < flash_cache.size(); i++) {
        used = base;
        std::string p = "flash.blk." + std::to_string(i) + ".";
        int width = fkv * fdim;
        auto k = linear(p + "attn_k.weight", x, d, width), v = linear(p + "attn_v.weight", x, d, width);
        norm(s, k, vec(p + "attn_k_norm.weight", fdim), k, fdim, fkv, feps, true);
        flash_rope(s, k, fkv, fdim, frot, positions, fbase);
        inject_kv(s, k, flash_cache[i].first, positions, width);
        inject_kv(s, v, flash_cache[i].second, positions, width);
    }
}
void Model::build_diffusion(int count, bool compact) {
    require(flash_block && count <= flash_block, "draft exceeds DFlash block");
    auto saved = rt->s;
    struct Reset {
        Stream &s;
        Stream saved;
        ~Reset() { s = saved; }
    } reset{rt->s, saved};
    rt->s.count = count;
    rt->s.stride = available;
    auto s = rt->s;
    used = 0;
    auto x = buffer(d);
    embedding(s,
              weights.at(weights.contains("flash.token_embd.weight") ? "flash.token_embd.weight"
                                                                     : "token_embd.weight"),
              ids, x, 1);
    for (int i = 0; i < flash_cache.size(); i++) {
        used = d;
        std::string p = "flash.blk." + std::to_string(i) + ".";
        auto conv_side = [&](std::string kind, float *in, float *&coeff, int side) {
            if (!ftaps)
                return in;
            if (side == 0)
                coeff = linear(p + kind + "_conv_proj.weight", in, d, 2 * ftaps * (d / fgroup));
            auto out = buffer(d);
            diffusion_conv(s, in, coeff, vec(p + kind + "_conv_base", 2 * d * ftaps), out, d, fgroup, ftaps,
                           side);
            return out;
        };
        float *coef = nullptr;
        auto z = buffer(d);
        norm(s, x, vec(p + "attn_norm.weight", d), z, d, 1, feps);
        z = conv_side("attn", z, coef, 0);
        auto q = linear(p + "attn_q.weight", z, d, fdim * fheads);
        auto k = linear(p + "attn_k.weight", z, d, fdim * fkv);
        auto v = linear(p + "attn_v.weight", z, d, fdim * fkv);
        norm(s, q, vec(p + "attn_q_norm.weight", fdim), q, fdim, fheads, feps, true);
        norm(s, k, vec(p + "attn_k_norm.weight", fdim), k, fdim, fkv, feps, true);
        flash_rope(s, q, fheads, fdim, frot, positions, fbase);
        flash_rope(s, k, fkv, fdim, frot, positions, fbase);
        int span = (windows[i] ? std::min(graph_context, windows[i]) : graph_context) + count;
        auto scores = buffer(size_t(span) * fheads), a = buffer(fdim * fheads);
        diffusion_attention(s, q, k, v, flash_cache[i].first, flash_cache[i].second, scores, a, fheads, fkv,
                            fdim, positions, windows[i], span);
        auto out = conv_side("attn", linear(p + "attn_output.weight", a, fdim * fheads, d), coef, 1);
        add_scaled(s, x, out, 1, d);
        norm(s, x, vec(p + "ffn_norm.weight", d), z, d, 1, feps);
        z = conv_side("ffn", z, coef, 0);
        auto gate = linear(p + "ffn_gate.weight", z, d, fff), up = linear(p + "ffn_up.weight", z, d, fff);
        swiglu(s, gate, up, gate, fff, 1, fff);
        out = conv_side("ffn", linear(p + "ffn_down.weight", gate, fff, d), coef, 1);
        add_scaled(s, x, out, 1, d);
    }
    used = d;
    norm(s, x, vec("flash.output_norm.weight", d), x, d, 1, feps);
    auto m = short_ids ? shortlist
                       : weights.at(weights.contains("flash.output.weight") ? "flash.output.weight"
                                                                            : "output.weight");
    require(m.rows == (short_ids ? shortlist.rows : vocab) && m.cols == d, "invalid DFlash head");
    auto logits = buffer(m.rows);
    project(s, m, x, logits);
    if (!compact) {
        if (short_ids)
            scatter_logits(s, logits, short_ids, m.rows, predictions, vocab);
        else
            check(cudaMemcpy2DAsync(predictions, vocab * 4, logits, available * 4, vocab * 4, count,
                                    cudaMemcpyDeviceToDevice, s));
    } else if (lattice.width && count == flash_block) {
        correct_lattice(logits, m.rows, x);
    } else if (fselect) {
        auto gate = linear("flash.selector_hidden.weight", x, d, frank);
        top_candidates(s, logits, m.rows, fselect, sel_runs, sel_ids);
        select_chain(s, logits, sel_ids, short_ids, gate, weights.at("flash.selector_predecessor.weight"),
                     weights.at("flash.selector_successor.weight"), fselect, ids, winners);
    } else
        argmax(s, logits, m.rows, arg_scratch, winners, short_ids);
}
std::vector<int> Model::diffuse(int anchor, int drafts) {
    int n = std::min(drafts + 1, flash_block);
    require(n >= 2, "missing DFlash companion or invalid block");
    std::vector<int> noise(n, mask_token);
    noise[0] = anchor;
    auto result = predict(noise, Pass::Diffuse);
    return {result.begin() + 1, result.end()};
}
} // namespace q4

namespace q4 {
void Model::correct_lattice(const float *logits, int vocab_size, const float *hidden) {
    auto l = lattice;
    auto s = rt->s;
    int slots = s.count - 1, nodes = slots * l.top;
    Stream node{s.handle, nodes, l.pitch};
    size_t at = 0;
    auto reserve = [&](int width) {
        require(at + width <= l.pitch, "LiLiCorr scratch exceeded");
        float *p = l.workspace + at;
        at += width;
        return p;
    };
    auto project_bias = [&](std::string name, const float *in, int width, int out, bool activate = false) {
        auto m = weights.at(name + ".weight");
        require(m.cols == width && m.rows == out && m.experts == 1, "invalid " + name);
        auto y = reserve(out);
        project(node, m, in, y);
        bias_activation(node, y, vec(name + ".bias", out), out, activate);
        return y;
    };
    auto table = [&](std::string name, int rows) {
        auto m = weights.at("flash.lilicorr." + name + ".weight");
        require(m.cols == l.width && m.rows == rows && m.experts == 1, "invalid LiLiCorr embedding");
        return m;
    };
    top_candidates(s, logits, vocab_size, l.top, sel_runs, sel_ids);
    auto feature = reserve(5), token = reserve(d), pass = reserve(d), anchor = reserve(d);
    auto fp = "flash.blk." + std::to_string(flash_cache.size() + l.layers) + ".ffn_";
    std::string p = "flash.lilicorr.";
    lattice_inputs(s, node, l, logits, vocab_size, sel_ids, short_ids,
                   weights.at(weights.contains("flash.token_embd.weight") ? "flash.token_embd.weight"
                                                                          : "token_embd.weight"),
                   hidden, positions, vec(fp + "norm.weight", 5), vec(fp + "norm.bias", 5), feature, token,
                   pass, anchor, d);
    if (l.width != d)
        token = project_bias(p + "token_proj", token, d, l.width);
    pass = project_bias(p + "pass_hidden_proj", pass, d, l.width);
    anchor = project_bias(p + "context_proj", anchor, d, l.width);
    auto act = project_bias(fp + "up", feature, 5, l.width, true);
    auto x = project_bias(fp + "down", act, l.width, l.width);
    lattice_positions(node, l, table("slot_embedding", slots), table("rank_embedding", l.top), token, pass,
                      x);
    auto mark = at;
    for (int i = 0; i < l.layers; i++) {
        at = mark;
        auto b = "flash.blk." + std::to_string(flash_cache.size() + i) + ".";
        auto z = reserve(l.width);
        norm(node, x, vec(b + "attn_norm.weight", l.width), z, l.width, 1, feps);
        auto qkv = project_bias(p + "layers." + std::to_string(i) + ".attn.in_proj", z, l.width, 3 * l.width);
        auto attended = reserve(l.width);
        lattice_attention(node, l, qkv, vec(p + "attention_bias.bias", size_t(l.heads) * nodes * nodes),
                          attended);
        add_scaled(node, x, project_bias(b + "attn_output", attended, l.width, l.width), 1, l.width);
        norm(node, x, vec(b + "ffn_norm.weight", l.width), z, l.width, 1, feps);
        auto mlp = project_bias(b + "ffn_up", z, l.width, l.mlp, true);
        add_scaled(node, x, project_bias(b + "ffn_down", mlp, l.mlp, l.width), 1, l.width);
    }
    at = mark;
    norm(node, x, vec(p + "output_norm.weight", l.width), x, l.width, 1, feps);
    norm(node, anchor, vec(p + "anchor_norm.weight", l.width), anchor, l.width, 1, feps);
    auto factors = reserve(3 * l.width);
    lattice_factors(node, x, anchor, factors, l.width);
    factors = project_bias(p + "factor_input_proj", factors, 3 * l.width, l.width, true);
    auto from = project_bias(p + "out_head", factors, l.width, l.factors);
    auto to = project_bias(p + "in_head", factors, l.width, l.factors);
    auto first = project_bias(p + "anchor_out_head", anchor, l.width, l.factors);
    lattice_walk(node, l, from, to, first, sel_ids, short_ids, winners);
}
} // namespace q4
