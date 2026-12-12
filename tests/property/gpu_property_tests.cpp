#include "prop.h"
#include "projection_oracle.h"
#include "ple.h"
#include "state.h"
#include <numeric>
using namespace q4;
using prop::Input;
namespace {
template <class T> void put(Device &dst, const std::vector<T> &v) {
    check(cudaMemcpy(dst.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> get(const Device &d, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), d.p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
constexpr unsigned formats[] = {0, 1, 2, 3, 6, 8, 12, 13, 14, 16, 17, 21, 23, 24, 26, 30};
void quant_projection(Input &in, bool partial) {
    unsigned type = partial ? 8 : formats[in.between(0, 15)];
    int cols = (partial ? 128 : int(format(type).block)) * in.between(1, 4);
    int rows = partial ? 8 * in.between(1, 9) + in.between(1, 7) : in.between(1, 17),
        ex = partial ? 1 : in.between(1, 4);
    int selected = in.between(0, ex - 1);
    auto f = format(type);
    auto rb = row_bytes(type, cols);
    std::vector<uint8_t> raw(rb * rows * ex);
    std::mt19937 rng(in.next());
    for (size_t i = 0; i < raw.size(); i += f.bytes) {
        for (size_t j = 0; j < f.bytes; ++j)
            raw[i + j] = rng();
        if (type == 0) {
            float x = int(rng() % 101) * .001f;
            std::memcpy(raw.data() + i, &x, 4);
        } else if (type == 30)
            raw[i + 1] = 0x3e;
        else if (type != 24 && type != 26) {
            raw[i + (type == 14 ? 209 : 1)] = 0x30;
            if (type == 3 || type == 12 || type == 13)
                raw[i + 3] = 0x30;
        }
    }
    Tensor t{type, {unsigned(cols), unsigned(rows), unsigned(ex)}, raw};
    std::vector<std::unique_ptr<Device>> owned;
    auto m = upload(t, owned);
    Device x(cols * 4), y(rows * 4), id(4);
    std::vector<float> v(cols);
    for (auto &a : v)
        a = (int(rng() % 37) - 18) * .02f;
    put(x, v);
    put(id, std::vector{selected});
    project({}, m, x.floats(), y.floats(), 1, (int *)id.p);
    auto result = get<float>(y, rows);
    for (int i = 0; i < rows; i++) {
        auto w = t.row(selected * rows + i);
        double dot = 0, mag = 0;
        for (int j = 0; j < cols; j++) {
            double term = double(v[j]) * w[j];
            dot += term;
            mag += std::abs(term);
        }
        require(std::abs(result[i] - dot) < 1e-6 * (1 + mag), "decoded dot differs");
    }
}
void delta_case(Input &in, bool underflow) {
    Device mem(9 * 4);
    float q = in.bit() ? 0 : in.between(1, 120) * .000001f;
    float k = in.bit() ? 0 : in.between(1, 90) * .000001f;
    float eps = in.between(1, 99) * 1e-8f, v = in.between(1, 50) * .1f;
    std::vector<float> data = {q,
                               k,
                               v,
                               0,
                               underflow ? -float(in.between(256, 512)) : 0.f,
                               underflow ? 1.f : 0.f,
                               underflow ? 1.f : 0.f,
                               0,
                               0};
    if (underflow)
        data[1] = 0;
    put(mem, data);
    auto f = mem.floats();
    delta({}, f, f + 3, f + 4, f + 5, f + 3, f + 6, f + 7, 1, 1, 1, eps);
    auto y = get<float>(mem, 9);
    if (underflow)
        require(y[6] > 0 && y[6] <= 1, "zero recurrent decay");
    else {
        double ref = .5 * v * k * q / std::sqrt((double(k) * k + eps) * (double(q) * q + eps));
        require(std::abs(y[7] - ref) < 2e-7 * (1 + std::abs(ref)), "additive epsilon differs");
    }
}
void pooled(Input &in) {
    int pool = in.between(1, 5), blocks = in.between(1, 4), cells = in.between(pool * blocks + 1, 40);
    Attention a{1, 1, 1, 1, 1, pool, blocks * pool, 0, cells, 10000, 1e-6f};
    Device q(8), k(4), v(4), iq(4), ik(4), gain(4), pos(4), keys(cells * 8), values(cells * 8),
        raw(cells * 4), pooled(cells * 4), scores(cells * 4), selected(cells * 4), parts(cells * 12), out(4);
    put(gain, std::vector{1.f});
    std::vector<float> unpooled;
    for (int t = 0; t < cells; t++) {
        // Constant magnitude per block yields exact score ties and mixed positive/negative blocks.
        if (t % pool == 0)
            unpooled.push_back(in.bit() ? 1.f : -1.f);
        put(q, std::vector{0.f, 0.f});
        put(k, std::vector{0.f});
        put(iq, std::vector{1.f});
        put(ik, std::vector{unpooled.back()});
        put(v, std::vector{float(t)});
        put(pos, std::vector{t});
        auto w = gain.floats();
        attend({}, a, (int *)pos.p,
               {q.floats(), k.floats(), iq.floats(), v.floats(), ik.floats(), w, w, w, w},
               {keys.floats(), values.floats(), raw.floats(), static_cast<uint16_t *>(pooled.p)},
               scores.floats(), (int *)selected.p, parts.floats(), out.floats());
        std::vector<int> order((t + 1) / pool);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int l, int r) { return unpooled[l] > unpooled[r]; });
        order.resize(std::min<size_t>(order.size(), blocks));
        std::sort(order.begin(), order.end());
        std::vector<int> expected;
        for (int b : order)
            for (int i = 0; i < pool; i++)
                expected.push_back(b * pool + i);
        for (int j = (t + 1) / pool * pool; j <= t; j++)
            expected.push_back(j);
        require(get<int>(selected, expected.size()) == expected, "sparse cell set differs");
        double mean = std::accumulate(expected.begin(), expected.end(), 0.) / expected.size() * .5;
        require(std::abs(get<float>(out, 1)[0] - mean) < 1e-4, "sparse attention output differs");
    }
}
void ring_snapshot(Input &in) {
    int history = in.between(1, 49), rows = history + in.between(16, 32);
    int n = in.between(1, 4 * rows), stride = in.between(1, 7);
    bool partial = in.bit();
    State state;
    auto *ring = state.ring(rows, stride, history, partial);
    state.tokens.resize(n);
    std::vector<int> contents(rows * stride);
    for (auto &word : contents)
        word = int(in.next());
    check(cudaMemcpy(ring, contents.data(), contents.size() * 4, cudaMemcpyHostToDevice));
    int live = partial ? n % history : std::min(n, history);
    auto snap = state.save();
    require(snap.data.size() == live * stride, "snapshot includes dead ring rows");
    state.checkpoint();
    for (bool rewind : {false, true}) {
        check(cudaMemset(ring, 0, contents.size() * 4));
        state.tokens.resize(n + rows + 1);
        if (rewind)
            state.rewind();
        else
            state.restore(snap);
        std::vector<int> got(contents.size());
        check(cudaMemcpy(got.data(), ring, got.size() * 4, cudaMemcpyDeviceToHost));
        for (int i = n - live; i < n; ++i) {
            auto offset = (i % rows) * stride;
            require(
                std::equal(got.begin() + offset, got.begin() + offset + stride, contents.begin() + offset),
                "live ring bits changed");
            require(!std::memcmp(snap.data.data() + (i - n + live) * stride, contents.data() + offset,
                                 stride * 4),
                    "snapshot not in logical time order");
        }
    }
}
void collisions(Input &in) {
    int slots = in.between(1, 4), heads = in.between(2, 7), count = in.between(2, 16),
        rows = in.between(9, 27);
    std::vector<uint64_t> ids(heads * count);
    std::vector<float> table(rows);
    std::iota(table.begin(), table.end(), 1.f);
    Device dtab(rows * 4), ix(ids.size() * 8), out(ids.size() * 4), tags(slots * 8), cache(slots * 4);
    put(dtab, table);
    check(cudaMemset(tags.p, 255, slots * 8));
    for (int pass = 0; pass < 3; pass++) {
        for (auto &id : ids)
            id = in.between(0, rows - 1);
        put(ix, ids);
        gather_ple({nullptr, count, size_t(heads)}, {nullptr, 1, rows, 1, 0, 4, 1, 1}, (uint8_t *)dtab.p,
                   (uint64_t *)ix.p, cache.floats(), (uint64_t *)tags.p, out.floats(), heads, slots);
        auto result = get<float>(out, ids.size());
        auto owners = get<uint64_t>(tags, slots);
        auto lines = get<float>(cache, slots);
        for (size_t i = 0; i < ids.size(); ++i)
            require(result[i] == table[ids[i]], "colliding gather differs");
        for (auto id : owners)
            if (id != UINT64_MAX)
                require(lines[id % slots] == table[id], "cache tag/value mismatch");
    }
}
} // namespace
void gpu_properties() {
    prop::run("ring_snapshot_restore", 64, ring_snapshot);
    prop::run("all_quant_formats", 96, [](Input &i) { quant_projection(i, false); });
    prop::run("partial_tile_dots", 24, [](Input &i) { quant_projection(i, true); });
    prop::run("delta_small_norm", 64, [](Input &i) { delta_case(i, false); });
    prop::run("hot_row_ownership", 32, collisions);
    prop::run("qsa_selected_cells", 32, pooled);
    prop::run("batched_dot", 16, [](Input &i) {
        constexpr int types[] = {8, 12, 13, 23};
        testing::batched(types[i.between(0, 3)], false, i.bit() ? 1024 : 8 * i.between(1, 12),
                         256 * i.between(1, 3), i.between(2, 16), i.next());
    });
    prop::run("deduplicated_swiglu", 24, [](Input &i) {
        constexpr int types[] = {8, 12, 13, 23};
        testing::batched(types[i.between(0, 3)], true, 8 * i.between(1, 9), 256 * i.between(1, 3),
                         i.between(2, 16), i.next());
    });
    prop::run("positive_decay", 32, [](Input &i) { delta_case(i, true); });
    prop::run("dilated_history", 48, [](Input &in) {
        int big_k = in.between(1, 65535) * 16, order = in.between(2, 8192);
        require(conv_history(big_k, order) == uint64_t(big_k - 1) * order, "history count overflow");
        int k = in.between(1, 5), dil = in.between(1, 4), n = in.between(3, 16), d = in.between(1, 5);
        std::vector<float> x(n * d), w(d * k);
        for (auto &v : x)
            v = in.between(-10, 10) * .13f;
        for (auto &v : w)
            v = in.between(-6, 6) * .2f;
        std::vector<int> pos(n);
        std::iota(pos.begin(), pos.end(), 0);
        Device input(x.size() * 4), weight(w.size() * 4), out(x.size() * 4), position(n * 4),
            history(std::max<size_t>(1, conv_history(k, dil) * d) * 4);
        put(input, x);
        put(weight, w);
        put(position, pos);
        conv({nullptr, n, size_t(d)}, input.floats(), weight.floats(), history.floats(), out.floats(), d, k,
             dil, (int *)position.p, nullptr);
        auto got = get<float>(out, x.size());
        for (int t = 0; t < n; ++t)
            for (int c = 0; c < d; ++c) {
                double dot = 0;
                for (int j = 0; j < k; ++j) {
                    int old = t - (k - 1 - j) * dil;
                    if (old >= 0)
                        dot += w[c * k + j] * x[old * d + c];
                }
                require(std::abs(got[t * d + c] - dot / (1 + std::exp(-dot))) < 1e-5,
                        "ring differs from unbounded causal history");
            }
    });
    prop::run("hc_conservation", 36, [](Input &in) {
        int streams = in.between(1, 16), d = in.between(1, 24);
        std::vector<float> x(streams * d), delta(d), zero(streams * d);
        for (auto &v : delta)
            v = in.between(-100, 100) * .125f;
        for (int i = 0; i < streams * d; i++)
            x[i] = 2 * delta[i % d];
        Device wide(x.size() * 4), gates(x.size() * 4), mixed(d * 4), add(d * 4);
        put(wide, x);
        put(gates, zero);
        put(add, delta);
        mix({}, wide.floats(), gates.floats(), mixed.floats(), d, streams);
        require(get<float>(mixed, d) == delta, "HC stream mean");
        combine({}, wide.floats(), add.floats(), gates.floats(), d, streams);
        auto result = get<float>(wide, x.size());
        for (int i = 0; i < streams * d; i++)
            require(result[i] == x[i] + delta[i % d], "HC zero injection");
    });
    prop::run("kv_word_offset", 128, [](Input &in) {
        int t = in.between(0, 65535) * 16, heads = in.between(1, 256), h = in.between(0, heads - 1);
        int words = 1 + (in.between(1, 512) + 3) / 4;
        auto addr = kv_offset(t, h, heads, words);
        require(addr / words / heads == t && addr / words % heads == h && addr % words == 0,
                "KV offset alias");
    });
    prop::run("router_simplex", 96, [](Input &in) {
        int e = in.between(3, 128), k = in.between(1, e);
        bool tied = in.bit();
        std::vector<float> scores(e);
        for (auto &v : scores)
            v = tied ? 0 : in.between(-24, 2) * .5f;
        Device x(e * 4), p(k * 4), id(k * 4);
        put(x, scores);
        route({}, x.floats(), e, k, (int *)id.p, p.floats());
        auto weights = get<float>(p, k);
        auto ids = get<int>(id, k);
        std::vector<int> order(e);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        require(std::equal(ids.begin(), ids.end(), order.begin()), "router tie ordering");
        require(std::accumulate(weights.begin(), weights.end(), 0.) == 1., "router mass");
        double den = 0;
        for (int id : ids)
            den += std::exp(double(scores[id] - scores[ids[0]]));
        for (int n = 0; n < k; n++)
            require(weights[n] >= 0 &&
                        std::abs(weights[n] - std::exp(double(scores[ids[n]] - scores[ids[0]])) / den) < 3e-6,
                    "router probability");
    });
}
