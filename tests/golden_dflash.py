"""Independent dense DFlash2 block forward and conditional selector walk."""

import sys
import tempfile
import time
from pathlib import Path
import subprocess
import numpy as np
from fixture import fixture, write
from golden_qwen4exp import oracle, norm, rope, softmax, silu


def check(
    root,
    exe,
    *,
    seed=1953,
    prefix=None,
    anchor=3,
    top=4,
    width=16,
    taps=2,
    block=8,
    reverse_taps=False,
):
    w, base, _ = fixture(root)
    rng = np.random.default_rng(seed)
    d, nh, nk, dh, ff, group, rank = 64, 4, 2, 8, 40, 8, 8
    vocab = len(w["output.weight"])
    meta = {"general.architecture": "dflash", "tokenizer.ggml.mask_token_id": 19}
    config = {
        "block_count": 2,
        "block_size": block,
        "target_layers": [1, 0] if reverse_taps else [0, 1],
        "embedding_length": d,
        "attention.head_count": nh,
        "attention.head_count_kv": nk,
        "attention.key_length": dh,
        "attention.value_length": dh,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.dimension_count": 4,
        "rope.freq_base": 10000.0,
        "feed_forward_length": ff,
        "attention.sliding_window": 7,
        "attention.sliding_window_pattern": [0, 1],
        "conv_group_size": group,
        "conv_kernel_size": taps,
        "selector_rank": rank,
        "selector_top_k": top,
    }
    meta.update({"dflash." + k: v for k, v in config.items()})
    f = {}

    def add(key, *shape):
        f[key] = rng.normal(1 if "norm" in key else 0, 0.18, shape).astype("f")

    add("fc.weight", d, 2 * d)
    add("enc.output_norm.weight", d)
    add("output_norm.weight", d)
    add("selector_hidden.weight", rank, d)
    add("selector_predecessor.weight", vocab, rank)
    add("selector_successor.weight", vocab, rank)
    for i in range(2):
        p = f"blk.{i}."
        for name in ["attn", "ffn"]:
            add(p + name + "_norm.weight", d)
            add(p + name + "_conv_proj.weight", 2 * taps * (d // group), d)
            add(p + name + "_conv_base", 2, taps, d)
        for name, n in [("q", nh), ("k", nk), ("v", nk)]:
            add(p + "attn_" + name + ".weight", dh * n, d)
            if name != "v":
                add(p + "attn_" + name + "_norm.weight", dh)
        add(p + "attn_output.weight", d, nh * dh)
        for name in ["gate", "up"]:
            add(p + "ffn_" + name + ".weight", ff, d)
        add(p + "ffn_down.weight", d, ff)
    companion = root / "dflash.gguf"
    prefix = [17, 2, 4, 5, 31, 2, 4, 9] if prefix is None else prefix
    features = []
    oracle(w, prefix, features=features)
    features = np.stack(features).reshape(len(prefix), 2, d)
    if reverse_taps:
        features = features[:, ::-1, :]
    context = norm(
        features.reshape(len(prefix), 2 * d) @ f["fc.weight"].T,
        f["enc.output_norm.weight"],
    )
    for count, conv_head in [
        (2, True),
        (min(5, block), True),
        (block, False),
        (block, True),
    ]:
        metadata = {
            k: v
            for k, v in meta.items()
            if conv_head or not k.startswith(("dflash.conv_", "dflash.selector_"))
        }
        tensors = {
            k: (v, 0, v.tobytes())
            for k, v in f.items()
            if conv_head or ("_conv_" not in k and not k.startswith("selector_"))
        }
        write(companion, metadata, tensors)
        x = w["token_embd.weight"][[anchor] + [19] * (count - 1)].copy()
        offset = len(prefix)
        for il in range(2):
            p = f"blk.{il}."

            def mm(name, x):
                return x @ f[p + name + ".weight"].T

            def conv(kind, u, coeff, side):
                base = f[p + kind + "_conv_base"][side]
                weights = np.repeat(coeff[:, :, side, :], group, axis=-1) + base
                # The checkpoint stores the side plane outside the tap axis.
                return np.stack(
                    [
                        sum(u[t - j] * weights[t, j] for j in range(min(t + 1, taps)))
                        for t in range(count)
                    ]
                )

            def inner(kind, u, sublayer):
                z = norm(u, f[p + kind + "_norm.weight"])
                if not conv_head:
                    return u + sublayer(z)
                c = (
                    mm(kind + "_conv_proj", z)
                    .reshape(count, 2, taps, -1)
                    .transpose(0, 2, 1, 3)
                )
                return u + conv(kind, sublayer(conv(kind, z, c, 0)), c, 1)

            def attention(z):
                sources = np.concatenate((context, z))

                def rotate(name, u, heads, start):
                    a = norm(
                        mm("attn_" + name, u).reshape(-1, heads, dh),
                        f[p + "attn_" + name + "_norm.weight"],
                    )
                    return np.stack([rope(v, start + i) for i, v in enumerate(a)])

                q = rotate("q", z, nh, offset)
                k = np.repeat(rotate("k", sources, nk, 0), nh // nk, axis=1)
                v = np.repeat(
                    mm("attn_v", sources).reshape(-1, nk, dh), nh // nk, axis=1
                )
                # Only committed prefix K/V cross the binary16 cache boundary.
                k[:offset] = k[:offset].astype(np.float16)
                v[:offset] = v[:offset].astype(np.float16)
                a = np.einsum("thd,shd->ths", q, k) / np.sqrt(dh)
                if il == 1:
                    for i in range(count):
                        a[i, :, : max(0, offset + i - 6)] = -np.inf
                return mm(
                    "attn_output",
                    np.einsum("ths,shd->thd", softmax(a), v).reshape(count, -1),
                )

            x = inner("attn", x, attention)
            x = inner(
                "ffn",
                x,
                lambda z: mm("ffn_down", silu(mm("ffn_gate", z)) * mm("ffn_up", z)),
            )
        hidden = norm(x, f["output_norm.weight"])
        logits = hidden @ w["output.weight"].T
        chosen = [anchor]
        for i in range(1, count):
            candidates = np.argsort(-logits[i], kind="stable")[:top]
            correction = f["selector_successor.weight"][candidates] @ (
                f["selector_predecessor.weight"][chosen[-1]]
                * (f["selector_hidden.weight"] @ hidden[i])
            )
            chosen.append(candidates[np.argmax(logits[i, candidates] + correction)])
        if not conv_head:
            chosen = [anchor, *logits[1:].argmax(axis=-1)]
        path = root / "observed.f32"
        start = time.perf_counter()
        actual = subprocess.check_output(
            [
                exe,
                "--model",
                base[0],
                "--ctx",
                "64",
                "--spec",
                "dflash2" if conv_head else "dflash",
                "--dflash",
                companion,
                "--draft-tokens",
                str(count - 1),
                "--tokens",
                ",".join(map(str, prefix + [anchor])),
                "--dflash-logits",
                path,
            ],
            text=True,
        )
        np.testing.assert_allclose(
            np.fromfile(path, dtype="f").reshape(logits.shape),
            logits,
            atol=0.001,
            rtol=0.001,
        )
        assert list(map(int, actual.split())) == chosen[1:]
        print(
            f"Verified {count} positions, {count-1} selector decisions ({time.perf_counter()-start:.3f}s including process startup)"
        )

    # Exercise the alternate learned candidate head with 28 simultaneous nodes.
    f = {k: v for k, v in f.items() if not k.startswith("selector_")}
    for key in ("dflash.selector_rank", "dflash.selector_top_k"):
        del meta[key]
    heads, mlp, factors = 2, 24, 5
    meta.update(
        {
            "lilicorr.hidden_size": width,
            "lilicorr.num_heads": heads,
            "lilicorr.num_layers": 1,
            "lilicorr.factor_dim": factors,
            "lilicorr.mlp_hidden_size": mlp,
            "lilicorr.candidate_topk": top,
            "lilicorr.vector_eps": 1e-8,
            "lilicorr.logit_scale": 3.0,
        }
    )
    p = "lilicorr."
    nodes = (count - 1) * top
    for name, rows, cols in [
        (p + "token_proj", width, d),
        (p + "pass_hidden_proj", width, d),
        (p + "context_proj", width, d),
        ("blk.3.ffn_up", width, 5),
        ("blk.3.ffn_down", width, width),
        (p + "layers.0.attn.in_proj", 3 * width, width),
        ("blk.2.attn_output", width, width),
        ("blk.2.ffn_up", mlp, width),
        ("blk.2.ffn_down", width, mlp),
        (p + "factor_input_proj", width, 3 * width),
        (p + "out_head", factors, width),
        (p + "in_head", factors, width),
        (p + "anchor_out_head", factors, width),
    ]:
        add(name + ".weight", rows, cols)
        add(name + ".bias", rows)
    add("blk.3.ffn_norm.weight", 5)
    add("blk.3.ffn_norm.bias", 5)
    for key in [
        "blk.2.attn_norm",
        "blk.2.ffn_norm",
        p + "output_norm",
        p + "anchor_norm",
    ]:
        add(key + ".weight", width)
    add(p + "attention_bias.bias", heads, nodes, nodes)
    add(p + "slot_embedding.weight", count - 1, width)
    add(p + "rank_embedding.weight", top, width)

    def linear(key, x):
        return x @ f[key + ".weight"].T + f[key + ".bias"]

    cand = np.argsort(-logits[1:], axis=-1, kind="stable")[:, :top]
    prob = np.take_along_axis(softmax(logits[1:]), cand, axis=-1)
    lp = np.log(prob)
    ranks = np.broadcast_to(np.arange(top), lp.shape)
    ft = np.stack(
        (lp, prob, lp - lp[:, :1], ranks / max(1, top - 1), ranks == 0), axis=-1
    )
    ft = (ft - ft.mean(-1, keepdims=True)) / np.sqrt(ft.var(-1, keepdims=True) + 1e-5)
    ft = ft * f["blk.3.ffn_norm.weight"] + f["blk.3.ffn_norm.bias"]
    state = linear("blk.3.ffn_down", silu(linear("blk.3.ffn_up", ft)))
    state += linear(p + "token_proj", w["token_embd.weight"][cand])
    state += linear(p + "pass_hidden_proj", hidden[1:])[:, None, :]
    state += f[p + "slot_embedding.weight"][:, None, :] + f[p + "rank_embedding.weight"]
    state = state.reshape(nodes, width)
    q, k, v = np.split(
        linear(p + "layers.0.attn.in_proj", norm(state, f["blk.2.attn_norm.weight"])),
        3,
        axis=-1,
    )
    q, k, v = [a.reshape(nodes, heads, -1) for a in (q, k, v)]
    weights = softmax(
        np.einsum("qhd,khd->hqk", q, k) / np.sqrt(width // heads)
        + f[p + "attention_bias.bias"]
    )
    state += linear(
        "blk.2.attn_output", np.einsum("hqk,khd->qhd", weights, v).reshape(nodes, width)
    )
    state += linear(
        "blk.2.ffn_down",
        silu(linear("blk.2.ffn_up", norm(state, f["blk.2.ffn_norm.weight"]))),
    )
    state = norm(state, f[p + "output_norm.weight"])
    anchor_state = norm(
        linear(p + "context_proj", context[-1]), f[p + "anchor_norm.weight"]
    )
    joint = np.concatenate(
        (state, np.broadcast_to(anchor_state, state.shape), state * anchor_state),
        axis=-1,
    )
    z = silu(linear(p + "factor_input_proj", joint))

    def unit(vec):
        return vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1.0e-8)

    out = unit(linear(p + "out_head", z)).reshape(count - 1, top, -1)
    inc = unit(linear(p + "in_head", z)).reshape(count - 1, top, -1)
    prev = unit(linear(p + "anchor_out_head", anchor_state))
    chosen = []
    for t in range(count - 1):
        r = np.argmax(inc[t] @ prev)
        chosen.append(cand[t, r])
        prev = out[t, r]
    write(companion, meta, {k: (v, 0, v.tobytes()) for k, v in f.items()})
    actual = subprocess.check_output(
        [
            exe,
            "--model",
            base[0],
            "--ctx",
            "64",
            "--dflash",
            companion,
            "--draft-tokens",
            str(block - 1),
            "--tokens",
            ",".join(map(str, prefix + [anchor])),
            "--dflash-logits",
            path,
        ],
        text=True,
    )
    np.testing.assert_array_equal(list(map(int, actual.split())), chosen)
    sample_args = [
        exe,
        "--model",
        base[0],
        "--ctx",
        "64",
        "--tokens",
        "1,2,3,4,5,6",
        "--generate",
        "25",
        "--temperature",
        ".75",
        "--top-p",
        ".9",
        "--seed",
        "287",
        "--proposal-head",
        "optimized",
    ]
    reference = subprocess.check_output(sample_args + ["--spec", "none"])
    result = subprocess.check_output(
        sample_args
        + ["--spec", "dflash2", "--dflash", companion, "--draft-tokens", "15"]
    )
    assert result == reference


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(Path(root), sys.argv[1])
