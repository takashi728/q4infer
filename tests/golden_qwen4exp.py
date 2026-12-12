"""Independent token-at-a-time NumPy oracle, using dense math and unbounded histories."""

from pathlib import Path
import subprocess, sys, tempfile
import numpy as np
from fixture import fixture


def sig(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sig(x)


def norm(x, g):
    return x * g / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1.0e-6)


def rope(x, t):
    a = x.copy()
    z = (a[..., :2] + 1j * a[..., 2:4]) * np.exp(1j * t * np.array([1.0, 0.01]))
    a[..., :2] = z.real
    a[..., 2:4] = z.imag
    return a


def softmax(a):
    e = np.exp(a - np.max(a, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def oracle(w, tokens, adapter=True, chain_from=None, top=2, features=None):
    out, draft = [], []
    hist = {}
    S = np.zeros((4, 4, 4))
    previous = np.zeros((4, 64))

    def conv(name, x, dilation):
        history = hist.setdefault(name, [])
        history.append(x.copy())
        kernel = w[name].T
        result = sum(
            kernel[-1 - lag] * history[-1 - lag * dilation]
            for lag in range(len(kernel))
            if lag * dilation < len(history)
        )
        return silu(result)

    def hc(p, wide, head=False):
        xn = norm(wide, w[p + "norm.weight"]).ravel()
        gate = sig(w[p + "up.weight"] @ silu(w[p + "down.weight"] @ xn / 4))
        return (gate * xn).reshape(4, 64).mean(axis=0), (
            None if head else 2 * sig(w[p + "inject.weight"] @ xn / 4)[:, None]
        )

    def block(i, wide, t):
        p = f"blk.{i}."

        def weight(n):
            return w[p + n + ".weight"]

        def mm(n, x):
            return weight(n) @ x

        if i == 0:
            ctx = [tokens[t]]
            cut = False
            for lag in (1, 2):
                v = tokens[t - lag] if t >= lag else 9
                cut |= v == 9
                ctx.append(9 if cut else v)
            m = [0x9E3779B185EBCA87, 97, 0xF123456789ABCDEF]
            mask = 2**64 - 1
            v = (ctx[0] * m[0] ^ ctx[1] * m[1]) & mask
            e = w["per_layer_token_embd.weight"][
                [v % 31, 31 + ((v ^ ctx[2] * m[2]) & mask) % 29]
            ].flatten()
            key = norm(mm("ple_key", e).reshape(4, 64), weight("ple_norm_key"))
            dot = np.sum(key * norm(wide, weight("ple_norm_query")), axis=1) / 8
            value = (
                mm("ple_value", e)
                * sig(np.sign(dot) * np.sqrt(np.maximum(abs(dot), 1.0e-6)))[:, None]
            )
            wide = (
                wide
                + value
                + conv(
                    p + "ple_conv1d.weight",
                    norm(value, weight("ple_norm_conv")).flatten(),
                    3,
                ).reshape(4, 64)
            )
        x, inject = hc(p + "hc_attn_", wide)
        if i == 0:
            q, k, v = np.split(
                conv(p + "ssm_conv1d.weight", mm("attn_qkv", x), 1), [8, 16]
            )

            def l2(a):
                a = a.reshape(2, 4)
                return np.tile(
                    a / np.sqrt(np.sum(a * a, axis=1, keepdims=True) + 1.0e-6), (2, 1)
                )

            q, k = l2(q), l2(k)
            v = v.reshape(4, 4)
            decay = np.exp(
                w[p + "ssm_a"]
                * np.logaddexp(0, mm("ssm_alpha", x) + w[p + "ssm_dt.bias"])
            )
            S[:] *= decay[:, None, None]
            err = v - np.einsum("hij,hj->hi", S, k)
            S[:] += np.einsum("hi,hj,h->hij", err, k, sig(mm("ssm_beta", x)))
            z = np.einsum("hij,hj->hi", S, q) / 2
            y = mm(
                "ssm_out",
                norm(z, weight("ssm_norm")).flatten() * sig(mm("attn_gate", x)),
            )
        else:
            q, gate = np.split(mm("attn_q", x).reshape(4, 16), 2, axis=1)
            q = rope(norm(q, weight("attn_q_norm")), t)
            key = rope(norm(mm("attn_k", x).reshape(2, 8), weight("attn_k_norm")), t)
            keys = hist.setdefault(p + "keys", [])
            values = hist.setdefault(p + "values", [])
            raw = hist.setdefault(p + "raw", [])

            def kv8(a):
                scale = np.abs(a).max(1, keepdims=True) / 127
                return np.rint(a / np.where(scale == 0, 1, scale)) * scale

            keys.append(kv8(key))
            values.append(kv8(mm("attn_v", x).reshape(2, 8)))
            raw.append(mm("indexer.k_proj", x))
            iq = rope(
                norm(mm("indexer.q_proj", x).reshape(2, 8), weight("indexer.q_norm")), t
            )
            scores = []
            for first in range(0, t, 2):
                pool = rope(
                    norm(
                        np.mean(raw[first : first + 2], axis=0),
                        weight("indexer.k_norm"),
                    ),
                    first,
                )
                pooled = pool.astype(np.float16).astype(np.float32)
                scores.append(np.maximum(iq @ pooled, 0).sum() / np.sqrt(8))
            chosen = [
                2 * int(b) + j
                for b in sorted(
                    np.argsort(-np.asarray(scores), kind="stable")[: top // 2]
                )
                for j in range(2)
            ]
            if t % 2 == 0:
                chosen.append(t)
            key = np.array(keys)[chosen].repeat(2, axis=1)
            value = np.array(values)[chosen].repeat(2, axis=1)
            prob = softmax(np.einsum("hd,shd->hs", q, key) / np.sqrt(8))
            z = np.einsum("hs,shd->hd", prob, value)
            y = mm("attn_output", (z * sig(gate)).flatten())
        wide = wide + y * inject
        x, inject = hc(p + "hc_ffn_", wide)
        scores = mm("ffn_gate_inp", x)
        ids = np.argsort(-scores, kind="stable")[:2]
        z = 0.0
        for j, prob in zip(ids, softmax(scores[ids])):
            z += prob * (
                weight("ffn_down_exps")[j]
                @ (
                    silu(weight("ffn_gate_exps")[j] @ x)
                    * (weight("ffn_up_exps")[j] @ x)
                )
            )
        z += sig(mm("ffn_gate_inp_shexp", x)) * mm(
            "ffn_down_shexp", silu(mm("ffn_gate_shexp", x)) * mm("ffn_up_shexp", x)
        )
        return wide + z * inject

    def logits(p, wide):
        x, _ = hc(p, wide, True)
        y = w["output.weight"] @ x
        return (
            y + 0.5 * (w["output.weight.lora_b"] @ (w["output.weight.lora_a"] @ x))
            if adapter
            else y
        )

    for t, token in enumerate(tokens):
        e = w["token_embd.weight"][token]
        first = block(0, np.tile(e, (4, 1)), t)
        if features is not None:
            features.append(np.concatenate((e, first.mean(axis=0))))
        wide = block(1, first, t)
        out.append(logits("output_hc_", wide))
        p = "blk.2.nextn."
        e = norm(e, w[p + "enorm.weight"])
        hn = norm(previous, w[p + "hnorm.weight"])
        x = np.concatenate((np.tile(e, (4, 1)), hn), axis=1) @ w[p + "eh_proj.weight"].T
        draft_wide = block(2, x, t)
        draft.append(logits(p + "hc_head_", draft_wide))
        previous = draft_wide if chain_from is not None and t >= chain_from else wide
    return np.array(out), np.array(draft)


def main():
    ids = [3, 8, 9, 17, 35, 9, 1, 2, 4, 11, 17, 2, 5, 7, 19, 23, 5, 3]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for separate in [False, True]:
            w, paths, adapter = fixture(root, separate)
            for repair in [False, True]:
                golden = oracle(w, ids, repair)
                baseline = None
                for chunk in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16]:
                    args = [
                        sys.argv[1],
                        "--model",
                        str(paths[separate]),
                        "--tokens",
                        ",".join(map(str, ids)),
                        "--ctx",
                        "128",
                        "--chunk",
                        str(chunk),
                        "--logits",
                        str(root / "out"),
                        "--mtp-logits",
                        str(root / "draft"),
                    ]
                    if repair:
                        args += ["--lora", str(adapter)]
                    subprocess.run(args, check=True)
                    data = [
                        np.fromfile(root / k, "<f4").reshape(len(ids), -1)
                        for k in ["out", "draft"]
                    ]
                    for observed, reference in zip(data, golden):
                        np.testing.assert_allclose(
                            observed, reference, atol=0.0008, rtol=0.0008
                        )
                    if baseline is not None:
                        for a, b in zip(data, baseline):
                            np.testing.assert_array_equal(a, b)
                    baseline = data
            # Compare greedy decoding and verify rejection/rollback against fresh
            # independent target forwards, including a prompt with repeated n-grams.
            prompt = [1, 2, 3, 4, 1, 2]
            trace = prompt.copy()
            for _ in range(12):
                trace.append(int(oracle(w, trace)[0][-1].argmax()))
            for k in [0, 1, 2, 3, 4, 5, 6]:
                run = subprocess.check_output(
                    [
                        sys.argv[1],
                        "--model",
                        str(paths[0]),
                        "--lora",
                        str(adapter),
                        "--ctx",
                        "64",
                        "--tokens",
                        ",".join(map(str, prompt)),
                        "--generate",
                        "12",
                        "--drafts",
                        str(k),
                    ],
                    text=True,
                )
                assert list(map(int, run.strip().split(","))) == trace[len(prompt) :]
        # For point proposals the verifier consumes exactly one target draw for
        # each committed position, including the correction after a rejection.
        args = [
            sys.argv[1],
            "--model",
            str(paths[0]),
            "--lora",
            str(adapter),
            "--ctx",
            "128",
            "--tokens",
            "3,8,9,17,35,9",
            "--generate",
            "36",
            "--temperature",
            ".8",
            "--top-p",
            ".92",
            "--top-k",
            "5",
            "--seed",
            "722",
            "--proposal-head",
            "optimized",
        ]
        expected = subprocess.check_output(args + ["--spec", "none"])
        for mode in ["mtp", "hybrid"]:
            assert (
                subprocess.check_output(args + ["--spec", mode, "--draft-tokens", "15"])
                == expected
            )
        # Cross the attention tile boundary and force eviction of completed pools.
        w, shards, adapter = fixture(root, top=68)
        seq = list(range(81))
        expected = oracle(w, seq, top=68)[0]
        subprocess.run(
            [
                sys.argv[1],
                "--model",
                str(shards[0]),
                "--lora",
                str(adapter),
                "--ctx",
                "96",
                "--tokens",
                ",".join(map(str, seq)),
                "--logits",
                str(root / "wide"),
            ],
            check=True,
        )
        np.testing.assert_allclose(
            np.fromfile(root / "wide", "<f4").reshape(expected.shape),
            expected,
            atol=0.001,
            rtol=0.001,
        )
        # Reject an incomplete mapped shard before handing a tensor to CUDA.
        shards[1].write_bytes(shards[1].read_bytes()[:-1])
        invalid = subprocess.run(
            [sys.argv[1], "--model", str(shards[0]), "--ctx", "64"],
            capture_output=True,
            timeout=5,
        )
        assert invalid.returncode and b"invalid tensor range" in invalid.stderr


def prepare(root):
    root.mkdir(exist_ok=True)
    protocol = root / "protocol"
    protocol.mkdir(exist_ok=True)
    fixture(protocol, protocol=True)
    w, _, _ = fixture(root)
    seq = [42, 1, 9, 4, 19, 4, 7, 11, 13, 5]
    trunk, draft = oracle(w, seq, chain_from=6)
    trunk.astype("<f4").tofile(root / "trunk.f32")
    draft.astype("<f4").tofile(root / "chain.f32")


if __name__ == "__main__":
    if sys.argv[1] == "--prepare":
        prepare(Path(sys.argv[2]))
    else:
        main()
