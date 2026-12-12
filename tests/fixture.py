"""Write tiny GGUF v3 shards using only the public container and block layouts."""

import struct
from pathlib import Path
import numpy as np


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def encode_meta(v):
    if isinstance(v, str):
        return 8, string(v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, list):
        t = 8 if not v else encode_meta(v[0])[0]
        return 9, struct.pack("<IQ", t, len(v)) + b"".join(encode_meta(x)[1] for x in v)
    return 10, struct.pack("<Q", v)


def write(path, metadata, tensors):
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        t, b = encode_meta(val)
        hdr += string(key) + struct.pack("<I", t) + b
    data = bytearray()
    for key, (array, t, b) in tensors.items():
        data.extend(bytes(-len(data) % 32))
        hdr += (
            string(key)
            + struct.pack("<I", array.ndim)
            + struct.pack("<" + "Q" * array.ndim, *reversed(array.shape))
            + struct.pack("<IQ", t, len(data))
        )
        data.extend(b)
    path.write_bytes(hdr + bytes(-len(hdr) % 32) + data)


def fixture(folder, separate=False, protocol=False, top=2):
    rng = np.random.default_rng(702)
    w = {}
    tensors = {}
    g = {}

    def add(key, shape, typ=1, norm=False):
        x = rng.normal(1 if norm else 0, 0.12 if norm else 0.18, shape).astype(
            np.float32
        )
        if protocol:
            x.fill(1 if norm else 0)
        put(key, x, typ)

    def put(key, x, t):
        if t == 1:
            f = x.astype("<f2")
            b = f.tobytes()
            x = f.astype("f")
        elif t == 0:
            b = x.astype("<f4").tobytes()
        elif t == 3:
            blocks = x.reshape(-1, 32)
            lo = blocks.min(1).astype("<f2")
            scale = np.maximum((blocks.max(1) - lo) / 15, 0.001).astype("<f2")
            q = np.clip(np.rint((blocks - lo[:, None]) / scale[:, None]), 0, 15).astype(
                "B"
            )
            b = b"".join(
                scale[i].tobytes()
                + lo[i].tobytes()
                + (v[:16] | (v[16:] << 4)).tobytes()
                for i, v in enumerate(q)
            )
            x = (q.astype("f") * scale[:, None] + lo[:, None]).reshape(x.shape)
        elif t == 8:
            blocks = x.reshape(-1, 32)
            scale = np.maximum(np.max(abs(blocks), 1) / 127, 0.0001).astype("<f2")
            q = np.clip(np.rint(blocks / scale[:, None]), -127, 127).astype("b")
            b = b"".join(d.tobytes() + v.tobytes() for d, v in zip(scale, q))
            x = (q.astype("f") * scale[:, None]).reshape(x.shape)
        w[key] = x.astype(np.float64)
        tensors[key] = (x, t, b)

    def pair(p, merged, a, b, x, y, width, experts=None):
        prefix = () if experts is None else (experts,)
        add(p + a + ".weight", prefix + (x, width))
        add(p + b + ".weight", prefix + (y, width))
        if not separate:
            m = np.concatenate([w[p + a + ".weight"], w[p + b + ".weight"]], axis=-2)
            del tensors[p + a + ".weight"], tensors[p + b + ".weight"]
            put(p + merged + ".weight", m, 1)

    d, h, rank = 64, 4, 8
    g.update({"general.architecture": "qwen4exp", "qwen4exp." + "block_count": 3})
    params = {
        "context_length": 8192,
        "embedding_length": d,
        "hyper_connection.count": h,
        "hyper_connection.low_rank": rank,
        "expert_count": 6,
        "expert_used_count": 2,
        "expert_feed_forward_length": 32,
        "expert_shared_feed_forward_length": 32,
        "ssm.state_size": 4,
        "ssm.group_count": 2,
        "ssm.time_step_rank": 4,
        "ssm.conv_kernel": 3,
        "ssm.inner_size": 16,
        "nextn_predict_layers": 1,
        "attention.key_length": 8,
        "attention.value_length": 8,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.indexer.key_length": 8,
        "attention.indexer.head_count": 2,
        "attention.indexer.top_k": top,
        "rope.dimension_count": 4,
        "rope.dimension_sections": [1, 1, 0, 0],
        "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1.0e-6,
        "attention.compress_ratios": [0, 2, 2],
        "attention.recurrent_layers": [1, 0, 0],
        "ple.layers": [0],
        "ple.conv_kernel": 3,
        "ple.ngram_size": 3,
        "ple.heads_per_ngram": 1,
        "ple.eos_token_id": 9,
        "ple.layer_multipliers": [0x9E3779B185EBCA87, 97, 0xF123456789ABCDEF],
        "ple.head_offsets": [0, 31],
        "ple.head_vocab_sizes": [31, 29],
        "embedding_length_per_layer_input": 32,
    }
    g.update({"qwen4exp." + k: v for k, v in params.items()})
    alphabet = [
        chr(i) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else None
        for i in range(256)
    ]
    nextcode = 256
    for i, c in enumerate(alphabet):
        if c is None:
            alphabet[i] = chr(nextcode)
            nextcode += 1
    tags = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "plan",
        "ok",
        '{"name":"read","arguments":',
        '{"path":',
        '"a"}',
        "}</tool_call>",
    ]
    vocab = alphabet + tags
    g.update(
        {
            "tokenizer.ggml.eos_token_id": 257,
            "tokenizer.ggml.tokens": vocab,
            "tokenizer.ggml.merges": [],
            "tokenizer.ggml.token_type": [1] * 256 + [3] * len(tags),
        }
    )
    add("token_embd.weight", (len(vocab), d), 8)
    add("output.weight", (len(vocab), d), 8)

    def hc(p, head):
        add(p + "norm.weight", (h, d), 0, True)
        add(p + "up.weight", (h * d, rank))
        if head:
            add(p + "down.weight", (rank, h * d))
        else:
            pair(p, "down_inject", "down", "inject", rank, h, h * d)

    hc("output_hc_", True)
    add("per_layer_token_embd.weight", (61, 32), 3)
    for i in range(3):
        p = f"blk.{i}."
        hc(p + "hc_attn_", False)
        hc(p + "hc_ffn_", False)
        for k, shape in {
            "ffn_gate_inp": (6, d),
            "ffn_down_exps": (6, d, 32),
            "ffn_gate_inp_shexp": (d,),
            "ffn_gate_shexp": (32, d),
            "ffn_up_shexp": (32, d),
            "ffn_down_shexp": (d, 32),
        }.items():
            add(p + k + ".weight", shape)
        pair(p, "ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", 32, 32, d, 6)
        if i == 0:
            pair(p, "attn_qkv_gate", "attn_qkv", "attn_gate", 32, 16, d)
            pair(p, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", 4, 4, d)
            add(p + "ssm_conv1d.weight", (32, 3))
            add(p + "ssm_dt.bias", (4,), 0)
            put(p + "ssm_a", -np.ones(4), 0)
            add(p + "ssm_norm.weight", (4,), 0, True)
            add(p + "ssm_out.weight", (d, 16))
            add(p + "ple_key.weight", (h * d, d))
            add(p + "ple_value.weight", (d, d))
            add(p + "ple_conv1d.weight", (h * d, 3))
            for k in ("key", "conv", "query"):
                add(p + "ple_norm_" + k + ".weight", (h, d), 0, True)
        else:
            for k, n in [
                ("attn_q", 64),
                ("attn_k", 16),
                ("attn_v", 16),
                ("indexer.k_proj", 8),
                ("indexer.q_proj", 16),
            ]:
                add(p + k + ".weight", (n, d))
            for k in ("attn_q_norm", "attn_k_norm", "indexer.k_norm", "indexer.q_norm"):
                add(p + k + ".weight", (8,), 0, True)
            add(p + "attn_output.weight", (d, 32))
    p = "blk.2.nextn."
    hc(p + "hc_head_", True)
    add(p + "hnorm.weight", (h, d), 0, True)
    add(p + "enorm.weight", (d,), 0, True)
    add(p + "eh_proj.weight", (d, d * 2))
    if protocol:
        path = [258, 261, 259, 262, 260, 263, 264, 265, 266, 257]
        emb = np.zeros((len(vocab), d))
        out = emb.copy()
        for j, (a, b) in enumerate(zip(path, path[1:])):
            emb[a, j] = 1
            out[b, j] = 1
        put("token_embd.weight", emb, 8)
        put("output.weight", out, 8)
    ple = tensors.pop("per_layer_token_embd.weight")
    count = len(tensors) + 1
    names = [folder / f"mini-{i:05d}-of-00002.gguf" for i in [1, 2]]
    split = {"split.count": 2, "split.tensors.count": count}
    write(names[0], g | split | {"split.no": 0}, tensors)
    write(names[1], split | {"split.no": 1}, {"per_layer_token_embd.weight": ple})
    tensors.clear()
    add("output.weight.lora_a", (4, d))
    add("output.weight.lora_b", (len(vocab), 4))
    adapter = folder / "repair.gguf"
    write(adapter, {"adapter.lora.alpha": 2.0}, tensors)
    return w, names, adapter
