"""Generated GGUF, NumPy, compilation and live HTTP properties."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixture import encode_meta, string, write
from golden_dflash import check as diffusion_oracle


def property_cases(name, trials, check):
    rng = random.Random("q4infer/" + name)
    for trial in range(trials):
        case = [rng.randrange(65536) for _ in range(12)]
        try:
            check(case)
        except Exception as original:
            for i in range(len(case)):
                for v in sorted({0, 1, case[i] // 2}):
                    if v >= case[i]:
                        continue
                    smaller = case.copy()
                    smaller[i] = v
                    try:
                        check(smaller)
                    except type(original):
                        case = smaller
                        break
            print(f"{name} trial {trial} shrunk inputs {case}", file=sys.stderr)
            check(case)
            raise
    print(f"{name} passed {trials} generated cases", flush=True)


def check_ledger():
    rows = re.findall(
        r"^\| BUG-(\d+) \|.*?\| `([a-z_0-9]+)` \|$",
        (ROOT / "docs/BUG_PROPERTY_LEDGER.md").read_text(),
        re.M,
    )
    assert rows and [int(n) for n, _ in rows] == list(
        range(1, len(rows) + 1)
    ), "missing or duplicate BUG ID"
    names = [name for _, name in rows]
    assert len(set(names)) == len(names), "two bugs map to the same property"
    sources = [*Path(__file__).parent.glob("*.cpp"), Path(__file__)]
    registered = re.findall(
        r'(?:prop::run|property_cases)\(\s*"([a-z_0-9]+)"',
        "\n".join(s.read_text() for s in sources),
    )
    assert all(registered.count(name) == 1 for name in names), set(names) - set(
        registered
    )
    print(f"Verified {len(rows)} ledger mappings", flush=True)


def checked(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr}")
    return result.stdout


def container_properties(exe, fixture, root):
    def shards(c):
        align = 1 << (c[0] % 10)
        rng = random.Random(c[1])
        parts = [
            [
                (f"t{i}_{rng.randrange(1000000)}", rng.randrange(-400, 400))
                for i in range(1 + count % 5)
            ]
            for count in c[2:4]
        ]
        count = sum(map(len, parts))
        defect = c[4] % 5
        if defect == 1:
            parts[1][0] = parts[0][0]
        for i, tensors in enumerate(parts):
            meta = {
                "general.alignment": align,
                "split.no": i + (i == 1 and defect == 2),
                "split.count": 2,
                "split.tensors.count": count + (defect == 3),
            }
            buf = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
            for key, value in meta.items():
                tag, data = encode_meta(value)
                buf += string(key) + struct.pack("<I", tag) + data
            data = bytearray()
            for name, value in tensors:
                data.extend(bytes(-len(data) % align))
                buf += string(name) + struct.pack("<IQIQ", 1, 1, 26, len(data))
                data.extend(struct.pack("<i", value))
            file = root / f"property-0000{i+1}-of-00002.gguf"
            file.write_bytes(
                buf
                + bytes(-len(buf) % align)
                + (data[:-1] if defect == 4 and i else data)
            )
        result = subprocess.run([exe, "--gguf", file], capture_output=True, text=True)
        if defect:
            assert result.returncode == 1 and any(
                s in result.stderr
                for s in (
                    "duplicate tensor",
                    "shard metadata mismatch",
                    "missing split tensors",
                    "invalid tensor range",
                )
            ), result
        else:
            assert json.loads(result.stdout) == dict(parts[0] + parts[1])

    property_cases("split_tensor_directory", 48, shards)


def model_properties(exe, fixture, root):
    def flash(c):
        prefix = [c[i] % 120 for i in range(2, 2 + c[1] % 8 + 1)]
        with contextlib.redirect_stdout(io.StringIO()):
            diffusion_oracle(
                root,
                exe,
                seed=c[0],
                prefix=prefix,
                anchor=c[11] % 120,
                top=1 + c[2] % 7,
                width=2 * (3 + c[3] % 10),
                taps=1 + c[4] % 4,
                block=8 + c[5] % 9,
                reverse_taps=bool(c[6] % 2),
            )

    property_cases("diffusion_conditioning", 5, flash)

    def wrap(c):
        prefix = [c[i % len(c)] % 120 for i in range(40 + c[0] % 8)]
        with contextlib.redirect_stdout(io.StringIO()):
            diffusion_oracle(root, exe, seed=c[1], prefix=prefix, anchor=c[2] % 120)

    property_cases("flash_window_wrap", 4, wrap)

    def geometry(c):
        # Use a metadata-only companion for the admission check. Validated candidates
        # proceed to the tensor lookup; invalid candidates must fail at admission.
        k = 8 + c[0] % 25
        meta = {"general.architecture": "dflash", "tokenizer.ggml.mask_token_id": 0}
        meta.update(
            {
                "dflash." + key: value
                for key, value in {
                    "block_size": 8,
                    "attention.head_count": 4,
                    "attention.head_count_kv": 2,
                    "attention.key_length": 8,
                    "feed_forward_length": 32,
                    "rope.dimension_count": 4,
                    "rope.freq_base": 10000.0,
                    "attention.layer_norm_rms_epsilon": 1e-6,
                    "block_count": 1,
                    "embedding_length": 64,
                    "target_layers": [0],
                }.items()
            }
        )
        meta.update(
            {
                "lilicorr." + key: value
                for key, value in {
                    "hidden_size": 16,
                    "candidate_topk": k,
                    "num_heads": 2,
                    "num_layers": 1,
                    "mlp_hidden_size": 24,
                    "factor_dim": 4,
                    "logit_scale": 3.0,
                    "vector_eps": 1e-8,
                }.items()
            }
        )
        bad = root / "candidate.gguf"
        write(bad, meta, {})
        result = subprocess.run(
            [exe, "--model", fixture, "--ctx", "32", "--dflash", bad],
            capture_output=True,
            text=True,
        )
        assert (
            result.returncode and "invalid LiLiCorr geometry" in result.stderr
        ), result

    property_cases("lilicorr_candidate_geometry", 12, geometry)


def build_properties(cxx, nvcc):
    headers = [
        "gguf.h",
        "unpack.cuh",
        "gpu.h",
        "model.h",
        "stream_parser.h",
        "speculate.h",
        "runtime.h",
        "chat.h",
        "tokenizer.h",
    ]

    def compile_case(c):
        order = random.Random(c[0]).sample(headers, len(headers))
        # Vary which header stands alone and also vary the complete include order.
        selected = order if c[1] % 2 else order[:1]
        text = "".join(f'#include "{h}"\n' for h in selected)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "headers.cpp"
            path.write_text(text)
            cuda = Path(nvcc).resolve().parents[1]
            checked(
                [
                    cxx,
                    "-std=c++20",
                    "-fsyntax-only",
                    "-I" + str(ROOT / "src"),
                    "-I" + str(cuda / "include"),
                    path,
                ]
            )
            if "unpack.cuh" in selected:
                path = path.with_suffix(".cu")
                path.write_text(
                    '#include "unpack.cuh"\n__global__ void decode_half(float *out) { *out=q4::half_value(0x3c00); }'
                )
                checked(
                    [
                        nvcc,
                        "-std=c++20",
                        "-allow-unsupported-compiler",
                        "-arch=sm_120a",
                        "-I" + str(ROOT / "src"),
                        "-c",
                        path,
                        "-o",
                        str(path) + ".o",
                    ]
                )

    property_cases("header_order_build", 10, compile_case)


def protocol(base):
    # The production server is launched on an ephemeral port by the existing harness.
    def events(body, c):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "x-session-id": f"p3-{c[0]}"},
        )
        with urllib.request.urlopen(req, timeout=10) as reply:
            frames = [
                line.decode().strip()[6:]
                for line in reply
                if line.startswith(b"data: ")
            ]
        assert frames.pop() == "[DONE]"
        rows = [json.loads(row) for row in frames]
        assert rows[-1]["choices"][0]["finish_reason"] in (
            "length",
            "stop",
            "tool_calls",
        )
        assert all(row["choices"][0]["finish_reason"] is None for row in rows[:-1])
        return rows

    def wire(c):
        req = {
            "messages": [{"role": "user", "content": "Read file a. " + str(c[2])}],
            "stream": True,
            "temperature": 0,
            "max_tokens": 1 + c[1] % 7,
        }
        assert events(req, c)[-1]["choices"][0]["finish_reason"] == "length"
        req.update(max_tokens=30, temperature=0.1 + c[3] % 10 / 10, top_k=1)
        rows = events(req, c)
        assert rows[-1]["choices"][0]["finish_reason"] == "tool_calls"
        calls = [
            x for row in rows for x in row["choices"][0]["delta"].get("tool_calls", [])
        ]
        assert calls[0]["function"]["name"] == "read"
        assert json.loads("".join(x["function"]["arguments"] for x in calls)) == {
            "path": "a"
        }
        usage = rows[-1]["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]

        stats = rows[-1]["q4infer_stats"]
        assert stats["context_used"] == usage["total_tokens"]
        assert stats["cached_tokens"] == usage["prompt_tokens"]
        assert stats["decode_ms"] > 0 and stats["tok_per_sec"] > 0

    property_cases("sse_request_variants", 24, wire)

    def post(path, body=None, headers=None):
        request = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else b"",
                                         {"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(request, timeout=15) as reply:
            return json.load(reply)

    def sources_and_branches(c):
        parent, child = f"parent-{c[0]}", f"child-{c[0]}"
        clear = "/v1/sessions/clear"
        chat = "/v1/chat/completions"
        key = {"x-session-id": parent, "x-session-affinity": str(c[1])}
        body = {"messages": [{"role": "user", "content": "Read file a. " + str(c[2])}],
                "temperature": 0, "max_tokens": 2 + c[3] % 24, "prompt_cache_key": str(c[4])}
        original = post(chat, body, key)
        n = original["usage"]["prompt_tokens"]
        hints = ['"path":"a"', "wrong/file.py" * (1 + c[5] % 15), "tool_call"]
        branch = {"x-session-id": child}
        body.update(speculate_sources=hints, prompt_cache_key=str(c[6]))
        if c[7] % 2:
            branch["x-branch-from"] = parent
        else:
            body["branch_from"] = parent
        fork = post(chat, body, branch)
        stats = fork["q4infer_stats"]
        assert fork["usage"]["prompt_tokens"] == n == stats["cached_tokens"]
        def visible(reply):
            message = reply["choices"][0]["message"]
            for call in message.get("tool_calls", []):
                assert call.pop("id").startswith(reply["id"])
            return message
        assert visible(fork) == visible(original)
        assert stats["context_used"] == fork["usage"]["total_tokens"] <= stats["context_capacity"] == 2048
        assert 0 <= stats["accepted"] <= stats["verified"] and stats["suffix_drafts"] >= 0
        assert stats["prefill_ms"] >= 0 and stats["tok_per_sec"] > 0
        assert post(clear, {"session_id": parent}) == {"cleared": 1}
        branch.pop("x-branch-from", None)
        body.pop("branch_from", None)
        assert post(chat, body, branch)["q4infer_stats"]["cached_tokens"] == n
        assert post(clear)["cleared"] >= 1
        assert post(chat, body, branch)["q4infer_stats"]["cached_tokens"] == 0

    property_cases("sources_and_branches", 8, sources_and_branches)
    adapter = os.environ.get("Q4INFER_PI_ADAPTER")
    if adapter:

        def pi(c):
            # Extra declared tools and a varying transcript must survive Pi's own normalization.
            checked(
                [
                    "node",
                    ROOT / "tests/pi_client.mjs",
                    adapter,
                    base + "/v1",
                    "fixture",
                    str(c[0]),
                    str(c[1] % 4),
                ]
            )

        property_cases("pi_normalized_tools", 6, pi)

        def schema_capacity(c):
            # Three extra declarations with the byte-level tokenizer cross 1,024 input tokens.
            checked(
                [
                    "node",
                    ROOT / "tests/pi_client.mjs",
                    adapter,
                    base + "/v1",
                    "fixture",
                    str(c[0]),
                    "3",
                ]
            )

        property_cases("pi_schema_capacity", 3, schema_capacity)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].startswith("http://"):
        protocol(sys.argv[1])
    else:
        parser = argparse.ArgumentParser()
        for key in ("exe", "fixture", "properties", "cxx", "nvcc"):
            parser.add_argument("--" + key, required=True)
        a = parser.parse_args()
        check_ledger()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            container_properties(a.properties, a.fixture, root)
            model_properties(a.exe, a.fixture, root)
        build_properties(a.cxx, a.nvcc)
