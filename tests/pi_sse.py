"""Exercise the socket server with a deterministic transition encoded in real GGUF weights."""

import os, json, subprocess, sys
from urllib.request import urlopen, Request
from pathlib import Path


def main():
    base = sys.argv[1]
    with urlopen(base + "/health", timeout=3) as r:
        assert json.load(r)["status"] == "ok"
    with urlopen(base + "/v1/models", timeout=5) as r:
        model = json.load(r)["data"][0]["id"]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Read file a."}],
        "stream": True,
        "temperature": 0,
        "max_tokens": 20,
        "prompt_cache_key": "p",
    }

    def request(session="test", affinity="local"):
        return urlopen(
            Request(
                base + "/v1/chat/completions",
                json.dumps(body).encode(),
                {
                    "Content-Type": "application/json",
                    "x-session-id": session,
                    "x-session-affinity": affinity,
                },
            ),
            timeout=30,
        )

    def chunks(**kwargs):
        with request(**kwargs) as r:
            assert r.headers["Content-Type"] == "text/event-stream"
            rows = [x.decode().strip()[6:] for x in r if x.startswith(b"data: ")]
        assert rows.pop() == "[DONE]"
        return [json.loads(x) for x in rows]

    data = chunks()
    assert len({x["id"] for x in data}) == 1
    choices = [x["choices"][0] for x in data]
    assert choices[-1]["finish_reason"] == "tool_calls"
    deltas = [x["delta"] for x in choices]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "plan"
    assert "".join(d.get("content", "") for d in deltas) == "ok"
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert calls[0]["function"]["name"] == "read" and calls[0]["id"]
    parts = [c["function"]["arguments"] for c in calls if c["function"]["arguments"]]
    assert (
        len(parts) >= 2
        and json.loads("".join(parts)) == {"path": "a"}
        and all(c["index"] == 0 for c in calls)
    )
    usage = data[-1]["usage"]
    assert (
        usage["prompt_tokens_details"]["cached_tokens"] == 0
        and usage["completion_tokens"] == 9
    )

    def cached(**kwargs):
        return chunks(**kwargs)[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]

    assert cached() == usage["prompt_tokens"]
    assert cached(session="second") == 0 and cached(affinity="other") == 0
    body["prompt_cache_key"] = "q"
    assert cached() == 0
    body["max_tokens"] = 1
    assert chunks()[-1]["choices"][0]["finish_reason"] == "length"
    body.update(stream=False, max_tokens=20)
    with request() as r:
        v = json.load(r)
        assert (
            v["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read"
            and v["choices"][0]["finish_reason"] == "tool_calls"
        )
    body["stop"] = "lan"
    with request() as r:
        v = json.load(r)
        assert (
            v["choices"][0]["message"]["reasoning_content"] == "p"
            and v["choices"][0]["finish_reason"] == "stop"
        )
    # Reuse the same prefix while changing sampling policy. Top-1 must
    # reproduce the greedy tool arguments through the compact GPU sampler.
    del body["stop"]
    body.update(temperature=0.7, top_k=1, top_p=0.9)
    with request() as r:
        sampled = json.load(r)
    assert json.loads(
        sampled["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    ) == {"path": "a"}
    body.update(
        stream=True,
        reasoning_effort="off",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "read"}},
        max_tokens=1 + len('\n{"name": "read", "arguments": {"path": "'),
    )
    fixed = chunks()
    assert fixed[-1]["choices"][0]["finish_reason"] == "length"
    emitted = [
        c for event in fixed for c in event["choices"][0]["delta"].get("tool_calls", [])
    ]
    assert emitted[0]["function"]["name"] == "read"
    assert "".join(c["function"]["arguments"] for c in emitted) == '{"path": "'
    if adapter := os.environ.get("Q4INFER_PI_ADAPTER"):
        subprocess.run(
            [
                "node",
                str(Path(__file__).with_name("pi_client.mjs")),
                adapter,
                base + "/v1",
                "fixture",
            ],
            check=True,
            timeout=30,
        )


if __name__ == "__main__":
    main()
