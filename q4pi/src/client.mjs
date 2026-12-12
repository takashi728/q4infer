export class Client {
  constructor(base = "http://127.0.0.1:8080/v1") {
    this.base = base.replace(/\/$/, "");
  }
  async clear(session_id) {
    const r = await fetch(this.base + "/sessions/clear", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ session_id }),
    });
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  }
  async complete({
    messages,
    tools,
    session,
    parent,
    key,
    sources = [],
    effort = "low",
    maxTokens = 1536,
    onDelta = () => {},
    signal,
  }) {
    const headers = { "content-type": "application/json", "x-session-id": session };
    if (parent) headers["x-branch-from"] = parent;
    const r = await fetch(this.base + "/chat/completions", {
      method: "POST",
      headers,
      signal,
      body: JSON.stringify({
        model: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        messages,
        tools,
        stream: true,
        stream_options: { include_usage: true },
        temperature: 0,
        reasoning_effort: effort,
        prompt_cache_key: key,
        speculate_sources: sources,
        max_tokens: maxTokens,
      }),
    });
    if (!r.ok) throw new Error(`q4infer ${r.status}: ${await r.text()}`);
    let buffer = "",
      data = [],
      done = false,
      finish,
      usage,
      stats,
      content = "",
      reasoning = "";
    const calls = new Map();
    function line(s) {
      if (s.startsWith("data:")) {
        data.push(s.slice(5).trimStart());
        return;
      }
      if (s || !data.length) return;
      const payload = data.join("\n");
      data = [];
      if (payload === "[DONE]") {
        done = true;
        return;
      }
      const e = JSON.parse(payload);
      if (e.error) throw new Error(JSON.stringify(e.error));
      usage = e.usage ?? usage;
      stats = e.q4infer_stats ?? stats;
      for (const c of e.choices || []) {
        finish = c.finish_reason ?? finish;
        const d = c.delta || {};
        content += d.content || "";
        reasoning += d.reasoning_content || "";
        for (const part of d.tool_calls || []) {
          const i = part.index ?? 0,
            call = calls.get(i) ?? { id: "", type: "function", function: { name: "", arguments: "" } };
          call.id += part.id || "";
          call.function.name += part.function?.name || "";
          call.function.arguments += part.function?.arguments || "";
          calls.set(i, call);
        }
        onDelta(d);
      }
    }
    for await (const text of r.body.pipeThrough(new TextDecoderStream())) {
      buffer += text;
      let pos;
      while ((pos = buffer.indexOf("\n")) >= 0) {
        line(buffer.slice(0, pos).replace(/\r$/, ""));
        buffer = buffer.slice(pos + 1);
      }
    }
    if (buffer) line(buffer);
    line("");
    if (!done || !finish || !usage || !stats) throw new Error("incomplete q4infer stream");
    const message = { role: "assistant", content };
    if (reasoning) message.reasoning_content = reasoning;
    if (calls.size) message.tool_calls = [...calls].sort(([a], [b]) => a - b).map(([, v]) => v);
    return { message, finish, usage, stats };
  }
}
