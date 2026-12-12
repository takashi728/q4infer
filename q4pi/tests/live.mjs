import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { Client } from "../src/client.mjs";
const client = new Client(process.argv[2] + "/v1"),
  parent = randomUUID(),
  child = randomUUID();
const common = {
  messages: [{ role: "user", content: "Read file a." }],
  effort: "high",
  key: "fixture",
  maxTokens: 30,
};
try {
  const first = await client.complete({ ...common, session: parent });
  const fork = await client.complete({
    ...common,
    session: child,
    parent,
    sources: ["unrelated source text"],
  });
  assert.equal(fork.stats.cached_tokens, first.usage.prompt_tokens);
  assert.equal(fork.usage.prompt_tokens, first.usage.prompt_tokens);
  for (const r of [first, fork]) {
    assert.equal(r.message.reasoning_content, "plan");
    assert.equal(r.message.content, "ok");
    assert.equal(r.message.tool_calls[0].function.name, "read");
    assert.deepEqual(JSON.parse(r.message.tool_calls[0].function.arguments), { path: "a" });
    assert.equal(r.finish, "tool_calls");
    assert.ok(r.stats.tok_per_sec > 0);
  }
  await client.clear(parent);
  assert.equal(
    (await client.complete({ ...common, session: child })).stats.cached_tokens,
    first.usage.prompt_tokens,
  );
} finally {
  await client.clear(parent);
  await client.clear(child);
}
