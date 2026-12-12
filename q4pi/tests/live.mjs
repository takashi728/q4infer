import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { Context } from "../src/context.mjs";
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
  // In the byte-token fixture, checkpoint 1024 falls inside the initial goal.
  // Replacing that user message would lose the checkpoint on compaction.
  const c = new Context({
    goal: "Audit these changes. ".repeat(22),
    map: Array.from({ length: 20 }, (_, i) => "src/adapter" + i + ".js").join("\n"),
    tools: [],
    threshold: 250,
  });
  for (const n of [1, 2, 3]) c.window.push([{ role: "user", content: "Observation " + n }]);
  const ask = () =>
    client.complete({ ...common, session: parent, key: c.key, messages: c.messages(), maxTokens: 1 });
  const before = await ask();
  assert.ok(c.needsCompaction());
  c.note("verified_facts", "inspected three records");
  c.compact();
  const after = await ask();
  assert.ok(before.usage.prompt_tokens > 1024);
  assert.equal(after.stats.cached_tokens, 1024);
  assert.ok(after.stats.cached_tokens < after.usage.prompt_tokens);
} finally {
  await client.clear(parent);
  await client.clear(child);
}
