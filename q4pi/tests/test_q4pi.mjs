import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createServer } from "node:http";
import { RecordStore } from "../src/record.mjs";
import { Context, Sources, effort } from "../src/context.mjs";
import { Client } from "../src/client.mjs";
import { Agent } from "../src/agent.mjs";
import { Toolset, tools } from "../src/tools.mjs";
import { repoMap } from "../src/workspace.mjs";

function tmp(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "q4pi-test-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}
const usage = { prompt_tokens: 20, completion_tokens: 4, total_tokens: 24 },
  stats = {
    accepted: 1,
    verified: 2,
    context_capacity: 65536,
    cached_tokens: 5,
    context_used: 24,
    prefill_ms: 1,
    decode_ms: 4,
    tok_per_sec: 1000,
    suffix_drafts: 1,
  };
const call = (id, name, args) => ({
  id,
  type: "function",
  function: { name, arguments: JSON.stringify(args) },
});

test("append offsets survive reopen, large unicode rows, concurrent handles and selective recall", (t) => {
  const root = tmp(t),
    a = new RecordStore(root),
    b = new RecordStore(root);
  const text = "龍".repeat(70000) + "\nneedle in file\ntail";
  assert.equal(a.append("file", text), 1);
  assert.equal(b.append("event", "second"), 2);
  a.close();
  b.close();
  const c = new RecordStore(root);
  assert.equal(c.recall(1, "needle", 1, 2), "2: needle in file");
  assert.equal(c.recall(1, "", 3, 3), "3: tail");
  assert.match(c.recall(undefined, "second"), /record 2/);
  assert.throws(() => c.get(0));
  assert.throws(() => c.recall(1, "", -1));
  assert.equal(c.append("test", "third"), 3);
  c.close();
});

test("sources deduplicate and evict whole entries within a UTF-8 byte budget", () => {
  const s = new Sources(100);
  s.add("a", "abc");
  s.add("b", "abc");
  assert.equal(s.items.size, 1);
  s.add("b", "new");
  s.add("c", "龍".repeat(500));
  assert.ok(s.values().reduce((n, v) => n + Buffer.byteLength(v), 0) <= 100);
  s.add("c", "latest");
  assert.ok(!s.values().includes("abc"));
  assert.equal(s.values().at(-1), "latest");
});

test("pinned prefix, bounded SAC state, threshold transition and unabridged FHA", () => {
  for (const regime of ["fha", "sac", "eocc"]) {
    const c = new Context({ goal: "goal", map: "x", tools, regime, threshold: 6000 });
    const prefix = c.messages()[0],
      state = c.messages()[1];
    let saw = false;
    for (let i = 0; i < 80; i++) {
      c.window.push([{ role: "user", content: "record " + i + "x".repeat(1200) }]);
      c.note("record_refs", i + 1);
      if (c.needsCompaction()) {
        saw = true;
        c.note("active_plan", "plan " + i);
        c.compact();
      }
      assert.deepEqual(c.messages().slice(0, 2), [prefix, state]);
      if (regime === "sac") assert.ok(c.size() < 5000 && c.window.length === 1);
    }
    assert.equal(saw, regime !== "fha");
    assert.deepEqual(
      c.state.record_refs,
      Array.from({ length: 80 }, (_, i) => i + 1),
    );
    if (regime === "eocc") {
      c.compact();
      assert.deepEqual(
        c.window.map((t) => t[0].content.slice(0, 9)),
        ["record 78", "record 79"],
      );
      assert.equal(JSON.parse(c.presented).record_refs.length, 12);
    }
    if (regime === "fha") {
      assert.equal(c.window.length, 80);
      assert.deepEqual(c.messages()[1], state);
    } else assert.ok(c.state.active_plan.length && c.compactions > 0);
  }
});

test("selective tools, unified diff, shell timeout, complete record and source map", async (t) => {
  const root = tmp(t),
    record = new RecordStore(root),
    sources = new Sources();
  t.after(() => record.close());
  const ops = new Toolset({ root, record, sources, goal: "find the specificNeedle function" });
  const original = Array.from({ length: 181 }, (_, i) =>
    i === 140 ? "export function specificNeedle() { return 7; }" : "// padding " + i,
  ).join("\n");
  fs.writeFileSync(path.join(root, "lib.mjs"), original, { mode: 0o750 });
  const result = await ops.run("read", { path: "lib.mjs" });
  assert.match(result.text, /141: export function specificNeedle/);
  assert.ok(!result.text.includes("padding 66"));
  assert.equal(record.get(result.id).text, original);
  assert.equal(sources.values()[0], original);
  assert.match((await ops.run("read", { path: "lib.mjs", start: 66, end: 68 })).text, /67: \/\/ padding 66/);
  assert.match(repoMap(root), /specificNeedle/);
  assert.match((await ops.run("grep", { pattern: "specificNeedle" })).text, /lib.mjs:141/);
  assert.equal((await ops.run("find", { glob: "*.mjs" })).text, "lib.mjs");
  await assert.rejects(ops.run("edit", { path: "lib.mjs", old_text: "padding", new_text: "x" }));
  const edit = await ops.run("edit", { path: "lib.mjs", old_text: "return 7", new_text: "return 9" });
  assert.match(edit.text, /@@ /);
  assert.equal(fs.statSync(path.join(root, "lib.mjs")).mode & 511, 0o750);
  const shell = await ops.run("bash", { command: "seq 500; echo error-sentinel >&2; exit 3" });
  assert.equal(shell.code, 3);
  assert.ok(!shell.text.includes("\n222\n"));
  assert.ok(record.get(shell.id).text.includes("\n222\n"));
  assert.match(shell.text, /error-sentinel/);
  assert.equal((await ops.run("bash", { command: "sleep 10", timeout_ms: 20 })).code, 124);
  await assert.rejects(ops.run("write", { path: "../outside", content: "unsafe" }));
  fs.symlinkSync(os.tmpdir(), path.join(root, "link"));
  await assert.rejects(ops.run("read", { path: "link/anything" }));
});

test("client reassembles fragmented UTF-8, tool arguments, reason and final stats", async (t) => {
  const frames = [
    {
      choices: [
        {
          delta: {
            content: "龍",
            reasoning_content: "plan",
            tool_calls: [{ index: 0, id: "c", function: { name: "ed", arguments: '{"p"' } }],
          },
        },
      ],
    },
    {
      choices: [
        {
          delta: { tool_calls: [{ index: 0, function: { name: "it", arguments: ":1}" } }] },
          finish_reason: "tool_calls",
        },
      ],
      usage,
      q4infer_stats: stats,
    },
  ];
  let received;
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const p of req) body += p;
    received = { body: JSON.parse(body), headers: req.headers };
    res.writeHead(200, { "content-type": "text/event-stream" });
    const bytes = Buffer.from(
      frames.map((f) => "data: " + JSON.stringify(f) + "\r\n\r\n").join("") + "data: [DONE]\r\n\r\n",
    );
    for (let i = 0; i < bytes.length; i += 3) {
      res.write(bytes.subarray(i, i + 3));
      await new Promise((r) => setImmediate(r));
    }
    res.end();
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const r = await new Client("http://127.0.0.1:" + server.address().port).complete({
    messages: [{ role: "user", content: "task" }],
    session: "child",
    parent: "parent",
    key: "k",
    effort: "off",
    sources: ["hidden diff"],
  });
  assert.equal(r.message.content, "龍");
  assert.equal(r.message.reasoning_content, "plan");
  assert.deepEqual(r.message.tool_calls, [call("c", "edit", { p: 1 })]);
  assert.deepEqual(r.stats, stats);
  assert.equal(received.headers["x-branch-from"], "parent");
  assert.equal(received.headers["x-session-id"], "child");
  assert.deepEqual(received.body.speculate_sources, ["hidden diff"]);
  assert.ok(!JSON.stringify(received.body.messages).includes("hidden diff"));
});

function script(t, root, responses, options = {}) {
  const requests = [],
    clears = [],
    events = [];
  const client = {
    clear: async (id) => clears.push(id),
    complete: async (req) => {
      const reply = responses[requests.length];
      assert.ok(reply, "unexpected extra inference request");
      requests.push(req);
      const message = { role: "assistant", content: "", ...reply };
      req.onDelta({ content: message.content });
      return { message, usage, stats, finish: message.tool_calls ? "tool_calls" : "stop" };
    },
  };
  const agent = new Agent({
    root,
    goal: "debug the build",
    client,
    onEvent: (e) => events.push(e),
    ...options,
  });
  t.after(() => agent.close());
  return { agent, requests, clears, events };
}

test("effort escalates once on complex goals and after actual failures", () => {
  assert.equal(effort("debug the root cause", false), "high");
  assert.equal(effort("design the architecture", false), "high");
  assert.equal(effort("rename x", false), "low");
  for (const action of ["read", "grep", "find"])
    assert.equal(effort("debug the build", false, action), "off");
  for (const action of ["bash", "write", "edit"])
    assert.equal(effort("debug the build", false, action), "low");
  assert.equal(effort("rename", true, "read"), "high");
});

test("SAC accepts a full batch of reads in one turn, preserving evidence without summary inference", async (t) => {
  const root = tmp(t);
  fs.writeFileSync(path.join(root, "a"), "export function first() {}");
  fs.writeFileSync(path.join(root, "b"), "line 1\nexport function second() {}");
  const { agent, requests } = script(
    t,
    root,
    [
      { tool_calls: [call("a", "read", { path: "a" }), call("b", "read", { path: "b", start: 2, end: 2 })] },
      { tool_calls: [call("find", "find", {})] },
      { content: "done" },
    ],
    { regime: "sac" },
  );
  assert.equal(await agent.run(), "done");
  assert.equal(requests.length, 3);
  assert.deepEqual(
    requests[1].messages.slice(-2).map((m) => m.tool_call_id),
    ["a", "b"],
  );
  assert.deepEqual(requests[2].messages.slice(0, 2), requests[0].messages.slice(0, 2));
  assert.deepEqual(
    requests.map((r) => r.effort),
    ["high", "off", "off"],
  );
  const state = JSON.parse(requests[2].messages[2].content);
  for (const [file, line, symbol] of [
    ["a", 1, "first"],
    ["b", 2, "second"],
  ]) {
    const fact = state.verified_facts.find((f) => f.startsWith("read " + file + " "));
    assert.ok(fact.includes("lines " + line) && fact.includes(symbol));
    const id = Number(/record_id=(\d+)/.exec(fact)[1]);
    assert.match(agent.record.recall(id, "", line, line), new RegExp(symbol));
  }
  assert.deepEqual(requests[2].sources, [
    "export function first() {}",
    "line 1\nexport function second() {}",
  ]);
});

test("automatic gate checks the completed multi-file edit exactly once", async (t) => {
  const root = tmp(t);
  const { agent, requests, events } = script(
    t,
    root,
    [
      { tool_calls: [call("a", "write", { path: "a", content: "1" })] },
      { tool_calls: [call("b", "write", { path: "b", content: "2" })] },
      { content: "finished" },
    ],
    { verify: "echo check >> count && test -f a && test -f b" },
  );
  assert.equal(await agent.run(), "finished");
  assert.deepEqual(
    requests.map((r) => r.effort),
    ["high", "low", "low"],
  );
  assert.equal(requests[1].parent, requests[0].session);
  assert.equal(requests[2].session, requests[1].session);
  assert.equal(fs.readFileSync(path.join(root, "count"), "utf8"), "check\n");
  assert.deepEqual(agent.context.state.modified_files, ["a", "b"]);
  assert.equal(agent.branches.length, 0);
  assert.equal(agent.dirtySinceVerify, false);
  assert.equal(events.filter((e) => e.delta?.content === "finished").length, 1);
});

test("explicit exact verification clears dirty state; a compound command cannot bypass the final check", async (t) => {
  const root = tmp(t);
  const verify = "echo check >> count";
  const { agent } = script(
    t,
    root,
    [
      {
        tool_calls: [
          call("w", "write", { path: "f", content: "one" }),
          call("b", "bash", { command: verify }),
        ],
      },
      { content: "first" },
      {
        tool_calls: [
          call("w2", "write", { path: "f", content: "two" }),
          call("b2", "bash", { command: verify + " || true" }),
        ],
      },
      { content: "second" },
    ],
    { verify },
  );
  await agent.run();
  assert.equal(agent.branches.length, 0);
  agent.followup("change f again");
  await agent.run();
  assert.equal(fs.readFileSync(path.join(root, "count"), "utf8"), "check\n".repeat(3));
});

test("rejected finals carry evidence, rollback repeated failures and retry from the parent", async (t) => {
  const root = tmp(t);
  fs.writeFileSync(path.join(root, "f"), "original");
  const { agent, requests, clears, events } = script(
    t,
    root,
    [
      { tool_calls: [call("edit", "write", { path: "f", content: "bad" })] },
      { content: "premature" },
      { content: "premature" },
      { tool_calls: [call("fix", "edit", { path: "f", old_text: "original", new_text: "good" })] },
      { content: "repaired" },
    ],
    { verify: "grep -qx good f" },
  );
  agent.sources.add("old", "old");
  assert.equal(await agent.run(), "repaired");
  assert.deepEqual(
    requests.map((r) => r.effort),
    ["high", "low", "high", "high", "low"],
  );
  assert.match(requests[2].messages.at(-1).content, /exit 1; record_id=\d+/);
  assert.match(requests[3].messages.at(-1).content, /Restored the pre-edit/);
  assert.equal(requests[3].session, requests[0].session);
  assert.deepEqual(requests[3].sources, ["old"]);
  assert.deepEqual(clears, [requests[1].session]);
  assert.equal(requests[4].parent, requests[0].session);
  assert.equal(fs.readFileSync(path.join(root, "f"), "utf8"), "good");
  assert.equal(agent.context.state.dead_ends.length, 2);
  assert.ok(!events.some((e) => e.delta?.content === "premature"));
});
test("nested named rollback restores file types and keeps the archive and original session", async (t) => {
  const root = tmp(t),
    f = path.join(root, "f");
  fs.writeFileSync(f, "first");
  const a = new Agent({ root, goal: "branch", client: { clear: async () => {} } });
  t.after(() => a.close());
  const initial = a.session;
  a.sources.add("original", "first");
  await a.branch("checkpoint", "outer");
  await a.act(call("new", "write", { path: "untracked", content: "scratch" }));
  fs.unlinkSync(f);
  fs.mkdirSync(path.join(f, "new"), { recursive: true });
  fs.writeFileSync(path.join(f, "new", "v"), "nested");
  await a.branch("checkpoint", "inner");
  await assert.rejects(a.branch("rollback", "missing"));
  assert.equal(a.branches.length, 2);
  const ref = a.record.append("observation", "evidence");
  await a.branch("rollback", "outer");
  assert.equal(fs.readFileSync(f, "utf8"), "first");
  assert.equal(a.session, initial);
  assert.ok(!fs.existsSync(path.join(root, "untracked")));
  assert.deepEqual(a.sources.values(), ["first"]);
  assert.deepEqual(a.context.state.modified_files, []);
  assert.equal(a.record.get(ref).text, "evidence");
  assert.equal(a.branches.length, 0);
});

test("completed journal rows remain readable beside an interrupted append", (t) => {
  const root = tmp(t),
    r = new RecordStore(root);
  t.after(() => r.close());
  r.append("message", "good");
  fs.appendFileSync(r.file, '{"record');
  assert.equal(r.get(1).text, "good");
  assert.throws(() => r.append("message", "later"), /incomplete/);
});

test("explicit writes to ignored files participate in rollback", async (t) => {
  const root = tmp(t),
    dir = path.join(root, "node_modules");
  fs.mkdirSync(dir);
  fs.writeFileSync(path.join(dir, "dirty"), "preserve");
  const agent = new Agent({ root, goal: "local test", client: { clear: async () => {} } });
  t.after(() => agent.close());
  await agent.branch("checkpoint", "test");
  for (const f of ["dirty", "new"])
    await agent.act(call(f, "write", { path: "node_modules/" + f, content: "edited" }));
  await agent.branch("rollback");
  assert.equal(fs.readFileSync(path.join(dir, "dirty"), "utf8"), "preserve");
  assert.ok(!fs.existsSync(path.join(dir, "new")));
});

test("SAC stays bounded over long interactive conversations without tool calls", async (t) => {
  const root = tmp(t);
  const client = {
    clear: async () => {},
    complete: async () => ({
      message: { role: "assistant", content: "answer".repeat(250) },
      finish: "stop",
      usage,
      stats,
    }),
  };
  const a = new Agent({ root, goal: "first", regime: "sac", client });
  t.after(() => a.close());
  for (let i = 0; i < 60; i++) {
    if (i) a.followup("goal " + i);
    await a.run();
    assert.ok(a.context.messages().length <= 6);
    assert.ok(a.context.size() < 3500);
  }
});

test("EoCC keeps two complete exchanges and archives facts outside the working state", async (t) => {
  const root = tmp(t);
  const { agent } = script(t, root, [], { regime: "eocc" });
  const c = agent.context;
  const pinned = c.messages().slice(0, 2);
  const turns = Array.from({ length: 15 }, (_, i) => {
    const file = "source-" + i + ".mjs";
    const source = agent.record.append("file", "export const value = " + i, { path: file });
    c.note("verified_facts", file + ":1 value record_id=" + source);
    c.note("modified_files", file);
    c.note("record_refs", source);
    return [
      { role: "assistant", content: "", tool_calls: [call("r" + i, "read", { path: file })] },
      { role: "tool", tool_call_id: "r" + i, content: "record_id=" + source },
    ];
  });
  c.note("active_plan", "check all exports");
  c.note("dead_ends", "initial check failed");
  c.window.push(...turns);
  agent.compact();
  assert.deepEqual(c.messages().slice(0, 2), pinned);
  assert.deepEqual(c.window, turns.slice(-2));
  const view = JSON.parse(c.presented);
  assert.equal(view.verified_facts.length, 12);
  const archived = JSON.parse(agent.record.get(view.state_record_id).text);
  assert.deepEqual(archived, c.state);
  assert.equal(archived.modified_files.length, 15);
  assert.match(archived.verified_facts[0], /source-0.mjs:1 value record_id=/);
  assert.equal(agent.record.recall(archived.record_refs[0], "", 1, 1), "1: export const value = 0");
  agent.followup("update the release note");
  agent.compact();
  assert.deepEqual(c.messages().slice(0, 2), pinned);
  assert.equal(JSON.parse(c.presented).goal, "update the release note");
  assert.deepEqual(c.state.verified_facts, archived.verified_facts);
  assert.deepEqual(c.state.dead_ends, archived.dead_ends);
});

test("a passing pipeline cannot certify its failing component or finish the task", async (t) => {
  const root = tmp(t),
    verify = "grep -qx good f";
  const { agent, requests } = script(
    t,
    root,
    [
      { tool_calls: [call("bad", "write", { path: "f", content: "bad" })] },
      { tool_calls: [call("pipeline", "bash", { command: verify + " | tail -1" })] },
      { content: "premature" },
      { tool_calls: [call("fix", "write", { path: "f", content: "good" })] },
      { content: "done" },
    ],
    { verify },
  );
  assert.equal(await agent.run(), "done");
  assert.match(requests[2].messages.at(-1).content, /Run exactly "grep -qx good f"/);
  assert.match(requests[3].messages.at(-1).content, /Completion check failed/);
  assert.equal(requests[3].effort, "high");
  assert.equal(agent.dirtySinceVerify, false);
});

test("a terminal tool action uses the same completion gate as a prose answer", async (t) => {
  const root = tmp(t);
  const complete = (answer) => ({ tool_calls: [call("end", "finish", { answer })] });
  const { agent, requests, events } = script(
    t,
    root,
    [
      { tool_calls: [call("bad", "write", { path: "f", content: "bad" })] },
      complete("premature"),
      { tool_calls: [call("fix", "write", { path: "f", content: "ok" })] },
      complete("checked"),
    ],
    { verify: "grep -qx ok f", regime: "sac" },
  );
  assert.equal(await agent.run(), "checked");
  assert.equal(requests.length, 4);
  assert.match(requests[2].messages.at(-1).content, /Completion check failed/);
  assert.deepEqual(agent.context.window.at(-1), [{ role: "assistant", content: "checked" }]);
  assert.ok(!events.some((e) => e.delta?.content === "premature"));
});

test("a long pinned request occupies one copy of the compacted prompt", () => {
  const goal = "Investigate these paths.\n" + Array.from({ length: 400 }, (_, i) => "source-" + i).join("\n");
  const c = new Context({ goal, map: "", tools, regime: "sac" });
  c.window.push([{ role: "user", content: "Observed source-2." }]);
  c.compact();
  assert.deepEqual(
    c.messages().filter((m) => m.content.includes(goal)),
    [{ role: "user", content: goal }],
  );
  assert.ok(c.presented.length < goal.length);
  assert.equal(c.state.goal, goal);
});
