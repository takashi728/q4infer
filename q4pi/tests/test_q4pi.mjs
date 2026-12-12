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
        c.compact({ active_plan: ["plan " + i] });
      }
      assert.deepEqual(c.messages()[0], prefix);
      if (regime === "sac") assert.ok(c.size() < 5000 && c.window.length === 1);
    }
    assert.equal(saw, regime !== "fha");
    assert.ok(c.state.record_refs.length <= 12);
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

test("failed verification routes high; rollback restores dirty files, sources, semantic state and parent identity", async (t) => {
  const root = tmp(t),
    requests = [],
    clears = [];
  fs.writeFileSync(path.join(root, "dirty"), "unsaved");
  const client = {
    clear: async (s) => clears.push(s),
    complete: async (opts) => {
      requests.push(opts);
      return { message: { role: "assistant", content: "done" }, stats, usage, finish: "stop" };
    },
  };
  const agent = new Agent({ root, goal: "replace a literal", verify: "exit 2", client });
  t.after(() => agent.close());
  const parent = agent.session;
  agent.sources.add("old", "old");
  const r = await agent.act(call("e", "edit", { path: "dirty", old_text: "unsaved", new_text: "changed" }));
  assert.equal(r.code, 2);
  agent.failed = true;
  assert.equal(agent.context.state.dead_ends.length, 1);
  assert.notEqual(agent.session, parent);
  fs.writeFileSync(path.join(root, "extra"), "extra");
  fs.unlinkSync(path.join(root, "dirty"));
  await agent.run();
  assert.equal(requests[0].parent, parent);
  assert.equal(requests[0].effort, "high");
  const child = agent.session;
  await agent.branch("rollback");
  assert.equal(agent.session, parent);
  assert.deepEqual(clears, [child]);
  assert.equal(fs.readFileSync(path.join(root, "dirty"), "utf8"), "unsaved");
  assert.ok(!fs.existsSync(path.join(root, "extra")));
  assert.deepEqual(agent.sources.values(), ["old"]);
  assert.deepEqual(agent.context.state.modified_files, []);
  assert.ok(agent.context.state.dead_ends.length);
  assert.equal(effort("rename x", false), "off");
});

test("agent requests model-assisted SAC compaction and retains one completed action", async (t) => {
  const root = tmp(t);
  fs.writeFileSync(path.join(root, "a"), "one");
  const requests = [];
  const client = {
    clear: async () => {},
    complete: async (req) => {
      requests.push(structuredClone({ ...req, onDelta: undefined }));
      const msg =
        requests.length === 1
          ? { role: "assistant", content: "", tool_calls: [call("c", "read", { path: "a" })] }
          : {
              role: "assistant",
              content: requests.length === 2 ? '{"active_plan":["check result"]}' : "done",
            };
      return { message: msg, usage, stats, finish: msg.tool_calls ? "tool_calls" : "stop" };
    },
  };
  const agent = new Agent({ root, goal: "read a", regime: "sac", client });
  t.after(() => agent.close());
  assert.equal(await agent.run(), "done");
  assert.equal(requests[1].effort, "off");
  assert.ok(requests[2].messages[1].content.includes("check result"));
  assert.deepEqual(requests[0].messages[0], requests[2].messages[0]);
  assert.deepEqual(requests[2].sources, ["one"]);
});

test("normal edit loop escalates after a failing guard, then rolls back by name", async (t) => {
  const root = tmp(t),
    pathA = path.join(root, "a");
  fs.writeFileSync(pathA, "old");
  const requests = [],
    responses = [
      { tool_calls: [call("first", "edit", { path: "a", old_text: "old", new_text: "new" })] },
      { tool_calls: [call("undo", "branch", { action: "rollback", label: "verify" })] },
      { content: "reverted" },
    ];
  const client = {
    async clear() {},
    async complete(req) {
      requests.push(req);
      return {
        message: { role: "assistant", content: "", ...responses[requests.length - 1] },
        finish: requests.length < 3 ? "tool_calls" : "stop",
        usage,
        stats,
      };
    },
  };
  const a = new Agent({ root, goal: "replace old", verify: "exit 17", client });
  t.after(() => a.close());
  assert.equal(await a.run(), "reverted");
  assert.deepEqual(
    requests.map((r) => r.effort),
    ["off", "high", "high"],
  );
  assert.equal(requests[1].parent, requests[0].session);
  assert.equal(requests[2].session, requests[0].session);
  assert.equal(fs.readFileSync(pathA, "utf8"), "old");
  assert.ok(a.context.state.dead_ends.some((s) => s.includes("exit 17")));
});

test("nested named rollback restores file types and keeps the archive and original session", async (t) => {
  const root = tmp(t),
    f = path.join(root, "f");
  fs.writeFileSync(f, "first");
  const a = new Agent({ root, goal: "branch", client: { clear: async () => {} } });
  t.after(() => a.close());
  const initial = a.session;
  await a.branch("checkpoint", "outer");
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
    assert.ok(a.context.messages().length <= 5);
    assert.ok(a.context.size() < 3500);
  }
});
