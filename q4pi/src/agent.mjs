import fs from "node:fs";
import { randomUUID } from "node:crypto";
import { RecordStore } from "./record.mjs";
import { Client } from "./client.mjs";
import { Context, Sources, clip, effort } from "./context.mjs";
import { Toolset, tools } from "./tools.mjs";
import { checkpoint, repoMap } from "./workspace.mjs";

export class Agent {
  constructor({
    root = process.cwd(),
    goal,
    regime = "eocc",
    threshold = 10000,
    client = new Client(),
    codesign = true,
    raw = regime === "fha",
    verify,
    launcher = [],
    maxTokens = 1536,
    capacity = 65536,
    onEvent = () => {},
  }) {
    this.root = fs.realpathSync(root);
    this.record = new RecordStore(this.root);
    this.sources = new Sources(codesign ? 65536 : 0);
    this.tools = tools.filter(
      ({ function: { name } }) => (name !== "branch" || codesign) && (name !== "compact" || regime !== "fha"),
    );
    this.context = new Context({
      goal,
      map: repoMap(this.root),
      tools: this.tools,
      regime,
      threshold,
      capacity,
    });
    this.ops = new Toolset({
      root: this.root,
      goal,
      sources: this.sources,
      record: this.record,
      raw,
      launcher,
    });
    Object.assign(this, { client, codesign, verify, maxTokens, onEvent });
    this.session = randomUUID();
    this.sessions = new Set([this.session]);
    this.branches = [];
    this.failed = false;
    this.autoGuard = false;
    this.dirtySinceVerify = false;
    this.verifyFailures = 0;
    this.calls = [];
    this.started = performance.now();
    this.record.append("system", this.context.prefix, { tools: this.tools, session: this.session });
    this.record.append("task", goal, { session: this.session, regime });
  }
  async request(messages, reasoning, gated) {
    const kind = "action";
    const r = await this.client.complete({
      messages,
      tools: this.tools,
      session: this.session,
      parent: this.parent,
      key: this.context.key,
      sources: this.sources.values(),
      effort: reasoning,
      maxTokens: this.maxTokens,
      onDelta: (d) => {
        if (!gated || !d.content) this.onEvent({ type: "delta", kind, delta: d });
      },
    });
    const branched = Boolean(this.parent);
    if (r.stats.cached_tokens > 0) this.parent = undefined;
    const tick = {
      kind,
      branched,
      regime: this.context.regime,
      reasoning_effort: reasoning,
      ...r.stats,
      ...r.usage,
      wall_seconds: (performance.now() - this.started) / 1000,
    };
    this.calls.push(tick);
    this.onEvent({ type: "stats", ...tick });
    this.record.append(kind, JSON.stringify(r.message), { session: this.session, finish: r.finish });
    return r;
  }
  compact() {
    const c = this.context;
    if (c.window.length)
      c.compact(this.record.append("state", JSON.stringify(c.state), { regime: c.regime }));
  }
  async branch(action, label) {
    if (action === "checkpoint") {
      label ??= "checkpoint";
      if (typeof label !== "string") throw new Error("expected branch label");
      const snap = checkpoint(this.root);
      this.branches.push({
        label,
        snap,
        session: this.session,
        parent: this.parent,
        context: this.context.snapshot(),
        sources: new Map(this.sources.items),
        failed: this.failed,
        last: this.last,
        autoGuard: this.autoGuard,
        dirty: this.dirtySinceVerify,
        verifyFailures: this.verifyFailures,
      });
      this.autoGuard = false;
      this.parent = this.session;
      this.session = randomUUID();
      this.sessions.add(this.session);
      return "Created branch " + label;
    }
    const index =
      label == null ? this.branches.length - 1 : this.branches.findLastIndex((b) => b.label === label);
    const b = this.branches[index];
    if (!b || !["commit", "rollback"].includes(action)) throw new Error("no matching branch action");
    if (action === "commit" && index !== this.branches.length - 1)
      throw new Error("commit the active child first");
    const abandoned = new Set();
    if (action === "rollback") {
      const deadEnds = [...this.context.state.dead_ends],
        recovery = this.failed;
      b.snap.restore();
      abandoned.add(this.session);
      for (const child of this.branches.slice(index + 1)) abandoned.add(child.session);
      this.context.restore(b.context);
      this.sources.items = new Map(b.sources);
      this.session = b.session;
      this.parent = b.parent;
      this.failed = recovery || b.failed;
      this.last = b.last;
      this.dirtySinceVerify = b.dirty;
      this.verifyFailures = b.verifyFailures;
      for (const fact of deadEnds) this.context.note("dead_ends", fact);
    }
    this.autoGuard = b.autoGuard;
    for (const child of this.branches.splice(index)) child.snap.discard();
    for (const session of abandoned) {
      try {
        await this.client.clear(session);
        this.sessions.delete(session);
      } catch (err) {
        // Local rollback is complete. Keep the remote ID for cleanup on close.
        this.record.append("cache_cleanup", err.message, { session });
      }
    }
    return action + " " + b.label;
  }
  async act(call) {
    const { name, arguments: args } = call.function;
    if (!this.tools.some((t) => t.function.name === name))
      throw new Error("tool unavailable in this regime: " + name);
    const a = JSON.parse(args);
    if (name === "branch")
      return { text: await this.branch(a.action, a.label), rolledBack: a.action === "rollback" };
    if (name === "finish") throw new Error("call finish alone with a nonempty answer");
    if (name === "compact") return { text: "Compaction requested.", compact: true };
    if (this.codesign && this.verify && ["edit", "write"].includes(name) && !this.branches.length) {
      await this.branch("checkpoint", "verify");
      this.autoGuard = true;
    }
    if (name === "edit" || name === "write") for (const b of this.branches) b.snap.beforeWrite(a.path);
    const result = await this.ops.run(name, a);
    if (result.modified) {
      this.context.note("modified_files", result.modified);
      this.dirtySinceVerify = true;
    }
    if (name === "bash" && this.verify && a.command.trim() === this.verify.trim()) {
      result.verified = result.code === 0;
      await this.checked(result);
    }
    return result;
  }
  async checked(result) {
    const c = this.context;
    c.note("record_refs", result.id);
    const check = this.verify + " exited " + result.code + " (record_id=" + result.id + ")";
    if (result.code === 0) {
      c.note("verified_facts", check);
      this.dirtySinceVerify = false;
      this.verifyFailures = 0;
      if (this.autoGuard) await this.branch("commit");
    } else {
      c.note("dead_ends", check);
      if (this.dirtySinceVerify && ++this.verifyFailures >= 2 && this.autoGuard) {
        await this.branch("rollback");
        this.verifyFailures = 1; // A rejected completion still needs a passing check after restore.
        result.rolledBack = true;
        result.text +=
          "\nRepeated verification failure. Restored the pre-edit checkpoint. Retry from the restored files.";
      }
    }
  }
  async run(maxTurns = 24) {
    const c = this.context;
    if (this.compactOnResume) {
      this.compact();
      this.compactOnResume = false;
    }
    const successfulCommands = new Map();
    for (let step = 0; step < maxTurns; step++) {
      const reasoning = this.codesign ? effort(c.state.goal, this.failed, this.last) : "low";
      const gated = this.codesign && this.verify && (this.dirtySinceVerify || this.verifyFailures > 0);
      const r = await this.request(c.messages(), reasoning, gated);
      this.failed = false;
      const calls = r.message.tool_calls ?? [];
      let answer;
      if (calls.length === 1 && calls[0].function.name === "finish" && r.finish !== "length") {
        try {
          const { answer: text } = JSON.parse(calls[0].function.arguments);
          if (typeof text === "string" && text.trim()) answer = text;
        } catch {
          // Malformed calls take the usual tool-error path below.
        }
      }
      if (!calls.length || answer !== undefined) {
        if (r.finish === "length") throw new Error("model exhausted its output limit");
        if (gated) {
          const checked = await this.ops.run("bash", { command: this.verify });
          await this.checked(checked);
          this.last = "bash";
          this.onEvent({
            type: "tool",
            name: "bash",
            id: checked.id,
            code: checked.code,
            preview: clip(checked.text, 300),
          });
          if (checked.code !== 0) {
            this.failed = true;
            c.window.push([
              { role: "user", content: "Completion check failed: " + this.verify + "\n" + checked.text },
            ]);
            if (c.needsCompaction()) this.compact();
            continue;
          }
        }
        const content = answer ?? r.message.content;
        if ((gated || answer !== undefined) && content)
          this.onEvent({ type: "delta", kind: "action", delta: { content } });
        c.window.push([answer === undefined ? r.message : { role: "assistant", content }]);
        return content;
      }
      const turn = [r.message];
      let checkNotice;
      let compact = false,
        rollback = false;
      // Tool batches observe program order, including dependent writes.
      for (const call of r.message.tool_calls) {
        let result;
        try {
          if (r.finish === "length")
            throw new Error("incomplete model tool call; retry with smaller arguments");
          result = await this.act(call);
        } catch (e) {
          result = { text: "Tool error: " + e.message, code: 1 };
          // The original stream is archived. Keep malformed partial arguments
          // out of the next chat template, which parses every historical call.
          try {
            JSON.parse(call.function.arguments);
          } catch {
            call.function.arguments = JSON.stringify({ incomplete: clip(call.function.arguments, 320) });
          }
        }
        this.last = call.function.name;
        const id = this.record.append("observation", result.text, { tool: this.last, session: this.session });
        c.note("record_refs", id);
        this.failed ||= Boolean(result.code);
        const args = JSON.parse(call.function.arguments) ?? {};
        if (this.last === "bash") {
          if (result.verified) checkNotice = "The configured check passed (record_id=" + result.id + ").";
          else if (this.dirtySinceVerify && this.verify && args.command?.includes(this.verify))
            checkNotice =
              "The shell command wrapped the configured check. Run exactly " +
              JSON.stringify(this.verify) +
              " to verify pending edits. The harness archives the full output and reports the exit code.";
          else if (result.code === 0 && successfulCommands.has(args.command))
            checkNotice =
              "This command already exited 0 since the last edit (record_id=" +
              successfulCommands.get(args.command) +
              ").";
          else checkNotice = undefined;
          if (result.code === 0) successfulCommands.set(args.command, result.id);
          else successfulCommands.delete(args.command);
        } else if (result.modified || result.code || result.rolledBack) {
          successfulCommands.clear();
          checkNotice = undefined;
        }
        const subject = args.path ?? args.command ?? args.pattern ?? args.glob ?? args.record_id ?? "";
        const evidence = result.id ?? id;
        c.note("record_refs", evidence);
        const fact = this.last + " " + subject + " (record_id=" + evidence + ")";
        if (result.code) c.note("dead_ends", fact + " exit " + result.code + ": " + clip(result.text, 240));
        else
          c.note(
            "verified_facts",
            fact + " " + (result.fact ?? (result.code === 0 ? "exit 0" : clip(result.text, 240))),
          );
        let content = result.text;
        if (c.regime !== "fha") content = clip(content, 6000);
        content = "[record " + id + "]\n" + content;
        turn.push({ role: "tool", tool_call_id: call.id, content });
        this.onEvent({ type: "tool", name: this.last, id, code: result.code, preview: clip(content, 300) });
        compact ||= result.compact;
        rollback ||= result.rolledBack;
        if (rollback) break;
      }
      if (rollback) c.window.push([{ role: "user", content: "Branch rolled back. " + turn.at(-1).content }]);
      else {
        if (checkNotice)
          turn.push({
            role: "user",
            content:
              checkNotice +
              " Compare the changes to the current request. If all requested work is complete, call finish now with your answer. Otherwise finish the outstanding work.",
          });
        c.window.push(turn);
      }
      if (compact || c.needsCompaction()) this.compact();
    }
    throw new Error("action turn limit reached");
  }
  followup(text) {
    const c = this.context;
    c.state.goal = text;
    c.state.active_plan = [];
    if (c.regime === "sac") {
      // A final answer is also an observation. Chat-only follow-ups must
      // have the same horizon-independent bound as tool-driven turns.
      const last = c.window.flat().at(-1);
      c.window = last
        ? [[{ role: "user", content: "Previous outcome: " + clip(last.content || "", 1600) }]]
        : [];
      this.compact();
    }
    c.window.push([{ role: "user", content: text }]);
    this.compactOnResume = c.regime === "eocc" && c.needsCompaction();
    this.last = "";
    this.failed = false;
    this.ops.goal = this.context.state.goal;
    this.record.append("user", text, { session: this.session });
  }
  async close() {
    for (const b of this.branches) b.snap.discard();
    this.record.close();
    await Promise.allSettled([...this.sessions].map((s) => this.client.clear(s)));
  }
}
