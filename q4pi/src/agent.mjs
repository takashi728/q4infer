import fs from "node:fs";
import { randomUUID } from "node:crypto";
import { RecordStore } from "./record.mjs";
import { Client } from "./client.mjs";
import { Context, Sources, clip, effort } from "./context.mjs";
import { Toolset, tools } from "./tools.mjs";
import { checkpoint, repoMap } from "./workspace.mjs";

const summaryPrompt =
  "Update the compact task state for another coding agent. Return only a JSON object with string arrays verified_facts, active_plan, open_hypotheses, dead_ends. Include exact paths, symbols, evidence IDs and next steps. Distinguish observations from hypotheses. Maximum 3 short items per field.";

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
    this.calls = [];
    this.started = performance.now();
    this.record.append("system", this.context.prefix, { tools: this.tools, session: this.session });
    this.record.append("task", goal, { session: this.session, regime });
  }
  async request(messages, reasoning, kind = "action") {
    const summary = kind === "summary";
    const r = await this.client.complete({
      messages,
      tools: this.tools,
      session: this.session,
      parent: this.parent,
      key: this.context.key,
      sources: summary ? [] : this.sources.values(),
      effort: reasoning,
      maxTokens: summary ? 384 : this.maxTokens,
      onDelta: (d) => this.onEvent({ type: "delta", kind, delta: d }),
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
  async compact() {
    const c = this.context;
    if (!c.window.length) return;
    const r = await this.request(
      [...c.messages(), { role: "user", content: summaryPrompt }],
      "off",
      "summary",
    );
    let summary;
    try {
      summary = JSON.parse(r.message.content.replace(/^\s*```(?:json)?\s*|\s*```\s*$/g, ""));
    } catch {
      summary = { open_hypotheses: [clip(r.message.content, 320)] };
    }
    c.compact(summary ?? {});
    this.record.append("state", JSON.stringify(c.state), { regime: c.regime });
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
      for (const fact of deadEnds) this.context.note("dead_ends", fact);
      this.context.presented = JSON.stringify(this.context.state);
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
    if (name === "compact") return { text: "Compaction requested.", compact: true };
    if (this.codesign && this.verify && ["edit", "write"].includes(name) && !this.branches.length) {
      await this.branch("checkpoint", "verify");
      this.autoGuard = true;
    }
    if (name === "edit" || name === "write") for (const b of this.branches) b.snap.beforeWrite(a.path);
    const result = await this.ops.run(name, a);
    if (result.modified) this.context.note("modified_files", result.modified);
    if (result.modified && this.codesign && this.verify) {
      const checked = await this.ops.run("bash", { command: this.verify });
      result.text += "\nVerification: " + checked.text;
      result.code = checked.code;
      this.context.note("record_refs", checked.id);
      if (checked.code !== 0)
        this.context.note("dead_ends", this.verify + " failed: " + clip(checked.text, 240));
      else {
        this.context.note("verified_facts", this.verify + " exited 0 (record " + checked.id + ")");
        // Keep the child identity and its pending parent header for the next inference.
        if (this.autoGuard) await this.branch("commit");
      }
    }
    return result;
  }
  async run(maxTurns = 24) {
    const c = this.context;
    if (this.compactOnResume) {
      await this.compact();
      this.compactOnResume = false;
    }
    for (let step = 0; step < maxTurns; step++) {
      const reasoning = this.codesign ? effort(c.state.goal, this.failed, this.last) : "low";
      const r = await this.request(c.messages(), reasoning);
      if (!r.message.tool_calls?.length) {
        if (r.finish === "length") throw new Error("model exhausted its output limit");
        c.window.push([r.message]);
        return r.message.content;
      }
      const turn = [r.message];
      let compact = false,
        rollback = false;
      for (const [i, call] of r.message.tool_calls.entries()) {
        let result;
        try {
          if (r.finish === "length")
            throw new Error("incomplete model tool call; retry with smaller arguments");
          if (c.regime === "sac" && i > 0) throw new Error("SAC executes one action per turn");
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
        this.failed = result.code ? true : result.code === 0 ? false : this.failed;
        if (result.code) {
          let action = this.last;
          if (action === "bash") {
            try {
              action = JSON.parse(call.function.arguments).command || action;
            } catch {}
          }
          c.note("dead_ends", clip(action, 120) + " record " + id + ": " + clip(result.text, 160));
        } else c.note("verified_facts", this.last + " record " + id + ": " + clip(result.text, 150));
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
      else c.window.push(turn);
      if (compact || c.needsCompaction()) await this.compact();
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
      c.presented = JSON.stringify(c.state);
    }
    c.window.push([{ role: "user", content: text }]);
    this.compactOnResume = c.regime === "eocc" && c.needsCompaction();
    this.ops.goal = this.context.state.goal;
    this.record.append("user", text, { session: this.session });
  }
  async close() {
    for (const b of this.branches) b.snap.discard();
    this.record.close();
    await Promise.allSettled([...this.sessions].map((s) => this.client.clear(s)));
  }
}
