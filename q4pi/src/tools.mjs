import fs from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";
import { spawn, spawnSync } from "node:child_process";
import { numbered } from "./record.mjs";
import { clip } from "./context.mjs";
import { atomic, files, local, symbols } from "./workspace.mjs";

const definitions = [
  [
    "read",
    "Read a file or a 1-based inclusive line range. Long files get an outline and relevant slices.",
    ["path", "start?", "end?"],
  ],
  [
    "edit",
    "Replace exactly one occurrence of old_text. Use an exact unique substring.",
    ["path", "old_text", "new_text"],
  ],
  ["write", "Create or replace a file atomically.", ["path", "content"]],
  ["bash", "Run a shell command in the workspace. Inspect the exit status.", ["command", "timeout_ms?"]],
  ["grep", "Search workspace file lines by regular expression.", ["pattern", "path?"]],
  ["find", "List matching workspace files.", ["glob?", "path?"]],
  ["outline", "List line-numbered declarations in a source file.", ["path"]],
  [
    "recall",
    "Retrieve archived lines by ID, or search records by query.",
    ["record_id?", "query?", "start?", "end?"],
  ],
  [
    "finish",
    "End the current task with a concise answer to the user after the requested work is complete. Call alone.",
    ["answer"],
  ],
  ["compact", "Distill the current conversation into semantic state.", []],
  [
    "branch",
    "Checkpoint into a child session, commit it, or rollback files and context.",
    ["action", "label?"],
  ],
];
export const tools = definitions.map(([name, description, args]) => {
  const properties = {},
    required = [];
  for (let key of args) {
    if (key.endsWith("?")) key = key.slice(0, -1);
    else required.push(key);
    properties[key] = {
      type: ["record_id", "timeout_ms", "start", "end"].includes(key) ? "integer" : "string",
    };
  }
  if (name === "branch") properties.action.enum = ["checkpoint", "commit", "rollback"];
  return {
    type: "function",
    function: {
      name,
      description,
      parameters: { type: "object", properties, required, additionalProperties: false },
    },
  };
});

export function shell(root, command, timeout = 30000, launcher = []) {
  if (!Number.isSafeInteger(timeout) || timeout < 1 || timeout > 600000)
    throw new Error("timeout_ms must be 1..600000");
  return new Promise((resolve, reject) => {
    const [bin, ...args] = [...launcher, "/bin/bash", "-c", command];
    const p = spawn(bin, args, { cwd: root, detached: true, stdio: ["ignore", "pipe", "pipe"] });
    const out = [],
      err = [];
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        process.kill(-p.pid, "SIGKILL");
      } catch {}
    }, timeout);
    p.stdout.on("data", (b) => out.push(b));
    p.stderr.on("data", (b) => err.push(b));
    p.on("error", (e) => {
      clearTimeout(timer);
      reject(e);
    });
    p.on("close", (code, signal) => {
      clearTimeout(timer);
      resolve({
        code: code ?? (timedOut ? 124 : 1),
        signal,
        timedOut,
        stdout: Buffer.concat(out).toString(),
        stderr: Buffer.concat(err).toString(),
      });
    });
  });
}
function digest(text) {
  const lines = text.split("\n");
  if (lines.length < 36 && text.length <= 4800) return text;
  const errors = lines.filter((l) => /error|fail|exception|expected|actual/i.test(l)).slice(0, 12);
  return clip([...lines.slice(0, 8), "…", ...errors, "…", ...lines.slice(-10)].join("\n"), 4800);
}
function relevant(text, goal) {
  const lines = text.split("\n"),
    terms = new Set(goal.toLowerCase().match(/[a-z_][\w.-]{3,}/g) || []);
  const declarations = new Set(symbols(text).map(([line]) => line));
  const hits = lines
    .map((line, i) => [
      i + 1,
      (declarations.has(i + 1) ? 2 : 0) + [...terms].filter((t) => line.toLowerCase().includes(t)).length,
    ])
    .sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const selected = new Set();
  for (const [i] of hits.slice(0, 3))
    for (let j = Math.max(1, i - 1); j <= Math.min(lines.length, i + 2); j++) selected.add(j);
  return [...selected]
    .sort((a, b) => a - b)
    .map((j) => j + ": " + lines[j - 1])
    .join("\n");
}
export class Toolset {
  constructor({ root, record, sources, goal, raw = false, launcher = [] }) {
    Object.assign(this, { root, record, sources, goal, raw, launcher });
  }
  async run(name, a) {
    const def = tools.find((t) => t.function.name === name)?.function;
    if (!def) throw new Error("unknown tool: " + name);
    for (const key of def.parameters.required) if (!(key in a)) throw new Error("missing argument: " + key);
    for (const [key, v] of Object.entries(a)) {
      const type = def.parameters.properties[key]?.type;
      if (type === "integer" ? !Number.isSafeInteger(v) : type !== "string" || typeof v !== "string")
        throw new Error("invalid argument: " + key);
    }
    const p = a.path ? local(this.root, a.path) : this.root;
    if (name === "recall") return { text: this.record.recall(a.record_id, a.query, a.start, a.end) };
    if (name === "bash") {
      const r = await shell(this.root, a.command, a.timeout_ms, this.launcher);
      const text = r.stdout + "\n[stderr]\n" + r.stderr;
      const id = this.record.append("bash", text, {
        command: a.command,
        exit: r.code,
        signal: r.signal,
        timed_out: r.timedOut,
      });
      return {
        text:
          `exit ${r.code}${r.timedOut ? " (timeout)" : ""}; record_id=${id}\n` +
          (this.raw ? text : digest(text)),
        code: r.code,
        id,
      };
    }
    if (name === "find" || name === "grep") {
      const subset = files(this.root).filter((f) => {
        const full = path.join(this.root, f);
        return full === p || full.startsWith(p + path.sep);
      });
      if (name === "find")
        return {
          text: subset
            .filter(
              (f) => !a.glob || path.matchesGlob(f, a.glob) || path.matchesGlob(path.basename(f), a.glob),
            )
            .join("\n"),
        };
      const re = new RegExp(a.pattern, "i"),
        hits = [];
      for (const f of subset) {
        const full = path.join(this.root, f),
          st = fs.lstatSync(full);
        if (!st.isFile()) continue;
        const input = fs.createReadStream(full, { encoding: "utf8" });
        const lines = createInterface({ input, crlfDelay: Infinity });
        const base = hits.length;
        let lineNo = 0;
        try {
          for await (const line of lines) {
            if (line.includes("\0")) {
              hits.length = base;
              break;
            }
            ++lineNo;
            if (re.test(line)) hits.push(`${f}:${lineNo}: ${line}`);
          }
        } finally {
          lines.close();
          input.destroy();
        }
      }
      const text = hits.join("\n"),
        id = this.record.append("grep", text, a);
      return { text: "record_id=" + id + "\n" + (this.raw ? text : digest(text)), id };
    }
    if (name === "read" || name === "outline") {
      const text = fs.readFileSync(p, "utf8"),
        id = this.record.append("file", text, { path: a.path });
      this.sources.add(p, text);
      const lines = text.split("\n").length - (text.endsWith("\n") ? 1 : 0);
      let body;
      if (name === "read" && (this.raw || lines <= 120 || a.start != null || a.end != null))
        body = numbered(text, "", a.start, a.end ?? (a.start && !this.raw ? a.start + 119 : undefined));
      else {
        body = symbols(text)
          .slice(0, 32)
          .map(([n, s]) => n + ": " + s)
          .join("\n");
        if (name === "read") body += "\nRelevant lines\n" + relevant(text, this.goal);
        body = clip(body, 4800);
      }
      const shown = new Set([...body.matchAll(/^(\d+): /gm)].map((m) => Number(m[1])));
      const ranges = [];
      for (const n of [...shown].sort((a, b) => a - b)) {
        if (ranges.at(-1)?.[1] === n - 1) ranges.at(-1)[1] = n;
        else ranges.push([n, n]);
      }
      const spans = ranges.map(([lo, hi]) => (lo === hi ? lo : lo + "-" + hi));
      const declarations = symbols(text)
        .filter(([n]) => shown.has(n))
        .map(([n, s]) => n + ": " + s);
      const excerpt = body
        .split("\n")
        .filter((line) => /^\d+: /.test(line) && !/^\d+: \s*(?:\/\/|#|[{};]*$)/.test(line));
      const detail = clip(excerpt.join("\n"), 280);
      const fact = ["lines " + spans.join(","), ...declarations, detail].filter(Boolean).join(" | ");
      return { text: `${a.path} (${lines} lines), record_id=${id}\n${body}`, id, fact };
    }
    if (name === "edit" || name === "write") {
      const exists = fs.existsSync(p),
        old = exists ? fs.readFileSync(p, "utf8") : "";
      let next = a.content;
      if (name === "edit") {
        const at = old.indexOf(a.old_text);
        if (!a.old_text || at < 0 || old.indexOf(a.old_text, at + 1) !== -1)
          throw new Error("old_text must match exactly once");
        next = old.slice(0, at) + a.new_text + old.slice(at + a.old_text.length);
      }
      const dir = fs.mkdtempSync(path.join(this.root, ".q4pi", "diff-"));
      let diff;
      try {
        const oldPath = path.join(dir, "old"),
          newPath = path.join(dir, "new");
        fs.writeFileSync(oldPath, old);
        fs.writeFileSync(newPath, next);
        const r = spawnSync(
          "diff",
          ["-u", "--label", exists ? "a/" + a.path : "/dev/null", "--label", "b/" + a.path, oldPath, newPath],
          { encoding: "utf8", maxBuffer: 64 << 20 },
        );
        if (![0, 1].includes(r.status)) throw r.error ?? new Error(r.stderr);
        diff = r.stdout;
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
      atomic(p, next);
      const id = this.record.append("diff", diff, { path: a.path });
      this.sources.add(p, next);
      this.sources.add("diff:" + id, diff);
      return { text: `updated ${a.path}; record_id=${id}\n` + digest(diff), modified: a.path, id };
    }
    throw new Error("context action requires agent");
  }
}
