import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";

const internal = (p) => p.split(path.sep).some((c) => c === ".q4pi" || c === ".git");
export function local(root, input, allowLink = false) {
  if (typeof input !== "string" || !input) throw new Error("expected workspace path");
  const full = path.resolve(root, input),
    rel = path.relative(root, full);
  if (rel === ".." || rel.startsWith("../") || internal(rel)) throw new Error("outside workspace");
  let dir = full;
  for (;;) {
    if (fs.lstatSync(dir, { throwIfNoEntry: false })?.isSymbolicLink() && !(allowLink && dir === full))
      throw new Error("symlink in workspace path: " + input);
    if (dir === root) return full;
    dir = path.dirname(dir);
  }
}
export function files(root) {
  const git = spawnSync("git", ["ls-files", "-co", "--exclude-standard", "-z", "--", "."], {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 64 << 20,
  });
  if (git.status === 0) {
    const names = git.stdout.split("\0").filter((f) => {
      if (!f || internal(f)) return false;
      const st = fs.lstatSync(path.join(root, f), { throwIfNoEntry: false });
      return st?.isFile() || st?.isSymbolicLink();
    });
    return [...new Set(names)].sort();
  }
  const found = [];
  function walk(rel) {
    for (const e of fs.readdirSync(path.join(root, rel), { withFileTypes: true })) {
      const name = path.join(rel, e.name);
      if (internal(name) || ["node_modules", ".venv", "__pycache__"].includes(e.name)) continue;
      if (e.isDirectory()) walk(name);
      else if (e.isFile() || e.isSymbolicLink()) found.push(name);
    }
  }
  walk("");
  return found.sort();
}
export function symbols(text) {
  const found = [];
  const declaration =
    /^\s*(?:(?:export|default|async|pub|static|abstract|inline|consteval)\s+)*(?:(?:class|function|def|fn|struct|enum|interface|type|trait|impl|func|namespace)\s+\w+|(?:const|let)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>|[\w:<>*&]+\s+[\w:~]+\([^;]*\)\s*(?:const\s*)?\{)/;
  for (const [i, line] of text.split("\n").entries())
    if (declaration.test(line)) found.push([i + 1, line.trim().slice(0, 160)]);
  return found;
}
export function repoMap(root) {
  const rows = [];
  for (const file of files(root).slice(0, 100)) {
    const p = path.join(root, file),
      st = fs.lstatSync(p);
    if (!st.isFile() || st.size > 256000) continue;
    const defs = /\.(?:[cm]?[jt]sx?|py|cu|cuh|c|cpp|cc|hpp|h|rs|go|java)$/.test(file)
      ? symbols(fs.readFileSync(p, "utf8"))
          .slice(0, 3)
          .map(([, s]) => s)
          .join(" | ")
      : "";
    rows.push(defs ? file + " — " + defs : file);
  }
  return rows.join("\n").slice(0, 6000);
}
export function atomic(file, bytes, mode = fs.statSync(file, { throwIfNoEntry: false })?.mode) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = path.join(path.dirname(file), ".q4pi-" + randomUUID());
  try {
    fs.writeFileSync(tmp, bytes, { flag: "wx", mode: mode ?? 0o666 });
    if (mode != null) fs.chmodSync(tmp, mode & 0o7777);
    fs.renameSync(tmp, file);
  } finally {
    fs.rmSync(tmp, { force: true });
  }
}
// Keep dirty and untracked source files, binary contents, symlinks and modes.
// Store snapshots on disk; checkpoints do not duplicate the repository in the JS heap.
export function checkpoint(root) {
  const dir = fs.mkdtempSync(path.join(root, ".q4pi", "branch-"));
  const entries = files(root);
  const saved = new Set(entries),
    absent = new Set();
  const put = (from, to) => {
    fs.mkdirSync(path.dirname(to), { recursive: true });
    const st = fs.lstatSync(from);
    if (st.isSymbolicLink()) fs.symlinkSync(fs.readlinkSync(from), to);
    else if (st.isFile()) {
      fs.copyFileSync(from, to, fs.constants.COPYFILE_FICLONE);
      fs.chmodSync(to, st.mode & 0o7777);
    } else throw new Error("unsupported checkpoint entry: " + from);
  };
  const discard = () => fs.rmSync(dir, { recursive: true, force: true });
  try {
    for (const f of entries) put(local(root, f, true), path.join(dir, f));
  } catch (err) {
    discard();
    throw err;
  }
  return {
    discard,
    beforeWrite(input) {
      const file = local(root, input),
        rel = path.relative(root, file);
      if (saved.has(rel) || absent.has(rel)) return;
      // Ignored files are outside the eager snapshot, but an explicit edit to
      // one still needs its original content and mode for rollback.
      if (fs.existsSync(file) && !files(root).includes(rel)) {
        put(file, path.join(dir, rel));
        entries.push(rel);
        saved.add(rel);
      } else absent.add(rel);
    },
    restore() {
      const removedDirs = new Set();
      for (const f of new Set([...files(root), ...absent]))
        if (!saved.has(f)) {
          const target = local(root, f, true);
          const st = fs.lstatSync(target, { throwIfNoEntry: false });
          if (!st || st.isDirectory()) continue;
          fs.unlinkSync(target);
          for (let dir = path.dirname(f); dir !== "."; dir = path.dirname(dir)) removedDirs.add(dir);
        }
      for (const dir of [...removedDirs].sort((a, b) => b.length - a.length)) {
        if (!entries.some((f) => f.startsWith(dir + "/"))) {
          try {
            fs.rmdirSync(local(root, dir));
          } catch (e) {
            if (e.code !== "ENOTEMPTY" && e.code !== "ENOENT") throw e;
          }
        }
      }
      for (const f of entries) {
        const p = local(root, f, true),
          st = fs.lstatSync(p, { throwIfNoEntry: false });
        if (st?.isDirectory()) fs.rmdirSync(p);
        else if (st) fs.unlinkSync(p);
        put(path.join(dir, f), p);
      }
    },
  };
}
