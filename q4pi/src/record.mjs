import fs from "node:fs";
import path from "node:path";

export function numbered(text, query = "", start = 1, end = Infinity, limit = Infinity) {
  if (
    !Number.isSafeInteger(start) ||
    start < 1 ||
    !(end === Infinity || Number.isSafeInteger(end)) ||
    end < start
  )
    throw new Error("expected a 1-based inclusive line range");
  const lines = text.split("\n");
  if (lines.at(-1) === "") lines.pop();
  const hits = [];
  for (let i = start - 1; i < Math.min(end, lines.length) && hits.length < limit; i++)
    if (!query || lines[i].toLowerCase().includes(query.toLowerCase())) hits.push(`${i + 1}: ${lines[i]}`);
  return hits.join("\n");
}

// Byte offsets index only complete records. Reopening scans newlines without loading the transcript.
export class RecordStore {
  #offsets = [0];
  constructor(root) {
    const dir = path.join(root, ".q4pi");
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    if (!fs.lstatSync(dir).isDirectory()) throw new Error("record directory must be a workspace directory");
    this.file = path.join(dir, "record.jsonl");
    this.fd = fs.openSync(
      this.file,
      fs.constants.O_CREAT | fs.constants.O_APPEND | fs.constants.O_RDWR | fs.constants.O_NOFOLLOW,
      0o600,
    );
  }
  close() {
    fs.closeSync(this.fd);
  }
  #refresh(forAppend = false) {
    const size = fs.fstatSync(this.fd).size;
    let at = this.#offsets.at(-1);
    if (at > size) throw new Error("record was truncated");
    if (at === size) return;
    const buf = Buffer.allocUnsafe(64 * 1024);
    while (at < size) {
      const n = fs.readSync(this.fd, buf, 0, Math.min(size - at, buf.length), at);
      if (!n) throw new Error("unexpected end of record");
      for (let i = 0; i < n; ++i) if (buf[i] === 10) this.#offsets.push(at + i + 1);
      at += n;
    }
    if (forAppend && this.#offsets.at(-1) !== size) throw new Error("incomplete record at end of journal");
  }
  append(kind, text, meta = {}) {
    const lock = this.file + ".lock";
    const deadline = Date.now() + 3000;
    for (;;) {
      try {
        fs.mkdirSync(lock);
        break;
      } catch (error) {
        if (error.code !== "EEXIST" || Date.now() >= deadline) throw error;
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10);
      }
    }
    try {
      this.#refresh(true);
      const record_id = this.#offsets.length;
      const row = Buffer.from(JSON.stringify({ record_id, kind, text, meta }) + "\n");
      fs.writeFileSync(this.fd, row);
      fs.fsyncSync(this.fd);
      this.#offsets.push(this.#offsets.at(-1) + row.length);
      return record_id;
    } finally {
      fs.rmdirSync(lock);
    }
  }
  get(id) {
    this.#refresh();
    if (!Number.isSafeInteger(id) || id <= 0 || id >= this.#offsets.length)
      throw new Error("unknown record_id");
    const at = this.#offsets[id - 1],
      data = Buffer.allocUnsafe(this.#offsets[id] - at);
    let n = 0;
    while (n < data.length) {
      const read = fs.readSync(this.fd, data, n, data.length - n, at + n);
      if (!read) throw new Error("incomplete record");
      n += read;
    }
    const row = JSON.parse(data.toString());
    if (row.record_id !== id) throw new Error("record order mismatch");
    return row;
  }
  recall(id, query, start, end) {
    if (id != null) return numbered(this.get(id).text, query, start, end);
    if (!query) throw new Error("supply a record_id or search query");
    this.#refresh();
    const hits = [];
    for (let i = this.#offsets.length - 1; i > 0 && hits.length < 32; --i) {
      const row = this.get(i),
        match = numbered(row.text, query, start, end, 1);
      if (match) hits.push(`record ${i} (${row.kind}) ${match.slice(0, 240)}`);
    }
    return hits.join("\n");
  }
}
