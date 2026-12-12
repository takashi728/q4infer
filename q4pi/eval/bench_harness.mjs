// Run with Q4INFER_URL=http://127.0.0.1:PORT/v1 node q4pi/eval/bench_harness.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { Agent } from "../src/agent.mjs";
import { Client } from "../src/client.mjs";

const base = process.env.Q4INFER_URL || "http://127.0.0.1:8080/v1";
const client = new Client(base),
  results = [];
const noise =
  Array.from(
    { length: 210 },
    (_, i) => `// Historic migration ${i + 1}: previously deployed profiles retain their public identifiers.`,
  ).join("\n") + "\n";
const tasks = [
  {
    name: "retry policy",
    goals: [
      "Debug the retry scheduler. Customers see retry delays exceed the cap and HTTP 429 is incorrectly terminal. Preserve all other decisions. Start with node check.mjs to reproduce, inspect source via read, use edit for changes and verify.",
    ],
    files: {
      "retry.mjs":
        noise +
        "export function nextDelay(attempt, base, cap) {\n  return Math.min(base, cap) * 2 ** attempt;\n}\n",
      "status.mjs": "export function retryable(status) {\n  return status >= 500 && status <= 599;\n}\n",
      "schedule.mjs":
        "import { nextDelay } from './retry.mjs';\nimport { retryable } from './status.mjs';\nexport const schedule = (status, attempt) => retryable(status) ? nextDelay(attempt, 250, 3000) : null;\n",
    },
    checks: `const {schedule}=await import('./schedule.mjs');const {nextDelay}=await import('./retry.mjs');const {retryable}=await import('./status.mjs');assert.equal(schedule(429,0),250);assert.equal(schedule(503,5),3000);assert.equal(schedule(404,0),null);`,
    hidden: `for(const s of [200,408,428,429,430,499,500,599,600])assert.equal(retryable(s),s===429||(s>=500&&s<=599));for(let i=0;i<10;i++)assert.equal(nextDelay(i,37,96),Math.min(96,37*2**i));`,
  },
  {
    name: "key normalization",
    goals: [
      "Consolidate duplicated key normalization across cache.mjs, queue.mjs and report.mjs into a named export normalizeKey in keys.mjs. Preserve all public functions and current behavior. Use read/edit for the source and run node check.mjs.",
      "Follow-up: normalize spaces and tabs inside each key to one hyphen. Keep case folding and trimming. Verify all three consumers share the change.",
    ],
    files: {
      "keys.mjs": "// Shared key utilities.\n",
      ...Object.fromEntries(
        ["cache", "queue", "report"].map((n, i) => [
          n + ".mjs",
          (i === 1 ? noise : "") +
            `export function ${n}Key(input) {\n  return input.trim().toLowerCase();\n}\n`,
        ]),
      ),
    },
    checks: `for(const name of ['cache','queue','report']){const mod=await import('./'+name+'.mjs');assert.equal(mod[name+'Key'](' AbC  '),'abc');}`,
    hidden: `const {normalizeKey}=await import('./keys.mjs');assert.equal(normalizeKey(' One \\t Two '),'one-two');for(const n of ['cache','queue','report']){const m=await import('./'+n+'.mjs');assert.equal(m[n+'Key'](' A  B '),'a-b');assert.match((await import('node:fs')).readFileSync(n+'.mjs','utf8'),/import[^;]*normalizeKey[^;]*keys\\.mjs/);}`,
  },
];
const variants = [
  ["FHA", "fha", false],
  ["EoCC", "eocc", false],
  ["SAC", "sac", false],
  ["q4pi", "eocc", true],
];
function sandbox(root) {
  return [
    "bwrap",
    "--die-with-parent",
    "--new-session",
    "--unshare-all",
    "--clearenv",
    "--setenv",
    "PATH",
    "/usr/bin:/bin",
    "--ro-bind",
    "/usr",
    "/usr",
    "--symlink",
    "usr/bin",
    "/bin",
    "--symlink",
    "usr/lib",
    "/lib",
    "--symlink",
    "usr/lib",
    "/lib64",
    "--proc",
    "/proc",
    "--dev",
    "/dev",
    "--tmpfs",
    "/tmp",
    "--bind",
    root,
    "/work",
    "--ro-bind",
    path.join(root, ".q4pi"),
    "/work/.q4pi",
    "--chdir",
    "/work",
    "--",
  ];
}
for (const [variant, regime, codesign] of variants)
  for (const task of tasks) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "q4pi-eval-"));
    for (const [name, text] of Object.entries(task.files)) fs.writeFileSync(path.join(root, name), text);
    const imports = "import assert from 'node:assert/strict';\n";
    fs.writeFileSync(
      path.join(root, "check.mjs"),
      imports +
        `for(let i=0;i<160;i++) console.log('build: validated generated configuration row',i);\n` +
        task.checks +
        "console.log('checks passed');\n",
    );
    const launcher = sandbox(root);
    const start = performance.now();
    const agent = new Agent({
      root,
      goal: task.goals[0],
      regime,
      codesign,
      threshold: 3000,
      verify: "node check.mjs",
      client,
      launcher,
      onEvent: (e) => {
        if (e.type === "tool")
          console.error(variant, task.name, e.name, e.code ?? "", e.preview.slice(0, 100));
      },
    });
    let error;
    try {
      for (const [i, g] of task.goals.entries()) {
        if (i) agent.followup(g);
        await agent.run(18);
        if (task.goals.length > 1 && i === 0) {
          const midpoint = spawnSync(
            launcher[0],
            [
              ...launcher.slice(1),
              "node",
              "--input-type=module",
              "-e",
              imports +
                task.checks +
                "const {normalizeKey}=await import('./keys.mjs');assert.equal(normalizeKey(' A B '),'a b');",
            ],
            { encoding: "utf8", timeout: 15000 },
          );
          if (midpoint.status !== 0)
            throw new Error("first milestone failed: " + midpoint.stderr.slice(0, 300));
        }
      }
    } catch (e) {
      error = e.message;
    }
    const elapsed = (performance.now() - start) / 1000;
    const judged = spawnSync(
      launcher[0],
      [...launcher.slice(1), "node", "--input-type=module", "-e", imports + task.checks + task.hidden],
      { encoding: "utf8", timeout: 15000 },
    );
    const calls = agent.calls,
      sum = (k) => calls.reduce((n, c) => n + c[k], 0);
    const row = {
      variant,
      task: task.name,
      passed: judged.status === 0 && !error,
      checks_passed: judged.status === 0,
      error,
      judge: judged.stderr?.slice(0, 800),
      peak: Math.max(0, ...calls.map((c) => c.context_used)),
      prompt: sum("prompt_tokens"),
      output: sum("completion_tokens"),
      seconds: elapsed,
      decode_ms: sum("decode_ms"),
      accepted: sum("accepted"),
      verified: sum("verified"),
      cached: sum("cached_tokens"),
      compactions: agent.context.compactions,
      calls: calls.length,
      branch_requests: calls.filter((c) => c.branched).length,
      branch_hits: calls.filter((c) => c.branched && c.cached_tokens > 0).length,
    };
    console.log(JSON.stringify(row));
    results.push(row);
    await agent.close();
    fs.rmSync(root, { recursive: true, force: true });
  }

for (const [variant] of variants) {
  const rows = results.filter((r) => r.variant === variant),
    sum = (k) => rows.reduce((n, r) => n + r[k], 0);
  console.error(
    JSON.stringify({
      variant,
      passed: rows.filter((r) => r.passed).length,
      tasks: rows.length,
      peak_context: Math.max(...rows.map((r) => r.peak)),
      total_tokens: sum("prompt") + sum("output"),
      seconds: sum("seconds"),
      committed_tok_s: (sum("output") * 1000) / sum("decode_ms"),
      end_to_end_tok_s: sum("output") / sum("seconds"),
      accepted_percent: (100 * sum("accepted")) / sum("verified"),
      cached_tokens: sum("cached"),
    }),
  );
}
