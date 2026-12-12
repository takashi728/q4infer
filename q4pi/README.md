# q4pi

q4pi is a local Node 26 coding harness for q4infer. Start the engine, then run the executable from the workspace to edit. It has no npm runtime dependencies.

```sh
q4pi/bin/q4pi --root /path/to/repo --task 'Fix the failing parser test' --verify 'node --test'
q4pi/bin/q4pi --root /path/to/repo --regime sac
q4pi/bin/q4pi --root /path/to/repo --task 'Explain the serializer' --json
```

The default endpoint is `http://127.0.0.1:8080/v1`. Set `Q4INFER_URL` or pass `--url` to use another q4infer instance. In the REPL, enter a follow-up to continue the same task or `/exit` to finish. The terminal streams text and prints inference counters after each request. JSON mode emits incremental `delta`, per-call `stats`, tool outcomes and a final answer.

## What enters the model context

| Regime | Active context |
|---|---|
| `eocc` (default) | Append turns until the estimated context reaches `--threshold` (default 10,000). Resume with the recorded state and the two most recent turns. |
| `sac` | Update the semantic state locally after each action turn. Keep the entire last tool batch, including grouped reads and their observations. |
| `fha` | Retain the conversation and raw reads up to the engine's configured context limit. |

The system instructions, ordered tool schemas, initial repository outline and first user goal stay fixed across compactions and follow-ups. The current goal, evidence, plan, modified files, hypotheses, failed approaches and record references occupy a separate state message. Compaction archives the full state index and renders a bounded view with a record ID for recall. Reads record the path, observed line ranges and declarations. The threshold uses UTF-8 bytes divided by three as a token estimate. The HUD uses actual server token counts.

A read of more than 120 lines ordinarily returns a declaration outline and relevant numbered excerpts. Use an explicit line range for exact text, or `recall` for archived evidence. Recent file contents and diffs also enter a deduplicated 64 KiB proposal budget through `speculate_sources`. The server bills only the visible prompt. Changes of reasoning effort can reduce cache hits because the q4infer chat template places effort before its tool declarations.

## Tools and checkpoints

- `read`, `outline`, `grep` and `find` inspect workspace files. Read and recall line numbers are one-based and inclusive. Git workspaces use tracked and non-ignored files for discovery.
- `edit` requires a unique exact match. `write` creates or replaces a file. Both use same-directory atomic rename, return unified diff feedback and archive the complete diff.
- `bash` runs under the local user's shell permissions. The journal stores stdout, stderr, exit status and timeout status. The default deadline is 30 seconds. Long output is distilled for selective regimes.
- `finish` submits a model-authored answer as a standalone tool action. It uses the same completion check as a prose answer.
- `branch` accepts `checkpoint`, `rollback` or `commit` and an optional label. A child uses a new server session with `x-branch-from`. Rollback restores workspace files, the semantic state, working window, source hints and parent session. The journal keeps the history of the attempt. A named rollback can unwind nested checkpoints.
- A checkpoint includes tracked and non-ignored regular files and symlink entries, including dirty and untracked source. Explicit writes to ignored files also save their preimages. Ignored build products created by shell commands are outside the snapshot. The agent expects exclusive use of the working files during a rollback.
- Pass `--verify COMMAND` to checkpoint before the first edit or write. A final answer with pending changes triggers the command. Running that exact command successfully through Bash also satisfies the gate until the next edit. On failure the agent receives the exit status, output and record ID and retries with high reasoning effort. Two failed checks on an automatic checkpoint roll it back. A passing check commits the automatic checkpoint. Finish or exit clears the harness's server sessions.

The workspace journal is `.q4pi/record.jsonl`. The record API appends and fsyncs numbered records. It seeks by byte offset for ID lookup. A query without an ID searches newest records first. The file and checkpoints are ordinary user-owned storage; the CLI's local shell has the same filesystem privileges as its operator.

## Verification

```sh
node --test q4pi/tests/test_q4pi.mjs
ctest --test-dir build -R q4pi --output-on-failure
Q4INFER_URL=http://127.0.0.1:8080/v1 node q4pi/eval/bench_harness.mjs
```

The harness uses Node built-ins, Bash, POSIX `diff`, and Git when available. The Linux evaluation additionally uses Bubblewrap for isolated command execution. It prints one JSON observation per task on stdout and progress and configuration totals on stderr. [RTX 5090 ablation and reproduction details](../docs/Q4PI_HARNESS_REPORT.md)
