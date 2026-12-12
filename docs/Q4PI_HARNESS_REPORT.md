# q4pi harness ablation on RTX 5090

This experiment measures a local coding agent over two fresh repositories per configuration. Each run used the published AtomicChat Qwen4-35B-A3B AD-IQ4_XS split checkpoint, Repair LoRA and Q8_0 DFlash2 on one RTX 5090. The server used 65,536 native context slots, the optimized proposal head and a maximum of 15 draft tokens. The host ran Node v26.12.1 with zero external npm dependencies in the harness.

EoCC summarizes at a threshold, SAC updates a bounded semantic state after an action, and selective reading retrieves evidence from an external record. q4pi implements those mechanisms in the harness around the existing Qwen checkpoint. The evaluation uses local fixtures and its own executable checks. [Belcak et al., sections 2.4 and 5](https://arxiv.org/html/2611.05306v1)

## Results

A task pass requires the agent to return a final answer within 18 action turns per user instruction and pass the independent repository checks. The refactor must also pass its intermediate milestone. The separate final-checks column reports the outcome of executing the independent final assertions even when the loop exhausted its budget.

| Configuration | Task passes | Final checks | Peak context | Prompt + output tokens | Wall seconds | Committed decode tok/s | End-to-end tok/s | Draft acceptance | Cached prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FHA | 2/2 (100%) | 2/2 | 10,798 | 111,594 | 37.702563 | 156.17 | 57.85 | 69.87% | 90,756 |
| EoCC | 2/2 (100%) | 2/2 | 3,083 | 61,500 | 45.052588 | 147.99 | 74.16 | 65.21% | 38,727 |
| SAC | 0/2 (0%) | 1/2 | 2,853 | 137,295 | 139.124790 | 167.79 | 81.02 | 68.73% | 60,544 |
| q4pi | 0/2 (0%) | 1/2 | 3,366 | 115,576 | 86.075984 | 160.51 | 56.93 | 68.79% | 61,459 |

Peak is the largest server-reported `context_used` for any request. Prompt totals include cache hits and repeated prefills. Output totals include reasoning, tool syntax, summaries and final answers as counted by q4infer. Committed decode rate divides total completion tokens by summed server decode time. End-to-end rate uses harness wall time, including tool execution, compaction, prefix restoration and the intermediate milestone. The final independent judge and session cleanup run after the timer stops. Acceptance divides total accepted by total verified draft positions. Summary inference is charged in every metric.

EoCC completed both tasks with a 71.4% smaller peak context than FHA. FHA had the shortest total wall time. SAC and full co-design each produced a correct retry repair but exhausted the turn budget before returning a final answer. Both also exhausted the budget on the refactor; the final whitespace-normalization assertion failed. The full configuration saw cached prefixes on five of eight requests carrying a parent header. The comparison covers one measured run per task and configuration.

## Per-task counters

Times below retain nanosecond wall-clock resolution and the server's accumulated decode milliseconds. A branch hit is a request carrying the parent header that reported a positive cached prefix.

| Configuration | Task | Pass | Final checks | Calls | Compactions | Branch hits/requests | Peak | Prompt | Output | Cached | Accepted/verified | Decode ms | Wall seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FHA | retry policy | yes | yes | 7 | 0 | 0/0 | 8,519 | 42,931 | 824 | 34,805 | 577/826 | 5374.584527 | 15.561866683 |
| FHA | key normalization | yes | yes | 10 | 0 | 0/0 | 10,798 | 66,482 | 1,357 | 55,951 | 944/1351 | 8591.032940 | 22.140696554 |
| EoCC | retry policy | yes | yes | 6 | 0 | 0/0 | 2,711 | 11,181 | 661 | 8,712 | 474/660 | 3667.774328 | 6.663033677 |
| EoCC | key normalization | yes | yes | 22 | 4 | 0/0 | 3,083 | 46,978 | 2,680 | 30,015 | 1702/2677 | 18907.425270 | 38.389554157 |
| SAC | retry policy | no | yes | 36 | 18 | 0/0 | 2,853 | 68,701 | 4,788 | 31,976 | 3042/4766 | 33659.550536 | 74.389935055 |
| SAC | key normalization | no | no | 36 | 18 | 0/0 | 2,205 | 57,322 | 6,484 | 28,568 | 4657/6436 | 33521.182218 | 64.734854953 |
| q4pi | retry policy | no | yes | 25 | 7 | 2/3 | 3,366 | 60,970 | 3,192 | 34,058 | 2150/3183 | 20791.885751 | 51.432513936 |
| q4pi | key normalization | no | no | 23 | 5 | 3/5 | 3,145 | 49,706 | 1,708 | 27,401 | 1213/1706 | 9735.160154 | 34.643470446 |

- SAC, retry policy: action turn limit reached. Final repository assertions passed.
- SAC, key normalization: action turn limit reached. Final repository assertions failed.
- q4pi, retry policy: action turn limit reached. Final repository assertions passed.
- q4pi, key normalization: action turn limit reached. Final repository assertions failed.

## Workloads and controls

- **Retry scheduler.** Locate two interacting defects in backoff and HTTP status classification. The public command emits 160 build-log lines. The independent judge checks the 429 exception, 5xx boundaries, unaffected statuses and ten backoff attempts with a different base and cap.
- **Key normalization.** Move three consumers onto one shared helper across four source files while preserving original behavior. A follow-up changes the treatment of internal spaces and tabs. The judge checks the shared export, consumer imports and outputs. One module in each workload has 210 lines of migration comments before the implementation.
- **FHA** uses raw file reads and command output, full conversation history and fixed low effort. **EoCC** uses selective observations and threshold compaction. **SAC** executes one environment action per context and requests a short state update. **q4pi** uses EoCC with selective observations, source proposals, adaptive effort and a branch-backed verification hook after edits and writes. The baseline configurations omit the branch tool and out-of-band sources. All use the same speculative engine.
- The measured EoCC threshold is 3,000 estimated tokens to exercise compaction on these small repositories. The CLI default is 10,000. Inference is greedy. Each action request allows 1,536 output tokens; each summary allows 384. Runs use fresh files and session IDs. The server stays up across the fixed configuration order, so later runs can reuse initialized CUDA graphs. Each task/configuration has one measured trial. The two-task pass fractions are descriptive and settings change together.

## Reproduction

From the repository root, start the server in one terminal and run the evaluation in another. The evaluator creates disposable workspaces. Its Bash commands and independent judges run inside Bubblewrap with the workspace mounted writable, the journal read-only and networking unshared.

```sh
./build/q4infer --ctx 65536 --port 8080 --spec hybrid --draft-tokens 15 \
  --proposal-head optimized \
  --model models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf \
  --lora models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf

Q4INFER_URL=http://127.0.0.1:8080/v1 node q4pi/eval/bench_harness.mjs
```

Across 31 local process launches each, the executable's median time to `--help` exit was 18.12 ms and median time to the first REPL prompt was 26.64 ms. The slowest observed prompt took 28.28 ms. The prompt measurement used an empty workspace and stopped timing before sending the first task. Repository indexing and model inference begin with a task.

A separate real-weight headless CLI smoke test used the read tool to recover a workspace-specific build identifier and emitted both JSON telemetry and the correct final answer.

The Release build passed all 13 CTest suites, including `q4pi_unit` and `q4pi_live`. The live fixture checked streamed reasoning, content, tool arguments, telemetry, parent prefix reuse and child survival after clearing the parent. The standalone engine proof runner returned UNSAT on all 58 invariants. [Harness usage](../q4pi/README.md)
