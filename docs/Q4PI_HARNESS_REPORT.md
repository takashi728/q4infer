# q4pi harness ablation on RTX 5090

Full q4pi passed 3/3 tasks in 37.57 seconds. FHA passed 3/3 in 140.51 seconds. Full q4pi reduced the largest active context by 92.2% and aggregate wall time by 73.3% (3.74× speedup). EoCC was the fastest configuration at 26.96 seconds.

## Measured results

| Configuration | Tasks passed | Final checks passed | Peak context tokens | Prompt + output tokens | Wall seconds | Committed decode tok/s | End-to-end tok/s | Draft acceptance | Cached prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FHA | 3/3 | 3/3 | 59,522 | 340,767 | 140.509639 | 138.62 | 20.06 | 69.12% | 258,111 |
| EoCC | 3/3 | 3/3 | 3,946 | 53,951 | 26.964321 | 174.49 | 96.28 | 70.89% | 41,454 |
| SAC | 3/3 | 3/3 | 3,896 | 59,102 | 61.131704 | 150.54 | 65.84 | 66.83% | 24,576 |
| q4pi | 3/3 | 3/3 | 4,652 | 68,138 | 37.569373 | 177.75 | 71.41 | 71.71% | 46,405 |

Each configuration ran once per task, in fresh workspaces and sessions, on the same running server during the reported trial. A pass requires a final model answer within 18 action turns per instruction, the intermediate milestone where applicable, and the independent judge. The wall clock includes workspace indexing, inference, tools and the intermediate milestone. It stops before the final judge and session cleanup. The peak is the largest server-reported `context_used`. Token totals include cached input, tool calls and reasoning. Committed decode rate divides completion tokens by summed server decode time. Draft acceptance divides accepted by verified draft positions.

## Per-task measurements

| Configuration | Task | Passed | Calls | Compactions | Parent hits/requests | Peak | Prompt | Output | Cached | Accepted/verified | Decode ms | Wall seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FHA | retry policy | yes | 5 | 0 | 0/0 | 10,175 | 34,472 | 698 | 24,604 | 492/694 | 4402.382163 | 16.724822205 |
| FHA | key normalization | yes | 10 | 0 | 0/0 | 11,013 | 73,856 | 1,251 | 63,063 | 861/1243 | 8067.020709 | 21.992066236 |
| FHA | prepaid zone tariffs | yes | 6 | 0 | 0/0 | 59,522 | 229,621 | 869 | 170,444 | 583/864 | 7859.676839 | 101.792750426 |
| EoCC | retry policy | yes | 5 | 0 | 0/0 | 2,986 | 10,508 | 649 | 7,774 | 456/645 | 3765.297627 | 7.027522818 |
| EoCC | key normalization | yes | 10 | 0 | 0/0 | 3,946 | 25,919 | 1,169 | 22,173 | 848/1161 | 6197.019295 | 10.925618161 |
| EoCC | prepaid zone tariffs | yes | 6 | 0 | 0/0 | 3,682 | 14,928 | 778 | 11,507 | 525/774 | 4915.058933 | 9.011180401 |
| SAC | retry policy | yes | 4 | 3 | 0/0 | 2,596 | 7,827 | 621 | 3,072 | 439/615 | 3532.857808 | 8.826162346 |
| SAC | key normalization | yes | 10 | 9 | 0/0 | 2,667 | 20,629 | 1,079 | 9,216 | 776/1072 | 5850.543957 | 18.543296999 |
| SAC | prepaid zone tariffs | yes | 10 | 9 | 0/0 | 3,896 | 26,621 | 2,325 | 12,288 | 1458/2313 | 17353.338667 | 33.762245127 |
| q4pi | retry policy | yes | 5 | 0 | 1/2 | 3,197 | 11,336 | 769 | 6,411 | 556/765 | 4271.558972 | 9.826118636 |
| q4pi | key normalization | yes | 10 | 0 | 2/2 | 3,809 | 25,973 | 1,033 | 20,642 | 734/1025 | 5751.946175 | 12.104372821 |
| q4pi | prepaid zone tariffs | yes | 9 | 0 | 1/1 | 4,652 | 28,146 | 881 | 19,352 | 621/875 | 5071.139913 | 15.638882020 |

A parent hit is a request carrying `x-branch-from` and reporting a positive cached prefix. A compaction updates local state and makes zero inference requests. Selective reads kept the EoCC and full q4pi runs below their compaction threshold on these fixtures. SAC compacted after every action batch.

A separate real-weight EoCC probe forced compaction after three observations and a long initial request. It retained the last two observations and restored 3,072 cached tokens. The original prompt contained 3,881 tokens and the compacted prompt contained 3,918, including the new state note. Referencing the pinned goal removed a redundant copy that had previously expanded this prompt to 7,651 tokens. The live CTest also verifies reuse of a 1,024-token checkpoint that falls inside the initial goal.

## Workloads

- **Retry policy** repairs capped backoff and HTTP 429 handling. The public check emits 160 build-log lines. The independent judge exercises the retry classification boundaries and ten attempts with different delay parameters.
- **Key normalization** moves three consumers onto a shared export, with a separate follow-up changing internal whitespace. A midpoint judge requires the original whitespace behavior. The final judge checks consumer imports, the shared export and behavior across all three consumers.
- **Prepaid zone tariffs** audits six 519-line carrier modules, each with a published 512-zone rate table. Two adapters charge the fallback tariff for zero-cent deliveries. The task requests a read of every carrier and starts with a 400-line integration log. The independent judge checks all 3,072 rates and custom fallbacks on missing zones.

## Controls and interpretation

FHA retains raw reads, full command output and conversation history. EoCC uses selective reads and compacts at 6,000 estimated tokens, retaining two turns. SAC presents the most recent action batch with its observations and a bounded view of the evidence index. The full configuration adds out-of-band source speculation, adaptive reasoning effort and branch-backed completion verification to EoCC. All configurations can run the public verifier through Bash. The full configuration also runs it automatically if a model offers a final answer with unchecked edits. The CLI default EoCC threshold is 10,000. [Harness usage](../q4pi/README.md)

The original two-task run at `6074184` recorded 2/2 for FHA and EoCC and 0/2 for SAC and full q4pi. EoCC previously peaked at 3,083 tokens against FHA’s 10,798. That revision also measured median CLI launch to help at 18.12 ms and to the first REPL prompt at 26.64 ms over 31 launches each. Startup was outside this evaluation. The present comparison uses three tasks, so timing and context reductions use the FHA baseline from this run.

An initial three-task tuning run exposed repeated verification commands after successful edits. The harness now distinguishes a wrapped shell invocation from a passing verifier, identifies repeated successful commands, and accepts a standalone `finish` action through the same gate as a prose answer. Both forms carry the model's own final answer and count toward the turn budget. Hidden judge outcomes are unavailable to the agent.

The preceding full run also passed all 12 cells and measured 37.48 seconds for full q4pi against 140.25 seconds for FHA. The tables report the subsequent run after the long-goal fix. These three controlled fixtures compare the configurations together. Attributing a speedup to an individual feature requires separate ablations. [Paper mechanics](https://arxiv.org/html/2611.05306v1)

## Reproduction

The measured server used the published split AD-IQ4_XS target, Repair LoRA and Q8_0 DFlash2 companion on a single RTX 5090. The host used Node v26.12.1. All configurations used greedy inference, the optimized proposal head, 15 draft positions, 65,536 context slots and at most 1,536 output tokens per action. The evaluator runs FHA, EoCC, SAC and full q4pi in that order. Shell commands and judges run inside Bubblewrap with a writable fixture, read-only journal and isolated networking.

```sh
./build/q4infer --ctx 65536 --port 8080 --spec hybrid --draft-tokens 15 \
  --proposal-head optimized \
  --model models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf \
  --lora models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf

Q4INFER_URL=http://127.0.0.1:8080/v1 node q4pi/eval/bench_harness.mjs
ctest --test-dir build --output-on-failure
.venv/bin/python formal/verify_invariants.py
```

All 13 CTest suites passed, including 18 q4pi unit cases and the live SSE and cache test. The standalone solver returned UNSAT for the negation of each of the 58 engine invariants.
