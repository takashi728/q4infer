# Phase 4 compaction report

## Source counts

The comparison covers every file directly under `src/`. The baseline is tag `pre-compaction` at `0fbe0a8`. The candidate column is the verified Phase 4 source tree. Counts include comments and blank lines and use the same newline count as `wc -l`. A zero denotes an added or removed file.

| Scope | Baseline | Candidate | Net lines removed | Reduction | Limit | Lines over limit |
|---|---:|---:|---:|---:|---:|---:|
| All source | 7,798 | 6,165 | 1,633 | 20.94% | 3,899 | 2,266 |
| C++/CUDA excluding `.inc` | 6,448 | 5,914 | 534 | 8.28% | 3,224 | 2,690 |

**Both 50% deletion gates remain open.** The largest reduction comes from encoding the Unicode ranges. The kernel consolidation and shared generation path account for much of the remaining net deletion.

| File in `src/` | Baseline | Candidate | Change |
|---|---:|---:|---:|
| `bench.cpp` | 324 | 462 | +138 |
| `bench_agentic.cpp` | 196 | 0 | -196 |
| `bench_agentic.h` | 6 | 0 | -6 |
| `bench_profile.inc` | 109 | 109 | +0 |
| `chat.h` | 0 | 40 | +40 |
| `dflash.cpp` | 278 | 244 | -34 |
| `gguf.cpp` | 186 | 181 | -5 |
| `gguf.h` | 30 | 39 | +9 |
| `gpu.h` | 106 | 120 | +14 |
| `iq_grids.inc` | 88 | 88 | +0 |
| `json.h` | 240 | 248 | +8 |
| `kernels.cu` | 2,025 | 1,636 | -389 |
| `lilicorr.h` | 19 | 0 | -19 |
| `main.cpp` | 127 | 109 | -18 |
| `model.cpp` | 728 | 728 | +0 |
| `model.h` | 103 | 114 | +11 |
| `ple.cpp` | 61 | 61 | +0 |
| `ple.h` | 19 | 19 | +0 |
| `quant.cpp` | 56 | 29 | -27 |
| `quant.h` | 13 | 0 | -13 |
| `runtime.h` | 44 | 49 | +5 |
| `server.cpp` | 277 | 262 | -15 |
| `server.h` | 6 | 0 | -6 |
| `speculate.cpp` | 407 | 392 | -15 |
| `speculate.h` | 67 | 95 | +28 |
| `state.cpp` | 85 | 77 | -8 |
| `state.h` | 65 | 65 | +0 |
| `stream_parser.h` | 330 | 284 | -46 |
| `tokenizer.cpp` | 479 | 480 | +1 |
| `tokenizer.h` | 55 | 60 | +5 |
| `unicode_ranges.inc` | 1,153 | 54 | -1,099 |
| `unpack.cuh` | 116 | 120 | +4 |

## Implementation

- The tokenizer reconstructs 1,152 Unicode category ranges at compile time from gap, length and category fields. The tokenizer, JSON serializer and stream parser share UTF-8 scalar validation while retaining their individual malformed-input policies.
- The CUDA projections share packed weight decoding and vectorized integer dot products. The gate and up halves of an expert use the same projection as its down matrix, with a shared-memory join for SwiGLU. The number of tokens routed to each expert determines its accumulator count. The large-matrix tensor-core path, CUDA Graphs and host-resident PLE remain active.
- Trunk, MTP and DFlash share parameter loading, scratch allocation, vocabulary projection and full-logit export. The speculative verifier receives the full target head with the repair adapter. DFlash conditioning and diffusion share query/key normalization and rotation.
- The server, CLI and benchmarks use one committed-token emission loop. Both benchmark workloads use the same warm-up and median timing code. The prefix cache tracks bytes and recency per session, so eviction can select a victim without scanning every snapshot in every radix tree.

## Verification

- A fresh Release configuration and clean build completed with GCC 16.2.1 and CUDA 13.5.79 targeting `sm_120a`. CTest passed all 11 suites in 49.38 seconds. All 46 names in the bug ledger appeared in the passing CTest transcript. The property header compilation test follows the consolidated headers.
- The standalone Z3 run proved all 53 obligations UNSAT. The historical CTest run also reproduced 15 pre-fix SAT witnesses. Changes to the proof script update source-symbol references.
- An exhaustive comparison of the compiled Unicode classifier against the tagged ranges matched at all 1,114,112 code points.
- A separate instrumented run compared the committed token IDs for the Python edit and all five Pi prompts against executables built from the tag. All six token sequences matched exactly. Instrumentation was confined to temporary benchmark copies, and the performance measurements below used the normal Release executables.

## RTX 5090 measurements

The real-weight benchmark loaded both published AD-IQ4_XS shards, the Repair LoRA and the Q8_0 DFlash2 companion. Rates are committed output tokens per second, measured as the median of three warmed single-stream runs. Generation stopped at EOS or the completed named tool call within the requested 256-token limit.

| Real workload | Output tokens | Baseline tok/s | Candidate tok/s |
|---|---:|---:|---:|
| T=1 | 41 | 174.173 | 177.66 |
| MTP K=15 | 41 | 152.397 | 154.529 |
| suffix + MTP K=15 | 41 | 384.71 | 396.356 |
| DFlash2 K=15 | 41 | 358.145 | 373.035 |
| suffix + DFlash2 K=15 | 41 | 406.375 | 418.61 |
| Pi file edit | 71 | 192.063 | 198.312 |
| Pi multi-hunk refactor | 69 | 362.173 | 368.583 |
| Pi JSON tool call | 35 | 192.914 | 199.254 |
| Pi shell helper edit | 131 | 738.429 | 753.43 |
| Pi shell helper, raw file response | 131 | 770.549 | 786.704 |
| Pi four-turn aggregate | 306 | 332.964 | 341.994 |

The four-turn Pi aggregate excludes the fresh-session shell response. The JSON call emitted the requested edit arguments. Both shell responses comprise 131 tokens, and the fresh-session file matches the requested edit up to its final line feed.

| Synthetic workload | Output tokens | Baseline tok/s | Candidate tok/s |
|---|---:|---:|---:|
| T=1 | 48 | 176.479 | 179.84 |
| MTP K=15 | 48 | 60.3424 | 61.2945 |
| suffix + MTP K=15 | 48 | 661.76 | 673.223 |
| DFlash2 K=15 | 48 | 85.0927 | 88.5964 |
| suffix + DFlash2 K=15 | 48 | 537.135 | 548.308 |

| Telemetry | Real baseline | Real candidate | Synthetic baseline | Synthetic candidate |
|---|---:|---:|---:|---:|
| Engine allocation (MiB) | 23118 | 23118 | 23114 | 23114 |
| Pinned PLE (bytes) | 12800286720 | 12800286720 | 12800286720 | 12800286720 |
| Cold prefill and first token (ms) | 126.459 | 126.755 | 31.3946 | 30.8473 |
| DDR5 restore and first token (ms) | 7.75709 | 7.65048 | 7.39951 | 7.21841 |
| Restored prefix (tokens) | 95 | 95 | 8 | 8 |
| Target verification replay (positions/s) | 917.001 | 927.362 | 1096.21 | 1100.96 |
| Final VRAM used/free (MiB) | 24098.4/8072.62 | 24096.4/8074.62 | 23988.4/8182.62 | 23986.4/8184.62 |
| Pi prefix snapshot storage (MiB) | 508.265 | 508.265 | — | — |

The tagged Python edit measured 406.375 tok/s on this host. The absolute gates for the candidate are 408 tok/s for that edit and 700 tok/s for each shell edit.

One intermediate clean build measured 396.443 tok/s on the Python edit. It reduced every floating-point row accumulator before writing any output. Reducing and storing each completed row in the same loop restored throughput to 418.610 tok/s. The intermediate and final MoE event timings were 1.35710 and 1.22807 ms per committed token.

### Hybrid Python profile

CUDA event time in milliseconds per committed output token, from a separate profiled pass after timing.

| Section | Baseline | Candidate |
|---|---:|---:|---:|
| DFlash conditioning | 0.0310439 | 0.0271953 |
| DFlash draft | 0.092391 | 0.087872 |
| DeltaNet | 0.393936 | 0.379759 |
| HC | 0.459612 | 0.414568 |
| LM head | 0.122546 | 0.127157 |
| MoE | 1.22181 | 1.22807 |
| PLE | 0.0152929 | 0.0152336 |
| QSA | 0.134996 | 0.128466 |
| embedding | 0.00147746 | 0.001408 |

The target verification replay consumes a known continuation. The committed-output tables above measure generation.

## Reproduction

```sh
cmake --preset release --fresh
cmake --build build --clean-first -j
ctest --test-dir build --output-on-failure
.venv/bin/python formal/verify_invariants.py
./build/q4infer_bench \
  --model models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf \
  --lora models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --proposal-head optimized --draft-tokens 15 --tokens 256 --profile 1
./build/q4infer_bench --draft-tokens 15 --tokens 48
wc -l src/*
wc -l src/*.{cpp,cu,cuh,h}
```
