# Phase 1 bring-up ledger

| ID | Area | Observed issue or failing assumption | Root cause and fix | Regression to preserve | Property Test |
|---|---|---|---|---|---|
| BUG-01 | GGUF names | The final mixer could be missed when resolving the design's `hc_head_*` names. | The published trunk header names it `output_hc_*`. Resolve that spelling and the alternate spelling. MTP uses `nextn.hc_head_*`. | A split model with the production spelling has the same logits as the NumPy head. | `hc_alias_logits` |
| BUG-02 | EOS | Treating the PLE reset ID as the generation stop ID would continue past the assistant turn. | Shard 1 specifies tokenizer EOS 248046 and PLE EOS 248044. Read the two metadata fields separately. | Generate an EOS and hash windows containing EOS, including EOS as the current token. | `separate_eos` |
| BUG-03 | Pinning | The first full allocation failed with CUDA “operation not supported”. | This driver reports host registration support and no read-only registration support. Use a private, writable mmap with a read-only file descriptor, register the pages with the mapped flag, and expose const tensor views. | Read from a pinned, non-page-aligned shard tensor and verify the file contents are unchanged. | `pinned_rows_readonly` |
| BUG-04 | Quantization | The name AD-IQ4_XS underestimated the variety of required GPU kernels. | The shard header contains six trunk types, including Q5_K expert tensors and Q8_0 MTP experts. The benchmark uses the per-tensor layout from the published header. | Check every quant format on CPU and GPU, including expert offsets and output counts that do not fill a tile. | `all_quant_formats` |
| BUG-05 | Repacking | Byte-interleaved output rows took 77 ms per synthetic token in the initial build. Expanded scale planes later consumed over 4 GiB of extra VRAM. | Use aligned four-coefficient loads, keep scale factors and high bits in compact planes, and pad partial output tiles. Warp lanes cooperate on the same output row. | Compare repacked dot products against decoded source rows, including the 260-row HC projection. | `partial_tile_dots` |
| BUG-06 | DeltaNet | A denominator floor diverged from the architecture's L2 normalization for small Q/K vectors. The original oracle shared the floor assumption. | The specified RMS reduction with epsilon divided by the head width simplifies to a denominator of `sqrt(sum(x*x) + eps)`. Correct both implementations. | Include a near-zero, nonzero head as well as an all-zero head. | `delta_small_norm` |
| BUG-07 | Stream ordering | Seed, snapshot and reset operations could race a graph launched on a nonblocking stream. | Legacy-stream device copies do not establish a dependency with a nonblocking stream. Use an ordered CUDA stream for the graph and its state transfers. | Alternate branch restoration, batched verification, and chained MTP. Compare the entire vocabulary after each switch. | `branch_stream_restore` |
| BUG-08 | Verification | Replaying the accepted trunk prefix and copying recurrent state to DDR5 on every rejection inflated latency. | Journal each mutable recurrent and convolution state on device while verifying. Restore the accepted slot and truncate append-only attention/indexer positions. Evaluate just the correction token. | Reject at each draft offset and compare continuation logits with a clean replay. | `accepted_prefix_logits` |
| BUG-09 | Draft alignment | Chained draft hidden states differ from the trunk states needed to resume drafting after verification. | Keep the preceding trunk hidden and each verified hidden slot. Rebuild canonical MTP history with the accepted target inputs. | Compare teacher-forced logits, chained MTP logits and mixed accepted/rejected greedy decoding against NumPy. | `draft_realign` |
| BUG-10 | Suffix lookup | A complete suffix proposal still paid for all MTP proposal passes. | Check suffix coverage before starting a draft transaction. Point-mass proposals use the same rejection rule. | Verify all-suffix, partial-suffix and MTP-only proposals against the target distribution. | `lookup_target_parity` |
| BUG-11 | Pi tools | The first direct Pi adapter probe omitted the declared tool, and the model finished by length. | The adapter expects a normalized transcript. Apply Pi's `normalizeContext` to fold public tool declarations into its system message. | Pi must reconstruct a named tool call and its arguments and terminate with `toolUse`. | `pi_normalized_tools` |
| BUG-12 | Streaming | A closing-tag-only XML parser delayed the function name and arguments until the end of a call. | Emit the name when the function header closes and each typed property when its parameter closes. Buffer tag prefixes and incomplete UTF-8 across tokens. | Split tool tags, argument strings and stop sequences across BPE pieces. Check both JSON and XML calls. | `chunked_tool_deltas` |
| BUG-13 | C++ / CUDA build | Unit compilation missed `<algorithm>`. A batched collapse wrapper used the wrong output identifier. An XML position variable shadowed the XML parser. Formatting exposed an include-order dependency in the half decoder. | Include the declaring header explicitly, use the kernel's actual output pointer, and remove the shadowing local, and include CUDA half intrinsics in the decoder header. | Build every executable from a fresh CMake configuration. | `header_order_build` |
| BUG-14 | Profiling | A scratch CUPTI activity collector crashed during graph tracing. | The fault occurred on a collector thread. Its exact cause is unverified. Removed the collector from the measurement path and timed synchronized production forwards. | Run the standalone benchmark without profiler injection, require identical greedy token IDs in all three modes. | `profile_readout` |

The GGUF importance-quantization lookup values are format constants from the [ONNX DequantizePacked specification](https://onnx.ai/onnx/repo-docs/DequantizePacked.html). The runtime has no ONNX or GGML dependency.

## Verification on the RTX 5090

CUDA 13.5.79 and GCC 16.2.1 produced an `sm_120a` cubin. The five CTest entries cover GPU quantization and sampling, CLI NumPy parity, fixture creation, chained-MTP/state replay, and Pi HTTP/SSE. The Pi integration also ran the installed JavaScript adapter. With published weights and repair LoRA, Pi reconstructed `read({"path":"a"})` and reported 170 cached prompt tokens when the request was repeated.

The synthetic run populated 912 tensors using the published AD-IQ4_XS per-tensor geometry. Its 160,003,584-row Q4_1 PLE table occupied 12,800,286,720 pinned host bytes. The second run used both published shards and the output repair adapter at Hugging Face revision `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`.

| Workload | T=1 tok/s | Chained MTP tok/s | Hybrid tok/s | DDR5 prefix restore through first token |
|---|---:|---:|---:|---:|
| Synthetic, 8-token prefix, 48 output tokens | 144.83 | 64.88 | 94.58 | 13.12 ms |
| Published weights + LoRA, 95-token code-edit prefix, 41 output tokens | 143.58 | 119.91 | 143.97 | 13.37 ms |

Each mode used greedy decoding. The benchmark warms the same workload, restores its prefix, and times complete generation with synchronized GPU results. Both speculative modes use K=3. On the published model, MTP accepted 21 draft tokens over 11 steps. Hybrid proposed 24 tokens through suffix lookup and accepted 26 draft tokens overall across 11 steps. All three modes returned identical token IDs through EOS. The published-weight run ended with 23,512 MiB of device memory in use and 8,659 MiB free as reported by CUDA. The synthetic run ended with 23,506 MiB in use and 8,665 MiB free.

**Open performance issue.** The measured hybrid result on this code-edit workload is 143.97 tok/s against the 700 tok/s goal. Decoder throughput here is a single-stream short-context result. The context arena is sized to the workload. A long-context throughput curve and a multi-prompt estimate of Pi acceptance remain unmeasured.

From the repository root, the following commands reproduce the build, test suite, and synthetic run.

```sh
cmake --preset release
cmake --build --preset release
ctest --test-dir build --output-on-failure
./build/q4infer_bench
```

For the published-weight benchmark and Pi server, use the same two-shard directory. Either shard can be the model entry point.

```sh
scripts/fetch_model.sh models
model=models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf
lora=models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
./build/q4infer_bench --model "$model" --lora "$lora" --tokens 96
./build/q4infer --model "$model" --lora "$lora" --ctx 4096 --drafts 3
```

The server listens on `127.0.0.1:8080` by default and processes one completion at a time. The [Pi provider snippet](../examples/pi-models-snippet.json) uses the same endpoint and context capacity.

## Phase 2 bring-up

| ID | Area | Failure or counterexample | Cause and fix | Regression to preserve | Property Test |
|---|---|---|---|---|---|
| BUG-15 | Verification width | An eight-token block exceeded the original workspace and graph-key range. | Size ID arrays, prediction buffers and journals for 16 positions. Include the pass, readout, sampler, conditioning and context bucket in the graph key. | Compare T=1, 8, 12 and 16 against independent target and teacher logits. | `verify_batch_width` |
| BUG-16 | Teacher input | A batched teacher needs the hidden state immediately *before* each input, including lane zero. | Place the previous hidden row immediately before the contiguous trunk output rows. Use a pitched copy into the batched workspace. | Cross a prefill chunk boundary with both tensor naming schemes and LoRA. | `teacher_predecessor` |
| BUG-17 | Stateful kernels | Independent token blocks could read an unwritten pooled index key or overwrite a colliding PLE cache line. | Pool old positions from stored raw keys and new positions from the batch input. Give the final request for a PLE slot exclusive access to its cache line. | Cross a pooling boundary, repeat rows and collide distinct rows in one batch. | `hot_row_ownership` |
| BUG-18 | Journal ownership | PLE ring rollback had been tied to DeltaNet layer allocation. A PLE on an attention layer also owns mutable history. | Allocate and restore PLE journals according to the PLE schedule. | Attach PLE to an attention layer and reject in the middle of a block. | `attention_ple_reject` |
| BUG-19 | Recurrent verification traffic | Saving a dense DeltaNet matrix for each candidate consumed roughly 900 MiB of scratch on the published geometry. | Keep the running matrix in registers across the batch. Journal the initial state and compact recurrence inputs. Replay the accepted prefix on rejection. | Branch, reject at different offsets, and compare continuation logits with a single-token replay. | `compact_recurrence_journal` |
| BUG-20 | Sparse attention | Short-context graphs launched index scoring and attention tiles for thousands of unreachable positions. | Bucket the launch extent, bypass selection when every block fits, and retain indexer keys whenever a later position can enter sparse mode. | Start below the selection threshold and cross it within a 96-position context. | `qsa_selected_cells` |
| BUG-21 | Batched projection | Dynamically indexed accumulators produced 32- and 64-byte CUDA stack frames per thread. Small output ranks also left most SMs idle. | Unroll bounded register tiles, choose reduction width by shape, and use integer MMA for dense row tiles. | Compare every output row at T=1 and T=16. Check Q8_1 affine minimum corrections against an independent CPU dot product. | `batched_dot` |
| BUG-22 | Expert reuse | Independent token launches reloaded expert matrices. Separate gate and up passes duplicated routing and intermediate traffic. | The first occurrence owns a gathered job. Reuse its route map for the down projection and fuse both quantized gate projections with SwiGLU. | Compare repeated and distinct routes with separate dequantized dots, including Q5 high bits and IQ lookup levels. | `deduplicated_swiglu` |
| BUG-23 | Draft shortlist | A dynamic token could retain its initial row and also enter a different hash slot. | Hash relative to the start of the dynamic range and update the packed row and ID map on the same stream. | Verify that shortlist decoding always maps to target vocabulary IDs and target greedy output stays invariant. | `draft_shortlist_ids` |
| BUG-24 | Compact predictions | Saving only a greedy winner made a restored prefix insufficient for a subsequent stochastic request. | Snapshot the canonical target logits on device with the rest of the state. On rejection retain the row for the committed prefix. | Reuse a session at another temperature. Compare top-1 sampling with greedy tool arguments. | `snapshot_sampler` |
| BUG-25 | Stochastic rollback | Drawing uniforms for discarded lookahead advanced the random stream beyond the committed position. | Rewind discarded draws, carry the correction into the next anchor, and keep the target distribution on the device. | Compare fixed-seed top-k and nucleus sequences with unspeculated decoding. Include ties, partial sort tiles and K=15. | `rng_rewind` |
| BUG-26 | DFlash conditioning | Reading post-layer activations or including rejected K/V changes the draft context. | Take stream means before PLE and HC, keep companion K/V in append-only trunk regions, and mask to the committed length. | Compare dense NumPy DFlash and DFlash2 logits, selector decisions and a separate 28-node LiLiCorr forward. | `diffusion_conditioning` |
| BUG-27 | Named tools | A real-weight request for JSON produced XML under automatic choice. Forcing only an opening JSON brace with the original XML instructions could produce an empty arguments object. | Keep automatic choice on the native template. Named choice uses JSON instructions and fast-forwards the selected name and the first required property into model state. | Exercise a length limit inside the fixed prefix, then verify real streamed arguments and cache hits on a complete request. | `named_schema_prefix` |
| BUG-28 | Named tool termination | The real edit response closed the JSON object and appended a Markdown fence without an XML closing tag. A valid call was lost and the next turn received incorrect history. | End a named call at the balanced outer JSON brace. Ignore delimiter-like text in quoted arguments and count the terminal token once. | Split a quoted escape across tokens, then close the object with trailing text in the same token. Replay the four-turn trace using the parsed tool result. | `named_json_boundary` |
| BUG-29 | Benchmark and SSE test | The new trace initially tried to mutate a read-only JSON accessor. A top-1 test compared against the prior stop-truncated response. | Update the request object through its mutable object representation. Check parsed arguments against the protocol fixture. | Build the benchmark in the default preset and run the independent HTTP client against the production binary. | `sse_request_variants` |

### Reproduction

The real benchmark uses both published target shards, the repair LoRA and the Q8_0 companion. The companion's SHA-256 is `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a`. [Pinned companion GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/blob/90c21e219ee542ceaf02bb5e55adaf34688e7c56/dflash2-Qwen4-35B-A3B-Q8_0.gguf)

```sh
scripts/fetch_model.sh models
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --revision 90c21e219ee542ceaf02bb5e55adaf34688e7c56 --local-dir models
cmake --preset release
cmake --build --preset release
ctest --test-dir build --output-on-failure
./build/q4infer_bench \
  --model models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf \
  --lora models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --proposal-head optimized --draft-tokens 15 --tokens 256 --profile 1
./build/q4infer_bench --draft-tokens 15 --tokens 48
```

The benchmark times a single stream after warm-up and reports the median of three runs. Each timed run compares committed token IDs with the unspeculated target. The Pi trace exercises the tokenizer, speculation and session snapshots in process. CTest separately exercises HTTP/SSE with the built Pi adapter. A real-weight loopback smoke test streamed a named `read` call with `{"path":"src/model.cpp"}` twice. Each response emitted nine tool-call deltas and finished with `tool_calls`. The replay reported all 162 prompt tokens cached.

### RTX 5090 measurements on 2026-12-12

The real 41-token Python edit used the published AD-IQ4_XS trunk and repair adapter. Each column gives committed output tokens per second with the optimized proposal head. The external companion can propose seven tokens per invocation. At K=15 the hybrid can extend a matching source span to fifteen.

| Decode path | K=3 | K=7 | K=15 |
| --- | ---: | ---: | ---: |
| Target T=1 | 175.3 | 175.3 | 175.3 |
| MTP | 270.5 | 236.8 | 164.6 |
| Suffix + MTP | 304.8 | 395.2 | 382.1 |
| Trained DFlash2 | 317.9 | 322.5 | 321.7 |
| Suffix + trained DFlash2 | 331.2 | 375.9 | 408.1 |

The Pi trace used the same weights with K=15. Decode timing includes request-local context indexing. Prompt restoration, prefill and checkpoint times are reported separately by the benchmark. Only the named-tool workload forces literal tokens. The assistant generated the values for the path, old text and new text, and the benchmark validated all three.

| Pi workload | Output tokens | Forced literal tokens | Verify steps | Prompt tokens restored | Committed tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| TypeScript file edit | 71 | 0 | 27 | 0 / 277 | 190.6 |
| Multi-hunk refactor | 69 | 0 | 12 | 277 / 392 | 367.8 |
| Named JSON edit call | 35 | 15 | 13 | 139 / 501 | 173.1 |
| Shell helper edit, fourth turn | 131 | 0 | 11 | 392 / 757 | 740.7 |
| Four-turn total | 306 | 15 | 63 | | **325.9** |
| Shell helper edit, fresh session with raw file response | 131 | 0 | 11 | 0 / 230 | **784.4** |

The fresh-session shell edit accepted 121 draft tokens. Its output reproduced the requested file with the changed default apart from the final newline. Both shell-edit workloads exceeded 700 committed tok/s. The multi-turn aggregate and the standalone Python edit fell short.

At context capacity 2,048 the engine allocated 23,118 MiB of VRAM. Device-wide usage at the end was 24,098 MiB with 8,073 MiB free. Host-pinned PLE used 12,800,286,720 bytes. The Pi trace held 508.3 MiB of prefix snapshots. On the 95-token Python prompt, cold prefill through first prediction took 129.3 ms including graph instantiation. Restoring that prompt from pinned DDR5 through first prediction took 7.79 ms. Indexed CPU lookup took 0.219 μs at p99 in the isolated lookup benchmark.

| CUDA event time per committed token on the real Python edit | Target T=1 (ms) | Suffix + DFlash2 K=15 (ms) |
| --- | ---: | ---: |
| MoE | 1.930 | 1.218 |
| Hyper-connections | 1.707 | 0.461 |
| DeltaNet | 1.478 | 0.390 |
| QSA | 0.603 | 0.132 |
| LM head | 0.367 | 0.122 |
| PLE | 0.058 | 0.015 |
| Companion conditioning and draft | | 0.123 |

The hybrid accepted 35 draft tokens in seven verify steps on the Python edit. MoE remained the largest measured cost after fusing expert gate/up projections. Replaying a known continuation took 909.6 target positions/s at T=16. That measurement excludes proposal and rejection time.

On full-geometry synthetic weights at K=15, T=1 produced 177.4 tok/s, MTP 60.6, suffix + MTP 663.1, DFlash2 85.2 and suffix + DFlash2 535.2. The random companion alone had zero accepted candidates over the 48-token run.

## Phase 3 counterexamples and regression coverage

The SMT runner can replay the historical arithmetic and transition predicates with `--historical`. The property names below are the names printed by the test runners. The [formal audit](FORMAL_INVARIANTS.md) defines the proof domains.

| ID | Area | Counterexample or observed failure | Root cause and fix | Property Test |
|---|---|---|---|---|
| BUG-30 | QSA geometry | With top_k=5 and kpool=2 the integer quota retained only four complete-block cells. A large unsigned ratio could also narrow to a small valid int. | Validate positivity, range and divisibility on the original metadata before storing the ratio. | `qsa_ratio_guard` |
| BUG-31 | LiLiCorr geometry | A 64-wide target admitted k=8, whose candidate budget is 72. | Enforce the requested k(k+1) bound at companion admission. This is a checkpoint geometry contract. | `lilicorr_candidate_geometry` |
| BUG-32 | DeltaNet decay | With alpha+dt=0 and a=−400, the real decay is 2⁻⁴⁰⁰ and binary32 rounds it to zero. | Clamp the computed decay to the smallest positive binary32 value before multiplying the state. | `positive_decay` |
| BUG-33 | Router normalization | Three equal logits yielded three binary32 thirds. Their exact stored weights summed to 1 + 2⁻²⁵. | Round cumulative softmax boundaries to a grid of 2²⁴ ticks and take adjacent differences. The stored weights sum exactly to one. | `router_simplex` |
| BUG-34 | Cache admission | Two 2⁶³-byte charges wrapped their size_t sum to zero in the budget predicate. | Compare the incoming charge with remaining capacity by subtraction. Test the public arithmetic at size_t boundaries without allocating those sizes. | `cache_charge_arithmetic` |
| BUG-35 | Truncated UTF-8 | At a completion limit, a lone two-byte lead was emitted in the last SSE fragment. | Retain unfinished scalars and emit U+FFFD for the remaining incomplete scalar on final flush. | `terminal_utf8` |
| BUG-36 | Tool delimiters | Automatic JSON calls containing a literal closing tag in a quoted argument terminated early. Quoted XML parameter data had the analogous problem. | Carry quote and escape state across token fragments and scan parameter boundaries outside quoted data. | `quoted_tool_delimiters` |
| BUG-37 | PLE row width | Multiplying a 2³⁰-column row width by four in signed int overflowed before division by row size. | Compute row bytes in size_t and reject a zero slot count. | `ple_wide_cache` |
| BUG-38 | QSA KV addressing | A valid long-context dimension tuple can put a KV word offset above INT32_MAX while the cell ID itself fits. | Compute packed word offsets in size_t on both read and write paths. Keep that width in shared memory and promote the adjacent indexer and attention strides. | `kv_word_offset` |
| BUG-39 | Prefix snapshot refresh | With two sessions filling the budget, storing the same second-session prefix again removed the first session. | Credit the exact-key snapshot being replaced when deciding whether to evict. Remove the credit if its session is evicted. | `replacement_keeps_sessions` |
| BUG-40 | Dilated convolution | Individually admissible tap counts and dilations can have a product beyond a signed 32-bit history length. | Use the same size_t history formula for allocation and kernel indexing. Check lag against position before subtracting. | `dilated_history` |
| BUG-41 | Invalid UTF-8 within a stream | Two isolated continuation bytes could satisfy the old suffix-width heuristic and escape in an SSE string. | Validate each lead and restricted second byte. Replace malformed prefixes consistently across fragment boundaries. | `invalid_utf8_fragmentation` |
| BUG-42 | Pi fixture capacity | Three additional normalized tool declarations exceeded the socket harness's 1,024-token context with its byte-level fixture tokenizer. | Run the harness with a 2,048-token context supported by the fixture and report the same size in the Pi test model. | `pi_schema_capacity` |
| BUG-43 | Raw XML text | A raw inch measurement with one quotation mark could hold the new quote-aware scanner open through the closing XML tags. | On final flush resolve an unmatched raw-text quote only at structural parameter boundaries in a completed XML call. | `raw_xml_quotes` |
| BUG-44 | Journal lifetime | A restored snapshot of the same length still met the old rollback guard. An invalid host logit row also passed the width check. | Arm the exact verified width, invalidate it on state switch, workspace reuse and consumption, and validate the optional row size before copying. | `journal_lifetime` |
| BUG-45 | Manual verification readout | Accepting one of two verified tokens with an empty host logit vector retained the second prediction. | Remember the graph's canonical target rows until the journal expires. Copy the committed row only when the compact verifier has not already retained it. | `rollback_exact_readout` |
| BUG-46 | Verify batch admission | At width 2³²+1 the original size_t span length narrowed to int one before the capacity guard. | Check the native-width length against 16 and the remaining context before narrowing or allocating a journal. Test width arithmetic independently of storage. | `batch_admission` |

The randomized suites exercise CPU code, CUDA kernels, real split-file loading, compiler include ordering, a NumPy diffusion oracle, and the installed Pi adapter. The historical build and profiler rows retain their original observations. Their properties check compilation and prediction parity; the CUPTI collector's historical crash cause remains unknown.

## Phase 5 long-context and harness regressions

| ID | Area | Observed issue or failing assumption | Root cause and fix | Property Test |
|---|---|---|---|---|
| BUG-47 | DFlash cache precision | Four logits in the two-position NumPy fixture fell outside tolerance after switching the cache to binary16. | Apply the FP16 storage boundary to the oracle's committed K/V before dense attention. Keep the noise block at compute precision and keep the existing tolerance. Exercise full and sliding layers beyond physical wrap. | `flash_window_wrap` |
| BUG-48 | Branch admission | A copied parent checkpoint could not fit a child when the parent occupied the cache budget. | Link the immutable snapshot into the child radix tree and charge its pinned memory once, until the final owner releases it. Exercise admission and clearing with a one-checkpoint budget. | `branch_budget` |
| BUG-49 | Response parity | Comparing two equivalent tool responses failed on their per-request call identifiers. | Check that each call ID belongs to its own response, then compare the generated fields. Check prompt accounting, fork hits and independent clearing on the same requests. | `sources_and_branches` |
| BUG-50 | Request-local draft shortlist | A source-only token could remain in its dynamic proposal slot for a later request that never mentioned it. | At request priming, restore unused dynamic slots to their base IDs before applying the new sources. Check the actual GPU proposal row map across request boundaries. | `request_shortlist_isolation` |
