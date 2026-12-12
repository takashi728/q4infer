# Phase 1 bring-up ledger

| Area | Observed issue or failing assumption | Root cause and fix | Regression to preserve |
|---|---|---|---|
| GGUF names | The final mixer could be missed when resolving the design's `hc_head_*` names. | The published trunk header names it `output_hc_*`. Resolve that spelling and the alternate spelling. MTP uses `nextn.hc_head_*`. | A split model with the production spelling has the same logits as the NumPy head. |
| EOS | Treating the PLE reset ID as the generation stop ID would continue past the assistant turn. | Shard 1 specifies tokenizer EOS 248046 and PLE EOS 248044. Read the two metadata fields separately. | Generate an EOS and hash windows containing EOS, including EOS as the current token. |
| Pinning | The first full allocation failed with CUDA “operation not supported”. | This driver reports host registration support and no read-only registration support. Use a private, writable mmap with a read-only file descriptor, register the pages with the mapped flag, and expose const tensor views. | Read from a pinned, non-page-aligned shard tensor and verify the file contents are unchanged. |
| Quantization | The name AD-IQ4_XS underestimated the variety of required GPU kernels. | The shard header contains six trunk types, including Q5_K expert tensors and Q8_0 MTP experts. The benchmark uses the per-tensor layout from the published header. | Check every quant format on CPU and GPU, including expert offsets and output counts that do not fill a tile. |
| Repacking | Byte-interleaved output rows took 77 ms per synthetic token in the initial build. Expanded scale planes later consumed over 4 GiB of extra VRAM. | Use aligned four-coefficient loads, keep scale factors and high bits in compact planes, and pad partial output tiles. Warp lanes cooperate on the same output row. | Compare repacked dot products against decoded source rows, including the 260-row HC projection. |
| DeltaNet | A denominator floor diverged from the architecture's L2 normalization for small Q/K vectors. The original oracle shared the floor assumption. | The specified RMS reduction with epsilon divided by the head width simplifies to a denominator of `sqrt(sum(x*x) + eps)`. Correct both implementations. | Include a near-zero, nonzero head as well as an all-zero head. |
| Stream ordering | Seed, snapshot and reset operations could race a graph launched on a nonblocking stream. | Legacy-stream device copies do not establish a dependency with a nonblocking stream. Use an ordered CUDA stream for the graph and its state transfers. | Alternate branch restoration, batched verification, and chained MTP. Compare the entire vocabulary after each switch. |
| Verification | Replaying the accepted trunk prefix and copying recurrent state to DDR5 on every rejection inflated latency. | Journal each mutable recurrent and convolution state on device while verifying. Restore the accepted slot and truncate append-only attention/indexer positions. Evaluate just the correction token. | Reject at each draft offset and compare continuation logits with a clean replay. |
| Draft alignment | Chained draft hidden states differ from the trunk states needed to resume drafting after verification. | Keep the preceding trunk hidden and each verified hidden slot. Rebuild canonical MTP history with the accepted target inputs. | Compare teacher-forced logits, chained MTP logits and mixed accepted/rejected greedy decoding against NumPy. |
| Suffix lookup | A complete suffix proposal still paid for all MTP proposal passes. | Check suffix coverage before starting a draft transaction. Point-mass proposals use the same rejection rule. | Verify all-suffix, partial-suffix and MTP-only proposals against the target distribution. |
| Pi tools | The first direct Pi adapter probe omitted the declared tool, and the model finished by length. | The adapter expects a normalized transcript. Apply Pi's `normalizeContext` to fold public tool declarations into its system message. | Pi must reconstruct a named tool call and its arguments and terminate with `toolUse`. |
| Streaming | A closing-tag-only XML parser delayed the function name and arguments until the end of a call. | Emit the name when the function header closes and each typed property when its parameter closes. Buffer tag prefixes and incomplete UTF-8 across tokens. | Split tool tags, argument strings and stop sequences across BPE pieces. Check both JSON and XML calls. |
| C++ / CUDA build | Unit compilation missed `<algorithm>`. A batched collapse wrapper used the wrong output identifier. An XML position variable shadowed the XML parser. Formatting exposed an include-order dependency in the half decoder. | Include the declaring header explicitly, use the kernel's actual output pointer, and remove the shadowing local, and include CUDA half intrinsics in the decoder header. | Build every executable from a fresh CMake configuration. |
| Profiling | A scratch CUPTI activity collector crashed during graph tracing. | The fault occurred on a collector thread. Its exact cause is unverified. Removed the collector from the measurement path and timed synchronized production forwards. | Run the standalone benchmark without profiler injection, require identical greedy token IDs in all three modes. |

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
