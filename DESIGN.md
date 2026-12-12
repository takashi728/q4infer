# q4infer — From-Scratch RTX 5090 + 192 GB DDR5 Inference Engine

`q4infer` is a clean-room, from-scratch C++20 + CUDA (`sm_120a`) inference engine targeting **`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`** (`general.architecture = "qwen4exp"`) on:
- **GPU**: NVIDIA GeForce RTX 5090 (32 GiB GDDR7, Compute Capability `12.0` / `sm_120a`, ~1.79 TB/s memory bandwidth)
- **Host**: Intel Core Ultra 9 285K (24 CPUs), 192 GB DDR5 RAM
- **Primary Consumer**: Pi agentic coding harness (`openai-completions` SSE protocol)
- **Target Output Throughput**: ≥ 700 tok/s output token generation for agentic workloads

---

## 1. Zero-Framework Philosophy
No GGML, no PyTorch, no libtorch, no Boost, no third-party tensor runtime. Only:
- C++20 standard library
- CUDA 13.4 runtime/driver (`cuda_runtime.h`, custom PTX/CUDA `sm_120a` kernels)
- POSIX (`mmap`, `epoll`/sockets, pthreads)

---

## 2. Exact `qwen4exp` (`Qwen4-35B-A3B`) Architectural Specification
Based on the `qwen4exp` GGUF schema and model geometry:
- **Backbone Dimensions**: `hidden_size = 2048`, `num_hidden_layers = 40` trunk layers + `1` MTP draft block (`blk.40.*`), `vocab_size ~ 248k` (read dynamically from GGUF).
- **3:1 Hybrid Attention Schedule** (10 repeating groups of 4 layers; `is_recr(il)` unless overridden by `qwen4exp.attention.recurrent_layers` or `full_attention_interval = 4`):
  - **Layers `0,1,2, 4,5,6, ...` (30 Gated DeltaNet layers)**:
    - Merged `blk.%d.attn_qkv_gate` or separate `attn_qkv` + `attn_gate` (`z`)
    - `ssm_conv1d` causal depthwise conv1d + `SiLU` -> split `Q_conv`, `K_conv`, `V_conv`, L2-norm `Q_conv` and `K_conv`
    - `ssm_beta_alpha` (or `ssm_beta` + `ssm_alpha`): `beta = sigmoid(...)`, `gate = softplus(alpha + ssm_dt) * ssm_a` (negative decay)
    - Recurrent delta-rule state `S` (`[head_v_dim, head_v_dim, num_v_heads]`) + conv history
    - **Sigmoid output gate** (`RMSNorm(o, ssm_norm) * sigmoid(z)` — *not* SiLU), followed by `ssm_out`
  - **Layers `3, 7, 11, ..., 39` (10 QSA Sparse Attention layers + MTP `blk.40`)**:
    - `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`
    - `wq` outputs interleaved `[Q | gate]` per head; `attn_q_norm`, `attn_k_norm` (RMSNorm), IMRoPE (`rope`), attention output multiplied by `sigmoid(gate)` before `attn_out`
    - **QSA Block-Pooled Lightning Indexer** (`indexer.q_proj`, `indexer.k_proj`, `indexer.q_norm`, `indexer.k_norm`, `compress_ratios[il] = kpool`, `top_k`):
      - Raw keys stored BEFORE norm/RoPE; blocks of `kpool` cells are mean-pooled, RMSNormed, rotated to the first member's position, and scored against `indexer.q` with ReLU-sum scaled by `1/sqrt(idx_dim)`.
      - Top `top_k / kpool` blocks + **always-retained incomplete tail** (`kpool - 1` cells) form the sparse attention mask.
- **Hyper-Connections (`hc = 4`, `hc_low_rank = 256`)**:
  - Wide residual `res_hc` of shape `[n_embd, hc, T]` (`4 × 2048 = 8192`).
  - Pre-mix (`hc_*_norm`, `hc_*_down_inject` or `hc_*_down` + `hc_*_inject`, `hc_*_up`): grouped RMSNorm across `n_embd` per stream, `1/hc` scaling, `SiLU` bottleneck -> `sigmoid` gate -> stream mean collapse.
  - Post-combine: `res_hc += block_out * (2 * sigmoid(inject))` per stream (zero `inject` gives exact `+1.0` identity residual).
  - **No separate `output_norm`**: final `hc_head_norm` / `hc_head_down` / `hc_head_up` collapses the 4 streams directly before `output.weight` (or tied `token_embd.weight`).
- **Sparse MoE + Shared Expert**:
  - 256 routed experts, top-8 softmax routing (`ffn_gate_inp`), SwiGLU (`ffn_gate_up_exps` or `ffn_gate_exps` + `ffn_up_exps`, `ffn_down_exps`).
  - 1 shared expert (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`) scaled by `sigmoid(dot(cur, ffn_gate_inp_shexp))`.
- **Per-Layer N-gram Embedding (PLE / Engram)**:
  - `per_layer_token_embd.weight` (~20.5B params) indexed on host via 64-bit XOR-multiply n-gram hashes (`ngram_size`, `heads_per_ngram`, `layer_multipliers`, `head_offsets`, `head_vocab_sizes`).
  - **EOS resets preceding context** (a missing predecessor or EOS sets all older window slots to `eos_token_id`, while an EOS token's own `ctx[0]` remains `eos_token_id`).
  - Injected at PLE layer(s) (`blk.%d.ple_key`, `ple_value`, `ple_norm_*`, `ple_conv1d`) using signed-sqrt-sigmoid gating and a **dilated** causal depthwise conv1d (`dilation = ple_ngram_size`, history length `(ple_conv_kernel - 1) * ple_ngram_size`).
- **MTP Draft Block (`blk.40.*`) & Optional Repair LoRA**:
  - Single QSA+MoE block fed by `eh_proj([enorm(e); hnorm(h)_s])`, preserving 4-stream `res_hc` across chained draft steps.
  - Optional `--lora` adapter (`Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`).

---

## 3. Memory Tiering (32 GB RTX 5090 + 192 GB DDR5)

| Tier | Contents | Size Estimate | Access Pattern |
|---|---|---|---|
| **RTX 5090 GDDR7 (32 GiB)** | All 40 trunk layers + MTP `blk.40` (4-bit `IQ4_XS`/`Q4_K` repacked into Blackwell coalesced warp tiles), `tok_embd`, `output` | ~20–22 GiB | 100% GPU-resident, zero PCIe weight streaming |
| **RTX 5090 GDDR7 Workspace** | Int8 QSA K/V with FP32 per-head scales, FP32 raw indexer ring and FP16 pooled keys, 30 DeltaNet `S`+conv states, PLE conv history, 256 MiB PLE GPU hot-row cache, CUDA Graph activations | ~9–10 GiB | Static zero-malloc arena + transactional snapshot buffer |
| **192 GB DDR5 Host RAM (Pinned / mmap)** | `per_layer_token_embd.weight` (PLE/Engram table) | ~12–21 GB (quant-dependent) | Async prefetch + GPU hot-row cache (<15 μs/step) |
| **192 GB DDR5 Radix Prefix Cache** | Session-keyed prefix pages (QSA KV pages + DeltaNet `S`/conv snapshots + PLE conv state + MTP hidden state) | 128 GiB snapshot budget | Keyed by token prefix + `x-session-id` / `prompt_cache_key` |

---

## 4. Decode and block verification on Blackwell

The target graph accepts 1–16 tokens. On `sm_120a`, Q8_0, Q4_K, Q5_K and IQ4_XS projections quantize each group of 32 activations to Q8_1. Repacked weights put aligned coefficient loads and scale metadata in separate planes. Narrow projections and grouped SwiGLU use `uint4` loads and `__dp4a`. Dense 16-row tiles reuse integer MMA fragments across up to 16 tokens. One routing job owns each distinct expert in a verification batch and scatters its results to the original token and top-8 slots. The target uses the same projection arithmetic at T=1 and T>1.

`--spec mtp` chains block 40 inside a CUDA graph. `--spec dflash` and `--spec dflash2` load the architecture declared by `--dflash FILE`. Before each configured target layer, the trunk records the mean of its four residual streams. The companion projects and normalizes their concatenation, then appends per-layer K/V to the session. One draft pass attends from an anchor and mask tokens to both the target context and the noise block. Companion tensors select dynamic grouped convolution, a predecessor/successor selector or the LiLiCorr candidate network. The published Qwen4 DFlash2 checkpoint has eight positions including the anchor.

`--proposal-head optimized` builds an 18,432-row Q4_0 draft head on the GPU, about 20.3 MiB at width 2,048. It combines low merge-rank vocabulary, special tokens and a frequency-selected prompt/output subset. The target always uses the original full-vocabulary weights and any loaded repair adapter. `--proposal-head full` selects the full draft projection. Full logits are available through the CLI. Speculative parity uses the Phase 2 target at T=1 as its baseline. Q8_1 activation rounding can change logits relative to Phase 1.

`--spec hybrid --draft-tokens 15` combines a rolling suffix index, edited code spans, tokenized tool literals and the MTP or external diffusion draft. A neural branch can continue into a matching source span. For a named tool the server can commit the fixed name and schema prefix directly. Streamed JSON terminates at its balanced outer brace, even when a token also contains trailing text. The verifier checks every unconstrained proposal. For stochastic decoding a deterministic proposal has unit mass on its candidate. A target draw accepts on equality and supplies the exact residual draw on mismatch. Rejected lookahead also rewinds the random stream. The GPU returns the committed length and correction or bonus token in one 32-bit word. DeltaNet rollback restores its initial matrix and replays only the accepted recurrent inputs. QSA and companion K/V use the committed prefix length.

`q4infer_bench` measures committed output through EOS or the requested cap, checks timed repetitions against greedy baseline IDs, and reports pinned DDR5 and device memory. The independent known-token replay measures target verification capacity. Reproduction commands and observed rates are in the [bring-up ledger](docs/BUG_PROPERTY_LEDGER.md).

---

### Native context storage

The server defaults to 65,536 tokens, capped by the checkpoint's advertised context length. Use `--ctx 131072` for a 131,072-token session. The trunk keeps quantized attention K/V for all positions. Each QSA layer keeps FP32 raw indexer keys in a `max(32, pool + 16)`-row ring. Completed, normalized and rotated pool keys use FP16. A snapshot copies only the current incomplete raw pool.

Companion layers store FP16 K/V. A sliding layer has `min(capacity, window + 32)` physical rows. A global layer has one row per context position. The published companion uses five 2,048-token sliding layers. Attention scratch is shared across companion layers and sized for the largest live span. A snapshot serializes a wrapped window in two ordered copies. Verification can write up to 16 speculative positions ahead without destroying an accepted window.

The native-context benchmark repeats a tokenized coding prompt to the requested length. It restores a pinned checkpoint 49 tokens before the end of prefill, compares the full target logit vector and DFlash proposal IDs, and checks the hybrid completion against single-token greedy decoding. Restore and replay are outside the timed decode interval.

```sh
for ctx in 65536 131072; do
  ./build/q4infer_bench --ctx "$ctx" --prefill-tokens "$((ctx - 64))" --tokens 64 \
    --model models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf \
    --lora models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
    --dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf --proposal-head optimized --draft-tokens 15
done
```

RTX 5090 Release measurements use the median of three warmed 64-token completions. Both runs reached their final context position. The allocation column is the change in CUDA-reported free memory from before model construction to after decode, including graphs and verification journals.

| Context capacity | Prompt tokens | T=1 tok/s | Hybrid tok/s | Engine allocation delta (bytes) | Device free (bytes) |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 65,472 | 65.94 | 124.26 | 25,256,001,536 | 7,860,781,056 |
| 131,072 | 131,008 | 32.49 | 50.96 | 26,046,627,840 | 7,070,154,752 |

## 5. Pi Harness HTTP/SSE Protocol Compatibility
Compatible with `/home/me/repos/pi/packages/ai/src/api/openai-completions.ts`:
- Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + non-streaming JSON).
- Qwen4 chat template + incremental streaming parser separating:
  - `<think>...</think>` → `choice.delta.reasoning_content`
  - `<tool_call>{"name":...,"arguments":...}</tool_call>` → incremental `choice.delta.tool_calls`
  - Normal text → `choice.delta.content`
- **Protocol invariants**:
  - Every SSE stream emits a non-null `choice.finish_reason` (`"stop"`, `"tool_calls"`, or `"length"`) before `data: [DONE]`.
  - Emits `usage` (including `prompt_tokens_details.cached_tokens`) on the final/usage chunk.
  - Reads `x-session-id`, `x-session-affinity`, and `prompt_cache_key` to pin and restore DDR5 Radix Prefix Cache state.

### q4pi request fields

- Supply `speculate_sources` as an array of strings in a chat request. Each source is tokenized separately for suffix lookup and the optimized proposal head. Sources consume zero context positions and zero billed prompt tokens. The target verifies candidates with the full head and loaded adapter.
- Set `x-branch-from` or the JSON field `branch_from` together with a distinct destination `x-session-id`. The header takes precedence. The server restores the longest snapshot matching the supplied prompt in the child namespace or named parent's trees. A hit in the parent shares immutable DDR5 storage with the child. New child checkpoints protect the parent during eviction. A miss prefills the supplied prompt.
- `POST /v1/sessions/clear` with `{"session_id":"work"}` removes that session's cache namespaces across affinities and prompt keys. An empty body or `{}` clears all namespaces. The reply's `cleared` count is the number of namespaces removed. Other owners keep their shared snapshots.
- Both the JSON completion and the final SSE usage chunk contain top-level `q4infer_stats`. `accepted` and `verified` count draft positions through the first mismatch. `suffix_drafts` counts proposed lookup tokens. `cached_tokens` is the restored prompt length. `prefill_ms` includes request preparation and cache work before generation. `decode_ms` measures generation including streamed writes during decode. `tok_per_sec` divides emitted completion tokens by that interval. `context_used` counts visible prompt plus completion tokens, and `context_capacity` reports the configured limit.

---

## 6. Verification, Formal Invariants, & Codebase Compaction
1. **Golden Parity**: independent Python/NumPy `qwen4exp` reference forward pass compared against `q4infer` on synthetic split-shard mini-GGUFs (covering PLE, HC, DeltaNet, QSA, MoE, MTP, LoRA).
2. **Bug-to-Property-Test Ledger** (`docs/BUG_PROPERTY_LEDGER.md` + `tests/property/`): every bug fixed during bring-up or discovered via counterexamples becomes a deterministic seeded + shrinking property test.
3. **Formal Invariants** (`formal/verify_invariants.py` + `docs/FORMAL_INVARIANTS.md`): Z3 SMT proofs of all implicit engine invariants (or concrete counterexample discovery, bug fix, and re-proof to UNSAT).
4. **Codebase Halving** (`docs/COMPACTION_REPORT.md`): after Phase 2 verification passes, delete/consolidate ~50% of `src/` + `include/` LOC without breaking any feature, test, formal proof, or the ≥ 700 tok/s RTX 5090 benchmark.
