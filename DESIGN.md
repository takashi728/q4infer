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
| **RTX 5090 GDDR7 Workspace** | FP8/Q8 QSA KV cache, QSA raw+pooled indexer cache, 30 DeltaNet `S`+conv states, PLE conv history, 256 MiB PLE GPU hot-row cache, CUDA Graph activations | ~9–10 GiB | Static zero-malloc arena + transactional snapshot buffer |
| **192 GB DDR5 Host RAM (Pinned / mmap)** | `per_layer_token_embd.weight` (PLE/Engram table) | ~12–21 GB (quant-dependent) | Async prefetch + GPU hot-row cache (<15 μs/step) |
| **192 GB DDR5 Radix Prefix Cache** | Session-keyed prefix pages (QSA KV pages + DeltaNet `S`/conv snapshots + PLE conv state + MTP hidden state) | Up to ~128 GB | Keyed by token prefix + `x-session-id` / `prompt_cache_key` |

---

## 4. Path to ≥ 700 tok/s Output Throughput on RTX 5090
1. **Unspeculated Decode Baseline**:
   - ~3.8B active params/step at 4-bit (~1.9–2.2 GB weight traffic/token) on 1.79 TB/s GDDR7 gives a hardware bandwidth ceiling around ~750–900 tok/s theoretical and ~280–420 tok/s realistic unspeculated with fused kernels + CUDA Graphs.
   - **Coalesced Blackwell `sm_120a` Weight Repacking**: transpose & interleave `IQ4_XS`/`Q4_K`/`Q6_K`/`Q8_0` blocks on load so 32 warp lanes read contiguous 128-byte cachelines without bank conflicts or bit-unpack divergence.
   - **Fused Kernels**: fused Hyper-Connection pre/post ops, fused QKV+gate/beta-alpha projections, fused Gated DeltaNet decode & K-token chunked verify, fused Top-8 MoE router + grouped SwiGLU + shared expert.
   - **CUDA Graph Capture**: capture full 40-layer forward pass for `T=1` decode and `T=K+1` verify (`K=1..6`) to eliminate host launch overhead.
2. **Hybrid Speculative Decoding (MTP + Agentic Suffix Lookup) → ≥ 700 tok/s**:
   - **Chained MTP (`blk.40`, `K=3..5`)**: drafts `K` candidate tokens per step using the single MTP block.
   - **Zero-Cost Agentic Suffix / N-gram Prompt Lookup**: in Pi coding loops, model outputs frequently repeat identifiers, file paths, JSON tool schemas, and edited code hunks from the prompt/tool results; instant host hash-suffix matching proposes 3–6 token drafts at near-zero cost, seamlessly blended with MTP when suffix confidence is low.
   - **Lossless Verification + Transactional Rollback**: verifies `K+1` tokens in one parallel pass (`T=K+1`), applies exact speculative acceptance/rejection sampling (`P_spec == P_target`), and rolls back DeltaNet `S`/conv, PLE conv, and QSA KV/indexer offsets cleanly to the exact accepted prefix.

---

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

---

## 6. Verification, Formal Invariants, & Codebase Compaction
1. **Golden Parity**: independent Python/NumPy `qwen4exp` reference forward pass compared against `q4infer` on synthetic split-shard mini-GGUFs (covering PLE, HC, DeltaNet, QSA, MoE, MTP, LoRA).
2. **Bug-to-Property-Test Ledger** (`docs/BUG_PROPERTY_LEDGER.md` + `tests/property/`): every bug fixed during bring-up or discovered via counterexamples becomes a deterministic seeded + shrinking property test.
3. **Formal Invariants** (`formal/verify_invariants.py` + `docs/FORMAL_INVARIANTS.md`): Z3 SMT proofs of all implicit engine invariants (or concrete counterexample discovery, bug fix, and re-proof to UNSAT).
4. **Codebase Halving** (`docs/COMPACTION_REPORT.md`): after Phase 2 verification passes, delete/consolidate ~50% of `src/` + `include/` LOC without breaking any feature, test, formal proof, or the ≥ 700 tok/s RTX 5090 benchmark.
