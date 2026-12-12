# Verified Profile: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`

All values below were verified directly against `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` on Hugging Face (`bf16/config.json`, `ple-shards/index.json`, `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf`, `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf`, and `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`).

## Split GGUF File Layout
- Recommended 5090 4-bit layout:
  - `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf` (22,629,933,344 B — trunk + MTP `blk.40`, 911 tensors)
  - `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf` (12,800,286,912 B — `per_layer_token_embd.weight`, 1 tensor; `split.no = 1`, `split.count = 2`, `split.tensors.count = 912`)
  - Optional: `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf` (4,006,208 B — rank-8 `output.weight.lora_a` `[2048, 8]` + `output.weight.lora_b` `[8, 248320]` in F16, `adapter.lora.alpha = 8.0`)
- Also available in HF repo: `AD-IQ2_XXS`, `AD-IQ2_XS`, `AD-IQ3_S`, `AD-Q4_K_M`, `AD-Q5_K_M`, `AD-Q6_K`, `Q8_0` (all 2-shard splits with shard 2 holding `per_layer_token_embd.weight`).

## Exact GGUF KV & Geometry
- `general.architecture = "qwen4exp"`
- `qwen4exp.block_count = 41` (`40` trunk layers `blk.0..39` + `1` MTP layer `blk.40`, `qwen4exp.nextn_predict_layers = 1`)
- `qwen4exp.context_length = 1048576`
- `qwen4exp.embedding_length = 2048`
- `vocab_size = 248320` (`bos/eos_token_id = 248044`, `image_token_id = 248056`)
- `qwen4exp.attention.head_count = 16`, `head_count_kv = 2`, `key_length = 256`, `value_length = 256`
- `qwen4exp.rope.dimension_count = 64`, `rope.dimension_sections = [11, 11, 10, 0]`, `rope.freq_base = 10000000.0` (`partial_rotary_factor = 0.25`, `mrope_interleaved = true`)
- `qwen4exp.attention.layer_norm_rms_epsilon = 1e-6`
- `qwen4exp.expert_count = 256`, `expert_used_count = 8`, `expert_feed_forward_length = 512`, `expert_shared_feed_forward_length = 512`
- `qwen4exp.ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`, `ssm.time_step_rank = 32`, `ssm.inner_size = 4096` (`output_gate_type = "sigmoid"`)
- `qwen4exp.attention.recurrent_layers = [1, 1, 1, 0, ...]` (`full_attention_interval = 4`; layers `3,7,11,...,39` + MTP `40` are QSA)
- `qwen4exp.hyper_connection.count = 4`, `hyper_connection.low_rank = 256`
- `qwen4exp.attention.indexer.head_count = 4`, `key_length = 128`, `top_k = 2048`, `compress_ratios = [0, 0, 0, 4, ...]` (`kpool = 4`)
- `qwen4exp.ple.layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8` (`ple_n_heads = 16`), `conv_kernel = 4`, `embedding_length_per_layer_input = 128`, `eos_token_id = 248044`, `image_token_id = 248056`
- `per_layer_token_embd.weight`: `dims = (128, 160003584)`, `GGML_TYPE_Q4_1` (`type = 3`) in `AD-IQ4_XS` shard 2 (`Q4_0`/`Q4_1`/`Q5_0`/`Q8_0` supported in host DDR5 PLE gather).
