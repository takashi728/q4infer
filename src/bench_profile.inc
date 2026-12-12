// Tensor geometry and quantization tags from the AD-IQ4_XS GGUF v3 header.
g.metadata["general.architecture"] = "qwen4exp";
g.metadata["qwen4exp.block_count"] = uint64_t(41);
g.metadata["qwen4exp.context_length"] = uint64_t(1048576);
g.metadata["qwen4exp.embedding_length"] = uint64_t(2048);
g.metadata["qwen4exp.attention.head_count"] = uint64_t(16);
g.metadata["qwen4exp.attention.head_count_kv"] = uint64_t(2);
g.metadata["qwen4exp.rope.dimension_sections"] = std::vector<uint64_t>{11, 11, 10, 0};
g.metadata["qwen4exp.rope.freq_base"] = 10000000.0;
g.metadata["qwen4exp.attention.layer_norm_rms_epsilon"] = 9.999999974752427e-07;
g.metadata["qwen4exp.expert_count"] = uint64_t(256);
g.metadata["qwen4exp.expert_used_count"] = uint64_t(8);
g.metadata["qwen4exp.attention.key_length"] = uint64_t(256);
g.metadata["qwen4exp.attention.value_length"] = uint64_t(256);
g.metadata["qwen4exp.expert_feed_forward_length"] = uint64_t(512);
g.metadata["qwen4exp.expert_shared_feed_forward_length"] = uint64_t(512);
g.metadata["qwen4exp.nextn_predict_layers"] = uint64_t(1);
g.metadata["qwen4exp.ssm.conv_kernel"] = uint64_t(4);
g.metadata["qwen4exp.ssm.state_size"] = uint64_t(128);
g.metadata["qwen4exp.ssm.group_count"] = uint64_t(16);
g.metadata["qwen4exp.ssm.time_step_rank"] = uint64_t(32);
g.metadata["qwen4exp.ssm.inner_size"] = uint64_t(4096);
g.metadata["qwen4exp.attention.recurrent_layers"] =
    std::vector<uint64_t>{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1,
                          1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0};
g.metadata["qwen4exp.full_attention_interval"] = uint64_t(4);
g.metadata["qwen4exp.rope.dimension_count"] = uint64_t(64);
g.metadata["qwen4exp.hyper_connection.count"] = uint64_t(4);
g.metadata["qwen4exp.hyper_connection.low_rank"] = uint64_t(256);
g.metadata["qwen4exp.attention.indexer.head_count"] = uint64_t(4);
g.metadata["qwen4exp.attention.indexer.key_length"] = uint64_t(128);
g.metadata["qwen4exp.attention.indexer.top_k"] = uint64_t(2048);
g.metadata["qwen4exp.attention.compress_ratios"] =
    std::vector<uint64_t>{0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0,
                          0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 4};
g.metadata["qwen4exp.ple.layers"] = std::vector<uint64_t>{1};
g.metadata["qwen4exp.ple.ngram_size"] = uint64_t(3);
g.metadata["qwen4exp.ple.heads_per_ngram"] = uint64_t(8);
g.metadata["qwen4exp.ple.conv_kernel"] = uint64_t(4);
g.metadata["qwen4exp.ple.eos_token_id"] = uint64_t(248044);
g.metadata["qwen4exp.ple.image_token_id"] = uint64_t(248056);
g.metadata["qwen4exp.embedding_length_per_layer_input"] = uint64_t(128);
g.metadata["qwen4exp.ple.layer_multipliers"] =
    std::vector<uint64_t>{23703573157769, 20109073645365, 8052911324071};
g.metadata["qwen4exp.ple.head_offsets"] = std::vector<uint64_t>{
    0,        10000019, 20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
g.metadata["qwen4exp.ple.head_vocab_sizes"] =
    std::vector<uint64_t>{10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                          10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
add("output.weight", {2048, 248320}, 8);
add("output_hc_down.weight", {8192, 256}, 8);
add("output_hc_norm.weight", {8192}, 0);
add("output_hc_up.weight", {256, 8192}, 8);
add("token_embd.weight", {2048, 248320}, 8);
for (int i = 0; i <= 40; i++) {
    std::string p = "blk." + std::to_string(i) + ".";
    add(p + "ffn_down_exps.weight", {512, 2048, 256}, i == 40 ? 8 : i < 3 || i >= 33 ? 13 : 12);
    add(p + "ffn_down_shexp.weight", {512, 2048}, 8);
    add(p + "ffn_gate_exps.weight", {2048, 512, 256}, i == 40 ? 8 : i < 3 || i >= 33 ? 13 : 23);
    add(p + "ffn_gate_inp.weight", {2048, 256}, 0);
    add(p + "ffn_gate_inp_shexp.weight", {2048}, 0);
    add(p + "ffn_gate_shexp.weight", {2048, 512}, 8);
    add(p + "ffn_up_exps.weight", {2048, 512, 256}, i == 40 ? 8 : i < 3 || i >= 33 ? 13 : 23);
    add(p + "ffn_up_shexp.weight", {2048, 512}, 8);
    add(p + "hc_attn_down_inject.weight", {8192, 260}, 8);
    add(p + "hc_attn_norm.weight", {8192}, 0);
    add(p + "hc_attn_up.weight", {256, 8192}, 8);
    add(p + "hc_ffn_down_inject.weight", {8192, 260}, 8);
    add(p + "hc_ffn_norm.weight", {8192}, 0);
    add(p + "hc_ffn_up.weight", {256, 8192}, 8);
    if (i % 4 != 3 && i < 40) {
        add(p + "ssm_norm.weight", {128}, 0);
        add(p + "attn_qkv_gate.weight", {2048, 12288}, 8);
        add(p + "ssm_dt.bias", {32}, 0);
        add(p + "ssm_a", {32}, 0);
        add(p + "ssm_beta_alpha.weight", {2048, 64}, 8);
        add(p + "ssm_out.weight", {4096, 2048}, 8);
        add(p + "ssm_conv1d.weight", {4, 8192}, 0);
    } else {
        add(p + "attn_k_norm.weight", {256}, 0);
        add(p + "attn_q.weight", {2048, 8192}, 8);
        add(p + "indexer.q_proj.weight", {2048, 512}, 30);
        add(p + "attn_output.weight", {4096, 2048}, 8);
        add(p + "indexer.q_norm.weight", {128}, 0);
        add(p + "indexer.k_proj.weight", {2048, 128}, 30);
        add(p + "attn_v.weight", {2048, 512}, 8);
        add(p + "indexer.k_norm.weight", {128}, 0);
        add(p + "attn_q_norm.weight", {256}, 0);
        add(p + "attn_k.weight", {2048, 512}, 8);
    }
    if (i == 1) {
        add(p + "ple_conv1d.weight", {4, 8192}, 30);
        add(p + "ple_key.weight", {2048, 8192}, 8);
        add(p + "ple_norm_conv.weight", {8192}, 0);
        add(p + "ple_norm_key.weight", {8192}, 0);
        add(p + "ple_norm_query.weight", {8192}, 0);
        add(p + "ple_value.weight", {2048, 2048}, 8);
    }
    if (i == 40) {
        add(p + "nextn.eh_proj.weight", {4096, 2048}, 8);
        add(p + "nextn.enorm.weight", {2048}, 0);
        add(p + "nextn.hc_head_down.weight", {8192, 256}, 8);
        add(p + "nextn.hc_head_norm.weight", {8192}, 0);
        add(p + "nextn.hc_head_up.weight", {256, 8192}, 8);
        add(p + "nextn.hnorm.weight", {8192}, 0);
    }
}
add("per_layer_token_embd.weight", {128, 160003584}, 3);
