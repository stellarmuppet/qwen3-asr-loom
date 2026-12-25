// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-ASR-1.7B recognition service command programs. All dynamic request
// extents live in the work header and are read by command-specific kernels;
// command schedules themselves contain only fixed launches, allocations,
// parameter views, and arithmetic over unrolled layer indices.

#include "decoder.cxx"

#include <loomcxx/command.h>

// --- Audio encode stage --------------------------------------------------

[[loom::command_program, loom::symbol("qwen_asr_encode")]]
void qwen_asr_encode(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  (void)output;
  auto* tables_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kTablesFloats});
  auto tables = loom::buffer::root(tables_storage);
  auto* posemb_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kTokensPerChunk * kEncoderDim});
  auto posemb = loom::buffer::root(posemb_storage);
  auto* power_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kPowerFloats});
  auto power = loom::buffer::root(power_storage);
  auto* mel_spec_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kMaxFrames * kMelBins});
  auto mel_spec = loom::buffer::root(mel_spec_storage);
  auto* frame_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kMaxFrames});
  auto frame_max = loom::buffer::root(frame_max_storage);
  auto* stats_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{8});
  auto stats = loom::buffer::root(stats_storage);
  auto* mel_f32_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kMaxFrames * kMelBins});
  auto mel_f32 = loom::buffer::root(mel_f32_storage);
  auto* mel_bf16_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxFrames * kMelBins});
  auto mel_bf16 = loom::buffer::root(mel_bf16_storage);
  auto* conv1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxChunks * kConvHidden * 64 * 50});
  auto conv1 = loom::buffer::root(conv1_storage);
  auto* conv2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxChunks * kConvHidden * 32 * 25});
  auto conv2 = loom::buffer::root(conv2_storage);
  auto* conv3_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxChunks * kConvHidden * 16 * 13});
  auto conv3 = loom::buffer::root(conv3_storage);
  auto* conv3_packed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * 7680});
  auto conv3_packed = loom::buffer::root(conv3_packed_storage);
  auto* im2col_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxChunks * 32 * 25 * kConvHidden * 9});
  auto im2col = loom::buffer::root(im2col_storage);
  auto* hidden_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* normed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto q = loom::buffer::root(q_storage);
  auto* k_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto k = loom::buffer::root(k_storage);
  auto* v_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto v = loom::buffer::root(v_storage);
  auto* attn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderDim});
  auto attn = loom::buffer::root(attn_storage);
  auto* fc1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kEncoderFfn});
  auto fc1 = loom::buffer::root(fc1_storage);
  auto* attn_weights_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kMaxAudioTokens * kEncoderHeads * kEncoderWindowTokens});
  auto attn_weights = loom::buffer::root(attn_weights_storage);

  loom::kernel::launch<qwen_asr_mel_tables>(tables);
  loom::kernel::launch<qwen_asr_posemb>(posemb);
  loom::kernel::launch<qwen_asr_cmd_fbank_power>(work, loom::buffer::cast<const float>(tables), power);
  loom::kernel::launch<qwen_asr_cmd_fbank_mel>(work, loom::buffer::cast<const float>(tables), power, mel_spec, frame_max);
  loom::kernel::launch<qwen_asr_cmd_fbank_global>(work, frame_max, stats);
  loom::kernel::launch<qwen_asr_cmd_fbank_finalize>(work, mel_spec, stats, mel_f32);
  loom::kernel::launch<qwen_asr_cmd_cast_bf16>(work, loom::buffer::cast<const float>(mel_f32), mel_bf16);

  auto conv1_w = loom::command::parameter<
      loom::type::shape<480, 1, 3, 3>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d1.weight");
  auto conv1_b = loom::command::parameter<loom::type::shape<480>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d1.bias");
  auto conv2_w = loom::command::parameter<
      loom::type::shape<480, 480, 3, 3>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d2.weight");
  auto conv2_b = loom::command::parameter<loom::type::shape<480>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d2.bias");
  auto conv3_w = loom::command::parameter<
      loom::type::shape<480, 480, 3, 3>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d3.weight");
  auto conv3_b = loom::command::parameter<loom::type::shape<480>, const BFloat>(
      parameters, "thinker.audio_tower.conv2d3.bias");
  loom::kernel::launch<qwen_asr_cmd_conv1>(
      work, mel_bf16, loom::command::base(conv1_w),
      loom::command::base(conv1_b), conv1);
  loom::kernel::launch<qwen_asr_cmd_conv2_im2col>(work, conv1, im2col);
  loom::kernel::launch<qwen_asr_cmd_conv2_gemm>(
      work, loom::buffer::cast<const BFloat>(im2col),
      loom::command::base(conv2_w), loom::command::base(conv2_b), conv2);
  loom::kernel::launch<qwen_asr_cmd_conv3_im2col>(
      work, loom::buffer::cast<const BFloat>(conv2), im2col);
  loom::kernel::launch<qwen_asr_cmd_conv3_gemm>(
      work, loom::buffer::cast<const BFloat>(im2col),
      loom::command::base(conv3_w), loom::command::base(conv3_b), conv3);
  loom::kernel::launch<qwen_asr_cmd_conv3_pack>(work, conv3, conv3_packed);

  auto conv_out_w = loom::command::parameter<
      loom::type::shape<1024, 7680>, const BFloat>(
      parameters, "thinker.audio_tower.conv_out.weight");
  auto conv_out_base = loom::command::base(conv_out_w);
  auto posemb_base = loom::buffer::cast<const BFloat>(posemb);
  loom::kernel::launch<qwen_asr_cmd_conv_out>(
      work, conv3_packed, conv_out_base, conv_out_base, posemb_base, hidden);

  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kEncoderLayers};
                        layer = layer + Index{1}) {
    auto ln1_w = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn_layer_norm.weight", layer);
    auto ln1_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn_layer_norm.bias", layer);
    auto q_w = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.q_proj.weight", layer);
    auto q_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.q_proj.bias", layer);
    auto k_w = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.k_proj.weight", layer);
    auto k_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.k_proj.bias", layer);
    auto v_w = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.v_proj.weight", layer);
    auto v_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.v_proj.bias", layer);
    auto o_w = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.out_proj.weight", layer);
    auto o_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.self_attn.out_proj.bias", layer);
    auto ln2_w = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.final_layer_norm.weight", layer);
    auto ln2_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.final_layer_norm.bias", layer);
    auto fc1_w = loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.fc1.weight", layer);
    auto fc1_b = loom::command::parameter<loom::type::shape<4096>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.fc1.bias", layer);
    auto fc2_w = loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.fc2.weight", layer);
    auto fc2_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "thinker.audio_tower.layers.{}.fc2.bias", layer);

    auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
    auto q_w_base = loom::command::base(q_w);
    auto q_b_base = loom::command::base(q_b);
    auto k_w_base = loom::command::base(k_w);
    auto k_b_base = loom::command::base(k_b);
    auto v_w_base = loom::command::base(v_w);
    auto v_b_base = loom::command::base(v_b);
    auto o_w_base = loom::command::base(o_w);
    auto o_b_base = loom::command::base(o_b);
    auto fc1_w_base = loom::command::base(fc1_w);
    auto fc1_b_base = loom::command::base(fc1_b);
    auto fc2_w_base = loom::command::base(fc2_w);
    auto fc2_b_base = loom::command::base(fc2_b);

    loom::kernel::launch<qwen_asr_cmd_enc_layernorm>(
        work, hidden_const, loom::command::base(ln1_w),
        loom::command::base(ln1_b), normed);
    auto normed_const = loom::buffer::cast<const BFloat>(normed);
    loom::kernel::launch<qwen_asr_cmd_enc_q>(
        work, normed_const, q_w_base, q_b_base, q_w_base, q);
    loom::kernel::launch<qwen_asr_cmd_enc_k>(
        work, normed_const, k_w_base, k_b_base, k_w_base, k);
    loom::kernel::launch<qwen_asr_cmd_enc_v>(
        work, normed_const, v_w_base, v_b_base, v_w_base, v);
    loom::kernel::launch<qwen_asr_cmd_enc_attn_weights>(
        work, q, k, attn_weights);
    auto attn_weights_const = loom::buffer::cast<const float>(attn_weights);
    loom::kernel::launch<qwen_asr_cmd_enc_attn_values>(
        work, attn_weights_const, v, attn);
    auto attn_const = loom::buffer::cast<const BFloat>(attn);
    loom::kernel::launch<qwen_asr_cmd_enc_o>(
        work, attn_const, o_w_base, o_b_base, hidden_const, hidden);
    loom::kernel::launch<qwen_asr_cmd_enc_layernorm>(
        work, hidden_const, loom::command::base(ln2_w),
        loom::command::base(ln2_b), normed);
    loom::kernel::launch<qwen_asr_cmd_enc_fc1>(
        work, normed_const, fc1_w_base, fc1_b_base, fc1_w_base, fc1);
    auto fc1_const = loom::buffer::cast<const BFloat>(fc1);
    loom::kernel::launch<qwen_asr_cmd_enc_fc2>(
        work, fc1_const, fc2_w_base, fc2_b_base, hidden_const, hidden);
  }

  auto ln_post_w = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "thinker.audio_tower.ln_post.weight");
  auto ln_post_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "thinker.audio_tower.ln_post.bias");
  auto proj1_w = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
      parameters, "thinker.audio_tower.proj1.weight");
  auto proj1_b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "thinker.audio_tower.proj1.bias");
  auto proj2_w = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "thinker.audio_tower.proj2.weight");
  auto proj2_b = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "thinker.audio_tower.proj2.bias");

  loom::kernel::launch<qwen_asr_cmd_enc_layernorm>(
      work, loom::buffer::cast<const BFloat>(hidden),
      loom::command::base(ln_post_w), loom::command::base(ln_post_b), normed);
  auto proj1_w_base = loom::command::base(proj1_w);
  auto proj1_b_base = loom::command::base(proj1_b);
  auto proj2_w_base = loom::command::base(proj2_w);
  auto proj2_b_base = loom::command::base(proj2_b);
  loom::kernel::launch<qwen_asr_cmd_enc_proj1>(
      work, loom::buffer::cast<const BFloat>(normed), proj1_w_base,
      proj1_b_base, proj1_w_base, hidden);
  loom::kernel::launch<qwen_asr_cmd_enc_proj2>(
      work, loom::buffer::cast<const BFloat>(hidden), proj2_w_base,
      proj2_b_base, proj2_w_base, loom::buffer::cast<BFloat>(streams));
}

// --- Decoder prefill stage ----------------------------------------------

[[loom::command_program, loom::symbol("qwen_asr_prefill")]]
void qwen_asr_prefill(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  auto* hidden_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderDim});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* normed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderDim});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderDim});
  auto q_proj = loom::buffer::root(q_storage);
  auto* qp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderDim});
  auto q_prepared = loom::buffer::root(qp_storage);
  auto* attn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderDim});
  auto attn_out = loom::buffer::root(attn_storage);
  auto* k_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderKvHeads * kDecoderHeadDim});
  auto k_proj = loom::buffer::root(k_storage);
  auto* v_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderKvHeads * kDecoderHeadDim});
  auto v_proj = loom::buffer::root(v_storage);
  auto* gate_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderFfn});
  auto gate_buf = loom::buffer::root(gate_storage);
  auto* up_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderFfn});
  auto up_buf = loom::buffer::root(up_storage);
  auto* fc_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderFfn});
  auto fc_buf = loom::buffer::root(fc_storage);
  auto* last_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto last_hidden = loom::buffer::root(last_storage);
  auto* logits_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kVocabSize});
  auto logits = loom::buffer::root(logits_storage);
  auto* argmax_v_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{1024});
  auto argmax_values = loom::buffer::root(argmax_v_storage);
  auto* argmax_i_storage = loom::buffer::alloca<int, loom::memory_space::global, 256>(Index{1024});
  auto argmax_indices = loom::buffer::root(argmax_i_storage);
  auto* w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kContextCapacity * kDecoderHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(w_storage);

  auto embed_w = loom::command::parameter<loom::type::shape<151936, 2048>, const BFloat>(
      parameters, "thinker.model.embed_tokens.weight");
  auto embed_base = loom::command::base(embed_w);
  loom::kernel::launch<qwen_asr_dec_embed_prompt>(
      work, streams, embed_base, hidden);

  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kDecoderLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.input_layernorm.weight", layer);
    auto qw = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.q_proj.weight", layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.k_proj.weight", layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.v_proj.weight", layer);
    auto ow = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.o_proj.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.post_attention_layernorm.weight", layer);
    auto gw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.gate_proj.weight", layer);
    auto uw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.up_proj.weight", layer);
    auto dw = loom::command::parameter<loom::type::shape<2048, 6144>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.down_proj.weight", layer);
    Offset layer_offset = Offset{static_cast<unsigned long long>(kStreamKvOffsets)} +
                          loom::index::scale(layer, Offset{static_cast<unsigned long long>(kStreamKvLayerBytes)});
    auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
    auto q_w_base = loom::command::base(qw);
    auto k_w_base = loom::command::base(kw);
    auto v_w_base = loom::command::base(vw);
    auto o_w_base = loom::command::base(ow);
    auto g_w_base = loom::command::base(gw);
    auto u_w_base = loom::command::base(uw);
    auto d_w_base = loom::command::base(dw);

    loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln1), normed);
    auto normed_const = loom::buffer::cast<const BFloat>(normed);
    loom::kernel::launch<qwen_asr_cmd_dec_q>(
        work, normed_const, q_w_base, q_w_base, q_w_base, q_proj);
    loom::kernel::launch<qwen_asr_cmd_dec_k>(
        work, normed_const, k_w_base, k_w_base, k_w_base, k_proj);
    loom::kernel::launch<qwen_asr_cmd_dec_v>(
        work, normed_const, v_w_base, v_w_base, v_w_base, v_proj);
    loom::kernel::launch<qwen_asr_dec_q_prepare>(
        work, q_proj, loom::command::base(qn), q_prepared);
    loom::kernel::launch<qwen_asr_dec_kv_prepare>(
        work, k_proj, v_proj, loom::command::base(kn), streams,
        layer_offset);
    loom::kernel::launch<qwen_asr_dec_attn_weights>(
        work, q_prepared, streams, layer_offset, attn_weights);
    loom::kernel::launch<qwen_asr_dec_attn_values>(
        work, loom::buffer::cast<const float>(attn_weights), streams,
        layer_offset, attn_out);
    loom::kernel::launch<qwen_asr_cmd_dec_o>(
        work, loom::buffer::cast<const BFloat>(attn_out), o_w_base,
        o_w_base, hidden_const, hidden);
    loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln2), normed);
    loom::kernel::launch<qwen_asr_cmd_dec_gate>(
        work, normed_const, g_w_base, g_w_base, g_w_base, gate_buf);
    loom::kernel::launch<qwen_asr_cmd_dec_up>(
        work, normed_const, u_w_base, u_w_base, u_w_base, up_buf);
    loom::kernel::launch<qwen_asr_dec_swiglu>(
        work, loom::buffer::cast<const BFloat>(gate_buf),
        loom::buffer::cast<const BFloat>(up_buf), fc_buf);
    loom::kernel::launch<qwen_asr_cmd_dec_down>(
        work, loom::buffer::cast<const BFloat>(fc_buf), d_w_base,
        d_w_base, hidden_const, hidden);
  }

  auto final_norm = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "thinker.model.norm.weight");
  loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(hidden),
      loom::command::base(final_norm), normed);
  loom::kernel::launch<qwen_asr_dec_select_last>(
      work, loom::buffer::cast<const BFloat>(normed), last_hidden);
  loom::kernel::launch<qwen_asr_cmd_dec_lm_head>(
      work, last_hidden, embed_base, embed_base, embed_base, logits);
  loom::kernel::launch<qwen_asr_dec_argmax_partial>(
      loom::buffer::cast<const BFloat>(logits), argmax_values, argmax_indices);
  loom::kernel::launch<qwen_asr_dec_argmax>(
      loom::buffer::cast<const float>(argmax_values),
      loom::buffer::cast<const int>(argmax_indices),
      loom::buffer::cast<int>(output));
}

// --- Decoder single-token stage -----------------------------------------

[[loom::command_program, loom::symbol("qwen_asr_decode")]]
void qwen_asr_decode(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  auto* hidden_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* normed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto q_proj = loom::buffer::root(q_storage);
  auto* qp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto q_prepared = loom::buffer::root(qp_storage);
  auto* attn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderDim});
  auto attn_out = loom::buffer::root(attn_storage);
  auto* k_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderKvHeads * kDecoderHeadDim});
  auto k_proj = loom::buffer::root(k_storage);
  auto* v_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderKvHeads * kDecoderHeadDim});
  auto v_proj = loom::buffer::root(v_storage);
  auto* gate_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderFfn});
  auto gate_buf = loom::buffer::root(gate_storage);
  auto* up_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderFfn});
  auto up_buf = loom::buffer::root(up_storage);
  auto* fc_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kDecoderFfn});
  auto fc_buf = loom::buffer::root(fc_storage);
  auto* logits_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kVocabSize});
  auto logits = loom::buffer::root(logits_storage);
  auto* argmax_v_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{1024});
  auto argmax_values = loom::buffer::root(argmax_v_storage);
  auto* argmax_i_storage = loom::buffer::alloca<int, loom::memory_space::global, 256>(Index{1024});
  auto argmax_indices = loom::buffer::root(argmax_i_storage);
  auto* attn_partial_out_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kDecoderHeads * kDecoderAttnBlocks * kDecoderHeadDim});
  auto attn_partial_out = loom::buffer::root(attn_partial_out_storage);
  auto* attn_partial_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kDecoderHeads * kDecoderAttnBlocks});
  auto attn_partial_max = loom::buffer::root(attn_partial_max_storage);
  auto* attn_partial_sum_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kDecoderHeads * kDecoderAttnBlocks});
  auto attn_partial_sum = loom::buffer::root(attn_partial_sum_storage);
  auto* w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{kDecoderHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(w_storage);

  auto embed_w = loom::command::parameter<loom::type::shape<151936, 2048>, const BFloat>(
      parameters, "thinker.model.embed_tokens.weight");
  auto embed_base = loom::command::base(embed_w);
  loom::kernel::launch<qwen_asr_dec_embed_token>(
      work, embed_base, hidden);

  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kDecoderLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.input_layernorm.weight", layer);
    auto qw = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.q_proj.weight", layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.k_proj.weight", layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.v_proj.weight", layer);
    auto ow = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.o_proj.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "thinker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.post_attention_layernorm.weight", layer);
    auto gw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.gate_proj.weight", layer);
    auto uw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.up_proj.weight", layer);
    auto dw = loom::command::parameter<loom::type::shape<2048, 6144>, const BFloat>(
        parameters, "thinker.model.layers.{}.mlp.down_proj.weight", layer);
    Offset layer_offset = Offset{static_cast<unsigned long long>(kStreamKvOffsets)} +
                          loom::index::scale(layer, Offset{static_cast<unsigned long long>(kStreamKvLayerBytes)});
    auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
    auto q_w_base = loom::command::base(qw);
    auto k_w_base = loom::command::base(kw);
    auto v_w_base = loom::command::base(vw);
    auto o_w_base = loom::command::base(ow);
    auto g_w_base = loom::command::base(gw);
    auto u_w_base = loom::command::base(uw);
    auto d_w_base = loom::command::base(dw);

    loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln1), normed);
    auto normed_const = loom::buffer::cast<const BFloat>(normed);
    loom::kernel::launch<qwen_asr_cmd_dec_q>(
        work, normed_const, q_w_base, q_w_base, q_w_base, q_proj);
    loom::kernel::launch<qwen_asr_cmd_dec_k>(
        work, normed_const, k_w_base, k_w_base, k_w_base, k_proj);
    loom::kernel::launch<qwen_asr_cmd_dec_v>(
        work, normed_const, v_w_base, v_w_base, v_w_base, v_proj);
    loom::kernel::launch<qwen_asr_dec_q_prepare>(
        work, q_proj, loom::command::base(qn), q_prepared);
    loom::kernel::launch<qwen_asr_dec_kv_prepare>(
        work, k_proj, v_proj, loom::command::base(kn), streams,
        layer_offset);
    loom::kernel::launch<qwen_asr_dec_decode_attn_stage1>(
        work, loom::buffer::cast<const BFloat>(q_prepared), streams,
        layer_offset, attn_partial_out, attn_partial_max, attn_partial_sum,
        attn_weights);
    loom::kernel::launch<qwen_asr_dec_decode_attn_stage2>(
        work, streams, layer_offset, attn_partial_out, attn_partial_max,
        attn_partial_sum, attn_weights, attn_out);
    loom::kernel::launch<qwen_asr_cmd_dec_o>(
        work, loom::buffer::cast<const BFloat>(attn_out), o_w_base,
        o_w_base, hidden_const, hidden);
    loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln2), normed);
    loom::kernel::launch<qwen_asr_cmd_dec_gate>(
        work, normed_const, g_w_base, g_w_base, g_w_base, gate_buf);
    loom::kernel::launch<qwen_asr_cmd_dec_up>(
        work, normed_const, u_w_base, u_w_base, u_w_base, up_buf);
    loom::kernel::launch<qwen_asr_dec_swiglu>(
        work, loom::buffer::cast<const BFloat>(gate_buf),
        loom::buffer::cast<const BFloat>(up_buf), fc_buf);
    loom::kernel::launch<qwen_asr_cmd_dec_down>(
        work, loom::buffer::cast<const BFloat>(fc_buf), d_w_base,
        d_w_base, hidden_const, hidden);
  }

  auto final_norm = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "thinker.model.norm.weight");
  loom::kernel::launch<qwen_asr_cmd_dec_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(hidden),
      loom::command::base(final_norm), normed);
  loom::kernel::launch<qwen_asr_cmd_dec_lm_head>(
      work, loom::buffer::cast<const BFloat>(normed), embed_base,
      embed_base, embed_base, logits);
  loom::kernel::launch<qwen_asr_dec_argmax_partial>(
      loom::buffer::cast<const BFloat>(logits), argmax_values, argmax_indices);
  loom::kernel::launch<qwen_asr_dec_argmax>(
      loom::buffer::cast<const float>(argmax_values),
      loom::buffer::cast<const int>(argmax_indices),
      loom::buffer::cast<int>(output));
}

[[loom::command_program, loom::symbol("qwen_asr_finalize")]]
void qwen_asr_finalize(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  auto final_norm =
      loom::command::parameter<loom::type::shape<2048>, const BFloat>(
          parameters, "thinker.model.norm.weight");
  loom::kernel::launch<qwen_asr_cmd_finalize>(
      work, requests, conditioning, streams, output,
      loom::command::base(final_norm));
}
