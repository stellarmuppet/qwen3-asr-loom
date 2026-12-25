// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-ASR-1.7B recognition service command programs: audio encode,
// decoder prefill, and single-token decode.

#include "audio.cxx"

#include <loomcxx/command.h>

// --- Shared workspace helpers -------------------------------------------

[[loom::inline]] int load_word(loom::type::view<loom::type::shape<16>, int> header,
                               int word) {
  return loom::view::load(header, Index{word});
}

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
  auto header = loom::buffer::view<16>(loom::buffer::cast<int>(work),
                                       Offset{kWorkHeaderOffset}, {});
  int sample_count = load_word(header, kWorkSampleCount);
  int valid_frames_i32 = load_word(header, kWorkValidFrames);
  int padded_frames_i32 = load_word(header, kWorkPaddedFrames);
  int chunks_i32 = load_word(header, kWorkChunks);
  int tokens_i32 = load_word(header, kWorkAudioTokens);
  Index valid_frames = loom::index::cast(valid_frames_i32);
  Index padded_frames = loom::index::cast(padded_frames_i32);
  Index chunks = loom::index::cast(chunks_i32);
  Index tokens = loom::index::cast(tokens_i32);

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
  auto* conv3_packed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(Index{kMaxAudioTokens * kConvHidden * 16 * 13});
  auto conv3_packed = loom::buffer::root(conv3_packed_storage);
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

  // Front end: tables, position table, log-mel, BF16 cast.
  loom::kernel::launch<qwen_asr_mel_tables>(tables);
  loom::kernel::launch<qwen_asr_posemb>(posemb);
  loom::kernel::launch<qwen_asr_fbank_power>(
      loom::kernel::workload(valid_frames),
      loom::buffer::cast<const float>(work), loom::buffer::cast<const float>(tables),
      power, sample_count, valid_frames_i32);
  loom::kernel::launch<qwen_asr_fbank_mel>(
      loom::kernel::workload(valid_frames),
      loom::buffer::cast<const float>(tables), loom::buffer::cast<const float>(power),
      mel_spec, frame_max, valid_frames_i32);
  loom::kernel::launch<qwen_asr_fbank_global>(frame_max, stats, valid_frames_i32);
  loom::kernel::launch<qwen_asr_fbank_finalize>(
      loom::kernel::workload(padded_frames),
      loom::buffer::cast<const float>(mel_spec), loom::buffer::cast<const float>(stats),
      mel_f32, valid_frames_i32, padded_frames_i32);
  Index mel_elems = padded_frames * Index{kMelBins};
  loom::kernel::launch<qwen_asr_cast_bf16>(
      loom::kernel::workload(mel_elems), loom::buffer::cast<const float>(mel_f32),
      mel_bf16, mel_elems);

  // Conv downsampling.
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
  loom::kernel::launch<qwen_asr_conv1>(
      loom::kernel::workload(chunks), mel_bf16,
      loom::command::base(conv1_w), loom::command::base(conv1_b), conv1, chunks);
  loom::kernel::launch<qwen_asr_conv2>(
      loom::kernel::workload(chunks), conv1,
      loom::command::base(conv2_w), loom::command::base(conv2_b), conv2, chunks);
  loom::kernel::launch<qwen_asr_conv3>(
      loom::kernel::workload(chunks), conv2,
      loom::command::base(conv3_w), loom::command::base(conv3_b), conv3, chunks);
  loom::kernel::launch<qwen_asr_conv3_pack>(
      loom::kernel::workload(tokens), conv3, conv3_packed, chunks, tokens);

  // conv_out + sinusoidal positions -> encoder hidden.
  auto conv_out_w = loom::command::parameter<
      loom::type::shape<1024, 7680>, const BFloat>(
      parameters, "thinker.audio_tower.conv_out.weight");
  auto conv_out_base = loom::command::base(conv_out_w);
  auto posemb_base = loom::buffer::cast<const BFloat>(posemb);
  loom::kernel::launch<qwen_asr_conv_out>(
      loom::kernel::workload(tokens), conv3_packed, conv_out_base, conv_out_base,
      posemb_base, hidden, tokens);

  // 24 encoder layers.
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

    loom::kernel::launch<qwen_asr_enc_layernorm>(
        loom::kernel::workload(tokens), hidden,
        loom::command::base(ln1_w), loom::command::base(ln1_b), normed, tokens);
    loom::kernel::launch<qwen_asr_enc_q>(
        loom::kernel::workload(tokens), normed,
        loom::command::base(q_w), loom::command::base(q_b), loom::command::base(q_w),
        q, tokens);
    loom::kernel::launch<qwen_asr_enc_k>(
        loom::kernel::workload(tokens), normed,
        loom::command::base(k_w), loom::command::base(k_b), loom::command::base(k_w),
        k, tokens);
    loom::kernel::launch<qwen_asr_enc_v>(
        loom::kernel::workload(tokens), normed,
        loom::command::base(v_w), loom::command::base(v_b), loom::command::base(v_w),
        v, tokens);
    loom::kernel::launch<qwen_asr_enc_attn_weights>(
        loom::kernel::workload(tokens), q, k, attn_weights, tokens);
    loom::kernel::launch<qwen_asr_enc_attn_values>(
        loom::kernel::workload(tokens), attn_weights, v, attn, tokens);
    loom::kernel::launch<qwen_asr_enc_o>(
        loom::kernel::workload(tokens), attn,
        loom::command::base(o_w), loom::command::base(o_b),
        loom::buffer::cast<const BFloat>(hidden), hidden, tokens);
    loom::kernel::launch<qwen_asr_enc_layernorm>(
        loom::kernel::workload(tokens), hidden,
        loom::command::base(ln2_w), loom::command::base(ln2_b), normed, tokens);
    loom::kernel::launch<qwen_asr_enc_fc1>(
        loom::kernel::workload(tokens), normed,
        loom::command::base(fc1_w), loom::command::base(fc1_b), loom::command::base(fc1_w),
        fc1, tokens);
    loom::kernel::launch<qwen_asr_enc_fc2>(
        loom::kernel::workload(tokens), fc1,
        loom::command::base(fc2_w), loom::command::base(fc2_b),
        loom::buffer::cast<const BFloat>(hidden), hidden, tokens);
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

  loom::kernel::launch<qwen_asr_enc_layernorm>(
      loom::kernel::workload(tokens), hidden,
      loom::command::base(ln_post_w), loom::command::base(ln_post_b), normed, tokens);
  loom::kernel::launch<qwen_asr_proj1>(
      loom::kernel::workload(tokens), normed,
      loom::command::base(proj1_w), loom::command::base(proj1_b),
      loom::command::base(proj1_w), hidden, tokens);
  loom::kernel::launch<qwen_asr_proj2>(
      loom::kernel::workload(tokens), hidden,
      loom::command::base(proj2_w), loom::command::base(proj2_b),
      loom::command::base(proj2_w), loom::buffer::cast<BFloat>(streams), tokens);
}
