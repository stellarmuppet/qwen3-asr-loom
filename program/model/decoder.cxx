// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-ASR-1.7B decoder kernels: BF16 projections, RMSNorm, GQA causal
// attention with BF16 KV cache, RoPE, SwiGLU, and vocabulary argmax.

#include "audio.cxx"

// --- Decoder linear projections -----------------------------------------

[[loom::kernel(config_linear<2048, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_q")]]
void qwen_asr_dec_q(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<2048, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<1024, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_k")]]
void qwen_asr_dec_k(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<1024, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<1024, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_v")]]
void qwen_asr_dec_v(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<1024, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<2048, 2048, false, 2>),
  loom::symbol("qwen_asr_dec_o")]]
void qwen_asr_dec_o(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<2048, 2048, false, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<6144, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_gate")]]
void qwen_asr_dec_gate(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<6144, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<6144, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_up")]]
void qwen_asr_dec_up(loom::type::buffer<const BFloat> input,
                     loom::type::buffer<const BFloat> weight,
                     loom::type::buffer<const BFloat> bias,
                     loom::type::buffer<const BFloat> aux,
                     loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<6144, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<2048, 6144, false, 2>),
  loom::symbol("qwen_asr_dec_down")]]
void qwen_asr_dec_down(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<2048, 6144, false, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<151936, 2048, false, 0>),
  loom::symbol("qwen_asr_dec_lm_head")]]
void qwen_asr_dec_lm_head(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<151936, 2048, false, 0>(input, weight, bias, aux, output, tokens);
}

static loom::kernel::configuration config_cmd_dec_linear() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_q")]]
void qwen_asr_cmd_dec_q(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<2048, 2048, false, 0>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_k")]]
void qwen_asr_cmd_dec_k(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<1024, 2048, false, 0>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_v")]]
void qwen_asr_cmd_dec_v(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<1024, 2048, false, 0>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_o")]]
void qwen_asr_cmd_dec_o(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<2048, 2048, false, 2>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_gate")]]
void qwen_asr_cmd_dec_gate(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> bias,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<6144, 2048, false, 0>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_up")]]
void qwen_asr_cmd_dec_up(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<const BFloat> aux,
                         loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<6144, 2048, false, 0>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_down")]]
void qwen_asr_cmd_dec_down(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> bias,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  linear_body<2048, 6144, false, 2>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_dec_linear), loom::symbol("qwen_asr_cmd_dec_lm_head")]]
void qwen_asr_cmd_dec_lm_head(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const BFloat> input,
                              loom::type::buffer<const BFloat> weight,
                              loom::type::buffer<const BFloat> bias,
                              loom::type::buffer<const BFloat> aux,
                              loom::type::buffer<BFloat> output) {
  (void)work;
  linear_body<151936, 2048, false, 0>(input, weight, bias, aux, output,
                                      Index{1});
}

// --- RMSNorm -------------------------------------------------------------

template <loom::type::size_type DimN>
static loom::kernel::configuration config_dec_rmsnorm(Index tokens) {
  (void)tokens;
  QWEN_ASR_LAUNCH_1024();
}

template <loom::type::size_type DimN>
[[loom::inline]] void dec_rmsnorm_body(loom::type::buffer<const BFloat> input,
                                       loom::type::buffer<const BFloat> weight,
                                       loom::type::buffer<BFloat> output,
                                       Index tokens) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimMax = static_cast<long long>(DimN) - 1;
  constexpr float kEps = 1.0e-6f;
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(weight), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
  Index vec_step = lanes * Index{8};
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    Float8 sq8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index channel = lane * Index{8}; channel < kDim;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      Float8 xf = loom::convert<Float8>(xv);
      sq8 = loom::vector::fmaf(xf, xf, sq8);
    }
    float partial = loom::vector::reduce::addf(sq8, 0.0f);
    float sq_sum = loom::kernel::workgroup::reduce::addf(partial);
    float inv = loom::scalar::approximate::rsqrtf(
        sq_sum / static_cast<float>(DimN) + kEps);
    Float8 inv_vec = inv;
    for (Index channel = lane * Index{8}; channel < kDim;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      BFloat8 wraw = loom::vector::load<BFloat8>(
          wv, loom::type::indices{channel});
      Float8 xf = loom::convert<Float8>(xv);
      Float8 norm_raw = xf * inv_vec;
      BFloat8 norm_bf = loom::convert<BFloat8>(norm_raw);
      Float8 norm = loom::convert<Float8>(norm_bf);
      Float8 wf = loom::convert<Float8>(wraw);
      Float8 y_raw = norm * wf;
      BFloat8 packed = loom::convert<BFloat8>(y_raw);
      loom::vector::store(packed, ov, loom::type::indices{token, channel});
    }
  }
}

[[loom::kernel(config_dec_rmsnorm<kDecoderDim>),
  loom::symbol("qwen_asr_dec_rmsnorm")]]
void qwen_asr_dec_rmsnorm(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<BFloat> output, Index tokens) {
  dec_rmsnorm_body<kDecoderDim>(input, weight, output, tokens);
}

static loom::kernel::configuration config_cmd_dec_rmsnorm() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_dec_rmsnorm),
  loom::symbol("qwen_asr_cmd_dec_rmsnorm")]]
void qwen_asr_cmd_dec_rmsnorm(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const BFloat> input,
                              loom::type::buffer<const BFloat> weight,
                              loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  dec_rmsnorm_body<kDecoderDim>(input, weight, output,
                                loom::index::cast(tokens_i32));
}

// --- Embedding lookup ----------------------------------------------------

static loom::kernel::configuration config_embed_prompt() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_embed_prompt),
  loom::symbol("qwen_asr_dec_embed_prompt")]]
void qwen_asr_dec_embed_prompt(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<unsigned char> streams,
                               loom::type::buffer<const BFloat> embed_weight,
                               loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  int audio_tokens_i32 = work_word(work, kWorkAudioTokens);
  Index tokens = loom::index::cast(tokens_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  Index audio_tokens = loom::index::cast(audio_tokens_i32);
  loom::assume(loom::predicate::range(audio_tokens, 1, kMaxAudioTokens));
  auto ids = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(work), Offset{kWorkPromptOffset},
      loom::type::indices{tokens});
  auto audio = loom::buffer::view<loom::type::dynamic, kOutputDim>(
      loom::buffer::cast<const BFloat>(streams),
      loom::type::indices{audio_tokens});
  auto ew = loom::buffer::view<kVocabSize, kDecoderDim>(embed_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      output, loom::type::indices{tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    int id = loom::view::load(ids, token);
    bool is_audio = id == static_cast<int>(kAudioPadToken);
    Index row = loom::index::cast(id);
    Index audio_index = Index{0};
    if (is_audio) {
      for (Index i = Index{0}; i < token; i = i + Index{1}) {
        loom::assume(loom::predicate::range(i, 0, kContextCapacity - 1));
        int prior = loom::view::load(ids, i);
        if (prior == static_cast<int>(kAudioPadToken)) {
          audio_index = audio_index + Index{1};
        }
      }
    } else {
      loom::assume(loom::predicate::range(id, 0, kVocabSize - 1));
      loom::assume(loom::predicate::range(row, 0, kVocabSize - 1));
    }
    for (Index d = lane; d < Index{kDecoderDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderDim - 1));
      BFloat value;
      if (is_audio) {
        loom::assume(loom::predicate::range(audio_index, 0, audio_tokens));
        loom::assume(loom::predicate::lt(audio_index, audio_tokens));
        value = loom::view::load(audio, audio_index, d);
      } else {
        loom::assume(loom::predicate::range(row, 0, kVocabSize - 1));
        value = loom::view::load(ew, row, d);
      }
      loom::view::store(value, ov, token, d);
    }
  }
}

static loom::kernel::configuration config_embed_token() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_embed_token),
  loom::symbol("qwen_asr_dec_embed_token")]]
void qwen_asr_dec_embed_token(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const BFloat> embed_weight,
                              loom::type::buffer<BFloat> output) {
  auto header = work_header(work);
  int id = load_header(header, kWorkToken);
  loom::assume(loom::predicate::range(id, 0, kTokenizerVocab - 1));
  auto ew = loom::buffer::view<kVocabSize, kDecoderDim>(
      loom::buffer::cast<const BFloat>(embed_weight), {});
  auto ov = loom::buffer::view<1, kDecoderDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index row = loom::index::cast(id);
  for (Index d = lane; d < Index{kDecoderDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderDim - 1));
    BFloat value = loom::view::load(ew, row, d);
    loom::view::store(value, ov, Index{0}, d);
  }
}

// --- RoPE + K/V cache preparation ---------------------------------------

static loom::kernel::configuration config_dec_q_prepare() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_dec_q_prepare),
  loom::symbol("qwen_asr_dec_q_prepare")]]
void qwen_asr_dec_q_prepare(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const BFloat> q_in,
                            loom::type::buffer<const BFloat> q_norm_weight,
                            loom::type::buffer<BFloat> q_out) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index tokens = loom::index::cast(tokens_i32);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto qv = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q_in, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q_out, loom::type::indices{tokens});
  auto nw = loom::buffer::view<kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(q_norm_weight), {});
  Index total = tokens * Index{kDecoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderHeads};
  Index head = task % Index{kDecoderHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  float local_sq = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
    float x = static_cast<float>(loom::view::load(qv, token, ch));
    local_sq = local_sq + x * x;
  }
  float sq_sum = loom::kernel::workgroup::reduce::addf(local_sq);
  float inv = loom::scalar::approximate::rsqrtf(
      sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
  for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
    Index i2 = i + Index{kDecoderHeadDim / 2};
    loom::assume(loom::predicate::range(i2, 0, kDecoderHeadDim - 1));
    Index c1 = head_base + i;
    Index c2 = head_base + i2;
    loom::assume(loom::predicate::range(c1, 0, kDecoderDim - 1));
    loom::assume(loom::predicate::range(c2, 0, kDecoderDim - 1));
    float x1 = static_cast<float>(loom::view::load(qv, token, c1));
    float x2 = static_cast<float>(loom::view::load(qv, token, c2));
    float w1 = static_cast<float>(loom::view::load(nw, i));
    float w2 = static_cast<float>(loom::view::load(nw, i2));
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float freq = loom::scalar::approximate::expf(
        -0.21586735246819178f * static_cast<float>(
                                    loom::index::cast<int>(i)));
    float angle = static_cast<float>(loom::index::cast<int>(pos)) * freq;
    float c = bf16_round(loom::scalar::approximate::cosf(angle));
    float s = bf16_round(loom::scalar::approximate::sinf(angle));
    float o1 = bf16_round(v1 * c - v2 * s);
    float o2 = bf16_round(v2 * c + v1 * s);
    loom::view::store(static_cast<BFloat>(o1), ov, token, c1);
    loom::view::store(static_cast<BFloat>(o2), ov, token, c2);
  }
  }
}

static loom::kernel::configuration config_dec_kv_prepare() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_dec_kv_prepare),
  loom::symbol("qwen_asr_dec_kv_prepare")]]
void qwen_asr_dec_kv_prepare(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const BFloat> k_in,
                             loom::type::buffer<const BFloat> v_in,
                             loom::type::buffer<const BFloat> k_norm_weight,
                             loom::type::buffer<unsigned char> streams,
                             Offset layer_offset) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index tokens = loom::index::cast(tokens_i32);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto kv_in_k = loom::buffer::view<loom::type::dynamic, kDecoderKvHeads * kDecoderHeadDim>(
      k_in, loom::type::indices{tokens});
  auto kv_in_v = loom::buffer::view<loom::type::dynamic, kDecoderKvHeads * kDecoderHeadDim>(
      v_in, loom::type::indices{tokens});
  auto nw = loom::buffer::view<kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(k_norm_weight), {});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<BFloat>(streams), layer_offset, {});
  Index total = tokens * Index{kDecoderKvHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderKvHeads};
  Index head = task % Index{kDecoderKvHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderKvHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  float local_sq = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    float x = static_cast<float>(loom::view::load(kv_in_k, token, ch));
    local_sq = local_sq + x * x;
  }
  float sq_sum = loom::kernel::workgroup::reduce::addf(local_sq);
  float inv = loom::scalar::approximate::rsqrtf(
      sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
  for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
    Index i2 = i + Index{kDecoderHeadDim / 2};
    loom::assume(loom::predicate::range(i2, 0, kDecoderHeadDim - 1));
    Index c1 = head_base + i;
    Index c2 = head_base + i2;
    loom::assume(loom::predicate::range(c1, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    loom::assume(loom::predicate::range(c2, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    float x1 = static_cast<float>(loom::view::load(kv_in_k, token, c1));
    float x2 = static_cast<float>(loom::view::load(kv_in_k, token, c2));
    float w1 = static_cast<float>(loom::view::load(nw, i));
    float w2 = static_cast<float>(loom::view::load(nw, i2));
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float freq = loom::scalar::approximate::expf(
        -0.21586735246819178f * static_cast<float>(
                                    loom::index::cast<int>(i)));
    float angle = static_cast<float>(loom::index::cast<int>(pos)) * freq;
    float c = bf16_round(loom::scalar::approximate::cosf(angle));
    float s = bf16_round(loom::scalar::approximate::sinf(angle));
    float o1 = bf16_round(v1 * c - v2 * s);
    float o2 = bf16_round(v2 * c + v1 * s);
    loom::view::store(static_cast<BFloat>(o1), kv, Index{0}, head, pos, i);
    loom::view::store(static_cast<BFloat>(o2), kv, Index{0}, head, pos, i2);
  }
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    BFloat v = loom::view::load(kv_in_v, token, ch);
    loom::view::store(v, kv, Index{1}, head, pos, d);
  }
  }
}

// --- Causal GQA attention with BF16 KV cache ----------------------------

static loom::kernel::configuration config_dec_attn() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void dec_attn_weights_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> weights) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index tokens = loom::index::cast(tokens_i32);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto qv = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), layer_offset, {});
  auto wv = loom::buffer::view<loom::type::dynamic, kDecoderHeads,
                               kContextCapacity>(
      weights, loom::type::indices{tokens});
  Index total = tokens * Index{kDecoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderHeads};
  Index head = task % Index{kDecoderHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index count = pos + Index{1};
  Index kv_head = head / Index{2};
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  if (lanes == Index{32}) {
    Index d0 = lane * Index{4};
    loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
    Index ch = head_base + d0;
    loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
    BFloat4 qraw = loom::vector::load<BFloat4>(
        qv, loom::type::indices{token, ch});
    Float4 qf = loom::convert<Float4>(qraw);
    [[loom::unroll(4)]] for (Index j = Index{0}; j < count; j = j + Index{1}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      BFloat4 kraw = loom::vector::load<BFloat4>(
          kv, loom::type::indices{Index{0}, kv_head, j, d0});
      Float4 kf = loom::convert<Float4>(kraw);
      Float4 prod = qf * kf;
      float partial = loom::vector::reduce::addf(prod, 0.0f);
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        loom::view::store(dot * 0.08838834764831845f, wv, token, head, j);
      }
    }
  } else {
    Index dim_step = lanes * Index{4};
    for (Index j = Index{0}; j < count; j = j + Index{1}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      float partial = 0.0f;
      for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
           d0 = d0 + dim_step) {
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        Index ch = head_base + d0;
        loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
        BFloat4 qraw = loom::vector::load<BFloat4>(
            qv, loom::type::indices{token, ch});
        BFloat4 kraw = loom::vector::load<BFloat4>(
            kv, loom::type::indices{Index{0}, kv_head, j, d0});
        Float4 qf = loom::convert<Float4>(qraw);
        Float4 kf = loom::convert<Float4>(kraw);
        Float4 prod = qf * kf;
        partial = partial + loom::vector::reduce::addf(prod, 0.0f);
      }
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        loom::view::store(dot * 0.08838834764831845f, wv, token, head, j);
      }
    }
  }
  float local_max = -1.0e30f;
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    local_max = s > local_max ? s : local_max;
  }
  float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
  float local_sum = 0.0f;
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    local_sum = local_sum + loom::scalar::approximate::expf(s - max_score);
  }
  float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
  float inv_sum = 1.0f / sum_exp;
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    float p = loom::scalar::approximate::expf(s - max_score) * inv_sum;
    loom::view::store(p, wv, token, head, j);
  }
  }
}

[[loom::kernel(config_dec_attn),
  loom::symbol("qwen_asr_dec_attn_weights")]]
void qwen_asr_dec_attn_weights(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const BFloat> q,
                               loom::type::buffer<unsigned char> streams,
                               Offset layer_offset,
                               loom::type::buffer<float> weights) {
  dec_attn_weights_body(work, q, streams, layer_offset, weights);
}

[[loom::inline]] void dec_attn_values_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> weights,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index tokens = loom::index::cast(tokens_i32);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto wv = loom::buffer::view<loom::type::dynamic, kDecoderHeads,
                               kContextCapacity>(
      loom::buffer::cast<const float>(weights), loom::type::indices{tokens});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), layer_offset, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      output, loom::type::indices{tokens});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if (tokens == Index{1} && lanes == Index{32}) {
    Index total = Index{kDecoderHeads * 4};
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total));
      Index head = task / Index{4};
      Index part = task % Index{4};
      loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
      loom::assume(loom::predicate::range(part, 0, 3));
      Index pos = base_pos;
      loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
      Index count = pos + Index{1};
      Index kv_head = head / Index{2};
      loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
      Index d = part * Index{32} + lane;
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      Index ch = head * Index{kDecoderHeadDim} + d;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
      float acc = 0.0f;
      [[loom::unroll(8)]] for (Index j = Index{0}; j < count;
                               j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        float p = loom::view::load(wv, Index{0}, head, j);
        float v = static_cast<float>(
            loom::view::load(kv, Index{1}, kv_head, j, d));
        acc = acc + p * v;
      }
      loom::view::store(static_cast<BFloat>(acc), ov, Index{0}, ch);
    }
  } else {
    Index total = tokens * Index{kDecoderHeads};
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kDecoderHeads};
    Index head = task % Index{kDecoderHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    Index pos = base_pos + token;
    loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
    Index count = pos + Index{1};
    Index kv_head = head / Index{2};
    loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
    Index head_base = head * Index{kDecoderHeadDim};
    Index dim_step = lanes * Index{4};
    Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
         d0 = d0 + dim_step) {
      loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
      Index ch = head_base + d0;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
      Float4 acc = zero;
      [[loom::unroll(4)]] for (Index j = Index{0}; j < count; j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        float p = loom::view::load(wv, token, head, j);
        BFloat4 vraw = loom::vector::load<BFloat4>(
            kv, loom::type::indices{Index{1}, kv_head, j, d0});
        Float4 vf = loom::convert<Float4>(vraw);
        Float4 pv = p;
        acc = loom::vector::fmaf(vf, pv, acc);
      }
      BFloat4 packed = loom::convert<BFloat4>(acc);
      loom::vector::store(packed, ov, loom::type::indices{token, ch});
    }
    }
  }
}

[[loom::kernel(config_dec_attn),
  loom::symbol("qwen_asr_dec_attn_values")]]
void qwen_asr_dec_attn_values(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> weights,
                              loom::type::buffer<unsigned char> streams,
                              Offset layer_offset,
                              loom::type::buffer<BFloat> output) {
  dec_attn_values_body(work, weights, streams, layer_offset, output);
}

// --- Decode flash attention (block-partial softmax + merge) ---------------

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_asr.decode_attn_stage1")
void qwen_asr_decode_attn_stage1_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_decode_attn_stage1_impl)
[[loom::target(qwen_asr_gfx11_target), loom::priority(20)]]
void qwen_asr_decode_attn_stage1_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  (void)weights;
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Index count = base_pos + Index{1};
  auto qv = loom::buffer::view<1, kDecoderDim>(
      loom::buffer::cast<const BFloat>(q), {});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), layer_offset, {});
  auto po = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks,
                               kDecoderHeadDim>(partial_out, {});
  auto pmax = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      partial_max, {});
  auto psum = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      partial_sum, {});
  auto* scores_storage = loom::buffer::alloca<float,
                                               loom::memory_space::workgroup,
                                               16>(Index{kDecoderAttnBlock});
  auto scores = loom::buffer::view<kDecoderAttnBlock>(scores_storage, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  constexpr Index kTotal = Index{kDecoderHeads * kDecoderAttnBlocks};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = group; task < kTotal; task = task + groups) {
    loom::assume(loom::predicate::lt(task, kTotal));
    Index head = task / Index{kDecoderAttnBlocks};
    Index block = task % Index{kDecoderAttnBlocks};
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    loom::assume(loom::predicate::range(block, 0, kDecoderAttnBlocks - 1));
    Index block_start = block * Index{kDecoderAttnBlock};
    if (block_start < count) {
      Index block_end = loom::index::min(
          block_start + Index{kDecoderAttnBlock}, count);
      Index block_len = block_end - block_start;
      loom::assume(loom::predicate::range(block_len, 1, kDecoderAttnBlock));
      Index head_base = head * Index{kDecoderHeadDim};
      Index kv_head = head / Index{2};
      loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
      if (lanes == Index{32}) {
        Index d0 = lane * Index{4};
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        BFloat4 qraw = loom::vector::load<BFloat4>(
            qv, loom::type::indices{Index{0}, head_base + d0});
        Float4 qf = loom::convert<Float4>(qraw);
        for (Index j = block_start; j < block_end; j = j + Index{1}) {
          loom::assume(loom::predicate::lt(j, count));
          BFloat4 kraw = loom::vector::load<BFloat4>(
              kv, loom::type::indices{Index{0}, kv_head, j, d0});
          Float4 kf = loom::convert<Float4>(kraw);
          Float4 prod = qf * kf;
          float partial = loom::vector::reduce::addf(prod, 0.0f);
          float dot = loom::kernel::workgroup::reduce::addf(partial);
          if (lane == Index{0}) {
            Index s = j - block_start;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            loom::view::store(dot * 0.08838834764831845f, scores, s);
          }
        }
      } else {
        Index dim_step = lanes * Index{4};
        for (Index j = block_start; j < block_end; j = j + Index{1}) {
          loom::assume(loom::predicate::lt(j, count));
          float partial = 0.0f;
          for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
               d0 = d0 + dim_step) {
            loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
            BFloat4 qraw = loom::vector::load<BFloat4>(
                qv, loom::type::indices{Index{0}, head_base + d0});
            BFloat4 kraw = loom::vector::load<BFloat4>(
                kv, loom::type::indices{Index{0}, kv_head, j, d0});
            Float4 qf = loom::convert<Float4>(qraw);
            Float4 kf = loom::convert<Float4>(kraw);
            Float4 prod = qf * kf;
            partial = partial + loom::vector::reduce::addf(prod, 0.0f);
          }
          float dot = loom::kernel::workgroup::reduce::addf(partial);
          if (lane == Index{0}) {
            Index s = j - block_start;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            loom::view::store(dot * 0.08838834764831845f, scores, s);
          }
        }
      }
      loom::kernel::workgroup::barrier();
      float local_max = -1.0e30f;
      for (Index s = lane; s < block_len; s = s + lanes) {
        loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
        float v = loom::view::load(scores, s);
        if (v > local_max) {
          local_max = v;
        }
      }
      float block_max = loom::kernel::workgroup::reduce::maxnumf(local_max);
      float local_sum = 0.0f;
      for (Index s = lane; s < block_len; s = s + lanes) {
        loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
        float v = loom::view::load(scores, s);
        float w = loom::scalar::approximate::expf(v - block_max);
        local_sum = local_sum + w;
        loom::view::store(w, scores, s);
      }
      float block_sum = loom::kernel::workgroup::reduce::addf(local_sum);
      loom::kernel::workgroup::barrier();
      Index dim_step = lanes * Index{4};
      for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
           d0 = d0 + dim_step) {
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        Float4 acc = zero;
        Index full = block_len / Index{8};
        for (Index sb = Index{0}; sb < full; sb = sb + Index{1}) {
          Index sbase = sb * Index{8};
          [[loom::unroll]] for (Index t = Index{0}; t < Index{8};
                                t = t + Index{1}) {
            Index s = sbase + t;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            float p = loom::view::load(scores, s);
            BFloat4 vraw = loom::vector::load<BFloat4>(
                kv, loom::type::indices{Index{1}, kv_head, block_start + s,
                                        d0});
            Float4 vf = loom::convert<Float4>(vraw);
            Float4 pv = p;
            acc = loom::vector::fmaf(vf, pv, acc);
          }
        }
        for (Index s = full * Index{8}; s < block_len; s = s + Index{1}) {
          loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
          float p = loom::view::load(scores, s);
          BFloat4 vraw = loom::vector::load<BFloat4>(
              kv, loom::type::indices{Index{1}, kv_head, block_start + s, d0});
          Float4 vf = loom::convert<Float4>(vraw);
          Float4 pv = p;
          acc = loom::vector::fmaf(vf, pv, acc);
        }
        loom::vector::store(acc, po,
                            loom::type::indices{head, block, d0});
      }
      if (lane == Index{0}) {
        loom::view::store(block_max, pmax, head, block);
        loom::view::store(block_sum, psum, head, block);
      }
      loom::kernel::workgroup::barrier();
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_decode_attn_stage1_impl)
[[loom::priority(1)]]
void qwen_asr_decode_attn_stage1_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights) {
  (void)partial_out;
  (void)partial_max;
  (void)partial_sum;
  dec_attn_weights_body(work, q, streams, layer_offset, weights);
}

static loom::kernel::configuration config_decode_attn_stage1() {
  unsigned wg = loom::target::subgroup::size();
  return {{256u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_decode_attn_stage1),
  loom::symbol("qwen_asr_dec_decode_attn_stage1")]]
void qwen_asr_dec_decode_attn_stage1(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights) {
  loom::template_apply<qwen_asr_decode_attn_stage1_impl>(
      work, q, streams, layer_offset, partial_out, partial_max, partial_sum,
      weights);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_asr.decode_attn_stage2")
void qwen_asr_decode_attn_stage2_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_decode_attn_stage2_impl)
[[loom::target(qwen_asr_gfx11_target), loom::priority(20)]]
void qwen_asr_decode_attn_stage2_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  (void)streams;
  (void)layer_offset;
  (void)weights;
  int base_pos_i32 = work_word(work, kWorkPosition);
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Index count = base_pos + Index{1};
  auto po = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks,
                               kDecoderHeadDim>(
      loom::buffer::cast<const float>(partial_out), {});
  auto pmax = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      loom::buffer::cast<const float>(partial_max), {});
  auto psum = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      loom::buffer::cast<const float>(partial_sum), {});
  auto ov = loom::buffer::view<1, kDecoderDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index nblocks = (count + Index{kDecoderAttnBlock - 1}) /
                  Index{kDecoderAttnBlock};
  loom::assume(loom::predicate::range(nblocks, 1, kDecoderAttnBlocks));
  constexpr Index kTotal = Index{kDecoderHeads * 4};
  for (Index task = group; task < kTotal; task = task + groups) {
    loom::assume(loom::predicate::lt(task, kTotal));
    Index head = task / Index{4};
    Index part = task % Index{4};
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    loom::assume(loom::predicate::range(part, 0, 3));
    Index end_d = part * Index{32} + Index{32};
    for (Index d = part * Index{32} + lane; d < end_d; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      float gmax = -1.0e30f;
      for (Index b = Index{0}; b < nblocks; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, kDecoderAttnBlocks - 1));
        float m = loom::view::load(pmax, head, b);
        if (m > gmax) {
          gmax = m;
        }
      }
      float denom = 0.0f;
      float numer = 0.0f;
      for (Index b = Index{0}; b < nblocks; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, kDecoderAttnBlocks - 1));
        float m = loom::view::load(pmax, head, b);
        float s = loom::view::load(psum, head, b);
        float scale = loom::scalar::approximate::expf(m - gmax);
        denom = denom + scale * s;
        float o = loom::view::load(po, head, b, d);
        numer = numer + scale * o;
      }
      float value = numer / denom;
      Index ch = head * Index{kDecoderHeadDim} + d;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
      loom::view::store(static_cast<BFloat>(value), ov, Index{0}, ch);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_decode_attn_stage2_impl)
[[loom::priority(1)]]
void qwen_asr_decode_attn_stage2_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output) {
  (void)partial_out;
  (void)partial_max;
  (void)partial_sum;
  dec_attn_values_body(work, loom::buffer::cast<const float>(weights), streams,
                       layer_offset, output);
}

static loom::kernel::configuration config_decode_attn_stage2() {
  unsigned wg = loom::target::subgroup::size();
  return {{64u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_decode_attn_stage2),
  loom::symbol("qwen_asr_dec_decode_attn_stage2")]]
void qwen_asr_dec_decode_attn_stage2(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_asr_decode_attn_stage2_impl>(
      work, streams, layer_offset, partial_out, partial_max, partial_sum,
      weights, output);
}

// --- SwiGLU --------------------------------------------------------------

static loom::kernel::configuration config_dec_swiglu() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_dec_swiglu), loom::symbol("qwen_asr_dec_swiglu")]]
void qwen_asr_dec_swiglu(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> gate,
                         loom::type::buffer<const BFloat> up,
                         loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  Index tokens = loom::index::cast(tokens_i32);
  Index count = tokens * Index{kDecoderFfn};
  loom::assume(loom::predicate::range(count, 1, 67108864));
  auto gv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(gate), loom::type::indices{count});
  auto uv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(up), loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 67108863));
    loom::assume(loom::predicate::lt(i, count));
    float g = bf16_round(static_cast<float>(loom::view::load(gv, i)));
    float silu_value = g / (1.0f + loom::scalar::approximate::expf(-g));
    float act = bf16_round(silu_value);
    float u = static_cast<float>(loom::view::load(uv, i));
    float y = bf16_round(act * u);
    loom::view::store(static_cast<BFloat>(y), ov, i);
  }
}

// --- Last-row selection --------------------------------------------------

static loom::kernel::configuration config_select_last() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_select_last),
  loom::symbol("qwen_asr_dec_select_last")]]
void qwen_asr_dec_select_last(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const BFloat> hidden,
                              loom::type::buffer<BFloat> last) {
  int tokens_i32 = work_word(work, kWorkPromptTokens);
  Index tokens = loom::index::cast(tokens_i32);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  auto hv = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      hidden, loom::type::indices{tokens});
  auto ov = loom::buffer::view<1, kDecoderDim>(last, {});
  Index row = tokens - Index{1};
  loom::assume(loom::predicate::range(row, 0, kContextCapacity - 1));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kDecoderDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderDim - 1));
    BFloat value = loom::view::load(hv, row, d);
    loom::view::store(value, ov, Index{0}, d);
  }
}

// --- Vocabulary argmax ---------------------------------------------------

static loom::kernel::configuration config_argmax_partial() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_argmax_partial),
  loom::symbol("qwen_asr_dec_argmax_partial")]]
void qwen_asr_dec_argmax_partial(loom::type::buffer<const BFloat> logits,
                                 loom::type::buffer<float> partial_values,
                                 loom::type::buffer<int> partial_indices) {
  auto lv = loom::buffer::view<kVocabSize>(logits, {});
  auto pv = loom::buffer::view<loom::type::dynamic>(
      partial_values, loom::type::indices{Index{1024}});
  auto pi = loom::buffer::view<loom::type::dynamic>(
      partial_indices, loom::type::indices{Index{1024}});
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(group, 0, 1023));
  constexpr Index kGroups = Index{1024};
  constexpr Index kChunk = Index{(kTokenizerVocab + 1024 - 1) / 1024};
  Index begin = group * kChunk;
  Index end = loom::index::min(begin + kChunk, Index{kTokenizerVocab});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float best = -3.0e38f;
  Index best_index = Index{kTokenizerVocab};
  for (Index i = begin + lane; i < end; i = i + lanes) {
    loom::assume(loom::predicate::lt(i, Index{kTokenizerVocab}));
    float v = static_cast<float>(loom::view::load(lv, i));
    if (v > best) {
      best = v;
      best_index = i;
    }
  }
  float group_max = loom::kernel::workgroup::reduce::maxnumf(best);
  Index candidate = best == group_max ? best_index : Index{kTokenizerVocab};
  unsigned int candidate32 = loom::index::cast<unsigned int>(candidate);
  unsigned int chosen = loom::kernel::workgroup::reduce::minui(candidate32);
  if (lane == Index{0}) {
    loom::view::store(group_max, pv, group);
    int chosen_i32 = static_cast<int>(chosen);
    loom::view::store(chosen_i32, pi, group);
  }
}

static loom::kernel::configuration config_argmax() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_argmax), loom::symbol("qwen_asr_dec_argmax")]]
void qwen_asr_dec_argmax(loom::type::buffer<const float> partial_values,
                         loom::type::buffer<const int> partial_indices,
                         loom::type::buffer<int> output) {
  auto pv = loom::buffer::view<loom::type::dynamic>(
      partial_values, loom::type::indices{Index{1024}});
  auto pi = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(partial_indices),
      loom::type::indices{Index{1024}});
  auto ov = loom::buffer::view<1>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float best = -3.0e38f;
  Index best_index = Index{kTokenizerVocab};
  for (Index i = lane; i < Index{1024}; i = i + lanes) {
    loom::assume(loom::predicate::lt(i, Index{1024}));
    float v = loom::view::load(pv, i);
    if (v > best) {
      best = v;
      best_index = loom::index::cast(loom::view::load(pi, i));
    }
  }
  float global_max = loom::kernel::workgroup::reduce::maxnumf(best);
  Index candidate = best == global_max ? best_index : Index{kTokenizerVocab};
  unsigned int candidate32 = loom::index::cast<unsigned int>(candidate);
  unsigned int chosen = loom::kernel::workgroup::reduce::minui(candidate32);
  if (lane == Index{0}) {
    int chosen_i32 = static_cast<int>(chosen);
    loom::view::store(chosen_i32, ov, Index{0});
  }
}

// --- Finalize no-op stage ------------------------------------------------

static loom::kernel::configuration config_noop() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_noop), loom::symbol("qwen_asr_noop")]]
void qwen_asr_noop() {}

[[loom::kernel(config_noop), loom::symbol("qwen_asr_cmd_finalize")]]
void qwen_asr_cmd_finalize(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<unsigned char> requests,
                           loom::type::buffer<unsigned char> conditioning,
                           loom::type::buffer<unsigned char> streams,
                           loom::type::buffer<unsigned char> output,
                           loom::type::buffer<const BFloat> parameter) {
  (void)work;
  (void)requests;
  (void)conditioning;
  (void)streams;
  (void)output;
  (void)parameter;
}
