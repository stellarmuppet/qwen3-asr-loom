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
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float local_sq = 0.0f;
    for (Index d = lane; d < kDim; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimMax));
      float x = static_cast<float>(loom::view::load(iv, token, d));
      local_sq = local_sq + x * x;
    }
    float sq_sum = loom::kernel::workgroup::reduce::addf(local_sq);
    float inv = loom::scalar::approximate::rsqrtf(
        sq_sum / static_cast<float>(DimN) + kEps);
    for (Index d = lane; d < kDim; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimMax));
      float x = static_cast<float>(loom::view::load(iv, token, d));
      float norm = bf16_round(x * inv);
      float w = static_cast<float>(loom::view::load(wv, d));
      float y = bf16_round(norm * w);
      loom::view::store(static_cast<BFloat>(y), ov, token, d);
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

[[loom::kernel(config_dec_attn),
  loom::symbol("qwen_asr_dec_attn_weights")]]
void qwen_asr_dec_attn_weights(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const BFloat> q,
                               loom::type::buffer<unsigned char> streams,
                               Offset layer_offset,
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
  for (Index j = Index{0}; j < count; j = j + Index{1}) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float partial = 0.0f;
    for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      Index ch = head_base + d;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
      float qval = static_cast<float>(loom::view::load(qv, token, ch));
      float kval = static_cast<float>(loom::view::load(kv, Index{0}, kv_head, j, d));
      partial = partial + qval * kval;
    }
    float dot = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      loom::view::store(dot * 0.08838834764831845f, wv, token, head, j);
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
  loom::symbol("qwen_asr_dec_attn_values")]]
void qwen_asr_dec_attn_values(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> weights,
                              loom::type::buffer<unsigned char> streams,
                              Offset layer_offset,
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
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
    float acc = 0.0f;
    for (Index j = Index{0}; j < count; j = j + Index{1}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      float p = loom::view::load(wv, token, head, j);
      float v = static_cast<float>(loom::view::load(kv, Index{1}, kv_head, j, d));
      acc = acc + p * v;
    }
    loom::view::store(static_cast<BFloat>(acc), ov, token, ch);
  }
  }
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

static loom::kernel::configuration config_argmax() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_argmax), loom::symbol("qwen_asr_dec_argmax")]]
void qwen_asr_dec_argmax(loom::type::buffer<const BFloat> logits,
                         loom::type::buffer<int> output) {
  auto lv = loom::buffer::view<kVocabSize>(logits, {});
  auto ov = loom::buffer::view<1>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float best = -3.0e38f;
  Index best_index = Index{0};
  for (Index i = lane; i < Index{kTokenizerVocab}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kTokenizerVocab - 1));
    float v = static_cast<float>(loom::view::load(lv, i));
    if (v > best) {
      best = v;
      best_index = i;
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
