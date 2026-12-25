// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-ASR-1.7B audio front end and AuT audio encoder kernels.
// Portable Loom C++: AMDGPU and x86-64 targets share the same numeric contract.

#include "model_math.h"

// --- Log-mel front end ---------------------------------------------------

static loom::kernel::configuration config_mel_tables() {
  unsigned wg = loom::target::subgroup::size();
  return {{64u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_mel_tables), loom::symbol("qwen_asr_mel_tables")]]
void qwen_asr_mel_tables(loom::type::buffer<float> tables) {
  auto tv = loom::buffer::view<kTablesFloats>(tables, {});
  Index i = grid_index();
  Index stride = grid_stride();
  constexpr float kTwoPiOver400 = 0.015707963267948967f;
  constexpr float kLogStepInv = 0.06875177742094912f;
  constexpr int kFilterCount = 128;
  constexpr int kFilterElems = kFilterCount * 201;
  constexpr int kFilterBegin = 400;
  constexpr int kFilterEnd = kFilterBegin + kFilterElems;
  constexpr int kTwiddleElems = 201 * 400;
  constexpr int kCosBegin = kFilterEnd;
  constexpr int kSinBegin = kCosBegin + kTwiddleElems;
  constexpr float kMelMax = 45.245640471924965f;

  for (; i < Index{kTablesFloats}; i = i + stride) {
    int idx = loom::index::cast<int>(i);
    if (idx < kFilterBegin) {
      int n = idx;
      float angle = static_cast<float>(n) * kTwoPiOver400;
      float w = 0.5f - 0.5f * loom::scalar::approximate::cosf(angle);
      loom::view::store(w, tv, i);
    } else if (idx < kFilterEnd) {
      int j = idx - kFilterBegin;
      int m = j / 201;
      int k = j - m * 201;
      int m0 = m;
      int m1 = m + 1;
      int m2 = m + 2;
      float mel0 = kMelMax * static_cast<float>(m0) / 129.0f;
      float mel1 = kMelMax * static_cast<float>(m1) / 129.0f;
      float mel2 = kMelMax * static_cast<float>(m2) / 129.0f;
      float f0 = mel0 >= 15.0f
                     ? 1000.0f * loom::scalar::approximate::expf(
                                     kLogStepInv * (mel0 - 15.0f))
                     : 200.0f * mel0 / 3.0f;
      float f1 = mel1 >= 15.0f
                     ? 1000.0f * loom::scalar::approximate::expf(
                                     kLogStepInv * (mel1 - 15.0f))
                     : 200.0f * mel1 / 3.0f;
      float f2 = mel2 >= 15.0f
                     ? 1000.0f * loom::scalar::approximate::expf(
                                     kLogStepInv * (mel2 - 15.0f))
                     : 200.0f * mel2 / 3.0f;
      float fft = static_cast<float>(k) * 40.0f;
      float down = (fft - f0) / (f1 - f0);
      float up = (f2 - fft) / (f2 - f1);
      float lower = down < up ? down : up;
      float positive = lower > 0.0f ? lower : 0.0f;
      float enorm = 2.0f / (f2 - f0);
      loom::view::store(positive * enorm, tv, i);
    } else if (idx < kCosBegin + kTwiddleElems) {
      int t = idx - kCosBegin;
      int k = t / 400;
      int n = t - k * 400;
      int rem = (k * n) % 400;
      float angle = static_cast<float>(rem) * kTwoPiOver400;
      float c = loom::scalar::approximate::cosf(angle);
      loom::view::store(c, tv, Index{kCosBegin + t});
    } else {
      int t = idx - kSinBegin;
      int k = t / 400;
      int n = t - k * 400;
      int rem = (k * n) % 400;
      float angle = static_cast<float>(rem) * kTwoPiOver400;
      float s = loom::scalar::approximate::sinf(angle);
      loom::view::store(s, tv, Index{kSinBegin + t});
    }
  }
}

static loom::kernel::configuration config_posemb() {
  unsigned wg = loom::target::subgroup::size();
  return {{64u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_posemb), loom::symbol("qwen_asr_posemb")]]
void qwen_asr_posemb(loom::type::buffer<BFloat> posemb) {
  auto pv = loom::buffer::view<kTokensPerChunk, kEncoderDim>(posemb, {});
  Index i = grid_index();
  Index stride = grid_stride();
  constexpr long long kElems = kTokensPerChunk * kEncoderDim;
  constexpr float kLogInc = 0.01802414945592208f;
  constexpr int kHalf = 512;
  for (; i < Index{kElems}; i = i + stride) {
    int idx = loom::index::cast<int>(i);
    int t = idx / kEncoderDim;
    int d = idx % kEncoderDim;
    bool cosine = d >= kHalf;
    int e = cosine ? d - kHalf : d;
    float inv = loom::scalar::approximate::expf(
        -kLogInc * static_cast<float>(e));
    float angle = static_cast<float>(t) * inv;
    float value = cosine ? loom::scalar::approximate::cosf(angle)
                         : loom::scalar::approximate::sinf(angle);
    loom::view::store(static_cast<BFloat>(value), pv, Index{t}, Index{d});
  }
}

static loom::kernel::configuration config_fbank_power(Index valid_frames) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void fbank_power_body(
    loom::type::buffer<const float> pcm_source,
    loom::type::buffer<const float> tables,
    loom::type::buffer<float> power,
    int sample_count, int valid_frames_i32, Offset pcm_offset) {
  Index valid_frames = loom::index::cast(valid_frames_i32);
  Index sample_index = loom::index::cast(sample_count);
  loom::assume(loom::predicate::range(valid_frames, 50, kMaxFrames));
  loom::assume(loom::predicate::range(sample_index, 1, kMaxSamples));
  Index w = loom::index::max(sample_index, Index{8000});
  auto pcm = loom::buffer::view<loom::type::dynamic>(
      pcm_source, pcm_offset, loom::type::indices{sample_index});
  auto tv = loom::buffer::view<kTablesFloats>(
      loom::buffer::cast<const float>(tables), {});
  auto pv = loom::buffer::view<loom::type::dynamic, kFftBins>(
      power, loom::type::indices{valid_frames});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = valid_frames * Index{kFftBins};
  for (Index t = task; t < total; t = t + stride) {
    loom::assume(loom::predicate::lt(t, total));
    Index f = t / Index{kFftBins};
    Index k = t - f * Index{kFftBins};
    loom::assume(loom::predicate::range(k, 0, kFftBins - 1));
    float re = 0.0f;
    float im = 0.0f;
    for (Index n = lane; n < Index{kFftSize}; n = n + lanes) {
      loom::assume(loom::predicate::range(n, 0, kFftSize - 1));
      Index j = f * Index{kHopLength} + n - Index{200};
      Index mapped = j;
      if (j < Index{0}) {
        mapped = Index{0} - j;
      } else if (j >= w) {
        mapped = w * Index{2} - Index{2} - j;
      }
      float sample = 0.0f;
      if (mapped >= Index{0} && mapped < sample_index) {
        loom::assume(loom::predicate::lt(mapped, sample_index));
        sample = loom::view::load(pcm, mapped);
      }
      float window = loom::view::load(tv, n);
      float x = sample * window;
      Index c_index = Index{kCosOffsetFloats} + k * Index{400} + n;
      Index s_index = Index{kSinOffsetFloats} + k * Index{400} + n;
      loom::assume(loom::predicate::range(c_index, 0, kTablesFloats - 1));
      loom::assume(loom::predicate::range(s_index, 0, kTablesFloats - 1));
      float c = loom::view::load(tv, c_index);
      float s = loom::view::load(tv, s_index);
      re = re + x * c;
      im = im - x * s;
    }
    float re_sum = loom::kernel::workgroup::reduce::addf(re);
    float im_sum = loom::kernel::workgroup::reduce::addf(im);
    if (lane == Index{0}) {
      float mag = re_sum * re_sum + im_sum * im_sum;
      loom::view::store(mag, pv, f, k);
    }
  }
}

[[loom::kernel(config_fbank_power), loom::symbol("qwen_asr_fbank_power")]]
void qwen_asr_fbank_power(loom::type::buffer<const float> pcm_source,
                          loom::type::buffer<const float> tables,
                          loom::type::buffer<float> power,
                          int sample_count, int valid_frames_i32,
                          Offset pcm_offset) {
  fbank_power_body(pcm_source, tables, power, sample_count,
                   valid_frames_i32, pcm_offset);
}

static loom::kernel::configuration config_cmd_fbank_power() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_fbank_power),
  loom::symbol("qwen_asr_cmd_fbank_power")]]
void qwen_asr_cmd_fbank_power(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> tables,
                              loom::type::buffer<float> power) {
  int valid_frames_i32 = work_word(work, kWorkValidFrames);
  int sample_count = work_word(work, kWorkSampleCount);
  fbank_power_body(loom::buffer::cast<const float>(work), tables, power,
                   sample_count, valid_frames_i32,
                   Offset{static_cast<unsigned long long>(kWorkPcmOffset)});
}

static loom::kernel::configuration config_fbank_mel(Index valid_frames) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void fbank_mel_body(
                        loom::type::buffer<const float> tables,
                        loom::type::buffer<const float> power,
                        loom::type::buffer<float> mel_spec,
                        loom::type::buffer<float> frame_max,
                        int valid_frames_i32) {
  Index valid_frames = loom::index::cast(valid_frames_i32);
  loom::assume(loom::predicate::range(valid_frames, 50, kMaxFrames));
  Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  auto tv = loom::buffer::view<kTablesFloats>(
      loom::buffer::cast<const float>(tables), {});
  auto pv = loom::buffer::view<loom::type::dynamic, kFftBins>(
      loom::buffer::cast<const float>(power),
      loom::type::indices{valid_frames});
  auto mv = loom::buffer::view<loom::type::dynamic, kMelBins>(
      mel_spec, loom::type::indices{valid_frames});
  auto fmv = loom::buffer::view<loom::type::dynamic>(
      frame_max, loom::type::indices{valid_frames});
  for (Index frame = task; frame < valid_frames; frame = frame + task_stride) {
    loom::assume(loom::predicate::lt(frame, valid_frames));
    float local_max = 0.0f;
    for (Index m = lane; m < Index{kMelBins}; m = m + lanes) {
      loom::assume(loom::predicate::range(m, 0, kMelBins - 1));
      float acc = 0.0f;
      for (Index k = Index{0}; k < Index{kFftBins}; k = k + Index{1}) {
        loom::assume(loom::predicate::range(k, 0, kFftBins - 1));
        Index f_index = Index{kFilterOffsetFloats} + m * Index{kFftBins} + k;
        loom::assume(loom::predicate::range(f_index, 0, kTablesFloats - 1));
        float filter = loom::view::load(tv, f_index);
        float mag = loom::view::load(pv, frame, k);
        acc = acc + filter * mag;
      }
      loom::view::store(acc, mv, frame, m);
      local_max = acc > local_max ? acc : local_max;
    }
    float frame_peak = loom::kernel::workgroup::reduce::maxnumf(local_max);
    if (lane == Index{0}) {
      loom::view::store(frame_peak, fmv, frame);
    }
  }
}

[[loom::kernel(config_fbank_mel), loom::symbol("qwen_asr_fbank_mel")]]
void qwen_asr_fbank_mel(loom::type::buffer<const float> tables,
                        loom::type::buffer<const float> power,
                        loom::type::buffer<float> mel_spec,
                        loom::type::buffer<float> frame_max,
                        int valid_frames_i32) {
  fbank_mel_body(tables, power, mel_spec, frame_max, valid_frames_i32);
}

static loom::kernel::configuration config_cmd_fbank_mel() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_fbank_mel),
  loom::symbol("qwen_asr_cmd_fbank_mel")]]
void qwen_asr_cmd_fbank_mel(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const float> tables,
                            loom::type::buffer<const float> power,
                            loom::type::buffer<float> mel_spec,
                            loom::type::buffer<float> frame_max) {
  int valid_frames_i32 = work_word(work, kWorkValidFrames);
  fbank_mel_body(tables, power, mel_spec, frame_max, valid_frames_i32);
}

static loom::kernel::configuration config_fbank_global() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::inline]] void fbank_global_body(
                           loom::type::buffer<const float> frame_max,
                           loom::type::buffer<float> stats_out,
                           int valid_frames_i32) {
  Index valid_frames = loom::index::cast(valid_frames_i32);
  loom::assume(loom::predicate::range(valid_frames, 50, kMaxFrames));
  auto fmv = loom::buffer::view<loom::type::dynamic>(
      frame_max, loom::type::indices{valid_frames});
  auto sv = loom::buffer::view<8>(stats_out, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float local_max = 0.0f;
  for (Index f = lane; f < valid_frames; f = f + lanes) {
    loom::assume(loom::predicate::lt(f, valid_frames));
    float v = loom::view::load(fmv, f);
    local_max = v > local_max ? v : local_max;
  }
  float peak = loom::kernel::workgroup::reduce::maxnumf(local_max);
  if (lane == Index{0}) {
    float clamped = peak > 1.0e-10f ? peak : 1.0e-10f;
    float max_log =
        loom::scalar::approximate::logf(clamped) * 0.4342944819032518f;
    loom::view::store(max_log, sv, Index{0});
  }
}

[[loom::kernel(config_fbank_global),
  loom::symbol("qwen_asr_fbank_global")]]
void qwen_asr_fbank_global(loom::type::buffer<const float> frame_max,
                           loom::type::buffer<float> stats_out,
                           int valid_frames_i32) {
  fbank_global_body(frame_max, stats_out, valid_frames_i32);
}

static loom::kernel::configuration config_cmd_fbank_global() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_fbank_global),
  loom::symbol("qwen_asr_cmd_fbank_global")]]
void qwen_asr_cmd_fbank_global(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const float> frame_max,
                               loom::type::buffer<float> stats_out) {
  int valid_frames_i32 = work_word(work, kWorkValidFrames);
  fbank_global_body(frame_max, stats_out, valid_frames_i32);
}

static loom::kernel::configuration config_fbank_finalize(Index padded_frames) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void fbank_finalize_body(
                             loom::type::buffer<const float> mel_spec,
                             loom::type::buffer<const float> stats_in,
                             loom::type::buffer<float> out,
                             int valid_frames_i32, int padded_frames_i32) {
  Index valid_frames = loom::index::cast(valid_frames_i32);
  Index padded_frames = loom::index::cast(padded_frames_i32);
  loom::assume(loom::predicate::range(valid_frames, 50, kMaxFrames));
  loom::assume(loom::predicate::range(padded_frames, 100, kMaxFrames));
  auto sv = loom::buffer::view<8>(loom::buffer::cast<const float>(stats_in), {});
  float max_log = loom::view::load(sv, Index{0});
  auto mv = loom::buffer::view<loom::type::dynamic, kMelBins>(
      loom::buffer::cast<const float>(mel_spec),
      loom::type::indices{valid_frames});
  auto ov = loom::buffer::view<loom::type::dynamic, kMelBins>(
      out, loom::type::indices{padded_frames});
  Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float floor_log = max_log - 8.0f;
  for (Index frame = task; frame < padded_frames; frame = frame + task_stride) {
    loom::assume(loom::predicate::lt(frame, padded_frames));
    bool valid = frame < valid_frames;
    for (Index m = lane; m < Index{kMelBins}; m = m + lanes) {
      loom::assume(loom::predicate::range(m, 0, kMelBins - 1));
      float y = 0.0f;
      if (valid) {
        loom::assume(loom::predicate::lt(frame, valid_frames));
        float v = loom::view::load(mv, frame, m);
        float clamped = v > 1.0e-10f ? v : 1.0e-10f;
        float l =
            loom::scalar::approximate::logf(clamped) * 0.4342944819032518f;
        if (l < floor_log) {
          l = floor_log;
        }
        y = (l + 4.0f) * 0.25f;
      }
      loom::view::store(y, ov, frame, m);
    }
  }
}

[[loom::kernel(config_fbank_finalize),
  loom::symbol("qwen_asr_fbank_finalize")]]
void qwen_asr_fbank_finalize(loom::type::buffer<const float> mel_spec,
                             loom::type::buffer<const float> stats_in,
                             loom::type::buffer<float> out,
                             int valid_frames_i32, int padded_frames_i32) {
  fbank_finalize_body(mel_spec, stats_in, out, valid_frames_i32,
                      padded_frames_i32);
}

static loom::kernel::configuration config_cmd_fbank_finalize() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_fbank_finalize),
  loom::symbol("qwen_asr_cmd_fbank_finalize")]]
void qwen_asr_cmd_fbank_finalize(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<const float> mel_spec,
                                 loom::type::buffer<const float> stats_in,
                                 loom::type::buffer<float> out) {
  int valid_frames_i32 = work_word(work, kWorkValidFrames);
  int padded_frames_i32 = work_word(work, kWorkPaddedFrames);
  fbank_finalize_body(mel_spec, stats_in, out, valid_frames_i32,
                      padded_frames_i32);
}

// Cast F32 elements to BF16. `count` is the live element count.
static loom::kernel::configuration config_cast(Index count) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void cast_bf16_body(
                        loom::type::buffer<const float> input,
                        loom::type::buffer<BFloat> output,
                        Index count) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto iv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(input), loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(output,
                                                    loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 1048575));
    loom::assume(loom::predicate::lt(i, count));
    float v = loom::view::load(iv, i);
    loom::view::store(static_cast<BFloat>(v), ov, i);
  }
}

[[loom::kernel(config_cast), loom::symbol("qwen_asr_cast_bf16")]]
void qwen_asr_cast_bf16(loom::type::buffer<const float> input,
                        loom::type::buffer<BFloat> output,
                        Index count) {
  cast_bf16_body(input, output, count);
}

static loom::kernel::configuration config_cmd_cast() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_cast), loom::symbol("qwen_asr_cmd_cast_bf16")]]
void qwen_asr_cmd_cast_bf16(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const float> input,
                            loom::type::buffer<BFloat> output) {
  int padded_frames_i32 = work_word(work, kWorkPaddedFrames);
  Index padded_frames = loom::index::cast(padded_frames_i32);
  Index count = padded_frames * Index{kMelBins};
  cast_bf16_body(input, output, count);
}

// --- Convolutional downsampling -----------------------------------------

template <loom::type::size_type CoutN, loom::type::size_type HoutN>
static loom::kernel::configuration config_conv(Index chunks) {
  QWEN_ASR_LAUNCH_1024();
}

// First conv reads mel in [padded_frames, 128] time-major layout; output is
// stored in [chunk, C, H, W] chunk-major layout consumed by conv2/conv3.
static loom::kernel::configuration config_conv1(Index chunks) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void conv1_body(
                    loom::type::buffer<const BFloat> mel,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<BFloat> output,
                    Index chunks) {
  loom::assume(loom::predicate::range(chunks, 1, kMaxChunks));
  Index frames = chunks * Index{kChunkFrames};
  auto melv = loom::buffer::view<loom::type::dynamic, kMelBins>(
      mel, loom::type::indices{frames});
  auto wv = loom::buffer::view<kConvHidden, 1, 3, 3>(weight, {});
  auto bv = loom::buffer::view<kConvHidden>(bias, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kConvHidden, 64, 50>(
      output, loom::type::indices{chunks});
  Index total = chunks * Index{kConvHidden} * Index{64};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index ho = task % Index{64};
    Index co = (task / Index{64}) % Index{kConvHidden};
    Index chunk = task / (Index{64} * Index{kConvHidden});
    loom::assume(loom::predicate::range(ho, 0, 63));
    loom::assume(loom::predicate::range(co, 0, kConvHidden - 1));
    loom::assume(loom::predicate::lt(chunk, chunks));
    float bias_value = static_cast<float>(loom::view::load(bv, co));
    for (Index wo = lane; wo < Index{50}; wo = wo + lanes) {
      loom::assume(loom::predicate::range(wo, 0, 49));
      float acc = 0.0f;
      for (Index kh = Index{0}; kh < Index{3}; kh = kh + Index{1}) {
        Index ih = ho * Index{2} + kh - Index{1};
        if (ih >= Index{0} && ih < Index{128}) {
          loom::assume(loom::predicate::range(ih, 0, 127));
          for (Index kw = Index{0}; kw < Index{3}; kw = kw + Index{1}) {
            Index iw = wo * Index{2} + kw - Index{1};
            if (iw >= Index{0} && iw < Index{100}) {
              loom::assume(loom::predicate::range(iw, 0, 99));
              Index time_index = chunk * Index{kChunkFrames} + iw;
              loom::assume(loom::predicate::lt(time_index, frames));
              float sample = static_cast<float>(loom::view::load(melv, time_index, ih));
              float w = static_cast<float>(loom::view::load(wv, co, Index{0}, kh, kw));
              acc = acc + sample * w;
            }
          }
        }
      }
      float y = bf16_gelu(acc + bias_value);
      loom::view::store(static_cast<BFloat>(y), ov, chunk, co, ho, wo);
    }
  }
}

[[loom::kernel(config_conv1), loom::symbol("qwen_asr_conv1")]]
void qwen_asr_conv1(loom::type::buffer<const BFloat> mel,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<BFloat> output,
                    Index chunks) {
  conv1_body(mel, weight, bias, output, chunks);
}

static loom::kernel::configuration config_cmd_conv() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv1")]]
void qwen_asr_cmd_conv1(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> mel,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<BFloat> output) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv1_body(mel, weight, bias, output, loom::index::cast(chunks_i32));
}

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type HN, loom::type::size_type WN>
[[loom::inline]] void conv2d_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<BFloat> output,
                                  Index chunks) {
  constexpr long long kHoutV = (static_cast<long long>(HN) - 1) / 2 + 1;
  constexpr long long kWoutV = (static_cast<long long>(WN) - 1) / 2 + 1;
  constexpr loom::type::size_type kHoutN = static_cast<loom::type::size_type>(kHoutV);
  constexpr loom::type::size_type kWoutN = static_cast<loom::type::size_type>(kWoutV);
  constexpr Index kHout = Index{kHoutV};
  constexpr Index kWout = Index{kWoutV};
  constexpr Index kCin = Index{static_cast<long long>(CinN)};
  constexpr Index kCout = Index{static_cast<long long>(CoutN)};
  constexpr Index kH = Index{static_cast<long long>(HN)};
  constexpr Index kW = Index{static_cast<long long>(WN)};
  constexpr long long kHoutMax = kHoutV - 1;
  constexpr long long kWoutMax = kWoutV - 1;
  constexpr long long kCoutMax = static_cast<long long>(CoutN) - 1;
  constexpr long long kCinMax = static_cast<long long>(CinN) - 1;
  constexpr long long kHMax = static_cast<long long>(HN) - 1;
  constexpr long long kWMax = static_cast<long long>(WN) - 1;
  loom::assume(loom::predicate::range(chunks, 1, kMaxChunks));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN, HN, WN>(
      input, loom::type::indices{chunks});
  auto wv = loom::buffer::view<CoutN, CinN, 3, 3>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN, kHoutN, kWoutN>(
      output, loom::type::indices{chunks});
  Index total = chunks * kCout * kHout;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index ho = task % kHout;
    Index co = (task / kHout) % kCout;
    Index chunk = task / (kHout * kCout);
    loom::assume(loom::predicate::range(ho, 0, kHoutMax));
    loom::assume(loom::predicate::range(co, 0, kCoutMax));
    loom::assume(loom::predicate::lt(chunk, chunks));
    float bias_value = static_cast<float>(loom::view::load(bv, co));
    for (Index wo = lane; wo < kWout; wo = wo + lanes) {
      loom::assume(loom::predicate::range(wo, 0, kWoutMax));
      float acc = 0.0f;
      for (Index ci = Index{0}; ci < kCin; ci = ci + Index{1}) {
        loom::assume(loom::predicate::range(ci, 0, kCinMax));
        for (Index kh = Index{0}; kh < Index{3}; kh = kh + Index{1}) {
          Index ih = ho * Index{2} + kh - Index{1};
          if (ih >= Index{0} && ih < kH) {
            loom::assume(loom::predicate::range(ih, 0, kHMax));
            for (Index kw = Index{0}; kw < Index{3}; kw = kw + Index{1}) {
              Index iw = wo * Index{2} + kw - Index{1};
              if (iw >= Index{0} && iw < kW) {
                loom::assume(loom::predicate::range(iw, 0, kWMax));
                float sample = static_cast<float>(
                    loom::view::load(iv, chunk, ci, ih, iw));
                float w = static_cast<float>(
                    loom::view::load(wv, co, ci, kh, kw));
                acc = acc + sample * w;
              }
            }
          }
        }
      }
      float y = bf16_gelu(acc + bias_value);
      loom::view::store(static_cast<BFloat>(y), ov, chunk, co, ho, wo);
    }
  }
}

[[loom::kernel(config_conv<kConvHidden, 32>),
  loom::symbol("qwen_asr_conv2")]]
void qwen_asr_conv2(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<BFloat> output,
                    Index chunks) {
  conv2d_body<kConvHidden, kConvHidden, 64, 50>(input, weight, bias, output,
                                                chunks);
}

[[loom::kernel(config_conv<kConvHidden, 16>),
  loom::symbol("qwen_asr_conv3")]]
void qwen_asr_conv3(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<BFloat> output,
                    Index chunks) {
  conv2d_body<kConvHidden, kConvHidden, 32, 25>(input, weight, bias, output,
                                                chunks);
}

[[loom::inline]] void conv2_im2col_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<BFloat> patches, Index chunks) {
  loom::assume(loom::predicate::range(chunks, 1, kMaxChunks));
  Index pixels = chunks * Index{32 * 25};
  auto iv = loom::buffer::view<loom::type::dynamic, kConvHidden, 64, 50>(
      input, loom::type::indices{chunks});
  auto pv = loom::buffer::view<loom::type::dynamic, kConvHidden * 9>(
      patches, loom::type::indices{pixels});
  Index total = pixels * Index{kConvHidden * 9};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index k = i % Index{kConvHidden * 9};
    Index p = i / Index{kConvHidden * 9};
    loom::assume(loom::predicate::range(k, 0, kConvHidden * 9 - 1));
    loom::assume(loom::predicate::lt(p, pixels));
    Index chunk = p / Index{800};
    loom::assume(loom::predicate::lt(chunk, chunks));
    Index pix = p - chunk * Index{800};
    loom::assume(loom::predicate::range(pix, 0, 799));
    Index ho = pix / Index{25};
    loom::assume(loom::predicate::range(ho, 0, 31));
    Index wo = pix - ho * Index{25};
    loom::assume(loom::predicate::range(wo, 0, 24));
    Index ci = k / Index{9};
    loom::assume(loom::predicate::range(ci, 0, kConvHidden - 1));
    Index r = k - ci * Index{9};
    loom::assume(loom::predicate::range(r, 0, 8));
    Index kh = r / Index{3};
    loom::assume(loom::predicate::range(kh, 0, 2));
    Index kw = r - kh * Index{3};
    loom::assume(loom::predicate::range(kw, 0, 2));
    Index ih = ho * Index{2} + kh - Index{1};
    Index iw = wo * Index{2} + kw - Index{1};
    BFloat value = static_cast<BFloat>(0.0f);
    if (ih >= Index{0} && ih < Index{64} &&
        iw >= Index{0} && iw < Index{50}) {
      loom::assume(loom::predicate::range(ih, 0, 63));
      loom::assume(loom::predicate::range(iw, 0, 49));
      value = loom::view::load(iv, chunk, ci, ih, iw);
    }
    loom::view::store(value, pv, p, k);
  }
}

[[loom::inline]] void conv3_im2col_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<BFloat> patches, Index chunks) {
  loom::assume(loom::predicate::range(chunks, 1, kMaxChunks));
  Index pixels = chunks * Index{16 * 13};
  Index input_pixels = chunks * Index{32 * 25};
  auto iv = loom::buffer::view<loom::type::dynamic, kConvHidden>(
      input, loom::type::indices{input_pixels});
  auto pv = loom::buffer::view<loom::type::dynamic, kConvHidden * 9>(
      patches, loom::type::indices{pixels});
  Index total = pixels * Index{kConvHidden * 9};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index k = i % Index{kConvHidden * 9};
    Index p = i / Index{kConvHidden * 9};
    loom::assume(loom::predicate::range(k, 0, kConvHidden * 9 - 1));
    loom::assume(loom::predicate::lt(p, pixels));
    Index chunk = p / Index{208};
    loom::assume(loom::predicate::lt(chunk, chunks));
    Index pix = p - chunk * Index{208};
    loom::assume(loom::predicate::range(pix, 0, 207));
    Index ho = pix / Index{13};
    loom::assume(loom::predicate::range(ho, 0, 15));
    Index wo = pix - ho * Index{13};
    loom::assume(loom::predicate::range(wo, 0, 12));
    Index ci = k / Index{9};
    loom::assume(loom::predicate::range(ci, 0, kConvHidden - 1));
    Index r = k - ci * Index{9};
    loom::assume(loom::predicate::range(r, 0, 8));
    Index kh = r / Index{3};
    loom::assume(loom::predicate::range(kh, 0, 2));
    Index kw = r - kh * Index{3};
    loom::assume(loom::predicate::range(kw, 0, 2));
    Index ih = ho * Index{2} + kh - Index{1};
    Index iw = wo * Index{2} + kw - Index{1};
    BFloat value = static_cast<BFloat>(0.0f);
    if (ih >= Index{0} && ih < Index{32} &&
        iw >= Index{0} && iw < Index{25}) {
      loom::assume(loom::predicate::range(ih, 0, 31));
      loom::assume(loom::predicate::range(iw, 0, 24));
      Index input_pixel = chunk * Index{800} + ih * Index{25} + iw;
      loom::assume(loom::predicate::lt(input_pixel, input_pixels));
      value = loom::view::load(iv, input_pixel, ci);
    }
    loom::view::store(value, pv, p, k);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<const BFloat> aux,
                                  loom::type::buffer<BFloat> output,
                                  Index tokens);

[[loom::inline]] void conv_gemm_body(
    loom::type::buffer<const BFloat> patches,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<BFloat> output, Index pixels) {
  linear_body<kConvHidden, kConvHidden * 9, true, 1>(
      patches, weight, bias, bias, output, pixels);
}

static loom::kernel::configuration config_conv_work(Index chunks) {
  (void)chunks;
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_conv_work), loom::symbol("qwen_asr_conv2_im2col")]]
void qwen_asr_conv2_im2col(loom::type::buffer<const BFloat> input,
                           loom::type::buffer<BFloat> patches, Index chunks) {
  conv2_im2col_body(input, patches, chunks);
}

[[loom::kernel(config_conv_work), loom::symbol("qwen_asr_conv2_gemm")]]
void qwen_asr_conv2_gemm(loom::type::buffer<const BFloat> patches,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<BFloat> output, Index chunks) {
  conv_gemm_body(patches, weight, bias, output, chunks * Index{32 * 25});
}

[[loom::kernel(config_conv_work), loom::symbol("qwen_asr_conv3_im2col")]]
void qwen_asr_conv3_im2col(loom::type::buffer<const BFloat> input,
                           loom::type::buffer<BFloat> patches, Index chunks) {
  conv3_im2col_body(input, patches, chunks);
}

[[loom::kernel(config_conv_work), loom::symbol("qwen_asr_conv3_gemm")]]
void qwen_asr_conv3_gemm(loom::type::buffer<const BFloat> patches,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<BFloat> output, Index chunks) {
  conv_gemm_body(patches, weight, bias, output, chunks * Index{16 * 13});
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv2_im2col")]]
void qwen_asr_cmd_conv2_im2col(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const BFloat> input,
                               loom::type::buffer<BFloat> patches) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv2_im2col_body(input, patches, loom::index::cast(chunks_i32));
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv2_gemm")]]
void qwen_asr_cmd_conv2_gemm(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const BFloat> patches,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<const BFloat> bias,
                             loom::type::buffer<BFloat> output) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv_gemm_body(patches, weight, bias, output,
                 loom::index::cast(chunks_i32) * Index{32 * 25});
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv3_im2col")]]
void qwen_asr_cmd_conv3_im2col(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const BFloat> input,
                               loom::type::buffer<BFloat> patches) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv3_im2col_body(input, patches, loom::index::cast(chunks_i32));
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv3_gemm")]]
void qwen_asr_cmd_conv3_gemm(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const BFloat> patches,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<const BFloat> bias,
                             loom::type::buffer<BFloat> output) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv_gemm_body(patches, weight, bias, output,
                 loom::index::cast(chunks_i32) * Index{16 * 13});
}

static loom::kernel::configuration config_pack_conv3(Index tokens) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void conv3_pack_body(
                         loom::type::buffer<const BFloat> conv3,
                         loom::type::buffer<BFloat> packed,
                         Index chunks, Index tokens) {
  loom::assume(loom::predicate::range(chunks, 1, kMaxChunks));
  loom::assume(loom::predicate::range(tokens, 1, kMaxAudioTokens));
  Index conv_pixels = chunks * Index{16 * 13};
  auto iv = loom::buffer::view<loom::type::dynamic, kConvHidden>(
      loom::buffer::cast<const BFloat>(conv3), loom::type::indices{conv_pixels});
  auto ov = loom::buffer::view<loom::type::dynamic, 7680>(
      packed, loom::type::indices{tokens});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    Index chunk = token / Index{kTokensPerChunk};
    Index time = token - chunk * Index{kTokensPerChunk};
    loom::assume(loom::predicate::lt(chunk, chunks));
    loom::assume(loom::predicate::range(time, 0, 12));
    for (Index k = lane; k < Index{7680}; k = k + lanes) {
      loom::assume(loom::predicate::range(k, 0, 7679));
      Index c = k / Index{16};
      Index f = k - c * Index{16};
      loom::assume(loom::predicate::range(c, 0, kConvHidden - 1));
      loom::assume(loom::predicate::range(f, 0, 15));
      Index pixel = chunk * Index{208} + f * Index{13} + time;
      loom::assume(loom::predicate::lt(pixel, conv_pixels));
      float v = static_cast<float>(loom::view::load(iv, pixel, c));
      loom::view::store(static_cast<BFloat>(v), ov, token, k);
    }
  }
}

[[loom::kernel(config_pack_conv3), loom::symbol("qwen_asr_conv3_pack")]]
void qwen_asr_conv3_pack(loom::type::buffer<const BFloat> conv3,
                         loom::type::buffer<BFloat> packed,
                         Index chunks, Index tokens) {
  conv3_pack_body(conv3, packed, chunks, tokens);
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv3_pack")]]
void qwen_asr_cmd_conv3_pack(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const BFloat> conv3,
                             loom::type::buffer<BFloat> packed) {
  int chunks_i32 = work_word(work, kWorkChunks);
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  conv3_pack_body(conv3, packed, loom::index::cast(chunks_i32),
                  loom::index::cast(tokens_i32));
}

// --- Portable BF16 linear projection ------------------------------------

template <bool HasBias, int Epilogue>
[[loom::inline]] BFloat linear_epilogue(float acc, float bias, float aux) {
  float v = acc;
  if constexpr (HasBias) {
    v = v + bias;
  }
  v = bf16_round(v);
  if constexpr (Epilogue == 1) {
    v = bf16_gelu(v);
  }
  if constexpr (Epilogue == 2 || Epilogue == 3) {
    v = bf16_round(v + aux);
  }
  return static_cast<BFloat>(v);
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration config_linear(Index tokens) {
  (void)tokens;
  QWEN_ASR_LAUNCH_1024();
}

// --- BF16 projection family: wave32 matrix-core path + portable fallback ---

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_asr.linear")
void qwen_asr_linear_tile(Index rows, Index cols, Index has_bias,
                          Index epilogue, Index wmma_ok,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens);

[[loom::inline]] BFloat linear_epilogue_dynamic(Index has_bias, Index epilogue,
                                               float acc, float bias_value,
                                               float aux_value) {
  float v = acc;
  if (has_bias != Index{0}) {
    v = v + bias_value;
  }
  v = bf16_round(v);
  if (epilogue == Index{1}) {
    v = bf16_gelu(v);
  }
  if (epilogue == Index{2} || epilogue == Index{3}) {
    v = bf16_round(v + aux_value);
  }
  return static_cast<BFloat>(v);
}

[[loom::inline]] void linear_scalar_publish(
    Index has_bias, Index epilogue, float acc, float b, Index token, Index row,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, const BFloat> rv,
    loom::type::view<loom::type::shape<kTokensPerChunk,
                                       loom::type::dynamic>, const BFloat> pv) {
  float a = 0.0f;
  if (epilogue == Index{2}) {
    a = static_cast<float>(loom::view::load(rv, token, row));
  } else if (epilogue == Index{3}) {
    Index p = token % Index{kTokensPerChunk};
    loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
    a = static_cast<float>(loom::view::load(pv, p, row));
  }
  loom::view::store(linear_epilogue_dynamic(has_bias, epilogue, acc, b, a), ov,
                    token, row);
}

[[loom::inline]] void linear_scalar_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 1, 1048576));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index groups = (tokens + Index{7}) / Index{8};
  Index total = groups * rows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index row_max = rows - Index{1};
  Index col_max = cols - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % rows;
    Index group = task / rows;
    loom::assume(loom::predicate::range(row, 0, row_max));
    loom::assume(loom::predicate::lt(group, groups));
    Index base = group * Index{8};
    Index last = tokens - Index{1};
    Index t0 = loom::index::min(base + Index{0}, last);
    Index t1 = loom::index::min(base + Index{1}, last);
    Index t2 = loom::index::min(base + Index{2}, last);
    Index t3 = loom::index::min(base + Index{3}, last);
    Index t4 = loom::index::min(base + Index{4}, last);
    Index t5 = loom::index::min(base + Index{5}, last);
    Index t6 = loom::index::min(base + Index{6}, last);
    Index t7 = loom::index::min(base + Index{7}, last);
    loom::assume(loom::predicate::lt(t0, tokens));
    loom::assume(loom::predicate::lt(t1, tokens));
    loom::assume(loom::predicate::lt(t2, tokens));
    loom::assume(loom::predicate::lt(t3, tokens));
    loom::assume(loom::predicate::lt(t4, tokens));
    loom::assume(loom::predicate::lt(t5, tokens));
    loom::assume(loom::predicate::lt(t6, tokens));
    loom::assume(loom::predicate::lt(t7, tokens));
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    for (Index k = lane; k < cols; k = k + lanes) {
      loom::assume(loom::predicate::range(k, 0, col_max));
      float w = static_cast<float>(loom::view::load(wv, row, k));
      a0 = a0 + w * static_cast<float>(loom::view::load(iv, t0, k));
      a1 = a1 + w * static_cast<float>(loom::view::load(iv, t1, k));
      a2 = a2 + w * static_cast<float>(loom::view::load(iv, t2, k));
      a3 = a3 + w * static_cast<float>(loom::view::load(iv, t3, k));
      a4 = a4 + w * static_cast<float>(loom::view::load(iv, t4, k));
      a5 = a5 + w * static_cast<float>(loom::view::load(iv, t5, k));
      a6 = a6 + w * static_cast<float>(loom::view::load(iv, t6, k));
      a7 = a7 + w * static_cast<float>(loom::view::load(iv, t7, k));
    }
    float r0 = loom::kernel::workgroup::reduce::addf(a0);
    float r1 = loom::kernel::workgroup::reduce::addf(a1);
    float r2 = loom::kernel::workgroup::reduce::addf(a2);
    float r3 = loom::kernel::workgroup::reduce::addf(a3);
    float r4 = loom::kernel::workgroup::reduce::addf(a4);
    float r5 = loom::kernel::workgroup::reduce::addf(a5);
    float r6 = loom::kernel::workgroup::reduce::addf(a6);
    float r7 = loom::kernel::workgroup::reduce::addf(a7);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      Index o0 = base + Index{0};
      if (o0 < tokens) {
        loom::assume(loom::predicate::lt(o0, tokens));
        linear_scalar_publish(has_bias, epilogue, r0, b, o0, row, ov, rv, pv);
      }
      Index o1 = base + Index{1};
      if (o1 < tokens) {
        loom::assume(loom::predicate::lt(o1, tokens));
        linear_scalar_publish(has_bias, epilogue, r1, b, o1, row, ov, rv, pv);
      }
      Index o2 = base + Index{2};
      if (o2 < tokens) {
        loom::assume(loom::predicate::lt(o2, tokens));
        linear_scalar_publish(has_bias, epilogue, r2, b, o2, row, ov, rv, pv);
      }
      Index o3 = base + Index{3};
      if (o3 < tokens) {
        loom::assume(loom::predicate::lt(o3, tokens));
        linear_scalar_publish(has_bias, epilogue, r3, b, o3, row, ov, rv, pv);
      }
      Index o4 = base + Index{4};
      if (o4 < tokens) {
        loom::assume(loom::predicate::lt(o4, tokens));
        linear_scalar_publish(has_bias, epilogue, r4, b, o4, row, ov, rv, pv);
      }
      Index o5 = base + Index{5};
      if (o5 < tokens) {
        loom::assume(loom::predicate::lt(o5, tokens));
        linear_scalar_publish(has_bias, epilogue, r5, b, o5, row, ov, rv, pv);
      }
      Index o6 = base + Index{6};
      if (o6 < tokens) {
        loom::assume(loom::predicate::lt(o6, tokens));
        linear_scalar_publish(has_bias, epilogue, r6, b, o6, row, ov, rv, pv);
      }
      Index o7 = base + Index{7};
      if (o7 < tokens) {
        loom::assume(loom::predicate::lt(o7, tokens));
        linear_scalar_publish(has_bias, epilogue, r7, b, o7, row, ov, rv, pv);
      }
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_linear_tile)
[[loom::priority(1)]]
void qwen_asr_linear_tile_fallback(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  (void)wmma_ok;
  linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                        aux, output, tokens);
}

[[loom::inline]] void wmma_publish_tile(
    Index tokens, Index tok_base, Index row_base, Index origin_row,
    Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<16, 16>, float> scratch,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    Index rows) {
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index idx = lane; idx < Index{256}; idx = idx + lanes) {
    Index r = idx / Index{16};
    Index c = idx % Index{16};
    Index token = origin_row + r;
    if (token < tokens && token >= tok_base) {
      loom::assume(loom::predicate::lt(token, tokens));
      loom::assume(loom::predicate::range(c, 0, 15));
      Index row = row_base + c;
      loom::assume(loom::predicate::lt(row, rows));
      float value = loom::view::load(scratch, r, c);
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = 0.0f;
      if (epilogue == Index{2}) {
        a = static_cast<float>(loom::view::load(rv, token, row));
      } else if (epilogue == Index{3}) {
        Index p = token % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
        a = static_cast<float>(loom::view::load(pv, p, row));
      }
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, value, b, a),
          ov, token, row);
    }
  }
}

template <int MTiles>
[[loom::inline]] void wmma_linear_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  loom::assume(loom::predicate::range(tokens, 16, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto layout = loom::encoding::layout::strided(1u, cols);
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{cols, rows}, layout);
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index m_tiles = (tokens + Index{MTiles * 16 - 1}) / Index{MTiles * 16};
  Index n_tiles = rows / Index{16};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  Index row_last = rows - Index{16};
  Index col_last = cols - Index{16};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = task % n_tiles;
    Index m_group = task / n_tiles;
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{MTiles * 16};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    loom::assume(loom::predicate::lt(m_group, m_tiles));
    Index last_start = tokens - Index{16};
    Index origin0 = loom::index::min(tok_base, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));
    if constexpr (MTiles == 1) {
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        acc0 = loom::vector::mma(lhs, rhs, acc0);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      loom::kernel::workgroup::barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      loom::kernel::workgroup::barrier();
    } else {
      Index origin1 = loom::index::min(tok_base + Index{16}, last_start);
      Index origin2 = loom::index::min(tok_base + Index{32}, last_start);
      Index origin3 = loom::index::min(tok_base + Index{48}, last_start);
      loom::assume(loom::predicate::range(origin1, 0, last_start));
      loom::assume(loom::predicate::range(origin2, 0, last_start));
      loom::assume(loom::predicate::range(origin3, 0, last_start));
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc1 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc2 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc3 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        acc0 = loom::vector::mma(lhs0, rhs, acc0);
        auto lhs1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin1, k}, tile_shape);
        acc1 = loom::vector::mma(lhs1, rhs, acc1);
        auto lhs2 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin2, k}, tile_shape);
        acc2 = loom::vector::mma(lhs2, rhs, acc2);
        auto lhs3 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin3, k}, tile_shape);
        acc3 = loom::vector::mma(lhs3, rhs, acc3);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      loom::kernel::workgroup::barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      loom::kernel::workgroup::barrier();
      if (tok_base + Index{16} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc1, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin1, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
      if (tok_base + Index{32} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc2, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin2, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
      if (tok_base + Index{48} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc3, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin3, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
    }
    (void)lane;
    (void)lanes;
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_asr_linear_tile)
[[loom::target(qwen_asr_gfx11_target), loom::priority(20)]]
void qwen_asr_linear_tile_wave32(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  if (wmma_ok == Index{0} || tokens < Index{16}) {
    linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                          aux, output, tokens);
  } else if (tokens <= Index{32}) {
    wmma_linear_dynamic<1>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
  } else {
    wmma_linear_dynamic<4>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<const BFloat> aux,
                                  loom::type::buffer<BFloat> output,
                                  Index tokens) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsMax = static_cast<long long>(ColsN) - 1;
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  Index num_tokens = tokens;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{num_tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto wv_view = wv;
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{num_tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  if constexpr ((static_cast<long long>(ColsN) % 256) == 0) {
    if (num_tokens == Index{1}) {
    constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
    Index vec_step = lanes * Index{8};
    Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
         row < kRows; row = row + task_stride) {
      loom::assume(loom::predicate::range(row, 0, kRowsMax));
      Float8 sum = zero;
      for (Index channel = lane * Index{8}; channel < kCols;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{Index{0}, channel});
        BFloat8 wv = loom::vector::load<BFloat8>(
            wv_view, loom::type::indices{row, channel});
        Float8 xf = loom::convert<Float8>(xv);
        Float8 wf = loom::convert<Float8>(wv);
        sum = loom::vector::fmaf(wf, xf, sum);
      }
      float partial = loom::vector::reduce::addf(sum, 0.0f);
      float r = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        float b = 0.0f;
        if constexpr (HasBias) {
          auto bv = loom::buffer::view<RowsN>(
              loom::buffer::cast<const BFloat>(bias), {});
          b = static_cast<float>(loom::view::load(bv, row));
        }
        float a = 0.0f;
        if constexpr (Epilogue == 2) {
          auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
              loom::buffer::cast<const BFloat>(aux),
              loom::type::indices{Index{1}});
          a = static_cast<float>(loom::view::load(rv, Index{0}, row));
        }
        if constexpr (Epilogue == 3) {
          auto pv = loom::buffer::view<kTokensPerChunk, RowsN>(
              loom::buffer::cast<const BFloat>(aux), {});
          a = static_cast<float>(loom::view::load(pv, Index{0}, row));
        }
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r, b, a),
                          ov, Index{0}, row);
      }
    }
    } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_asr_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
    }
  } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_asr_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
  }
}


[[loom::kernel(config_linear<1024, 7680, false, 3>),
  loom::symbol("qwen_asr_conv_out")]]
void qwen_asr_conv_out(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output,
                       Index tokens) {
  linear_body<1024, 7680, false, 3>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 1024, true, 0>),
  loom::symbol("qwen_asr_enc_q")]]
void qwen_asr_enc_q(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 1024, true, 0>),
  loom::symbol("qwen_asr_enc_k")]]
void qwen_asr_enc_k(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 1024, true, 0>),
  loom::symbol("qwen_asr_enc_v")]]
void qwen_asr_enc_v(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 1024, true, 2>),
  loom::symbol("qwen_asr_enc_o")]]
void qwen_asr_enc_o(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<1024, 1024, true, 2>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<4096, 1024, true, 1>),
  loom::symbol("qwen_asr_enc_fc1")]]
void qwen_asr_enc_fc1(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> bias,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output,
                      Index tokens) {
  linear_body<4096, 1024, true, 1>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 4096, true, 2>),
  loom::symbol("qwen_asr_enc_fc2")]]
void qwen_asr_enc_fc2(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> bias,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output,
                      Index tokens) {
  linear_body<1024, 4096, true, 2>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<1024, 1024, true, 1>),
  loom::symbol("qwen_asr_proj1")]]
void qwen_asr_proj1(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<1024, 1024, true, 1>(input, weight, bias, aux,
                                                   output, tokens);
}
[[loom::kernel(config_linear<2048, 1024, true, 0>),
  loom::symbol("qwen_asr_proj2")]]
void qwen_asr_proj2(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output,
                    Index tokens) {
  linear_body<2048, 1024, true, 0>(input, weight, bias, aux,
                                                   output, tokens);
}

static loom::kernel::configuration config_cmd_linear() {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_conv_out")]]
void qwen_asr_cmd_conv_out(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> bias,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 7680, false, 3>(input, weight, bias, aux, output,
                                    loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_q")]]
void qwen_asr_cmd_enc_q(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_k")]]
void qwen_asr_cmd_enc_k(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_v")]]
void qwen_asr_cmd_enc_v(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_o")]]
void qwen_asr_cmd_enc_o(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 1024, true, 2>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_fc1")]]
void qwen_asr_cmd_enc_fc1(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<4096, 1024, true, 1>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_fc2")]]
void qwen_asr_cmd_enc_fc2(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 4096, true, 2>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_proj1")]]
void qwen_asr_cmd_enc_proj1(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> bias,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<1024, 1024, true, 0>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

[[loom::kernel(config_cmd_linear), loom::symbol("qwen_asr_cmd_enc_proj2")]]
void qwen_asr_cmd_enc_proj2(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> bias,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  linear_body<2048, 1024, true, 0>(input, weight, bias, aux, output,
                                   loom::index::cast(tokens_i32));
}

// --- Encoder layer normalization ----------------------------------------

template <loom::type::size_type DimN>
static loom::kernel::configuration config_layernorm(Index tokens) {
  (void)tokens;
  QWEN_ASR_LAUNCH_1024();
}

template <loom::type::size_type DimN>
[[loom::inline]] void layernorm_body(loom::type::buffer<const BFloat> input,
                                     loom::type::buffer<const BFloat> weight,
                                     loom::type::buffer<const BFloat> bias,
                                     loom::type::buffer<BFloat> output,
                                     Index tokens) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimMax = static_cast<long long>(DimN) - 1;
  constexpr float kEps = 1.0e-5f;
  loom::assume(loom::predicate::range(tokens, 1, kMaxAudioTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(weight), {});
  auto bv = loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(bias), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if constexpr ((static_cast<long long>(DimN) % 256) == 0) {
    constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
    Index vec_step = lanes * Index{8};
    for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
         token < tokens; token = token + task_stride) {
      loom::assume(loom::predicate::lt(token, tokens));
      Float8 sum8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        Float8 xf = loom::convert<Float8>(xv);
        sum8 = sum8 + xf;
      }
      float partial = loom::vector::reduce::addf(sum8, 0.0f);
      float total = loom::kernel::workgroup::reduce::addf(partial);
      float mean = total / static_cast<float>(DimN);
      Float8 mean_vec = mean;
      Float8 var8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        Float8 diff = loom::convert<Float8>(xv) - mean_vec;
        var8 = loom::vector::fmaf(diff, diff, var8);
      }
      float var_partial = loom::vector::reduce::addf(var8, 0.0f);
      float var_sum = loom::kernel::workgroup::reduce::addf(var_partial);
      float var = var_sum / static_cast<float>(DimN);
      float inv = loom::scalar::approximate::rsqrtf(var + kEps);
      Float8 inv_vec = inv;
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        BFloat8 wraw = loom::vector::load<BFloat8>(
            wv, loom::type::indices{channel});
        BFloat8 braw = loom::vector::load<BFloat8>(
            bv, loom::type::indices{channel});
        Float8 centered = loom::convert<Float8>(xv) - mean_vec;
        Float8 scaled = centered * inv_vec;
        Float8 wf = loom::convert<Float8>(wraw);
        Float8 bf = loom::convert<Float8>(braw);
        Float8 y = loom::vector::fmaf(scaled, wf, bf);
        BFloat8 packed = loom::convert<BFloat8>(y);
        loom::vector::store(packed, ov, loom::type::indices{token, channel});
      }
    }
  } else {
    for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
         token < tokens; token = token + task_stride) {
      loom::assume(loom::predicate::lt(token, tokens));
      float local_sum = 0.0f;
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        local_sum = local_sum + static_cast<float>(loom::view::load(iv, token, d));
      }
      float total = loom::kernel::workgroup::reduce::addf(local_sum);
      float mean = total / static_cast<float>(DimN);
      float local_var = 0.0f;
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        float x = static_cast<float>(loom::view::load(iv, token, d));
        float diff = x - mean;
        local_var = local_var + diff * diff;
      }
      float var_sum = loom::kernel::workgroup::reduce::addf(local_var);
      float var = var_sum / static_cast<float>(DimN);
      float inv = loom::scalar::approximate::rsqrtf(var + kEps);
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        float x = static_cast<float>(loom::view::load(iv, token, d));
        float w = static_cast<float>(loom::view::load(wv, d));
        float b = static_cast<float>(loom::view::load(bv, d));
        float y = (x - mean) * inv * w + b;
        loom::view::store(static_cast<BFloat>(y), ov, token, d);
      }
    }
  }
}

[[loom::kernel(config_layernorm<kEncoderDim>),
  loom::symbol("qwen_asr_enc_layernorm")]]
void qwen_asr_enc_layernorm(loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> bias,
                            loom::type::buffer<BFloat> output,
                            Index tokens) {
  layernorm_body<kEncoderDim>(input, weight, bias, output, tokens);
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_enc_layernorm")]]
void qwen_asr_cmd_enc_layernorm(loom::type::buffer<unsigned char> work,
                                loom::type::buffer<const BFloat> input,
                                loom::type::buffer<const BFloat> weight,
                                loom::type::buffer<const BFloat> bias,
                                loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  layernorm_body<kEncoderDim>(input, weight, bias, output,
                              loom::index::cast(tokens_i32));
}

// --- Encoder windowed attention -----------------------------------------

static loom::kernel::configuration config_encoder_attn(Index tokens) {
  QWEN_ASR_LAUNCH_1024();
}

[[loom::inline]] void enc_attn_weights_body(
                               loom::type::buffer<const BFloat> q,
                               loom::type::buffer<const BFloat> k,
                               loom::type::buffer<float> weights,
                               Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxAudioTokens));
  auto qv = loom::buffer::view<loom::type::dynamic, kEncoderDim>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kEncoderDim>(
      k, loom::type::indices{tokens});
  auto wv = loom::buffer::view<loom::type::dynamic, kEncoderHeads,
                               kEncoderWindowTokens>(
      weights, loom::type::indices{tokens});
  Index total = tokens * Index{kEncoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kEncoderHeads};
    Index head = task % Index{kEncoderHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kEncoderHeads - 1));
    Index window_start =
        (token / Index{kEncoderWindowTokens}) * Index{kEncoderWindowTokens};
    Index window_end = loom::index::min(
        window_start + Index{kEncoderWindowTokens}, tokens);
    Index len = window_end - window_start;
    loom::assume(loom::predicate::range(len, 1, kEncoderWindowTokens));
    Index head_base = head * Index{kEncoderHeadDim};
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kEncoderWindowTokens - 1));
      Index key = window_start + idx;
      loom::assume(loom::predicate::lt(key, tokens));
      float partial = 0.0f;
      for (Index d = lane; d < Index{kEncoderHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kEncoderHeadDim - 1));
        Index channel = head_base + d;
        loom::assume(loom::predicate::range(channel, 0, kEncoderDim - 1));
        float qv_val = static_cast<float>(loom::view::load(qv, token, channel));
        float kv_val = static_cast<float>(loom::view::load(kv, key, channel));
        partial = partial + qv_val * kv_val;
      }
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        loom::view::store(dot * 0.125f, wv, token, head, idx);
      }
    }
    float local_max = -1.0e30f;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kEncoderWindowTokens - 1));
      float s = loom::view::load(wv, token, head, idx);
      local_max = s > local_max ? s : local_max;
    }
    float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kEncoderWindowTokens - 1));
      float s = loom::view::load(wv, token, head, idx);
      local_sum = local_sum +
                  loom::scalar::approximate::expf(s - max_score);
    }
    float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
    float inv_sum = 1.0f / sum_exp;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kEncoderWindowTokens - 1));
      float s = loom::view::load(wv, token, head, idx);
      float p = loom::scalar::approximate::expf(s - max_score) * inv_sum;
      loom::view::store(p, wv, token, head, idx);
    }
  }
}

[[loom::kernel(config_encoder_attn),
  loom::symbol("qwen_asr_enc_attn_weights")]]
void qwen_asr_enc_attn_weights(loom::type::buffer<const BFloat> q,
                               loom::type::buffer<const BFloat> k,
                               loom::type::buffer<float> weights,
                               Index tokens) {
  enc_attn_weights_body(q, k, weights, tokens);
}

[[loom::kernel(config_cmd_conv),
  loom::symbol("qwen_asr_cmd_enc_attn_weights")]]
void qwen_asr_cmd_enc_attn_weights(loom::type::buffer<unsigned char> work,
                                   loom::type::buffer<const BFloat> q,
                                   loom::type::buffer<const BFloat> k,
                                   loom::type::buffer<float> weights) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  enc_attn_weights_body(q, k, weights, loom::index::cast(tokens_i32));
}

[[loom::inline]] void enc_attn_values_body(
                              loom::type::buffer<const float> weights,
                              loom::type::buffer<const BFloat> v,
                              loom::type::buffer<BFloat> output,
                              Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxAudioTokens));
  auto wv = loom::buffer::view<loom::type::dynamic, kEncoderHeads,
                               kEncoderWindowTokens>(
      loom::buffer::cast<const float>(weights), loom::type::indices{tokens});
  auto vv = loom::buffer::view<loom::type::dynamic, kEncoderDim>(
      v, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kEncoderDim>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kEncoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kEncoderHeads};
    Index head = task % Index{kEncoderHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kEncoderHeads - 1));
    Index window_start =
        (token / Index{kEncoderWindowTokens}) * Index{kEncoderWindowTokens};
    Index window_end = loom::index::min(
        window_start + Index{kEncoderWindowTokens}, tokens);
    Index len = window_end - window_start;
    loom::assume(loom::predicate::range(len, 1, kEncoderWindowTokens));
    Index head_base = head * Index{kEncoderHeadDim};
    for (Index d = lane; d < Index{kEncoderHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kEncoderHeadDim - 1));
      Index channel = head_base + d;
      loom::assume(loom::predicate::range(channel, 0, kEncoderDim - 1));
      float acc = 0.0f;
      for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
        loom::assume(loom::predicate::range(idx, 0, kEncoderWindowTokens - 1));
        Index key = window_start + idx;
        loom::assume(loom::predicate::lt(key, tokens));
        float p = loom::view::load(wv, token, head, idx);
        float vv_val = static_cast<float>(loom::view::load(vv, key, channel));
        acc = acc + p * vv_val;
      }
      loom::view::store(static_cast<BFloat>(acc), ov, token, channel);
    }
  }
}

[[loom::kernel(config_encoder_attn),
  loom::symbol("qwen_asr_enc_attn_values")]]
void qwen_asr_enc_attn_values(loom::type::buffer<const float> weights,
                              loom::type::buffer<const BFloat> v,
                              loom::type::buffer<BFloat> output,
                              Index tokens) {
  enc_attn_values_body(weights, v, output, tokens);
}

[[loom::kernel(config_cmd_conv),
  loom::symbol("qwen_asr_cmd_enc_attn_values")]]
void qwen_asr_cmd_enc_attn_values(loom::type::buffer<unsigned char> work,
                                  loom::type::buffer<const float> weights,
                                  loom::type::buffer<const BFloat> v,
                                  loom::type::buffer<BFloat> output) {
  int tokens_i32 = work_word(work, kWorkAudioTokens);
  enc_attn_values_body(weights, v, output, loom::index::cast(tokens_i32));
}
