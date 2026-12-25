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

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv2")]]
void qwen_asr_cmd_conv2(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<BFloat> output) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv2d_body<kConvHidden, kConvHidden, 64, 50>(
      input, weight, bias, output, loom::index::cast(chunks_i32));
}

[[loom::kernel(config_cmd_conv), loom::symbol("qwen_asr_cmd_conv3")]]
void qwen_asr_cmd_conv3(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<BFloat> output) {
  int chunks_i32 = work_word(work, kWorkChunks);
  conv2d_body<kConvHidden, kConvHidden, 32, 25>(
      input, weight, bias, output, loom::index::cast(chunks_i32));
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
  auto iv = loom::buffer::view<loom::type::dynamic, kConvHidden, 16, 13>(
      loom::buffer::cast<const BFloat>(conv3), loom::type::indices{chunks});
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
      float v = static_cast<float>(loom::view::load(iv, chunk, c, f, time));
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
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  Index num_tokens = tokens;
  Index groups = (num_tokens + Index{7}) / Index{8};
  Index total = groups * kRows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index row = task % kRows;
  Index group = task / kRows;
  loom::assume(loom::predicate::range(row, 0, kRowsMax));
  loom::assume(loom::predicate::lt(group, groups));
  Index base = group * Index{8};
  Index last = num_tokens - Index{1};
  Index t0 = loom::index::min(base + Index{0}, last);
  Index t1 = loom::index::min(base + Index{1}, last);
  Index t2 = loom::index::min(base + Index{2}, last);
  Index t3 = loom::index::min(base + Index{3}, last);
  Index t4 = loom::index::min(base + Index{4}, last);
  Index t5 = loom::index::min(base + Index{5}, last);
  Index t6 = loom::index::min(base + Index{6}, last);
  Index t7 = loom::index::min(base + Index{7}, last);
  loom::assume(loom::predicate::lt(t0, num_tokens));
  loom::assume(loom::predicate::lt(t1, num_tokens));
  loom::assume(loom::predicate::lt(t2, num_tokens));
  loom::assume(loom::predicate::lt(t3, num_tokens));
  loom::assume(loom::predicate::lt(t4, num_tokens));
  loom::assume(loom::predicate::lt(t5, num_tokens));
  loom::assume(loom::predicate::lt(t6, num_tokens));
  loom::assume(loom::predicate::lt(t7, num_tokens));

  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{num_tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{num_tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float a0 = 0.0f;
  float a1 = 0.0f;
  float a2 = 0.0f;
  float a3 = 0.0f;
  float a4 = 0.0f;
  float a5 = 0.0f;
  float a6 = 0.0f;
  float a7 = 0.0f;
  for (Index k = lane; k < kCols; k = k + lanes) {
    loom::assume(loom::predicate::range(k, 0, kColsMax));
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
    if constexpr (HasBias) {
      auto bv = loom::buffer::view<RowsN>(loom::buffer::cast<const BFloat>(bias), {});
      b = static_cast<float>(loom::view::load(bv, row));
    }
    if constexpr (Epilogue == 2) {
      auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
          loom::buffer::cast<const BFloat>(aux), loom::type::indices{num_tokens});
      Index o0 = base + Index{0};
      if (o0 < num_tokens) {
        loom::assume(loom::predicate::lt(o0, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o0, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r0, b, a), ov, o0, row);
      }
      Index o1 = base + Index{1};
      if (o1 < num_tokens) {
        loom::assume(loom::predicate::lt(o1, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o1, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r1, b, a), ov, o1, row);
      }
      Index o2 = base + Index{2};
      if (o2 < num_tokens) {
        loom::assume(loom::predicate::lt(o2, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o2, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r2, b, a), ov, o2, row);
      }
      Index o3 = base + Index{3};
      if (o3 < num_tokens) {
        loom::assume(loom::predicate::lt(o3, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o3, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r3, b, a), ov, o3, row);
      }
      Index o4 = base + Index{4};
      if (o4 < num_tokens) {
        loom::assume(loom::predicate::lt(o4, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o4, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r4, b, a), ov, o4, row);
      }
      Index o5 = base + Index{5};
      if (o5 < num_tokens) {
        loom::assume(loom::predicate::lt(o5, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o5, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r5, b, a), ov, o5, row);
      }
      Index o6 = base + Index{6};
      if (o6 < num_tokens) {
        loom::assume(loom::predicate::lt(o6, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o6, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r6, b, a), ov, o6, row);
      }
      Index o7 = base + Index{7};
      if (o7 < num_tokens) {
        loom::assume(loom::predicate::lt(o7, num_tokens));
        float a = static_cast<float>(loom::view::load(rv, o7, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r7, b, a), ov, o7, row);
      }
    } else if constexpr (Epilogue == 3) {
      auto pv = loom::buffer::view<kTokensPerChunk, RowsN>(
          loom::buffer::cast<const BFloat>(aux), {});
      Index o0 = base + Index{0};
      if (o0 < num_tokens) {
        loom::assume(loom::predicate::lt(o0, num_tokens));
        Index p0 = o0 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p0, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p0, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r0, b, a), ov, o0, row);
      }
      Index o1 = base + Index{1};
      if (o1 < num_tokens) {
        loom::assume(loom::predicate::lt(o1, num_tokens));
        Index p1 = o1 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p1, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p1, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r1, b, a), ov, o1, row);
      }
      Index o2 = base + Index{2};
      if (o2 < num_tokens) {
        loom::assume(loom::predicate::lt(o2, num_tokens));
        Index p2 = o2 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p2, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p2, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r2, b, a), ov, o2, row);
      }
      Index o3 = base + Index{3};
      if (o3 < num_tokens) {
        loom::assume(loom::predicate::lt(o3, num_tokens));
        Index p3 = o3 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p3, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p3, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r3, b, a), ov, o3, row);
      }
      Index o4 = base + Index{4};
      if (o4 < num_tokens) {
        loom::assume(loom::predicate::lt(o4, num_tokens));
        Index p4 = o4 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p4, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p4, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r4, b, a), ov, o4, row);
      }
      Index o5 = base + Index{5};
      if (o5 < num_tokens) {
        loom::assume(loom::predicate::lt(o5, num_tokens));
        Index p5 = o5 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p5, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p5, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r5, b, a), ov, o5, row);
      }
      Index o6 = base + Index{6};
      if (o6 < num_tokens) {
        loom::assume(loom::predicate::lt(o6, num_tokens));
        Index p6 = o6 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p6, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p6, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r6, b, a), ov, o6, row);
      }
      Index o7 = base + Index{7};
      if (o7 < num_tokens) {
        loom::assume(loom::predicate::lt(o7, num_tokens));
        Index p7 = o7 % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p7, 0, kTokensPerChunk - 1));
        float a = static_cast<float>(loom::view::load(pv, p7, row));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r7, b, a), ov, o7, row);
      }
    } else {
      Index o0 = base + Index{0};
      if (o0 < num_tokens) {
        loom::assume(loom::predicate::lt(o0, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r0, b, 0.0f), ov, o0, row);
      }
      Index o1 = base + Index{1};
      if (o1 < num_tokens) {
        loom::assume(loom::predicate::lt(o1, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r1, b, 0.0f), ov, o1, row);
      }
      Index o2 = base + Index{2};
      if (o2 < num_tokens) {
        loom::assume(loom::predicate::lt(o2, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r2, b, 0.0f), ov, o2, row);
      }
      Index o3 = base + Index{3};
      if (o3 < num_tokens) {
        loom::assume(loom::predicate::lt(o3, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r3, b, 0.0f), ov, o3, row);
      }
      Index o4 = base + Index{4};
      if (o4 < num_tokens) {
        loom::assume(loom::predicate::lt(o4, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r4, b, 0.0f), ov, o4, row);
      }
      Index o5 = base + Index{5};
      if (o5 < num_tokens) {
        loom::assume(loom::predicate::lt(o5, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r5, b, 0.0f), ov, o5, row);
      }
      Index o6 = base + Index{6};
      if (o6 < num_tokens) {
        loom::assume(loom::predicate::lt(o6, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r6, b, 0.0f), ov, o6, row);
      }
      Index o7 = base + Index{7};
      if (o7 < num_tokens) {
        loom::assume(loom::predicate::lt(o7, num_tokens));
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r7, b, 0.0f), ov, o7, row);
      }
    }
  }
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
