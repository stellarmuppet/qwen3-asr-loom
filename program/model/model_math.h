// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared numeric carriers and portable kernel/layout helpers.

#ifndef QWEN3_ASR_LOOM_MODEL_MATH_H_
#define QWEN3_ASR_LOOM_MODEL_MATH_H_

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/fragment.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/target/amdgpu.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using BFloat = std::bfloat16_t;
using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using BFloat16 = std::bfloat16_t __attribute__((ext_vector_type(16)));

// Native wave32 matrix/flash paths select only on the validated AMDGPU target;
// other targets (x86 CPU, experimental Vulkan) use the portable fallbacks.
constexpr loom::amdgpu::target qwen_asr_gfx11_target{.kind = "gfx11-generic"};


// Config helpers must expand directly inside each kernel configuration
// function. Command-program preparation requires exact constant workgroup
// counts; kernels grid-stride over their dynamic task domains.
#define QWEN_ASR_LAUNCH_1024() \
  unsigned wg = loom::target::subgroup::size(); \
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};

// Portable launch geometry: on AMDGPU each workgroup is one subgroup
// (32 lanes); on x86 the task device executes one invocation per workgroup.
// Both targets use the same grid-stride kernel bodies.
[[loom::inline]] loom::kernel::configuration portable_grid(Index total) {
  unsigned wg = loom::target::subgroup::size();
  Index width = loom::index::cast(wg);
  Index count = total;
  Index groups = (count + width - Index{1}) / width;
  Index bounded = loom::index::max(groups, Index{1});
  return {{loom::index::cast<unsigned>(bounded), 1u, 1u}, {wg, 1u, 1u}};
}

// One workgroup per logical task (workgroup.id is the task index); lanes
// within the workgroup cooperate on that task.
[[loom::inline]] loom::kernel::configuration portable_task_grid(Index total) {
  unsigned wg = loom::target::subgroup::size();
  Index count = total;
  Index bounded = loom::index::max(count, Index{1});
  return {{loom::index::cast<unsigned>(bounded), 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::inline]] int work_word(loom::type::buffer<unsigned char> work, int word) {
  auto header = loom::buffer::view<16>(loom::buffer::cast<int>(work),
                                       Offset{kWorkHeaderOffset}, {});
  return loom::view::load(header, Index{word});
}

[[loom::inline]] Index grid_index() {
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return group * size + lane;
}

[[loom::inline]] Index grid_stride() {
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return groups * size;
}

[[loom::inline]] loom::type::view<loom::type::shape<16>, int> work_header(
    loom::type::buffer<unsigned char> work) {
  return loom::buffer::view<16>(loom::buffer::cast<int>(work),
                                Offset{kWorkHeaderOffset}, {});
}



[[loom::inline]] int load_header(loom::type::view<loom::type::shape<16>, int> header,
                       int word) {
  return loom::view::load(header, Index{word});
}

[[loom::inline]] float bf16_round(float value) {
  return static_cast<float>(static_cast<BFloat>(value));
}

[[loom::inline]] float gelu_exact(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  float erf = loom::scalar::approximate::erff(x * kInvSqrt2);
  return 0.5f * x * (1.0f + erf);
}

[[loom::inline]] float silu(float x) {
  return x / (1.0f + loom::scalar::approximate::expf(-x));
}

// Round-trip through BF16 where the reference publishes a BF16 tensor.
[[loom::inline]] float bf16_gelu(float x) {
  float rounded = bf16_round(x);
  return bf16_round(gelu_exact(rounded));
}

[[loom::inline]] float bf16_add(float a, float b) {
  return bf16_round(bf16_round(a) + bf16_round(b));
}

[[loom::inline]] Index post_cnn_length(Index frames) {
  Index v = frames;
  if (v > Index{0}) {
    v = (v - Index{1}) / Index{2} + Index{1};
    v = (v - Index{1}) / Index{2} + Index{1};
    v = (v - Index{1}) / Index{2} + Index{1};
  }
  return v;
}

[[loom::inline]] Index chunk_valid_frames(Index valid_frames, Index chunk) {
  Index full_chunks = valid_frames / Index{kChunkFrames};
  if (chunk < full_chunks) {
    return Index{kChunkFrames};
  }
  return valid_frames - full_chunks * Index{kChunkFrames};
}

[[loom::inline]] Index audio_token_count_from_frames(Index valid_frames) {
  Index chunks = (valid_frames + Index{kChunkFrames - 1}) / Index{kChunkFrames};
  Index total = Index{0};
  for (Index c = Index{0}; c < chunks; c = c + Index{1}) {
    Index vf = chunk_valid_frames(valid_frames, c);
    total = total + post_cnn_length(vf);
  }
  return total;
}

#endif  // QWEN3_ASR_LOOM_MODEL_MATH_H_
