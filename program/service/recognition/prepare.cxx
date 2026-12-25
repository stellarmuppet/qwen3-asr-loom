// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Cold preparation for the Qwen3-ASR-1.7B recognition service (ABI 1).

#include "service.h"

struct RecognitionPrepareValue {
  long long request_capacity;
  long long batch_units;
  long long input_stride;
  long long conditioning_capacity;
  long long stream_stride;
  long long batch_input_capacity;
  long long output_capacity;
  long long feedback_capacity;
  long long input_frames;
  long long frame_limit;
  long long event_bytes;
  long long sample_rate;
  long long channels;
  long long event_capacity;
  int outputs;
  ConstBytes tokenizer;
  ConstBytes name;
  Bytes model_state;
  Bytes initial_conditioning;
};

[[loom::import("prepare")]] int stage(ConstBytes root, long long tag);
[[loom::import("prepare")]] int source_scope(ConstBytes scope);
[[loom::import("prepare")]] void parameter(int stage, int binding, int input,
                                           int source, ConstBytes policy);
[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);

[[loom::symbol("recognition_prepare_v1")]]
RecognitionPrepareValue recognition_prepare_v1(ConstBytes directory,
                                               ConstBytes options) {
  (void)directory;
  (void)options;
  int c0 = 0;
  ConstBytes encode_root =
      loom::buffer::root(loom::buffer::constant("qwen_asr_encode"));
  ConstBytes prefill_root =
      loom::buffer::root(loom::buffer::constant("qwen_asr_prefill"));
  ConstBytes decode_root =
      loom::buffer::root(loom::buffer::constant("qwen_asr_decode"));
  ConstBytes finalize_root =
      loom::buffer::root(loom::buffer::constant("qwen_asr_finalize"));
  int encode_stage = stage(encode_root, 0);
  int prefill_stage = stage(prefill_root, 1);
  int decode_stage = stage(decode_root, 2);
  int finalize_stage = stage(finalize_root, 3);

  ConstBytes model_scope =
      loom::buffer::root(loom::buffer::constant("model"));
  int model_source = source_scope(model_scope);
  ConstBytes policy =
      loom::buffer::root(loom::buffer::constant("weights.loom"));
  parameter(encode_stage, c0, c0, model_source, policy);
  parameter(prefill_stage, c0, c0, model_source, policy);
  parameter(decode_stage, c0, c0, model_source, policy);
  parameter(finalize_stage, c0, c0, model_source, policy);

  // Persistent model state publishes the compiled stage index for each role.
  auto* model_state_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(
          Offset{kModelStateBytes});
  Bytes model_state = loom::buffer::root(model_state_storage);
  loom::buffer::fill(0, model_state, Offset{0}, Offset{kModelStateBytes});
  auto stage_view = loom::buffer::view<kModelStateWords>(
      loom::buffer::cast<int>(model_state), {});
  loom::view::store(encode_stage, stage_view, Index{0});
  loom::view::store(prefill_stage, stage_view, Index{1});
  loom::view::store(decode_stage, stage_view, Index{2});
  loom::view::store(finalize_stage, stage_view, Index{3});

  auto* initial_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(Offset{16});
  Bytes initial_conditioning = loom::buffer::root(initial_storage);
  loom::buffer::fill(0, initial_conditioning, Offset{0}, Offset{16});

  ConstBytes tokenizer =
      loom::buffer::root(loom::buffer::constant("text"));
  ConstBytes name =
      loom::buffer::root(loom::buffer::constant("qwen3-asr-1.7b"));

  return {
      1,                       // request_capacity
      1,                       // batch_units
      64,                      // input_stride (aligned)
      16,                      // conditioning_capacity
      static_cast<long long>(kStreamBytes),  // stream_stride
      static_cast<long long>(kWorkBytes) + 128,  // batch_input_capacity
      64,                      // output_capacity
      64,                      // feedback_capacity
      kMaxSamples,             // input_frames
      kMaxSamples,             // frame_limit
      16384,                   // event_bytes
      16000,                   // sample_rate
      1,                       // channels
      1,                       // event_capacity
      1,                       // outputs: transcript only
      tokenizer,
      name,
      model_state,
      initial_conditioning,
  };
}
