// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Test-only small-shape instantiations of the production template families.
// The production audio kernels are compiled from the same source file so the
// unit checks exercise the exact template bodies used by the model package.

#include "../../program/model/audio.cxx"

static loom::kernel::configuration test_config_conv_small(Index chunks) {
  return portable_task_grid(chunks * Index{3} * Index{4});
}

[[loom::kernel(test_config_conv_small), loom::symbol("test_conv_small")]]
void test_conv_small(loom::type::buffer<const BFloat> input,
                     loom::type::buffer<const BFloat> weight,
                     loom::type::buffer<const BFloat> bias,
                     loom::type::buffer<BFloat> output,
                     Index chunks) {
  conv2d_body<2, 3, 8, 10>(input, weight, bias, output, chunks);
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void test_linear_tokens(loom::type::buffer<const BFloat> input,
                                         loom::type::buffer<const BFloat> weight,
                                         loom::type::buffer<const BFloat> bias,
                                         loom::type::buffer<const BFloat> aux,
                                         loom::type::buffer<BFloat> output,
                                         Index tokens) {
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux, output,
                                               tokens);
}

[[loom::kernel(config_linear<7, 9, true, 0>),
  loom::symbol("test_linear_plain")]]
void test_linear_plain(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<7, 9, true, 1>),
  loom::symbol("test_linear_gelu")]]
void test_linear_gelu(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> bias,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 1>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<7, 9, true, 2>),
  loom::symbol("test_linear_residual")]]
void test_linear_residual(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<4, 3, false, 3>),
  loom::symbol("test_linear_posemb")]]
void test_linear_posemb(loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> bias,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<4, 3, false, 3>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<16, 256, true, 0>),
  loom::symbol("test_linear_tile_plain")]]
void test_linear_tile_plain(loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> bias,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<16, 256, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<16, 256, true, 1>),
  loom::symbol("test_linear_tile_gelu")]]
void test_linear_tile_gelu(loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> bias,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<16, 256, true, 1>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_linear<16, 256, true, 2>),
  loom::symbol("test_linear_tile_residual")]]
void test_linear_tile_residual(loom::type::buffer<const BFloat> input,
                               loom::type::buffer<const BFloat> weight,
                               loom::type::buffer<const BFloat> bias,
                               loom::type::buffer<const BFloat> aux,
                               loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<16, 256, true, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(config_layernorm<1024>), loom::symbol("test_layernorm_wide")]]
void test_layernorm_wide(loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<BFloat> output, Index tokens) {
  layernorm_body<1024>(input, weight, bias, output, tokens);
}

[[loom::kernel(config_layernorm<8>), loom::symbol("test_layernorm_small")]]
void test_layernorm_small(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<BFloat> output, Index tokens) {
  layernorm_body<8>(input, weight, bias, output, tokens);
}

static loom::kernel::configuration test_config_bf16_to_f32(Index count) {
  return portable_grid(count);
}

[[loom::kernel(test_config_bf16_to_f32),
  loom::symbol("test_bf16_to_f32")]]
void test_bf16_to_f32(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<float> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto iv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(input), loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(output,
                                                    loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 1048575));
    loom::assume(loom::predicate::lt(i, count));
    float v = static_cast<float>(loom::view::load(iv, i));
    loom::view::store(v, ov, i);
  }
}
