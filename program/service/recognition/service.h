// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared recognition-service host state layout and staged command names.

#ifndef QWEN3_ASR_LOOM_SERVICE_H_
#define QWEN3_ASR_LOOM_SERVICE_H_

#include "../../model/model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/object.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

// --- Request state layout -------------------------------------------------

inline constexpr long long kStateHeaderWords = 64;
inline constexpr long long kStateHeaderBytes = kStateHeaderWords * 4;
inline constexpr long long kMaxBasePromptTokens = 512;
inline constexpr long long kStateBasePromptOffset = kStateHeaderBytes;
inline constexpr long long kStateGenOffset =
    kStateBasePromptOffset + kMaxBasePromptTokens * 4;
inline constexpr long long kStateBytes =
    kStateGenOffset + kMaxOutputTokens * 4;

enum StateWord {
  kStatePhase = 0,
  kStateSampleCount = 1,
  kStateValidFrames = 2,
  kStatePaddedFrames = 3,
  kStateChunks = 4,
  kStateAudioTokens = 5,
  kStateBasePromptCount = 6,
  kStatePromptCount = 7,
  kStateGeneratedCount = 8,
  kStateDecodePosition = 9,
  kStateFinished = 10,
  kStateEofSeen = 11,
  kStateTotalFrames = 12,
  kStateRevision = 13,
  kStateMaxOutput = 14,
  kStatePendingConsumed = 15,
  kStateLanguageForced = 16,
  kStateStageEncode = 17,
  kStateStagePrefill = 18,
  kStateStageDecode = 19,
  kStateStageFinalize = 20,
};

enum RequestPhase {
  kPhaseWaitEncode = 0,
  kPhaseNeedPrefill = 1,
  kPhaseNeedDecode = 2,
  kPhaseFinishedPendingEof = 3,
  kPhaseFinalizeOffered = 4,
  kPhaseComplete = 5,
};

// --- Model state layout ---------------------------------------------------

inline constexpr long long kModelStateWords = 8;
inline constexpr long long kModelStateBytes = kModelStateWords * 4;

struct [[loom::import("hal", "buffer")]] HalBuffer;
using HalBufferPtr = loom::ptr<HalBuffer>;

struct EncodeResult {
  Bytes tokens;
  long long count;
};

struct DecodeResult {
  Bytes text;
  long long bytes;
};

#endif  // QWEN3_ASR_LOOM_SERVICE_H_
