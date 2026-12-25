// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen3-ASR-1.7B geometry, workspace layout, and helper declarations.
// All model source files use these contracts instead of repeating dimensions.

#ifndef QWEN3_ASR_LOOM_MODEL_H_
#define QWEN3_ASR_LOOM_MODEL_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

// --- Model geometry ------------------------------------------------------

inline constexpr long long kSampleRate = 16000;
inline constexpr long long kMaxSamples = 480000;      // 30 s
inline constexpr long long kMaxFrames = 3000;         // 10 ms hop
inline constexpr long long kMaxChunks = 30;           // 1 s mel chunks
inline constexpr long long kMaxAudioTokens = 390;     // 13 tokens/s
inline constexpr long long kMaxPromptTokens = 32;     // chat framing text
inline constexpr long long kContextCapacity = 1024;   // prompt + generated
inline constexpr long long kMaxOutputTokens = 256;    // generated tokens

inline constexpr long long kMelBins = 128;
inline constexpr long long kFftSize = 400;
inline constexpr long long kHopLength = 160;
inline constexpr long long kFftBins = 201;
inline constexpr long long kChunkFrames = 100;
inline constexpr long long kTokensPerChunk = 13;

inline constexpr long long kEncoderLayers = 24;
inline constexpr long long kEncoderDim = 1024;
inline constexpr long long kEncoderHeads = 16;
inline constexpr long long kEncoderHeadDim = 64;
inline constexpr long long kEncoderFfn = 4096;
inline constexpr long long kEncoderWindowTokens = 104;  // 8 s
inline constexpr long long kConvHidden = 480;
inline constexpr long long kOutputDim = 2048;

inline constexpr long long kDecoderLayers = 28;
inline constexpr long long kDecoderDim = 2048;
inline constexpr long long kDecoderHeads = 16;
inline constexpr long long kDecoderKvHeads = 8;
inline constexpr long long kDecoderHeadDim = 128;
inline constexpr long long kDecoderFfn = 6144;
inline constexpr long long kVocabSize = 151936;
inline constexpr long long kTokenizerVocab = 151705;  // valid token IDs
inline constexpr long long kAudioStartToken = 151669;
inline constexpr long long kAudioEndToken = 151670;
inline constexpr long long kAudioPadToken = 151676;
inline constexpr long long kDecoderAttnBlock = 64;
inline constexpr long long kDecoderAttnBlocks = 16;  // 1024 / 64
inline constexpr long long kAsrTextToken = 151704;
inline constexpr long long kImStartToken = 151644;
inline constexpr long long kImEndToken = 151645;
inline constexpr long long kEndOfTextToken = 151643;
inline constexpr long long kSystemToken = 8948;
inline constexpr long long kNewlineToken = 198;
inline constexpr long long kUserToken = 872;
inline constexpr long long kAssistantToken = 77091;
inline constexpr long long kLanguageToken = 11528;

// --- Work payload layout -------------------------------------------------

inline constexpr long long kWorkHeaderWords = 16;
inline constexpr long long kWorkHeaderBytes = kWorkHeaderWords * 4;
inline constexpr long long kWorkHeaderOffset = 0;
inline constexpr long long kWorkPcmOffset = kWorkHeaderBytes;
inline constexpr long long kWorkSamples = kMaxSamples;
inline constexpr long long kWorkPcmBytes = kWorkSamples * 4;
inline constexpr long long kWorkBytes = kWorkPcmOffset + kWorkPcmBytes;
inline constexpr long long kWorkPromptOffset = kWorkHeaderBytes;

// Work stage tags.
inline constexpr int kStageEncode = 0;
inline constexpr int kStagePrefill = 1;
inline constexpr int kStageDecode = 2;
inline constexpr int kStageFinalize = 3;

// Shared work header words.
inline constexpr int kWorkStage = 0;
inline constexpr int kWorkSampleCount = 1;
inline constexpr int kWorkValidFrames = 2;
inline constexpr int kWorkPaddedFrames = 3;
inline constexpr int kWorkChunks = 4;
inline constexpr int kWorkAudioTokens = 5;
inline constexpr int kWorkPromptTokens = 6;
inline constexpr int kWorkToken = 7;
inline constexpr int kWorkPosition = 8;
inline constexpr int kWorkMaxOutput = 9;

// --- Encode workspace layout --------------------------------------------

inline constexpr long long kTablesFloats = 400 + 128 * 201 + 2 * 201 * 400;
inline constexpr long long kTablesBytes = kTablesFloats * 4;
inline constexpr long long kWindowOffsetFloats = 0;
inline constexpr long long kFilterOffsetFloats = 400;
inline constexpr long long kCosOffsetFloats = 400 + 128 * 201;
inline constexpr long long kSinOffsetFloats = kCosOffsetFloats + 201 * 400;

inline constexpr long long kPowerFloats = kMaxFrames * kFftBins;
inline constexpr long long kPowerBytes = kPowerFloats * 4;
inline constexpr long long kMelSpecBytes = kMaxFrames * kMelBins * 4;
inline constexpr long long kMelBytes = kMaxFrames * kMelBins * 2;
inline constexpr long long kConv1Bytes =
    kMaxChunks * kConvHidden * 64 * 50 * 2;
inline constexpr long long kConv2Bytes =
    kMaxChunks * kConvHidden * 32 * 25 * 2;
inline constexpr long long kConv3Bytes =
    kMaxChunks * kConvHidden * 16 * 13 * 2;
inline constexpr long long kConv3PackedBytes =
    kMaxAudioTokens * kConvHidden * 16 * 13 * 2;
inline constexpr long long kPosEmbBytes = kTokensPerChunk * kEncoderDim * 2;
inline constexpr long long kHiddenBytes = kMaxAudioTokens * kEncoderDim * 2;
inline constexpr long long kFfnBytes = kMaxAudioTokens * kEncoderFfn * 2;

// --- Decoder persistent stream row layout (bytes) ------------------------

// Audio embeddings are stored at the beginning of each stream row, followed
// by the per-layer BF16 KV cache. The row is zeroed on request preparation.
inline constexpr long long kStreamAudioOffset = 0;
inline constexpr long long kStreamAudioBytes =
    kMaxAudioTokens * kOutputDim * 2;
inline constexpr long long kStreamKvOffsets = kStreamAudioBytes;
inline constexpr long long kStreamKvLayerElems =
    2 * kDecoderKvHeads * kContextCapacity * kDecoderHeadDim;
inline constexpr long long kStreamKvLayerBytes = kStreamKvLayerElems * 2;
inline constexpr long long kStreamBytes =
    kStreamAudioBytes + kDecoderLayers * kStreamKvLayerBytes;

#endif  // QWEN3_ASR_LOOM_MODEL_H_
