// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-ASR-1.7B recognition service ABI 1 host control program:
// request validation, prompt construction, work packing, stage scheduling,
// feedback interpretation, and finalized transcript event publication.

#include "service.h"

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("input")]] EncodeResult encode(ConstBytes text, int flags,
                                              long long capacity);
[[loom::import("input")]] DecodeResult decode(ConstBytes ids, int flags,
                                              long long byte_capacity);
[[loom::import("runner")]] long long execute_5(
    int stage, HalBufferPtr work, HalBufferPtr requests,
    HalBufferPtr conditioning, HalBufferPtr streams, HalBufferPtr output);
[[loom::import("runner")]] long long feedback(int slot, HalBufferPtr source,
                                              long long offset,
                                              long long length);

struct RequestValue {
  Bytes state;
  Bytes payload;
};

struct WorkValue {
  Bytes work;
  long long units;
  long long tag;
};

struct BatchValue {
  Bytes payload;
  Bytes plan;
};

struct CompleteValue {
  long long consumed;
  Bytes event;
  long long event_bytes;
  int complete;
};

struct EventResult {
  Bytes packet;
  long long bytes;
};

using ByteView = loom::type::view<loom::type::shape<loom::type::dynamic>,
                                  const unsigned char>;
using MutableByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, unsigned char>;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static Offset offset_from(long long value) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  return loom::offset::cast(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static MutableByteView mutable_byte_view(Bytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static int load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return static_cast<int>(loom::view::load(view, at));
}

static void store_byte(MutableByteView view, long long position, int value) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  loom::view::store(static_cast<unsigned char>(value), view, at);
}

static int byte_at(ConstBytes buffer, long long position) {
  return load_byte(byte_view(buffer), position);
}

static void put_byte(Bytes buffer, long long position, int value) {
  store_byte(mutable_byte_view(buffer), position, value);
}

static int read_i32(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  int b0 = byte_at(buffer, offset);
  int b1 = byte_at(buffer, offset + 1);
  int b2 = byte_at(buffer, offset + 2);
  int b3 = byte_at(buffer, offset + 3);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static long long read_i64(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long lo = 0;
  unsigned long long hi = 0;
  int shift = 0;
  for (int i = 0; i < 4; i = i + 1) {
    unsigned long long byte = static_cast<unsigned long long>(
        byte_at(buffer, offset + i));
    lo = lo | (byte << shift);
    shift = shift + 8;
  }
  shift = 0;
  for (int i = 4; i < 8; i = i + 1) {
    unsigned long long byte = static_cast<unsigned long long>(
        byte_at(buffer, offset + i));
    hi = hi | (byte << shift);
    shift = shift + 8;
  }
  unsigned long long bits = lo | (hi << 32);
  return static_cast<long long>(bits);
}

static void put_i32(Bytes buffer, long long offset, int value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  put_byte(buffer, offset, value & 255);
  put_byte(buffer, offset + 1, (value >> 8) & 255);
  put_byte(buffer, offset + 2, (value >> 16) & 255);
  put_byte(buffer, offset + 3, (value >> 24) & 255);
}

static void put_i64(Bytes buffer, long long offset, long long value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long bits = static_cast<unsigned long long>(value);
  for (int i = 0; i < 8; i = i + 1) {
    unsigned long long byte = (bits >> (i * 8)) & 255ULL;
    put_byte(buffer, offset + i, static_cast<int>(byte));
  }
}

static Bytes alloc_bytes(long long size) {
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 8>(offset_from(size));
  Bytes result = loom::buffer::root(pointer);
  loom::buffer::fill(0, result, Offset{0}, offset_from(size));
  return result;
}

static Bytes copy_range(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Bytes result = alloc_bytes(length);
  if (length > 0) {
    loom::buffer::copy(source, offset_from(begin), result, Offset{0},
                       offset_from(length));
  }
  return result;
}

static void copy_into(Bytes target, long long target_offset,
                      ConstBytes source, long long source_offset,
                      long long length) {
  if (length > 0) {
    loom::assume(loom::predicate::range(target_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(source_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
    loom::buffer::copy(source, offset_from(source_offset), target,
                       offset_from(target_offset), offset_from(length));
  }
}

static void append_literal(Bytes target, long long* cursor,
                           ConstBytes literal) {
  long long length = byte_length(literal);
  copy_into(target, *cursor, literal, 0, length);
  *cursor = *cursor + length;
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

static int ascii_lower(int c) {
  if (c >= 65 && c <= 90) return c + 32;
  return c;
}

static bool ascii_space(int c) {
  return c == 32 || c == 9 || c == 10 || c == 13;
}

static bool ci_equal(ConstBytes input, long long begin, long long end,
                     ConstBytes table, long long tbegin, long long tend) {
  if (end - begin != tend - tbegin) return false;
  long long count = end - begin;
  for (long long i = 0; i < count; i = i + 1) {
    int a = ascii_lower(byte_at(input, begin + i));
    int b = ascii_lower(byte_at(table, tbegin + i));
    if (a != b) return false;
  }
  return true;
}

// Returns canonical language name length (0 when empty, -1 unsupported).
static long long canonical_language(ConstBytes language, Bytes out) {
  long long length = byte_length(language);
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  long long begin = 0;
  long long end = length;
  while (begin < end &&
         ascii_space(byte_at(language, begin))) {
    begin = begin + 1;
  }
  while (end > begin &&
         ascii_space(byte_at(language, end - 1))) {
    end = end - 1;
  }
  if (begin == end) return 0;
  ConstBytes table = lit(loom::buffer::constant(
      "ar:Arabic;yue:Cantonese;zh:Chinese;cs:Czech;da:Danish;nl:Dutch;"
      "en:English;fil:Filipino;fi:Finnish;fr:French;de:German;el:Greek;"
      "hi:Hindi;hu:Hungarian;id:Indonesian;it:Italian;ja:Japanese;"
      "ko:Korean;mk:Macedonian;ms:Malay;fa:Persian;pl:Polish;"
      "pt:Portuguese;ro:Romanian;ru:Russian;es:Spanish;sv:Swedish;"
      "th:Thai;tr:Turkish;vi:Vietnamese"));
  long long tlen = byte_length(table);
  long long start = 0;
  while (start < tlen) {
    long long colon_pos = start;
    while (colon_pos < tlen && byte_at(table, colon_pos) != 58) {
      colon_pos = colon_pos + 1;
    }
    long long end_pos = colon_pos;
    while (end_pos < tlen && byte_at(table, end_pos) != 59) {
      end_pos = end_pos + 1;
    }
    if (colon_pos < end_pos) {
      bool match_code = ci_equal(language, begin, end, table, start, colon_pos);
      bool match_name =
          ci_equal(language, begin, end, table, colon_pos + 1, end_pos);
      if (match_code || match_name) {
        long long name_begin = colon_pos + 1;
        long long name_len = end_pos - name_begin;
        copy_into(out, 0, table, name_begin, name_len);
        return name_len;
      }
    }
    start = end_pos + 1;
  }
  return -1;
}

static long long compute_audio_tokens(long long valid_frames) {
  long long chunks = valid_frames / 100;
  long long leave = valid_frames - chunks * 100;
  long long tokens = chunks * 13;
  if (leave > 0) {
    long long f1 = (leave - 1) / 2 + 1;
    long long f2 = (f1 - 1) / 2 + 1;
    long long f3 = (f2 - 1) / 2 + 1;
    tokens = tokens + f3;
  }
  return tokens;
}

// --- Request state accessors --------------------------------------------

static int state_get(Bytes state, int word) {
  return read_i32(as_const(state), static_cast<long long>(word) * 4);
}

static void state_set(Bytes state, int word, int value) {
  put_i32(state, static_cast<long long>(word) * 4, value);
}

static int prompt_token(Bytes state, long long index) {
  return read_i32(as_const(state),
                  kStateBasePromptOffset + index * 4);
}

static void store_prompt_token(Bytes state, long long index, int token) {
  put_i32(state, kStateBasePromptOffset + index * 4, token);
}

static int generated_token(Bytes state, long long index) {
  return read_i32(as_const(state), kStateGenOffset + index * 4);
}

static void store_generated_token(Bytes state, long long index, int token) {
  put_i32(state, kStateGenOffset + index * 4, token);
}

// --- Final transcript event ---------------------------------------------

static EventResult build_event(Bytes state) {
  long long generated = static_cast<long long>(
      state_get(state, kStateGeneratedCount));
  check_valid(generated >= 0 && generated <= kMaxOutputTokens,
              loom::buffer::constant(
                  "Qwen3-ASR generated token count exceeds state bounds"));
  loom::assume(loom::predicate::range(generated, 0, kMaxOutputTokens));
  long long ids_bytes = generated * 4;
  Bytes ids = alloc_bytes(ids_bytes);
  if (ids_bytes > 0) {
    copy_into(ids, 0, as_const(state), kStateGenOffset, ids_bytes);
  }
  DecodeResult decoded = decode(as_const(ids), 0, 8192);
  long long text_len = decoded.bytes;
  check_valid(text_len >= 0 && text_len <= 8192,
              loom::buffer::constant(
                  "Qwen3-ASR decoded transcript exceeds capacity"));
  loom::assume(loom::predicate::range(text_len, 0, 8192));

  ConstBytes marker = lit(loom::buffer::constant("<asr_text>"));
  long long marker_len = 10;
  long long start = 0;
  if (text_len >= marker_len) {
    long long limit = text_len - marker_len;
    for (long long i = 0; i <= limit; i = i + 1) {
      bool equal = true;
      for (long long j = 0; j < marker_len; j = j + 1) {
        int a = byte_at(as_const(decoded.text), i + j);
        int b = byte_at(marker, j);
        if (a != b) equal = false;
      }
      if (equal) start = i + marker_len;
    }
  }
  long long end = text_len;
  while (start < end && ascii_space(byte_at(as_const(decoded.text), start))) {
    start = start + 1;
  }
  while (end > start &&
         ascii_space(byte_at(as_const(decoded.text), end - 1))) {
    end = end - 1;
  }
  long long out_len = end - start;
  long long previous_revision =
      static_cast<long long>(state_get(state, kStateRevision));
  long long revision = previous_revision + 1;
  state_set(state, kStateRevision, static_cast<int>(revision));
  long long total_frames =
      static_cast<long long>(state_get(state, kStateTotalFrames));
  long long packet_len = 60 + out_len;
  Bytes packet = alloc_bytes(packet_len);
  put_i32(packet, 0, 1);
  put_i32(packet, 4, 0);
  put_i32(packet, 8, static_cast<int>(48 + out_len));
  put_i64(packet, 12, 0LL);
  put_i64(packet, 20, revision);
  put_i64(packet, 28, 0LL);
  put_i64(packet, 36, total_frames);
  put_i32(packet, 44, 1);
  put_i32(packet, 48, static_cast<int>(out_len));
  put_i32(packet, 52, 0);
  put_i32(packet, 56, 0);
  if (out_len > 0) {
    copy_into(packet, 60, as_const(decoded.text), start, out_len);
  }
  return {packet, packet_len};
}

// --- Request preparation -------------------------------------------------

[[loom::symbol("recognition_prepare_request_v1")]]
RequestValue recognition_prepare_request_v1(Bytes model, Bytes language,
                                            Bytes prompt, float temperature,
                                            int outputs) {
  int ok_outputs = outputs == 1 ? 1 : 0;
  require(ok_outputs,
          lit(loom::buffer::constant(
              "Qwen3-ASR supports transcript output only")));
  float zero_f = 0.0f;
  int ok_temp = temperature == zero_f ? 1 : 0;
  require(ok_temp,
          lit(loom::buffer::constant(
              "Qwen3-ASR v0 supports greedy decoding (temperature 0)")));
  long long prompt_len = byte_length(as_const(prompt));
  check_valid(prompt_len >= 0 && prompt_len <= 1024,
              loom::buffer::constant(
                  "Qwen3-ASR prompt exceeds 1024 bytes"));
  long long language_len = byte_length(as_const(language));
  check_valid(language_len >= 0 && language_len <= 64,
              loom::buffer::constant(
                  "Qwen3-ASR language string exceeds 64 bytes"));

  Bytes lang_out = alloc_bytes(64);
  long long lang_len = canonical_language(as_const(language), lang_out);
  check_valid(lang_len >= 0,
              loom::buffer::constant(
                  "Qwen3-ASR unsupported language hint"));

  Bytes text = alloc_bytes(4096);
  long long cursor = 0;
  append_literal(text, &cursor, lit(loom::buffer::constant(
      "<|im_start|>system\n")));
  if (prompt_len > 0) {
    copy_into(text, cursor, as_const(prompt), 0, prompt_len);
    cursor = cursor + prompt_len;
  }
  append_literal(text, &cursor, lit(loom::buffer::constant(
      "<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|>"
      "<|audio_end|><|im_end|>\n<|im_start|>assistant\n")));
  if (lang_len > 0) {
    append_literal(text, &cursor, lit(loom::buffer::constant("language ")));
    copy_into(text, cursor, as_const(lang_out), 0, lang_len);
    cursor = cursor + lang_len;
    append_literal(text, &cursor,
                   lit(loom::buffer::constant("<asr_text>")));
  }
  check_valid(cursor > 0 && cursor <= 4096,
              loom::buffer::constant(
                  "Qwen3-ASR prompt template exceeds capacity"));
  Bytes token_text = copy_range(as_const(text), 0, cursor);

  long long probe_capacity = kMaxBasePromptTokens + 1;
  EncodeResult encoded = encode(as_const(token_text), 0, probe_capacity);
  long long base_count = encoded.count;
  check_valid(base_count > 0 && base_count <= kMaxBasePromptTokens,
              loom::buffer::constant(
                  "Qwen3-ASR prompt exceeds token capacity"));
  loom::assume(loom::predicate::range(base_count, 1, kMaxBasePromptTokens));

  long long audio_pad_count = 0;
  for (long long i = 0; i < base_count; i = i + 1) {
    int tok = read_i32(as_const(encoded.tokens), i * 4);
    check_valid(tok >= 0 && tok < kTokenizerVocab,
                loom::buffer::constant(
                    "Qwen3-ASR prompt token outside vocabulary"));
    if (tok == static_cast<int>(kAudioPadToken)) {
      audio_pad_count = audio_pad_count + 1;
    }
  }
  check_valid(audio_pad_count == 1,
              loom::buffer::constant(
                  "Qwen3-ASR prompt contains a reserved audio placeholder"));

  Bytes state = alloc_bytes(kStateBytes);
  state_set(state, kStatePhase, static_cast<int>(kPhaseWaitEncode));
  state_set(state, kStateBasePromptCount, static_cast<int>(base_count));
  state_set(state, kStateMaxOutput, static_cast<int>(kMaxOutputTokens));
  state_set(state, kStateLanguageForced, lang_len > 0 ? 1 : 0);
  state_set(state, kStateStageEncode,
            read_i32(as_const(model), 0 * 4));
  state_set(state, kStateStagePrefill,
            read_i32(as_const(model), 1 * 4));
  state_set(state, kStateStageDecode,
            read_i32(as_const(model), 2 * 4));
  state_set(state, kStateStageFinalize,
            read_i32(as_const(model), 3 * 4));
  for (long long i = 0; i < base_count; i = i + 1) {
    int tok = read_i32(as_const(encoded.tokens), i * 4);
    store_prompt_token(state, i, tok);
  }
  Bytes payload = alloc_bytes(0);
  return {state, payload};
}

// --- Work preparation ----------------------------------------------------

[[loom::symbol("recognition_prepare_work_v1")]]
WorkValue recognition_prepare_work_v1(Bytes model, Bytes state, Bytes pcm,
                                      long long position, int eof) {
  (void)model;
  (void)position;
  int phase = state_get(state, kStatePhase);
  if (eof != 0) {
    state_set(state, kStateEofSeen, 1);
  }
  long long pcm_bytes = byte_length(as_const(pcm));
  long long frames = pcm_bytes / 4;

  if (phase == kPhaseWaitEncode) {
    if (eof == 0 && frames < kWorkSamples) {
      return {alloc_bytes(0), 0, 0};
    }
    check_valid(frames >= 0 && frames <= kWorkSamples,
                loom::buffer::constant(
                    "Qwen3-ASR input exceeds 30 seconds"));
    loom::assume(loom::predicate::range(frames, 0, kWorkSamples));
    long long w = frames < 8000 ? 8000 : frames;
    long long valid_frames = w / 160;
    long long padded_frames = ((valid_frames + 99) / 100) * 100;
    long long chunks = padded_frames / 100;
    long long audio_tokens = compute_audio_tokens(valid_frames);
    long long kernel_frames = frames > 0 ? frames : 1;
    long long work_size = kWorkHeaderBytes + kernel_frames * 4;
    Bytes work = alloc_bytes(work_size);
    put_i32(work, kWorkStage * 4, kStageEncode);
    put_i32(work, kWorkSampleCount * 4,
            static_cast<int>(kernel_frames));
    put_i32(work, kWorkValidFrames * 4,
            static_cast<int>(valid_frames));
    put_i32(work, kWorkPaddedFrames * 4,
            static_cast<int>(padded_frames));
    put_i32(work, kWorkChunks * 4, static_cast<int>(chunks));
    put_i32(work, kWorkAudioTokens * 4,
            static_cast<int>(audio_tokens));
    if (pcm_bytes > 0) {
      copy_into(work, kWorkPcmOffset, as_const(pcm), 0, pcm_bytes);
    }
    state_set(state, kStateSampleCount, static_cast<int>(frames));
    state_set(state, kStateValidFrames, static_cast<int>(valid_frames));
    state_set(state, kStatePaddedFrames, static_cast<int>(padded_frames));
    state_set(state, kStateChunks, static_cast<int>(chunks));
    state_set(state, kStateAudioTokens, static_cast<int>(audio_tokens));
    state_set(state, kStateTotalFrames, static_cast<int>(frames));
    state_set(state, kStatePendingConsumed, static_cast<int>(frames));
    return {work, 1, kStageEncode};
  }

  if (phase == kPhaseNeedPrefill) {
    long long base_count = static_cast<long long>(
        state_get(state, kStateBasePromptCount));
    long long audio_tokens = static_cast<long long>(
        state_get(state, kStateAudioTokens));
    long long prompt_count = base_count - 1 + audio_tokens;
    check_valid(prompt_count >= 1 && prompt_count <= kContextCapacity,
                loom::buffer::constant(
                    "Qwen3-ASR prompt exceeds context capacity"));
    loom::assume(loom::predicate::range(prompt_count, 1,
                                        kContextCapacity));
    long long max_output = kContextCapacity + 1 - prompt_count;
    if (max_output > kMaxOutputTokens) max_output = kMaxOutputTokens;
    state_set(state, kStateMaxOutput, static_cast<int>(max_output));
    long long work_size = kWorkHeaderBytes + prompt_count * 4;
    Bytes work = alloc_bytes(work_size);
    put_i32(work, kWorkStage * 4,
            state_get(state, kStateStagePrefill));
    put_i32(work, kWorkAudioTokens * 4,
            static_cast<int>(audio_tokens));
    put_i32(work, kWorkPromptTokens * 4,
            static_cast<int>(prompt_count));
    long long cursor = 0;
    for (long long i = 0; i < base_count; i = i + 1) {
      int tok = prompt_token(state, i);
      if (tok == static_cast<int>(kAudioPadToken)) {
        for (long long j = 0; j < audio_tokens; j = j + 1) {
          put_i32(work, kWorkPromptOffset + cursor * 4, tok);
          cursor = cursor + 1;
        }
      } else {
        put_i32(work, kWorkPromptOffset + cursor * 4, tok);
        cursor = cursor + 1;
      }
    }
    check_valid(cursor == prompt_count,
                loom::buffer::constant(
                    "Qwen3-ASR prompt expansion mismatch"));
    state_set(state, kStatePromptCount, static_cast<int>(prompt_count));
    return {work, 1, kStagePrefill};
  }

  if (phase == kPhaseNeedDecode) {
    int generated_count = state_get(state, kStateGeneratedCount);
    int decode_position = state_get(state, kStateDecodePosition);
    check_valid(generated_count >= 1 &&
                    generated_count <= kMaxOutputTokens,
                loom::buffer::constant(
                    "Qwen3-ASR decode state is invalid"));
    check_valid(decode_position >= 0 &&
                    decode_position < kContextCapacity,
                loom::buffer::constant(
                    "Qwen3-ASR decode position exceeds context"));
    long long last_index = generated_count - 1;
    loom::assume(loom::predicate::range(last_index, 0,
                                        kMaxOutputTokens - 1));
    int token = generated_token(state, last_index);
    Bytes work = alloc_bytes(kWorkHeaderBytes);
    put_i32(work, kWorkStage * 4, state_get(state, kStateStageDecode));
    put_i32(work, kWorkToken * 4, token);
    put_i32(work, kWorkPosition * 4, decode_position);
    put_i32(work, kWorkPromptTokens * 4, 1);
    return {work, 1, kStageDecode};
  }

  if (phase == kPhaseFinishedPendingEof) {
    if (eof == 0) {
      return {alloc_bytes(0), 0, 0};
    }
    Bytes work = alloc_bytes(kWorkHeaderBytes);
    put_i32(work, kWorkStage * 4,
            state_get(state, kStateStageFinalize));
    state_set(state, kStatePhase, static_cast<int>(kPhaseFinalizeOffered));
    return {work, 1, kStageFinalize};
  }

  return {alloc_bytes(0), 0, 0};
}

// --- Batch packing -------------------------------------------------------

[[loom::symbol("recognition_prepare_batch_v1")]]
BatchValue recognition_prepare_batch_v1(Bytes model, Bytes tags, Bytes ranges,
                                        Bytes packed) {
  (void)model;
  long long ranges_len = byte_length(as_const(ranges));
  long long count = ranges_len / 24;
  check_valid(count == 1,
              loom::buffer::constant(
                  "Qwen3-ASR serialized batch expects one request"));
  long long packed_len = byte_length(as_const(packed));
  long long source_offset = read_i64(as_const(ranges), 8);
  long long source_length = read_i64(as_const(ranges), 16);
  check_valid(source_offset >= 0 && source_length >= kWorkHeaderBytes,
              loom::buffer::constant(
                  "Qwen3-ASR packed work range is invalid"));
  check_valid(source_offset <= packed_len - source_length,
              loom::buffer::constant(
                  "Qwen3-ASR packed work exceeds source extent"));
  loom::assume(loom::predicate::range(source_offset, 0,
                                      9223372036854775807LL));
  loom::assume(loom::predicate::range(source_length,
                                      kWorkHeaderBytes,
                                      9223372036854775807LL));
  int stage = read_i32(as_const(packed), source_offset + kWorkStage * 4);
  check_valid(stage >= 0 && stage <= 3,
              loom::buffer::constant(
                  "Qwen3-ASR packed work stage is invalid"));
  long long tag = read_i64(as_const(tags), static_cast<long long>(stage) * 8);
  check_valid(tag == static_cast<long long>(stage),
              loom::buffer::constant(
                  "Qwen3-ASR packed work stage tag mismatch"));
  Bytes payload = copy_range(as_const(packed), source_offset, source_length);
  Bytes plan = alloc_bytes(16);
  put_i32(plan, 0, stage);
  return {payload, plan};
}

// --- Stage submission and feedback --------------------------------------

[[loom::symbol("recognition_generate_v1")]]
void recognition_generate_v1(Bytes plan, HalBufferPtr work,
                             HalBufferPtr requests, HalBufferPtr conditioning,
                             HalBufferPtr streams, HalBufferPtr output) {
  int stage = read_i32(as_const(plan), 0);
  check_valid(stage >= 0 && stage <= 3,
              loom::buffer::constant(
                  "Qwen3-ASR generated stage index is invalid"));
  long long executed =
      execute_5(stage, work, requests, conditioning, streams, output);
  long long copied = feedback(0, output, 0, 4);
  (void)executed;
  (void)copied;
}

// --- Completion ----------------------------------------------------------

[[loom::symbol("recognition_complete_v1")]]
CompleteValue recognition_complete_v1(Bytes model, Bytes state, Bytes plan,
                                      long long ordinal, Bytes feedback) {
  (void)model;
  (void)plan;
  (void)ordinal;
  int phase = state_get(state, kStatePhase);
  Bytes empty = alloc_bytes(0);

  if (phase == kPhaseWaitEncode) {
    long long consumed = static_cast<long long>(
        state_get(state, kStatePendingConsumed));
    state_set(state, kStatePendingConsumed, 0);
    state_set(state, kStatePhase, static_cast<int>(kPhaseNeedPrefill));
    return {consumed, empty, 0, 0};
  }

  if (phase == kPhaseNeedPrefill || phase == kPhaseNeedDecode) {
    int token = read_i32(as_const(feedback), 0);
    check_valid(token >= 0 && token < kTokenizerVocab,
                loom::buffer::constant(
                    "Qwen3-ASR produced token outside vocabulary"));
    bool is_eos = token == static_cast<int>(kImEndToken) ||
                  token == static_cast<int>(kEndOfTextToken);
    int generated_count = state_get(state, kStateGeneratedCount);
    if (!is_eos) {
      check_valid(generated_count >= 0 &&
                      generated_count < kMaxOutputTokens,
                  loom::buffer::constant(
                      "Qwen3-ASR generated token capacity exceeded"));
      store_generated_token(state, generated_count, token);
      generated_count = generated_count + 1;
      state_set(state, kStateGeneratedCount, generated_count);
    }
    int max_output = state_get(state, kStateMaxOutput);
    bool stop = is_eos || generated_count >= max_output;
    if (stop) {
      int eof_seen = state_get(state, kStateEofSeen);
      if (eof_seen == 0) {
        state_set(state, kStatePhase,
                  static_cast<int>(kPhaseFinishedPendingEof));
        return {0, empty, 0, 0};
      }
      EventResult event = build_event(state);
      state_set(state, kStatePhase, static_cast<int>(kPhaseComplete));
      return {0, event.packet, event.bytes, 1};
    }
    if (phase == kPhaseNeedPrefill) {
      state_set(state, kStateDecodePosition,
                state_get(state, kStatePromptCount));
    } else {
      state_set(state, kStateDecodePosition,
                state_get(state, kStateDecodePosition) + 1);
    }
    state_set(state, kStatePhase, static_cast<int>(kPhaseNeedDecode));
    return {0, empty, 0, 0};
  }

  if (phase == kPhaseFinalizeOffered) {
    EventResult event = build_event(state);
    state_set(state, kStatePhase, static_cast<int>(kPhaseComplete));
    return {0, event.packet, event.bytes, 1};
  }

  return {0, empty, 0, 0};
}
