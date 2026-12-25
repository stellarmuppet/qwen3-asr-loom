# Qwen3-ASR-1.7B porting notes

## Checkpoint identity

- `Qwen/Qwen3-ASR-1.7B` (Apache-2.0)
- revision `7278e1e70fe206f11671096ffdd38061171dd6e5`
- architecture `Qwen3ASRForConditionalGeneration` (`model_type: qwen3_asr`)
- 2 safetensors shards: `model-00001-of-00002.safetensors`
  (`4,220,320,824` bytes, sha256 `a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6`)
  and `model-00002-of-00002.safetensors` (`478,200,688` bytes, sha256
  `6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc`);
  708 BF16 tensors, `4,698,521,512` bytes of weights; 12 files total
  (`4,703,114,308` bytes including config/tokenizer/README).
- Audio encoder (`thinker.audio_tower`): 24 layers, `d_model=1024`,
  16 attention heads (head dim 64), FFN 4096, GELU, 128 mel bins,
  `downsample_hidden_size=480`, `n_window=50` (100 mel frames = 1 s per
  chunk), `n_window_infer=800` (8 s = 104 encoder tokens attention window),
  `conv_chunksize=500`, `max_source_positions=13` (per-chunk sinusoidal
  position table), `output_dim=2048`.
- Projector: `proj1` `1024 -> 1024` (bias), GELU, `proj2` `1024 -> 2048`
  (bias), applied after `ln_post`.
- Text decoder (`thinker.model`): Qwen3, 28 layers, hidden 2048, 16 query /
  8 KV heads, head dim 128, intermediate 6144, SwiGLU, RMSNorm eps `1e-6`,
  RoPE theta `1,000,000`, vocabulary 151,936, tied embedding/head
  (`thinker.lm_head.weight` is byte-identical to
  `thinker.model.embed_tokens.weight`; the port binds one copy).
- Special tokens: `audio_start=151669`, `audio_end=151670`,
  `audio_pad=151676`, `asr_text=151704` (ordinary token), `im_start=151644`,
  `im_end=151645`, `endoftext=151643`; EOS is `[151643, 151645]`.
- Tokenizer: Qwen2 byte-level BPE (`vocab.json` 151,705 entries,
  `merges.txt`, `tokenizer_config.json`). The pinned original snapshot has no
  `tokenizer.json`; the Loom tokenizer loader requires the Hugging Face
  `huggingface-json` fast-tokenizer format. The card therefore sources
  `tokenizer.json` from the publisher's converted sibling repository
  `Qwen/Qwen3-ASR-1.7B-hf` at revision
  `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` (sha256
  `fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05`),
  which encodes the same vocab/merges/added tokens (verified by comparing
  token IDs for special tokens and sample strings). Vocab IDs 151705..151935
  are unused by the tokenizer; generation masks them out.
- Archive: read-only publisher-original copy at
  `/archive/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/`
  (12 files, no write bits, manifest record
  `huggingface/Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5`,
  checksums `Qwen__Qwen3-ASR-1.7B__7278e1e7.sha256`). Verified local NVMe
  copy for serving: `checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/`
  (git-ignored).
- Reference code inspected: Hugging Face Transformers 5.27.1
  `models/qwen3_asr/{configuration,feature_extraction,modeling,processing}_qwen3_asr.py`
  and the publisher's `qwen-asr` 0.0.6
  `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py` (the
  checkpoint-native `thinker.*` implementation) plus
  `qwen_asr/inference/{qwen3_asr,utils}.py`.

## Numerical contract

### Audio front end (log-mel)

- Input: mono normalized F32 PCM at 16 kHz, values in `[-1, 1]`.
  The HTTP adapter resamples/decodes to this geometry; the model receives
  continuing F32 frames. No dither (`dither=0`).
- Short clips are zero-padded to `min_length=8000` samples (0.5 s) before
  feature extraction, matching the publisher's `Qwen3ASRFeatureExtractor`.
- STFT: `n_fft=400`, `hop_length=160`, periodic Hann window
  (`torch.hann_window(400)`), `center=True` with reflect padding of 200
  samples on each side (PyTorch `torch.stft` default), complex FFT.
  Magnitudes are `|stft|^2` for bins `0..200` (the last frame is dropped:
  `stft[..., :-1]`, so `T_frames = floor(N / 160)`).
- Mel filter bank: 128 filters, `num_frequency_bins = 201`, Slaney scale and
  Slaney normalization, `min_frequency=0`, `max_frequency=8000`,
  `sampling_rate=16000` (Hugging Face `mel_filter_bank`).
- Log-mel: `log10(clamp(mel_spec, min=1e-10))`; global max clamp
  `max(log_spec, max(log_spec) - 8.0)`; then `(log_spec + 4.0) / 4.0`.
  All in F32. The max is over the whole utterance's valid mel frames.
- Mel time axis is right-padded with zeros to a multiple of
  `2 * n_window = 100` frames (1 s chunks). The valid-frame mask is the
  original frame count (not the padded count); the encoder uses it to select
  valid post-CNN positions per chunk. For a single utterance the raw audio is
  not padded to 30 s; `padding=True` pads only to the batch longest (one
  utterance = its own length, after the 0.5 s minimum).
- Feature dtype: the reference feature extractor produces F32 log-mel;
  the encoder consumes BF16 activations in the checkpoint's native dtype.
  The port computes the front end in F32 and rounds to BF16 at the encoder
  input boundary (documented deviation: reference `torch.stft` F32 and
  direct DFT summation order differ within F32 rounding; validated against
  the reference with tolerance).

### Audio encoder (AuT)

- Chunking: each 100-frame mel chunk is processed independently through
  three conv2d layers with `kernel=3, stride=2, padding=1` and exact GELU
  (`erf` form, not tanh): `conv2d1` `1 -> 480`, `conv2d2` `480 -> 480`,
  `conv2d3` `480 -> 480`, each with bias. Geometry per chunk:
  `[1, 128, 100] -> [480, 64, 50] -> [480, 32, 25] -> [480, 16, 13]`.
- `conv_out`: linear `7680 -> 1024`, no bias, input order
  `channel * 16 + freq` (conv2d output permuted `[T, C, F]`).
- Positional embedding: sinusoidal table of length 13, width 1024,
  `max_timescale=10000`:
  `log_inc = log(10000) / 511`,
  `inv[i] = exp(-log_inc * i)` for `i=0..511`,
  `pos[t] = concat(sin(t*inv), cos(t*inv))`; added to the BF16 conv output
  (rounded to BF16).
- Valid positions: for each chunk with `L` valid mel frames (1..100),
  post-CNN length is `((L-1)//2+1 -1)//2+1` iterated three times
  (equivalently `_get_feat_extract_output_lengths(L)` for `L<100`); full
  chunks produce 13 tokens. Total audio tokens:
  `_get_feat_extract_output_lengths(valid_mel_frames)` =
  `((feat-1)//2+1-1)//2+1 + (valid_frames//100)*13` where
  `feat=(valid_frames%100 - 1)//2+1` (with Python floor semantics; for
  `valid_frames%100==0`, the remainder term is 0 and full chunks give 13
  each). Tokens are packed in chunk order, valid positions only.
- Encoder stack: 24 identical layers, pre-norm residual:
  `x = x + attn(LayerNorm(x))`; `x = x + fc2(GELU(fc1(LayerNorm(x))))`.
  LayerNorm has weight and bias, eps `1e-5`, F32 statistics/accumulation,
  BF16 output. `fc1` `1024 -> 4096` + bias, `fc2` `4096 -> 1024` + bias,
  GELU exact.
- Attention: 16 heads, head dim 64, `q/k/v/out_proj` linear with bias,
  scaling `1/sqrt(64) = 0.125`, non-causal, softmax F32, BF16 values.
  Attention is block-diagonal over inference windows of 104 encoder tokens
  (8 s = `13 * (800/100)`), with a final shorter remainder window per
  utterance. No cross-window attention, no positional encoding inside the
  transformer layers beyond the per-chunk sinusoid.
- `ln_post`: LayerNorm 1024 (weight+bias, eps 1e-5).
- Projector: `proj1` linear `1024 -> 1024` + bias, GELU exact, `proj2`
  linear `1024 -> 2048` + bias. Output is the audio embedding sequence
  (one 2048-vector per audio token) inserted into the decoder prompt.

### Projector / prompt / tokenizer

- Chat template (from `chat_template.json`):
  `system` message text (empty if absent) is concatenated into
  `<|im_start|>system\n{system}<|im_end|>\n`;
  user message content is `<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n`;
  generation prompt is `<|im_start|>assistant\n`.
  The single `<|audio_pad|>` placeholder expands to `N_audio` copies of
  token 151676, where `N_audio` is the encoder token count.
- Language forcing: when `language` is provided (canonical full name, e.g.
  `English`, `Chinese`; case-normalized first letter upper/rest lower and
  validated against the 30 supported names), append
  `language <NAME><asr_text>` after the generation prompt (tokens
  `11528 6364 151704` for English, `11528 8453 151704` for Chinese). The
  model then emits only transcription text. Without a forced language the
  model emits `language <NAME><asr_text><transcription>` and the service
  parses the language prefix and strips it from the transcript.
- Prompt text (optional `prompt` field) is placed in the system message.
- Greedy decoding (`temperature=0`; `do_sample=false` in
  `generation_config.json`); EOS tokens `151643` and `151645`; max new
  tokens bounded by the service (256 in the v0 preset). The model's
  `generation_config` lists `eos_token_id=[151643,151645]`,
  `pad_token_id=151643`.
- Tokenizer: Qwen2 BPE; encode with added special tokens recognized as
  special tokens (the chat template text is tokenized as ordinary text
  containing special-token strings, which the tokenizer matches as added
  tokens). Prompt tokenization is byte-for-byte checked against the
  reference token list (`POST /tokenize` oracle in `test/smoke_asr.py`).
  Generated token IDs exclude EOS tokens (`151643`, `151645`) and are decoded
  with special tokens retained (`decode(ids, flags=0, capacity=8192)`); the
  service takes text after the last literal `<asr_text>` marker when present
  and trims ASCII whitespace from both ends. Forced-language prompts emit
  text without a marker, so the full decoded string is trimmed. No
  publisher repetition-cleanup pass is applied in v0; raw model text is
  emitted.

### Decoder (Qwen3-1.7B)

- 28 layers, hidden 2048, 16 query heads / 8 KV heads (GQA, 2 query heads
  per KV head), head dim 128, scaling `1/sqrt(128)`.
- Pre-norm residual: `x = x + attn(RMSNorm(x))`,
  `x = x + mlp(RMSNorm(x))`; final `RMSNorm` before `lm_head`.
- RMSNorm: plain weight (not `1+w`), eps `1e-6`, F32 mean-square/rsqrt,
  normalized value rounded to BF16 then multiplied by BF16 weight.
- Attention: `q_proj` `2048 -> 2048`, `k_proj`/`v_proj` `2048 -> 1024`,
  `o_proj` `2048 -> 2048`, all no bias. `q_norm`/`k_norm` RMSNorm over the
  128-dim head (plain weight, eps `1e-6`). RoPE over the full 128 dims with
  theta `1,000,000`, rotate-half pairing `(i, i+64)` (Neox style), F32
  sin/cos, applied to q and k. Causal attention, softmax F32, BF16 values,
  KV cache per layer in BF16. (The checkpoint config carries mrope fields
  for the Omni-derived thinker, but text-only ASR uses identical position
  IDs on all three axes, which reduces to standard RoPE; verified against
  the reference implementation.)
- MLP: SwiGLU `down_proj(silu(gate_proj(x)) * up_proj(x))`,
  `gate/up` `2048 -> 6144`, `down` `6144 -> 2048`, no bias.
- Embedding and `lm_head` share the same BF16 `[151936, 2048]` matrix
  (`thinker.model.embed_tokens.weight`); logits for token IDs `>= 151705`
  are masked out of argmax because the tokenizer has no such entries.
- Precision: all weights and activations BF16; projections accumulate in
  F32 and round to BF16; RMSNorm/LayerNorm statistics and softmax in F32;
  no quantization in v0 (native BF16 checkpoint precision preserved).
- Max audio length in v0 preset: 30 s (480,000 samples at 16 kHz); longer
  uploads are rejected by the service frame limit. Context capacity 1024
  tokens (prompt + generated) covers 30 s audio (390 audio tokens) plus
  prompt and 256 generated tokens; `prepare_work` caps `max_output` to the
  remaining context budget (`min(256, 1025 - prompt_tokens)`).
- Decoder command-program design: all dynamic request extents (token counts,
  prompt/audio tokens, decode position) are stored in the 64-byte work
  header at offset 0. Command programs only issue fixed-count launches;
  command-specific kernels (`qwen_asr_cmd_*`) read the work header inside
  the kernel. The decoder `lm_head` launch always uses one hidden row
  (`last_hidden` for prefill/decode) because prefill selects the last
  prompt position first. Kernels grid-stride over dynamic task domains with
  a fixed 1024-workgroup launch configuration, which is portable across
  gfx11 and x86 task targets under Loom's exact-dispatch-count rule.

### Optional activity / auxiliary outputs

- Not implemented in v0: the model produces transcripts only; no activity
  probabilities, speaker labels, word timestamps, or diarization are
  invented. The recognition service declares transcript output only.

## Package architecture

- `model.json`: portable card (schema v1) with HF origin for the checkpoint
  and the tokenizer origin above; recognition service version 1; one
  `bf16` variant; presets `default` (GPU) and `cpu` (same programs/weights,
  execution differs by deployment device).
- `program/model/`: portable C++ kernels and command programs:
  - `model.h` / `model_math.h`: geometry, workspace/stream layouts, work
    header offsets, portable grid helpers, BF16/GELU/SiLU helpers.
  - `audio.cxx`: log-mel front end, conv/downsample, encoder layers,
    projector, plus `qwen_asr_cmd_*` work-header-reading encoder kernels.
  - `decoder.cxx`: embedding, RMSNorm, linear projections, RoPE, causal
    attention with KV cache, SwiGLU, lm_head argmax, plus command-specific
    decoder kernels that read work-header extents/positions.
  - `commands.cxx`: `encode`, `prefill`, `decode`, `finalize` command
    programs (unrolled over 24 encoder / 28 decoder layers at planning
    time); no dynamic scalar reads occur in command schedules.
  - `weights.loom`: identity `prepare_weight` policy (canonical checkpoint
    tensors load directly).
- `program/service/recognition/`: `prepare.cxx` (cold preparation, four
  stages, parameter binding, sample/event/stream geometry) and `control.cxx`
  (recognition ABI 1 host control: request validation, prompt template and
  language canonicalization, PCM accumulation, work packing, batch plan,
  completion, token decoding and transcript events).
- `test/`: `loom/` check.case kernel tests and production-shape kernel
  benchmarks (`bench_kernels.loom`), `run_loom_unit.py` dual-target runner,
  `run_loom_bench.py` isolated benchmark runner, `smoke_asr.py`,
  `asr_boundary.py`, `bench_asr.py`, and `bench_cases.json`.
- No weights or tokenizer files are committed; the card points at origins
  and the local serving copy lives in the git-ignored `checkpoints/` /
  `asset/` paths.

## Validation record

### 2026-12-24, audio front end + AuT encoder + projector kernels (in progress)

- Front end (`qwen_asr_mel_tables`, `qwen_asr_posemb`, `qwen_asr_fbank_*`)
  checked against Hugging Face `Qwen3ASRFeatureExtractor` on synthetic 1.0 s
  and 1.5 s (partial chunk) waveforms: 2 cases pass on `amdgpu://1`
  (`amdgpu:gfx11-generic`) and `--device=task` (`x86:avx2`) with
  atol/rtol 0.002 on the normalized F32 log-mel.
- Template bodies (`conv2d`, BF16 linear with bias/GELU/residual/posemb
  epilogues, LayerNorm) and windowed encoder attention (104-token windows,
  including a 105-token two-window boundary) checked against PyTorch BF16/F32
  references: 6 cases pass on both targets.
- Production-shape reference checks with actual checkpoint tensors (scratch
  fixtures, not committed): conv1/conv2/conv3 chain, conv3 packing,
  conv_out + sinusoidal positions, encoder layer 0 (all 24 layers share the
  same kernels with different parameter keys), ln_post, and projector pass on
  both `amdgpu://1` and `--device=task` within BF16 tolerance (conv1 max diff
  1.5e-5; conv3 one-ulp differences; layer0/projector within 0.05).
- Compile: all 23 audio kernels compile for `amdgpu:gfx11-generic` and
  `x86:avx2` with 0 warnings / 0 errors (summary compile reports verified).
- Access sanitizer: `encoder_kernels_test.loom` passes with
  `--sanitizer=access` on `amdgpu://1`; the task HAL backend currently
  rejects sanitizer feature flags 0x3 (recorded limitation, not a kernel
  failure). `x86:scalar` currently fails scalar float legalization
  (`LOWERING/034` missing target math policy) and is recorded as the scalar
  baseline compiler gap; `x86:avx2` is the CPU target validated here.
- Kernel-level isolated benchmarks: recorded in the bead 2/4 notes once the
  full model is wired (see below).

## Remaining limits

- v0 is cold full-context decode at utterance commit; no half-streaming
  cached encoder/KV path yet (source keeps encoder output and decoder KV in
  stream state so it can be added later).
- No word timestamps, forced alignment, diarization, or activity output.
- Max recording length 30 s in the initial preset; longer audio must be
  segmented by the caller (the publisher chunks at 1200 s with energy-based
  boundaries; not implemented in v0).
- CPU target is correctness/reference and reported RTF only; TTFS budget is
  a W7900 target.
