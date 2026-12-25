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

### 2026-12-25, model commit 76865c2 + docs update (full model + recognition service)

Environment: AMD Radeon PRO W7900 GPU 1 (`amdgpu://1`,
`amdgpu:gfx11-generic`, power cap 204 W active), AMD Ryzen Threadripper 3970X
(64 threads, x86-64 AVX2), Loom tip-of-tree from `stellarmuppet/hrx-system`
`main` @ `ad1e21cf40` (`/home/stella/workspace/venvs/hrx-serve/bin`).
Model code commit `76865c2` (audio commit `ad90a09`); checkpoint revision
`7278e1e70fe206f11671096ffdd38061171dd6e5`. Offline reference oracle:
transformers 5.27.1 checkpoint loader in `scratch/ref/` with local fixtures
`scratch/audio/{asr_zh,asr_en,bench_short_2s,bench_med_8s,bench_long_20s}.wav`
(git-ignored, not committed).

#### Static / compile

- 73 kernel roots (`audio.cxx`, `decoder.cxx`, command-specific
  `qwen_asr_cmd_*` kernels) compiled for `amdgpu:gfx11-generic`
  (`amdgpu-hsaco`) and `x86:avx2` with **0 errors / 0 warnings** (summary
  compile reports under `scratch/compile_reports_final/`).
- 6 VM control roots (`recognition_prepare_v1`,
  `recognition_prepare_request_v1`, `recognition_prepare_work_v1`,
  `recognition_prepare_batch_v1`, `recognition_generate_v1`,
  `recognition_complete_v1`) compiled for `vm:core` with status `OK`.
- `x86:scalar` remains blocked by the known compiler gap (`LOWERING/034`
  missing target math policy for `x86.scalar.core` when legalizing
  `scalar.addf`); `x86:avx2` is the validated CPU target.
- Model card imports cleanly and registers with 4 command programs;
  `/v1/models` reports `kind: recognition`, version 1 endpoint
  `/v1/audio/transcriptions`, `tokenize: true`. Registration compilation is
  ~0.7 s on both targets.

#### Kernel unit suite

- `test/run_loom_unit.py --loom-bin-dir=/home/stella/workspace/venvs/hrx-serve/bin --device=task`
  and `--device=amdgpu://1`: `frontend_test.loom` 2 cases (1.0 s and 1.5 s/
  partial-chunk log-mel vs Hugging Face extractor, atol/rtol 0.002) and
  `encoder_kernels_test.loom` 6 cases (conv2d, BF16 linear epilogues,
  layernorm, 104-token windowed attention including a two-window boundary)
  both pass on both targets (8 cases total).
- `--sanitizer=access` passes both suites on `amdgpu://1`; the task HAL
  backend rejects sanitizer feature flags `0x3` (recorded backend limitation,
  not a kernel failure).
- Additional front-end check on the 15.05 s English fixture: computed
  log-mel vs Hugging Face features max abs error `1.10e-4`, mean `4.16e-7`
  on `1600x128` valid+padded frames.

#### Isolated kernel benchmarks (idle GPU)

Command: `python3 test/run_loom_bench.py --loom-bin-dir=/home/stella/workspace/venvs/hrx-serve/bin --device=amdgpu://1 --measure=dispatch_complete --batch-size=32 --max-batches=50 --output=scratch/bench_kernels.json` (8 checks, all correctness passed/states ok; `scratch/bench_kernels.json`):

| kernel | shape/workload | p50 µs | p90 µs | VGPR | SGPR | occupancy | code B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_asr_fbank_power` | 3000 frames, 480k samples/30 s | 2480.5 | 2490.8 | 11 | 29 | 100% | 796 |
| `qwen_asr_enc_layernorm` | 390 tokens, 1024 | 15.2 | 15.9 | 10 | 16 | 100% | 820 |
| `qwen_asr_enc_fc1` | 390 tokens, 1024->4096 GELU | 1800.7 | 1803.4 | 25 | 36 | 100% | 4388 |
| `qwen_asr_enc_attn_weights` | 390 tokens, 16 heads, 104 window | 246.3 | 256.3 | 11 | 22 | 100% | 1084 |
| `qwen_asr_dec_rmsnorm` | 408 tokens, 2048 | 23.2 | 24.3 | 10 | 14 | 100% | 616 |
| `qwen_asr_dec_q` | 408 tokens, 2048->2048 | 1598.4 | 1599.7 | 27 | 34 | 100% | 2012 |
| `qwen_asr_dec_gate` | 408 tokens, 2048->6144 | 4914.5 | 5068.7 | 27 | 36 | 100% | 2096 |
| `qwen_asr_dec_down` | 408 tokens, 6144->2048 residual | 5259.7 | 5728.5 | 27 | 36 | 100% | 2944 |

Compile reports show 0 spills/materialized reloads for these kernels; all use
the fixed 1024-workgroup portable launch configuration.

#### Full model test server — GPU and CPU

- GPU: `loom-serve --device=amdgpu://1 --pool_backing=elastic
  --memory_bytes=8gib --workers=8 --model=model.json --preset=default
  --listen=127.0.0.1:18080`; `/v1/status` ready/idle; parameters
  reserved `4,076,109,824` B (3.80 GiB), pool peak committed
  `4,478,763,008` B (4.17 GiB), workspace committed `278,802,432` B
  (266 MiB), limit 8 GiB.
- CPU: `loom-serve --device=task --pool_backing=fixed --workers=8
  --model=model.json --preset=cpu --listen=127.0.0.1:18082`; fixed pool
  backed (~4.08 GB weights + workspace as above); registration ~0.7 s.
- `test/smoke_asr.py`: passes on both targets — model metadata, byte-exact
  prompt tokenizer oracle for no-language/English/Chinese base prompts via
  `POST /tokenize` (16 tokens for no-language, 19 each for English/Chinese), Chinese JSON and
  text responses (`甚至出现交易几乎停滞的情况。`, exact on both targets,
  automatic language stripping), English transcription (WER 0.0556 vs the
  F32 reference string; stable key phrases verified), 1 s silence -> empty
  transcript HTTP 200, unsupported language -> HTTP 400 with model still
  ready.
- `test/asr_boundary.py`: passes on both targets — empty WAV (0 frames) ->
  200 empty, 1 s silence -> 200 empty, maximum 480,000 frames (30 s) -> 200
  with `input_frames=480000`, 480,001 frames -> HTTP 400 `OUT_OF_RANGE` and
  model remains ready, client disconnect mid-transcription followed by
  healthy transcript on next request.
- Note for future tests: prefill `lm_head` must run on one hidden row
  (`last_hidden`); running it over the full prompt row extent caused an
  out-of-bounds write and a GPU page fault at long prompts. Fixed in
  `qwen_asr_cmd_dec_lm_head` and covered by the 30 s boundary case.

#### Quality and latency (`test/bench_asr.py`, concurrency 1)

GPU W7900 (`--warm-repeats 5`; cold = first request after fresh model,
warm = 5 repeats; client wall from request start to response; server
`service_ms` within ~0.1-0.5% of client wall). Reference transcript is the
F32 Hugging Face run on the same PCM; WER uses word tokens for English and
character tokens for CJK:

| case | audio | cold ms | warm TTFS p50 / p95 ms | RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_2s (zh) | 2.0 s | 524.5 | 214.9 / 216.1 | 0.107 | 0.0000 |
| med_8s (en) | 8.0 s | 1078.5 | 1071.8 / 1076.2 | 0.134 | 0.0500 |
| long_20s (mixed) | 20.0 s | 2439.0 | 2455.8 / 2472.9 | 0.123 | 0.0278 |

Weighted WER `0.0323`; all three warm distributions have `min=max` within
~1-1.5% (5 repeats each). Short-utterance TTFS meets the 250 ms target; the
8 s and 20 s buckets exceed 500 ms because v0 decodes full context at commit
with one token per stage (cold TTFS includes the full encode+prefill+decode
chain). Moonshine bring-up baseline was not re-measured in this run.

CPU task device (`--warm-repeats 1`; same manifest and references):

| case | audio | cold ms | warm TTFS p50 ms | RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_2s (zh) | 2.0 s | 10057.2 | 9395.8 | 4.698 | 0.0000 |
| med_8s (en) | 8.0 s | 40043.9 | 40261.6 | 5.033 | 0.0500 |
| long_20s (mixed) | 20.0 s | 84064.1 | 84420.0 | 4.221 | 0.0278 |

GPU/CPU WER is identical per case (`0.0323` weighted). The English/mixed
differences from the F32 reference are BF16 near-tie punctuation/filler
tokens (e.g. `Uh huh`/`Mhm`/`Hmm`, `, but`/`. But`); in a BF16 PyTorch
reference run the first-token logits were exactly tied at 35.5/35.5 between
two filler token IDs, confirming expected sensitivity rather than a kernel
logic error. Full zh transcripts match exactly.

#### Known limitations/caveats

- CPU `--sanitizer=access` and `x86:scalar` target baseline are blocked by
  compiler/backend limitations above (documented, not worked around).
- Local direct serving used git-ignored symlinks for weights/tokenizer next
  to `model.json`. An offline `loom-fetch model.json --preset=default
  --offline --no-lock --origin=checkpoint=<local snapshot> --origin=tokenizer=<local -hf snapshot> --output=scratch/fetched`
  materialized a standalone card (12 files) and that copied card passed
  `test/smoke_asr.py` on GPU; network-fetch and lockfile publication were not
  exercised.
- v0 is full-context cold decode; no half-streaming cache, no activity,
  timestamps, or diarization yet. Offline reference fixture generation is
  CPU-only and not part of the package runtime.

## Handoff checklist (wave 1 complete)

- Model repo: `https://github.com/stellarmuppet/qwen3-asr-loom` (`main`
  commits `76865c2`, `db947e2`, `91f867a`; local commits validated before
  handoff; workspace GitHub proxy policy is read-only, so a human must push
  when ready).
- Checkpoint: `Qwen/Qwen3-ASR-1.7B` rev
  `7278e1e70fe206f11671096ffdd38061171dd6e5`, archived read-only at
  `/archive/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/`;
  tokenizer from `Qwen/Qwen3-ASR-1.7B-hf` rev
  `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` (`tokenizer.json`).
  Workspace provenance: `docs/setup.md` repo table + archived checkpoint
  section; `workspace.toml` lists the package at `sources/qwen3-asr-loom`.
- Serve commands (dev host tools:
  `/home/stella/workspace/venvs/hrx-serve/bin/loom-serve`):

  ```sh
  # GPU 1
  loom-serve --device=amdgpu://1 --pool_backing=elastic --memory_bytes=8gib \
    --workers=8 --model=model.json --preset=default --listen=127.0.0.1:18080
  # CPU
  loom-serve --device=task --pool_backing=fixed --workers=8 \
    --model=model.json --preset=cpu --listen=127.0.0.1:18082
  ```

  For direct local card loading link the two safetensors shards and
  `tokenizer.json` next to `model.json` (git-ignored); or materialize a
  standalone card with `loom-fetch model.json --preset=default` (see README).
- API: `POST /v1/audio/transcriptions` multipart fields `model`
  (`Qwen/Qwen3-ASR-1.7B`), `file` (WAV/FLAC/MP3 or raw
  `audio/pcm;rate=16000;channels=1` with `format=f32le|s16le`), optional
  `language` (30 names/codes), optional `prompt` <=1024 bytes,
  `response_format=json|text`. 30 s / 480,000 frame limit; 1 resident request,
  `pending_requests=4`. `/v1/models` reports recognition version 1 and
  tokenize support.
- Bench command: `python3 test/bench_asr.py --url <url> --manifest
  test/bench_cases.json --warm-repeats 5 --json-out <file>` on fixtures
  `scratch/audio/bench_{short_2s,med_8s,long_20s}.wav`; GPU WER 0.0323
  weighted, TTFS p50 215/1072/2456 ms for 2/8/20 s; CPU RTF 4.2-5.0x.
- Recommended wave-2 follow-ups: half-streaming/cached encoder+KV decode,
  chunked long-audio segmentation beyond 30 s, ForcedAligner word timestamps,
  0.6B/Confucius4-R2T2 family ports, activity/TTFS budget work for >2 s
  utterances, and a CPU optimization pass if CPU latency becomes a
  deployment target.

### 2026-12-25, Vulkan/RADV portability trial (experimental)

- No source changes were required to run the package through Vulkan/RADV
  (`AMD Radeon Pro W7900 (RADV NAVI31)`, Mesa 26.3.2, Vulkan 1.4.363,
  `vulkan://GPU-000000004c0000000000000000000000`) on GPU 1.
  `loom-serve --device=vulkan://... --pool_backing=fixed|elastic --model=model.json --preset=default`
  registers 4 commands / 42 command-used kernels with 0 errors/warnings.
  Smoke and boundary suites pass unchanged on Vulkan (exact zh transcript,
  en WER 0.0556, tokenizer byte oracle, 480000-frame max, over-limit 400,
  disconnect recovery).
- Serving benchmark (`test/bench_asr.py`, warm repeats 5, fixed backing;
  scratch/bench_vulkan.json): warm TTFS p50 228.2 / 1116.3 / 2501.3 ms for
  2 / 8 / 20 s buckets (+6.2% / +4.1% / +1.8% vs native AMDGPU 214.9 /
  1071.8 / 2455.8 ms), WER identical (weighted 0.0323). Fixed pool committed
  4,341,944,656 B storage + 146,800,640 B workspace on Vulkan; elastic also
  worked.
- Isolated `dispatch_complete` (`scratch/bench_kernels_vulkan.json`, target
  `spirv:vulkan1.3+bda+subgroup32+reductions+hal`, same shapes as native):
  `fbank_power` 1957.0 µs p50 (-21% vs native), `enc_layernorm` 48.7 µs,
  `enc_fc1` 2917.8 µs, `enc_attn_weights` 328.1 µs, `dec_rmsnorm` 68.8 µs,
  `dec_q` 2338.9 µs, `dec_gate` 6928.5 µs, `dec_down` 6832.9 µs (linear/
  norm/attention 30–62% slower than native AMDGPU); all correctness passed.
- Offline generic `spirv:vulkan1.3+bda` lacks `workgroup.reduce` and
  `workgroup.size` contracts; the device-selected Vulkan profile works
  automatically. For offline `loom-benchmark`/`loom-compile`, append
  `+subgroup32+reductions+hal` (or let the device select the profile).

### 2026-12-25, optimization pass (sw-gra.11, code commit 52d2475)

Scope, driven by the third-party review of `44356f3`: replace the scalar
FP32-per-row BF16 projections with native matrix-core kernels while keeping
portable fallbacks, remove repeated weight reads in prefill, optimize encoder
convolution and single-token decode, and cut attention/norm/argmax overhead.
All host/device caps were unchanged (GPU 1 `amdgpu://1`, 204 W board cap).
GPU runs used the workspace `gpu-lock` (`owner=lead`, `bead=sw-gra.11`,
clean preflight, 0 s wait) with the whole server lifecycle wrapped; CPU-only
runs did not take the lock, per `docs/gpu-lock.md`.

Changes:
- **Wave32 BF16 WMMA linear family** (`qwen_asr.linear` in `audio.cxx`):
  `v_wmma_f32_16x16x16_bf16` tiled projection with 64-token (4x16) token tiles
  for prefill (`<= 32` tokens uses one 16-token tile), dynamic bias/GELU/
  residual/position epilogues through a 1 KiB workgroup result stage, portable
  scalar fallback provider for CPU/Vulkan, and `wmma_ok` shape gating so
  non-16-multiple test shapes stay on the fallback. Provider is selected only
  on the validated `amdgpu:gfx11-generic` target; compile report VGPR 72,
  occupancy 75%, 0 spills.
- **Single-token GEMV path**: vectorized `BFloat8`/`Float8` dot (lane-step
  loop portable across subgroup widths) for `tokens == 1` and columns
  divisible by 256; used by decode projections and `lm_head`; scalar path for
  other target/shape cases.
- **Conv2/conv3 decomposition**: `conv2_im2col` / `conv3_im2col` gather to
  BF16 patches, then reused WMMA projection with bias+GELU; internal conv2/
  conv3 layout is pixel-major `[pixels, 480]` and `conv3_pack` now reads that
  layout. Encode workspace grows by the 207 MiB max im2col buffer (reused for
  conv3).
- **Vectorized LayerNorm/RMSNorm**: `BFloat8` loads/stores with lane-strided
  chunks; small-dimension (`DimN % 256 != 0`) test shapes keep the scalar
  body. Encoder LayerNorm and decoder RMSNorm mean-square/mean remain F32.
- **Two-stage argmax**: 1024-workgroup partial max/index reduction into a
  small scratch buffer followed by a 1-workgroup final reduction (6.4 us +
  2.3 us vs ~715 us).
- **Flash decode attention** (`qwen_asr_dec_decode_attn_stage1/2`, AMDGPU
  target only): 64-key blocks (up to 16 blocks/context) compute block-local
  QK/softmax/PV partials in a 256-byte workgroup score stage; stage 2 merges
  block partials with the standard max-rescale formula and writes BF16 output.
  CPU/Vulkan select the fallback providers that run the legacy decode
  attention bodies. Prefill attention also uses `BFloat4` dot/`Float4` value
  paths with branch-free unroll on wave32; generic paths remain for other
  subgroup widths.
- Tests: added `test_linear_tile_*` (tokens 1/20/70, plain/GELU/residual) and
  `test_layernorm_wide` (1024) kernels/fixtures; unit suite is now 8 cases
  per target.

Validation (all on the dev host, 204 W cap, `hrx-system` @ `ad1e21cf40`):
- GPU kernel unit suite under `gpu-lock` functional: `frontend_test.loom` 2
  cases + `encoder_kernels_test.loom` 8 cases pass on `amdgpu://1`; same 8
  cases pass on `x86:avx2` (`--device=task`).
- Final GPU server benchmark under `gpu-lock` benchmark (fresh server,
  `--device=amdgpu://1 --pool_backing=elastic --memory_bytes=8gib
  --workers=8 --model=model.json --preset=default`; registration ready with
  0 errors/0 warnings, 4 commands / 47 command-used kernels / 61 entries
  incl. 14 reused, ~0.92 s):
  smoke (all checks, English WER 0.0556) and boundary (empty, 1 s silence,
  30 s max, over-limit 400, disconnect recovery) pass. `bench_asr.py
  --warm-repeats 5`:

  | case | cold ms | warm TTFS p50 / p95 ms | RTF p50 | WER | baseline 44356f3 p50 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | short_2s (zh) | 52.9 | 49.4 / 49.9 | 0.025 | 0.0000 | 214.9 ms |
  | med_8s (en) | 233.1 | 232.2 / 233.8 | 0.029 | 0.0500 | 1071.8 ms |
  | long_20s (mixed) | 425.6 | 423.6 / 424.3 | 0.021 | 0.0278 | 2455.8 ms |

  Weighted WER 0.0323 (unchanged); warm transcripts are identical to the
  pre-optimization baseline. Pool parameters `4,076,109,824` B; peak pool
  commitment `4,747,198,464` B (4.42 GiB); workspace commitment
  `488,239,104` B (466 MiB). All three buckets now meet the ≤250 ms p50 /
  ≤500 ms p95 TTFS target. Speedups vs `44356f3`: 4.35x / 4.62x / 5.80x.
  Evidence: `scratch/opt/final_gpu_bench.json`,
  `scratch/opt/final_gpu_status.json`, `scratch/opt/final_gpu_run.log`.
- Final CPU server (`--device=task --pool_backing=fixed --preset=cpu`,
  outside GPU lock): smoke and boundary pass; `bench_asr.py --warm-repeats 1`:
  cold/warm p50 `4754.3 / 4740.4` ms (RTF 2.370), `15188.1 / 15215.5` ms
  (RTF 1.902), `34913.9 / 34437.8` ms (RTF 1.722); weighted WER 0.0323
  (same transcripts). CPU is about 2–2.6x faster than `44356f3`
  (RTF 4.2–5.0 -> 1.7–2.4). Evidence: `scratch/opt/final_cpu_bench.json`.
- Final Vulkan/RADV smoke + benchmark under `gpu-lock` benchmark (fixed
  backing, ready 0 errors/0 warnings, 47 kernels/4 commands): smoke passes;
  warm p50 `152.2 / 648.8 / 1481.4` ms, p95 `161.1 / 675.4 / 1539.5` ms,
  weighted WER 0.0323; fixed pool reserved/committed `4,899,787,344` B,
  workspace `704,643,072` B. This is 33–42% faster than the
  pre-optimization Vulkan numbers (`228.2 / 1116.3 / 2501.3` ms) but
  2.8–3.5x slower than optimized native AMDGPU because WMMA prefill/conv and
  flash-decode providers are AMDGPU-targeted. Evidence:
  `scratch/opt/final_vulkan_bench.json`,
  `scratch/opt/final_vulkan_status.json`.
- Isolated kernel benchmark under `gpu-lock` benchmark
  (`scratch/opt/final_gpu_kernels.json`, all correctness passed, 0 spills;
  pre-optimization p50 in parentheses): `enc_fc1_390` 164.8 us (1800.7),
  `dec_q_408` 192.4 us (1598.4), `dec_gate_408` 400.3 us (4914.5),
  `dec_down_408` 526.4 us (5259.7), `enc_layernorm_390` 4.5 us (15.2),
  `dec_rmsnorm_408` 6.1 us (23.2), `conv2_8s` 954.9 us (86398.1),
  `conv3_8s` 252.2 us (41302.2), `dec_q_1` 6.5 us (44.5), `dec_gate_1`
  14.3 us (114.7), `dec_down_1` 15.1 us (101.8), `dec_lm_head_1` 871.9 us
  (3339.8). Full final table is in `README.md`.
- Profiling during the pass (IRE HAL dispatch-event capture) confirmed the
  dominant initial costs were conv2+conv3 (~125 ms of 8 s cold chain),
  decoder prefill scalar projections (~200 ms) and per-token decode
  attention/linear (~25 ms/token); after the pass the decode linear/lm_head
  path is HBM-bandwidth-limited (~650–720 GB/s measured on the
  622 MB lm_head).

Remaining optimization opportunities (not required for the latency target):
LDS-staged/larger-tile or split-K WMMA prefill (72 VGPR / 75% occupancy limits
low-token-count wave count), fusing RMSNorm/RoPE/SwiGLU or adjacent projections
to cut per-layer launches, applying the block-partial scheme to prefill and
encoder attention, spinning conv1/fbank further, and optionally enabling a
Vulkan cooperative-matrix provider where the device profile exposes it.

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
- GPU BF16 near-tie tokens can vary from a float32 reference; WER numbers
  above quantify that difference.
