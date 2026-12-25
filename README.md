# Qwen3-ASR-1.7B in Loom

A source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
model package for [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
ported to run locally on an AMD Radeon PRO W7900 (`amdgpu://1`) and on x86-64
CPU (`--device=task`) without a PyTorch/ROCm serving stack in the middle.

The package implements the Qwen3-ASR architecture end to end in Loom:

- 16 kHz mono log-mel front end (128 bins, 400-point STFT, 10 ms hop);
- 300M-parameter AuT audio encoder: three stride-2 conv2d layers, 24
  transformer layers with 8 s (104-token) block-diagonal attention windows,
  sinusoidal per-chunk positions, and a 1024 -> 1024 -> 2048 projector;
- Qwen3-1.7B decoder: 28 layers, GQA (16 query / 8 KV heads, head dim 128),
  RMSNorm, full-head RoPE (theta 1e6), SwiGLU, tied BF16 embedding/lm_head;
- recognition service ABI 1 (`kind: "recognition"`, version 1): continuing
  normalized F32 PCM input with explicit EOF, bounded input credit, typed
  transcript events, and full-context cold decode at utterance commit.

No checkpoint or tokenizer files are committed here. The portable card in
[`model.json`](model.json) points at the original Hugging Face snapshot and
the publisher's tokenizer asset by origin descriptors;
[`loom-fetch`](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/)
(or `loom-serve` on first load) materializes a relocatable local card with
the weights next to it. For direct local serving, place the two safetensors
shards and `tokenizer.json` next to `model.json` as git-ignored symlinks or
copies.

## Layout

```text
model.json                       portable model card
program/model/                   model kernels and command programs (C++)
program/model/weights.loom       identity weight-preparation policy
program/service/recognition/     recognition ABI 1 prepare/control programs
motif/                           shared target-neutral helpers
docs/porting-notes.md            numerical contract, kernel design, validation
test/                            kernel unit checks, smoke/boundary/bench scripts
tools/                           checkpoint/tokenizer verification helpers
```

## Requirements

- A tip-of-tree **hrx-loom** build with the C++ frontend facades from
  [`stellarmuppet/hrx-system`](https://github.com/stellarmuppet/hrx-system)
  `main` @ `ad1e21cf40` (upstream draft PR #4256 / issue #4255). On the
  workspace dev host the staged tools live in
  `/home/stella/workspace/venvs/hrx-serve/bin`; pass
  `--loom-bin-dir=/home/stella/workspace/venvs/hrx-serve/bin` to the test
  runners or put that directory first on `PATH`. The older packaged 0.3.0
  SDK in the workspace `.venv` predates C++ facade features used here.
- A verified checkpoint copy of `Qwen/Qwen3-ASR-1.7B` at revision
  `7278e1e70fe206f11671096ffdd38061171dd6e5` (archived read-only at
  `/archive/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/`
  on the dev host, with a local copy under git-ignored `checkpoints/`),
  plus `tokenizer.json` from `Qwen/Qwen3-ASR-1.7B-hf` at revision
  `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` (sha256
  `fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05`).
  `tools/verify_checkpoint.py` checks the local copies.
- A Loom-supported compute device: AMD Radeon PRO W7900 (`amdgpu://1` on the
  dev host, target `amdgpu:gfx11-generic`) or x86-64 CPU (`--device=task`,
  target `x86:avx2`; `x86:scalar` is currently blocked by a compiler math
  policy gap).

Local direct-serve setup on the dev host (paths are git-ignored):

```sh
ln -sfn /home/stella/media-hub-ws/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00001-of-00002.safetensors model-00001-of-00002.safetensors
ln -sfn /home/stella/media-hub-ws/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00002-of-00002.safetensors model-00002-of-00002.safetensors
ln -sfn ~/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-hf/snapshots/bcd2b5b7f32b480ab5790554cfa8347f246a14f3/tokenizer.json tokenizer.json
```

## Serving

```sh
# GPU (W7900, GPU 1): ~4.4 GiB peak in the pool (3.80 GiB parameters + ~0.47 GiB workspace)
/my/venv/bin/loom-serve --device=amdgpu://1 --pool_backing=elastic \
  --memory_bytes=8gib --model=model.json --preset=default \
  --listen=127.0.0.1:18080

# CPU: fixed backing, ~4.4 GiB weights + workspace
/my/venv/bin/loom-serve --device=task --pool_backing=fixed \
  --model=model.json --preset=cpu --listen=127.0.0.1:18081
```

On the dev host use
`/home/stella/workspace/venvs/hrx-serve/bin/loom-serve`. Registration compiles
the 4 command stages / 47 command-used kernels (61 compiled entries including
14 reused kernels, 0 errors/warnings) and is ready in ~0.9 s; the first
request activates the 4.08 GB parameter set (streaming from local NVMe is
fast; from the `/archive` SSD it is disk-bound). Check `/v1/status` for
`registration: ready` and `parameters.primary.phase: ready`.

A Vulkan backend is also buildable from the same Loom sources with no model
changes (validated on RADV/Mesa, `vulkan://GPU-000000004c0000000000000000000000`
= GPU 1):

```sh
/my/venv/bin/loom-serve --device=vulkan://GPU-000000004c0000000000000000000000 \
  --pool_backing=fixed --model=model.json --preset=default \
  --listen=127.0.0.1:18083
```

Both fixed and elastic backing worked in the pre-optimization trial; the
optimization-pass benchmark above uses fixed backing, which eagerly commits
the weights during load.

Transcribe a recording:

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/transcriptions \
  -F model=Qwen/Qwen3-ASR-1.7B \
  -F 'file=@recording.wav;type=audio/wav' \
  -F language=English \
  -F response_format=json
```

`language` (optional) accepts one of the 30 supported language names or
codes (for example `English`/`en`, `Chinese`/`zh`); without it the model
emits its `language <Name><asr_text>` prefix and the service strips it.
`prompt` (optional, <=1024 bytes) goes into the system message. `temperature`
is greedy-only (0); non-transcript outputs are rejected. Raw uploads may be
WAV/FLAC/MP3 (when codecs are enabled) or `audio/pcm;rate=16000;channels=1`
with `format=f32le|s16le`. Maximum duration is 30 s (480,000 frames); longer
uploads return HTTP 400 and leave the model ready.

## Tests

On the dev host run with tip tools:

```sh
BIN=/home/stella/workspace/venvs/hrx-serve/bin
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=amdgpu://1
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=task
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=amdgpu://1 --sanitizer=access
python3 test/run_loom_bench.py --loom-bin-dir=$BIN --device=amdgpu://1 --measure=dispatch_complete --batch-size=32 --max-batches=50
```

Live-server checks are stdlib-only and take `--url`. Speech fixtures are
documented local files under the workspace scratch directory (git-ignored):

- `scratch/audio/asr_zh.wav` — 4.2 s Chinese utterance, expected
  `甚至出现交易几乎停滞的情况。`
- `scratch/audio/asr_en.wav` — 15 s 48 kHz English utterance (reference text
  in `test/smoke_asr.py`)
- `scratch/audio/bench_{short_2s,med_8s,long_20s}.wav` — 2 s Chinese,
  8 s English, and 20 s mixed clips used by `test/bench_cases.json`; their
  reference transcripts come from the Hugging Face feature extractor/model
  on the same audio.

```sh
python3 test/smoke_asr.py --url http://127.0.0.1:18080
python3 test/asr_boundary.py --url http://127.0.0.1:18080
python3 test/bench_asr.py --url http://127.0.0.1:18080 \
  --manifest test/bench_cases.json --warm-repeats 5 --json-out bench_gpu.json
```

Pass `--zh-wav`, `--en-wav`, or `--manifest` to point at other local audio.
The benchmark reports WER, client-observed TTFS/TTFS RTF per bucket, cold/warm
latency, and server timings. Run isolated kernel benchmarks only while no GPU
server is resident.

## Benchmarks

These are informal client-side sanity numbers from the development workstation
**as-is** — the headless compute AMD Radeon Pro W7900 (`amdgpu://1`) running
under a self-imposed **204 W board power cap** (intentional, for stability
under sustained load). They are not a claim about what an uncapped card or a
different host can do. Client wall time and the server's own `service_ms` were
within ~0.1–0.5% on these runs.

### Test workstation

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads, single socket)
- **Motherboard:** Gigabyte TRX40 AORUS MASTER (BIOS F7, 2022-09-07)
- **RAM:** 128 GiB DDR4 (8 × 16 GiB dual-rank DIMMs, 2133 MT/s)
- **GPUs:** 2 × AMD Radeon Pro W7900, 48 GB GDDR6 each; `0000:4c:00.0`
  (`amdgpu://1`) is the headless compute card, `0000:23:00.0` is the display
  card
- **OS:** Fedora Linux 45 (KDE Plasma), kernel `7.3.9-300.fc45.x86_64`
- **GPU runtime config:** 204 W board-power cap per card, runtime PM disabled;
  checkpoint served from the verified local NVMe copy (not `/archive`)
- **Toolchain:** `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`, staged
  tools in `/home/stella/workspace/venvs/hrx-serve/bin`; model code commit
  `52d2475` (pre-optimization baseline `44356f3`); BF16 native
  weights/activations (no quantization)

### Serving latency and WER

Measured with `test/bench_asr.py --manifest test/bench_cases.json
--warm-repeats 5` (GPU) / `--warm-repeats 1` (CPU) at concurrency 1. `cold` is
the first request on a fresh model (includes weight activation); `warm` is the
request after warmup, measured over 5 repeats on GPU. TTFS is client wall time
from request start to final response for a finite upload; RTF = wall time /
audio duration. WER compares against the float32 Hugging Face reference
transcripts on the same PCM (English word tokens, CJK character tokens). The
fixtures are local, git-ignored clips made from the two speech fixtures:
`short_2s` (2.0 s Chinese), `med_8s` (8.0 s English), `long_20s` (20.0 s mixed
English + Chinese). The WER set is deliberately small and is a sanity check,
not a broad corpus evaluation.

| Case | Audio | GPU cold TTFS | GPU warm TTFS p50 / p95 | GPU RTF p50 | CPU warm TTFS | CPU RTF p50 | WER (both targets) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_2s` (zh) | 2.0 s | 52.9 ms | 49.4 / 49.9 ms | 0.025 | 4740.4 ms | 2.370 | 0.0000 |
| `med_8s` (en) | 8.0 s | 233.1 ms | 232.2 / 233.8 ms | 0.029 | 15215.5 ms | 1.902 | 0.0500 |
| `long_20s` (mixed) | 20.0 s | 425.6 ms | 423.6 / 424.3 ms | 0.021 | 34437.8 ms | 1.722 | 0.0278 |

Weighted WER across the three cases is **0.0323** on both GPU and CPU; the
warm transcripts are unchanged from the pre-optimization baseline. All three
buckets meet the W7900 ≤ 250 ms p50 TTFS / ≤ 500 ms p95 target under the 204 W
cap (20 s p95 is 424.3 ms); v0 still performs cold full-context decode at
utterance commit. The Moonshine bring-up baseline was not re-measured.

GPU serving ran with
`loom-serve --device=amdgpu://1 --pool_backing=elastic --memory_bytes=8gib
--workers=8 --model=model.json --preset=default`; parameter reservation is
`4,076,109,824` B (3.80 GiB), peak pool commitment is `4,747,198,464` B
(4.42 GiB), workspace commitment is `488,239,104` B (466 MiB; includes the
`conv2`/`conv3` im2col patch buffer), and registration/JIT is ~0.9 s from a
warm page cache. CPU serving ran with
`loom-serve --device=task --pool_backing=fixed --workers=8 --model=model.json
--preset=cpu`; it is correctness/reference-oriented and now ~1.7–2.4×
real-time on this host.

The principal changes in the optimization pass are a wave32 BF16 `v_wmma`
16x16x16 matrix-core path for prefill projections and conv2/conv3 GEMMs
(im2col + tiled projection) with a portable scalar fallback, a vectorized
single-token GEMV path for decode linear projections and `lm_head`, vectorized
LayerNorm/RMSNorm, a two-stage parallel vocabulary argmax, and block-partial
flash decoding for single-token attention. The matrix/flash paths select on
the validated AMDGPU target and are transparently replaced by portable
fallbacks on CPU and Vulkan.

### Isolated kernel benchmarks

Idle-GPU `dispatch_complete` numbers from `test/run_loom_bench.py
--measure=dispatch_complete --batch-size=32 --max-batches=50` (median of the
per-operation host completion time; all correctness checks passed, 0 spills):

| Kernel | Workload | p50 | p90 | VGPR / SGPR | Code | Occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen_asr_fbank_power` | 3000 frames / 30 s | 2484.1 µs | 2488.4 µs | 11 / 29 | 796 B | 100% |
| `qwen_asr_enc_layernorm` | 390 tokens × 1024 | 4.5 µs | 6.5 µs | 32 / 30 | 1804 B | 100% |
| `qwen_asr_enc_fc1` | 390 tokens, 1024→4096 | 164.8 µs | 166.4 µs | 72 / 36 | 9388 B | 75% |
| `qwen_asr_enc_attn_weights` | 390 tokens, 16 heads, window 104 | 229.6 µs | 235.0 µs | 11 / 22 | 1084 B | 100% |
| `qwen_asr_dec_rmsnorm` | 408 tokens × 2048 | 6.1 µs | 6.1 µs | 38 / 28 | 1584 B | 100% |
| `qwen_asr_dec_q` | 408 tokens, 2048→2048 | 192.4 µs | 193.3 µs | 72 / 34 | 5044 B | 75% |
| `qwen_asr_dec_gate` | 408 tokens, 2048→6144 | 400.3 µs | 415.0 µs | 72 / 36 | 5116 B | 75% |
| `qwen_asr_dec_down` | 408 tokens, 6144→2048 + residual | 526.4 µs | 530.9 µs | 72 / 38 | 6560 B | 75% |
| `qwen_asr_dec_q` | 1 token (decode GEMV) | 6.5 µs | 7.0 µs | 72 / 34 | 5044 B | 75% |
| `qwen_asr_dec_gate` | 1 token (decode GEMV) | 14.3 µs | 16.0 µs | 72 / 36 | 5116 B | 75% |
| `qwen_asr_dec_down` | 1 token (decode GEMV) | 15.1 µs | 16.1 µs | 72 / 38 | 6560 B | 75% |
| `qwen_asr_dec_lm_head` | 1 token, vocab 151936×2048 | 871.9 µs | 880.3 µs | 72 / 36 | 5172 B | 75% |
| `qwen_asr_conv2` (im2col+GEMM) | 8 chunks, conv2d 480ch 3×3 | 954.9 µs | 964.7 µs | 11/12 + 56/38 | 460 + 3280 B | 100% |
| `qwen_asr_conv3` (im2col+GEMM) | 8 chunks, conv2d 480ch 3×3 | 252.2 µs | 261.6 µs | 11/14 + 56/38 | 476 + 3280 B | 100% |

These are single-dispatch microbenchmarks, not serving numbers (small decode
GEMV weights are cache-resident in the repeated-dispatch benchmark; serving
reads per-layer weights from HBM). Full compile reports, per-request server
timings, and validation evidence are in
[`docs/porting-notes.md`](docs/porting-notes.md).

### Vulkan (RADV) comparison

The same model card, programs, and kernels also run on Vulkan via system
RADV (`AMD Radeon Pro W7900 (RADV NAVI31)`, Mesa 26.3.2, Vulkan 1.4.363,
device URI above), with no source changes. The wave32 WMMA and flash-decode
providers are selected only for the validated AMDGPU target; Vulkan uses the
portable fallbacks (vectorized single-token GEMV/norm kernels remain
available). Smoke passes on Vulkan after the optimization pass. Serving
latency (`test/bench_asr.py`, fixed backing, same fixtures and warm repeats
5):

| Case | Native AMDGPU warm p50 | Vulkan warm p50 | Vulkan / native | WER |
| --- | ---: | ---: | ---: | ---: |
| `short_2s` (zh) | 49.4 ms | 152.2 ms | 3.08× | 0.0000 |
| `med_8s` (en) | 232.2 ms | 648.8 ms | 2.79× | 0.0500 |
| `long_20s` (mixed) | 423.6 ms | 1481.4 ms | 3.50× | 0.0278 |

Vulkan still improved over its pre-optimization numbers (228.2 → 152.2 ms,
1116.3 → 648.8 ms, 2501.3 → 1481.4 ms; -33% to -42%) thanks to vectorized
GEMV/norms and faster single-token attention, but it is 2.8–3.5× slower than
the optimized native AMDGPU path because the WMMA prefill/conv and
flash-decode paths are AMDGPU-targeted. Fixed Vulkan pool reserved/committed
storage is `4,899,787,344` B with `704,643,072` B workspace committed.
Offline compilation with the bare `spirv:vulkan1.3+bda` profile rejects
`workgroup.reduce`/`workgroup.size`; `loom-serve --device=vulkan` selects the
device profile automatically, while offline tools need
`--target=spirv:vulkan1.3+bda+subgroup32+reductions+hal`.

**Caveats:** the English/mixed WER differences from the float32 reference
are BF16 near-tie filler/punctuation choices (e.g. `Uh huh`/`Mhm`/`Hmm`,
`, but`/`. But`); in a BF16 PyTorch reference run the first-token logits were
exactly tied (35.5/35.5 between two filler token IDs). CPU timings use a
single warm repeat per bucket. Numbers are from the specific host and 204 W
GPU cap above; expect different absolute latencies on other hardware. The
Vulkan result is experimental (RADV/W7900 only); the validated production
targets remain native AMDGPU (`amdgpu://1`) and CPU (`--device=task`).
Small decode GEMV microbenchmarks reflect cache-resident weights, while
serving measures HBM traffic.

## Known limits

- v0 is cold full-context decode at utterance commit; half-streaming cached
  encoder/KV is designed-for but not implemented.
- No word timestamps, forced alignment, diarization, or activity output.
- Max recording length is 30 s in the initial preset.
- Native BF16 weights/activations are preserved; no quantization in v0.
- Numerical differences at BF16 near-ties can change punctuation or a
  leading filler word relative to a float32 PyTorch run (e.g. `Uh huh` vs
  `Hmm`); `docs/porting-notes.md` records the reference comparisons.
- CPU execution uses portable fallbacks and remains correctness-oriented
  (about 1.7–2.4x real-time on the dev host after vectorization); the W7900
  is the low-latency target.

## Generated with

The port, optimization pass, Vulkan trial, validation runs, benchmarks, and
documentation for this session were generated with **DeepSeek V4.1 Flash
1214** (`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the OpenRouter dashboard
reports the token cost of this session as **$1.38**.

## Attribution and license

The weights are distributed by the Qwen team under Apache-2.0. See
[`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for attribution and license terms.
