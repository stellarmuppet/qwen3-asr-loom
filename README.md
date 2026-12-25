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
# GPU (W7900, GPU 1): ~4.4 GiB parameters + ~0.3 GiB workspace in the pool
/my/venv/bin/loom-serve --device=amdgpu://1 --pool_backing=elastic \
  --memory_bytes=8gib --model=model.json --preset=default \
  --listen=127.0.0.1:18080

# CPU: fixed backing, ~4.4 GiB weights + up to ~0.4 GiB workspace
/my/venv/bin/loom-serve --device=task --pool_backing=fixed \
  --model=model.json --preset=cpu --listen=127.0.0.1:18081
```

On the dev host use
`/home/stella/workspace/venvs/hrx-serve/bin/loom-serve`. Registration compiles
the 4 command stages / 73 kernels and is ready in ~0.7 s; the first request
activates the 4.08 GB parameter set (streaming from local NVMe is fast; from
the `/archive` SSD it is disk-bound). Check `/v1/status` for
`registration: ready` and `parameters.primary.phase: ready`.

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

## Known limits

- v0 is cold full-context decode at utterance commit; half-streaming cached
  encoder/KV is designed-for but not implemented.
- No word timestamps, forced alignment, diarization, or activity output.
- Max recording length is 30 s in the initial preset.
- Native BF16 weights/activations are preserved; no quantization in v0.
- Numerical differences at BF16 near-ties can change punctuation or a
  leading filler word relative to a float32 PyTorch run (e.g. `Uh huh` vs
  `Hmm`); `docs/porting-notes.md` records the reference comparisons.
- CPU execution is scalar/portable and correctness-oriented (about 5x
  real-time on the dev host); the W7900 is the low-latency target.

## Attribution and license

The weights are distributed by the Qwen team under Apache-2.0. See
[`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for attribution and license terms.
