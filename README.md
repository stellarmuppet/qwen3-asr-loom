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
the weights next to it.

## Layout

```text
model.json                       portable model card
program/model/                   model kernels and command programs (C++)
program/service/recognition/     recognition ABI 1 prepare/control programs
motif/                           shared target-neutral helpers
docs/porting-notes.md            numerical contract, kernel design, validation
test/                            kernel unit tests and live-server checks
tools/                           checkpoint/tokenizer verification helpers
```

## Requirements

- `hrx-loom` SDK with the C++ frontend facades from
  [`stellarmuppet/hrx-system`](https://github.com/stellarmuppet/hrx-system)
  `main` @ `ad1e21cf40` (upstream draft PR #4256 / issue #4255).
- A checkpoint copy of `Qwen/Qwen3-ASR-1.7B` at revision
  `7278e1e70fe206f11671096ffdd38061171dd6e5` (archived read-only at
  `/archive/checkpoints/huggingface/Qwen/Qwen3-ASR-1.7B/7278e1e70fe206f11671096ffdd38061171dd6e5/`
  on the dev host, with a verified local copy under git-ignored
  `checkpoints/`).
- A Loom-supported compute device: AMD Radeon PRO W7900 (`amdgpu://1` on the
  dev host, target `amdgpu:gfx11-generic`) or x86-64 CPU (`--device=task`,
  target `x86:avx2`; scalar baseline `x86:scalar`).

## Serving

```sh
# GPU (W7900, GPU 1)
loom-serve --device=amdgpu://1 --pool_backing=elastic --memory_bytes=8gib \
  --model=model.json --preset=default --listen=127.0.0.1:18080

# CPU
loom-serve --device=task --pool_backing=fixed \
  --model=model.json --preset=cpu --listen=127.0.0.1:18081
```

Transcribe a recording:

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/transcriptions \
  -F model=Qwen/Qwen3-ASR-1.7B \
  -F 'file=@recording.wav;type=audio/wav' \
  -F language=English
```

## Tests

```sh
python3 test/run_loom_unit.py --device=amdgpu://1
python3 test/run_loom_unit.py --device=task
python3 test/smoke_asr.py --url http://127.0.0.1:18080
python3 test/asr_boundary.py --url http://127.0.0.1:18080
python3 test/bench_asr.py --url http://127.0.0.1:18080
```

## Known limits

- v0 is cold full-context decode at utterance commit; half-streaming cached
  encoder/KV is designed-for but not implemented.
- No word timestamps, forced alignment, diarization, or activity output.
- Max recording length is 30 s in the initial preset.
- Native BF16 weights/activations are preserved; no quantization in v0.

## Attribution and license

The weights are distributed by the Qwen team under Apache-2.0. See
[`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for attribution and license terms.
