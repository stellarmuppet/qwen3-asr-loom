#!/usr/bin/env python3
"""Stdlib-only smoke test for the Qwen3-ASR-1.7B recognition server.

Checks the model catalog/status, byte-exact prompt tokenization through
POST /tokenize, Chinese and English transcription, text response formatting,
silence behavior, and rejection of unsupported language hints.

The speech fixtures are documented local files (not committed):
  scratch/audio/asr_zh.wav  - 4.2 s Chinese utterance
  scratch/audio/asr_en.wav  - 15 s 48 kHz English utterance
Override them with --zh-wav / --en-wav.
"""

import argparse
import io
import json
import math
import pathlib
import sys
import tempfile
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent


def default_fixture(name):
    for base in (ROOT, ROOT.parent.parent):
        candidate = base / "scratch" / "audio" / name
        if candidate.exists():
            return str(candidate)
    return str(ROOT / "scratch" / "audio" / name)
MODEL = "Qwen/Qwen3-ASR-1.7B"

ZH_EXPECTED = "甚至出现交易几乎停滞的情况。"
EN_REFERENCE = (
    "Hmm. Oh yeah, yeah. He wasn't even that big when I started listening "
    "to him, but and his solo music didn't do overly well. But he did very "
    "well when he started writing for other people."
)
EN_PHRASES = ("started listening to him", "writing for other people")

PROMPT_PREFIX = (
    "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
    "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)
BASE_EN = [
    151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669,
    151676, 151670, 151645, 198, 151644, 77091, 198, 11528, 6364, 151704,
]
BASE_ZH = [
    151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669,
    151676, 151670, 151645, 198, 151644, 77091, 198, 11528, 8453, 151704,
]
BASE_NONE = [
    151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669,
    151676, 151670, 151645, 198, 151644, 77091, 198,
]


def multipart(fields, files):
    boundary = "----qwen3asr-smoke-boundary"
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        out.write(str(value).encode("utf-8"))
        out.write(b"\r\n")
    for name, (filename, data, content_type) in files.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'.encode())
        out.write(f"Content-Type: {content_type}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def post(url, body, content_type):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def post_json(url, value):
    body = json.dumps(value).encode("utf-8")
    status, raw = post(url, body, "application/json")
    return status, json.loads(raw.decode("utf-8"))


def transcribe(url, wav_path, language=None, response_format="json"):
    fields = {"model": MODEL, "response_format": response_format}
    if language:
        fields["language"] = language
    data = pathlib.Path(wav_path).read_bytes()
    body, content_type = multipart(
        fields, {"file": (pathlib.Path(wav_path).name, data, "audio/wav")})
    status, raw = post(url + "/v1/audio/transcriptions", body, content_type)
    return status, raw


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize_words(text):
    tokens = []
    for word in text.lower().split():
        cleaned = "".join(ch for ch in word if ch.isalnum() or ord(ch) > 127)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left != right),
            ))
        previous = current
    return previous[-1]


def wer(reference, hypothesis):
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def make_silence_wav(path, frames):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--zh-wav", default=default_fixture("asr_zh.wav"))
    parser.add_argument("--en-wav", default=default_fixture("asr_en.wav"))
    args = parser.parse_args()
    url = args.url.rstrip("/")

    status = get_json(url + "/v1/status")
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    loom = entry["loom"]
    assert loom["registration"] == "ready", loom
    assert loom["parameters"]["primary"]["phase"] == "ready", loom
    assert loom["kind"] == "recognition", loom
    assert loom["endpoint"] == "/v1/audio/transcriptions", loom
    print("PASS status/model metadata")

    for name, text, expected in [
        ("none", PROMPT_PREFIX, BASE_NONE),
        ("English", PROMPT_PREFIX + "language English<asr_text>", BASE_EN),
        ("Chinese", PROMPT_PREFIX + "language Chinese<asr_text>", BASE_ZH),
    ]:
        status, answer = post_json(
            url + "/tokenize",
            {"content": text, "add_special": False, "parse_special": True})
        assert status == 200, (name, status, answer)
        assert answer["tokens"] == expected, (name, answer["tokens"], expected)
    print("PASS prompt/tokenizer byte-exact oracle")

    status, raw = transcribe(url, args.zh_wav, "Chinese", "json")
    assert status == 200, (status, raw[:300])
    result = json.loads(raw)
    assert result["text"] == ZH_EXPECTED, result["text"]
    assert result["timings"]["sample_rate"] == 16000
    print("PASS Chinese JSON transcription")

    status, raw = transcribe(url, args.zh_wav, None, "text")
    assert status == 200, (status, raw[:300])
    assert raw.decode("utf-8").strip() == ZH_EXPECTED, raw
    print("PASS Chinese text response with automatic language")

    status, raw = transcribe(url, args.en_wav, "English", "json")
    assert status == 200, (status, raw[:300])
    text = json.loads(raw)["text"]
    score = wer(EN_REFERENCE, text)
    assert score <= 0.2, (score, text)
    for phrase in EN_PHRASES:
        assert phrase in text, (phrase, text)
    print(f"PASS English transcription (WER {score:.4f} vs reference)")

    with tempfile.TemporaryDirectory() as directory:
        silence = pathlib.Path(directory) / "silence.wav"
        make_silence_wav(silence, 16000)
        status, raw = transcribe(url, silence, None, "json")
        assert status == 200, (status, raw[:300])
        assert json.loads(raw)["text"] == "", raw
    print("PASS silence produces empty transcript")

    status, raw = transcribe(url, args.zh_wav, "Klingon", "json")
    assert status == 400, (status, raw[:300])
    error = json.loads(raw)
    assert "error" in error, error
    status = get_json(url + "/v1/status")
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    assert entry["loom"]["registration"] == "ready"
    print("PASS unsupported language rejected without harming the model")
    print("all Qwen3-ASR smoke checks passed")


if __name__ == "__main__":
    main()
