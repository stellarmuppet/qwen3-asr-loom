#!/usr/bin/env python3
"""Verify the pinned Qwen3-ASR-1.7B checkpoint and tokenizer asset.

Usage:
    python3 tools/verify_checkpoint.py [--checkpoint DIR] [--tokenizer FILE]

Defaults point at the workspace HF cache snapshot and the pinned
Qwen/Qwen3-ASR-1.7B-hf tokenizer.json. Exits nonzero on any mismatch.
"""

import argparse
import hashlib
import json
import os
import pathlib
import sys

REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
TOKENIZER_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
FILES = {
    ".gitattributes": (1519, None),
    "README.md": (57456, None),
    "chat_template.json": (1161, None),
    "config.json": (6194, None),
    "generation_config.json": (142, None),
    "merges.txt": (1671853, None),
    "model-00001-of-00002.safetensors": (
        4220320824,
        "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
    ),
    "model-00002-of-00002.safetensors": (
        478200688,
        "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
    ),
    "model.safetensors.index.json": (64821, None),
    "preprocessor_config.json": (330, None),
    "tokenizer_config.json": (12487, None),
    "vocab.json": (2776833, None),
}
TOKENIZER_SHA256 = "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05"
TOKENIZER_SIZE = 11429653


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    home = pathlib.Path.home()
    default_ckpt = (
        home
        / ".cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots"
        / REVISION
    )
    default_tok = (
        home
        / ".cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-hf/snapshots"
        / TOKENIZER_REVISION
        / "tokenizer.json"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(default_ckpt))
    ap.add_argument("--tokenizer", default=str(default_tok))
    ap.add_argument("--skip-hashes", action="store_true")
    args = ap.parse_args()

    ok = True
    root = pathlib.Path(args.checkpoint)
    present = sorted(
        p.name for p in root.iterdir() if p.is_file() or p.is_symlink()
    )
    expected = sorted(FILES)
    if present != expected:
        print("file list mismatch:", set(expected) ^ set(present))
        ok = False
    for name, (size, digest) in FILES.items():
        path = root / name
        if not path.exists():
            print("missing", name)
            ok = False
            continue
        actual = path.stat().st_size
        if actual != size:
            print(f"size mismatch {name}: {actual} != {size}")
            ok = False
        if digest and not args.skip_hashes:
            actual_digest = sha256(path)
            if actual_digest != digest:
                print(f"sha256 mismatch {name}: {actual_digest} != {digest}")
                ok = False
    tok = pathlib.Path(args.tokenizer)
    if not tok.exists():
        print("missing tokenizer", tok)
        ok = False
    else:
        if tok.stat().st_size != TOKENIZER_SIZE:
            print("tokenizer size mismatch", tok.stat().st_size)
            ok = False
        if not args.skip_hashes and sha256(tok) != TOKENIZER_SHA256:
            print("tokenizer sha256 mismatch")
            ok = False
    if ok:
        print(
            f"verified Qwen/Qwen3-ASR-1.7B@{REVISION} (12 files, "
            f"{sum(s for s, _ in FILES.values())} bytes) and tokenizer "
            f"Qwen/Qwen3-ASR-1.7B-hf@{TOKENIZER_REVISION}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
