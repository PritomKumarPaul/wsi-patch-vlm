#!/usr/bin/env python3
"""Download the public WSI and pinned model snapshots used by this demo."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
SLIDE_URL = "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1.svs"
SLIDE_SHA256 = "00a3d54482cd707abf254fe69dccc8d06b8ff757a1663f1290c23418c480eb30"
KAIKO_REPO = "1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms"
KAIKO_REV = "e3975143c0f9ba29dda8c95a9dd897276cfb96e1"
KAIKO_SHA256 = "cfd15389f79ebd86e8e40581cf87fd0dc63df97b2550ae1181173101f87bef5e"
QWEN_REPO = "Qwen/Qwen3-VL-2B-Instruct"
QWEN_REV = "89644892e4d85e24eaac8bacfd4f463576704203"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
    print(f"Verified {path}", flush=True)


def slide():
    path = ROOT / "data/CMU-1.svs"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, SLIDE_SHA256)
        return
    temporary = path.with_suffix(".svs.part")
    try:
        with urlopen(SLIDE_URL, timeout=60) as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                target.write(block)
        verify(temporary, SLIDE_SHA256)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def kaiko():
    directory = ROOT / "models/kaiko"
    directory.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        KAIKO_REPO, "model.safetensors", revision=KAIKO_REV,
        local_dir=directory,
    )
    verify(path, KAIKO_SHA256)


def qwen():
    directory = ROOT / "models/qwen"
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(QWEN_REPO, revision=QWEN_REV, local_dir=directory)
    if not (directory / "config.json").is_file():
        raise FileNotFoundError("Qwen snapshot has no config.json")
    print(f"Qwen snapshot ready at {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("slide", "kaiko", "qwen", "all"):
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    if not any((args.slide, args.kaiko, args.qwen, args.all)):
        parser.error("Choose --slide, --kaiko, --qwen, or --all")
    if args.all or args.slide:
        slide()
    if args.all or args.kaiko:
        kaiko()
    if args.all or args.qwen:
        qwen()


if __name__ == "__main__":
    main()
