#!/usr/bin/env python3
"""Download the baseline Qwen2.5 model from a Hugging Face endpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path("models/Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("MINI_INFER_HF_ENDPOINT", "https://hf-mirror.com"),
        help="Hugging Face endpoint; use https://huggingface.co for the official site.",
    )
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    path = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=args.local_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
