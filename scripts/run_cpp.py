#!/usr/bin/env python3
"""Tokenize text, run the standalone C++ Qwen2 engine, and decode its output."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer


DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("build/mini_infer"),
    )
    parser.add_argument(
        "--prompt",
        default="用一句话解释 CPU 上的大模型推理为什么受内存带宽影响。",
    )
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--show-tokens", action="store_true")
    return parser.parse_args()


def build_prompt(user_prompt: str, system: str, raw: bool) -> str:
    if raw:
        return user_prompt
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def parse_generated_ids(stdout: str) -> list[int]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("generated_ids="):
            payload = line.partition("=")[2]
            return [int(item) for item in payload.split(",") if item]
    raise RuntimeError(f"C++ engine did not return generated_ids:\n{stdout}")


def main() -> None:
    args = parse_args()
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompt = build_prompt(args.prompt, args.system, args.raw_prompt)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids

    command = [
        str(args.binary),
        "--model",
        str(args.model),
        "--prompt-ids",
        ",".join(str(token) for token in prompt_ids),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--max-seq-len",
        str(args.max_seq_len),
        "--threads",
        str(args.threads),
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)

    generated_ids = parse_generated_ids(completed.stdout)
    if args.show_tokens:
        print(f"prompt_ids={prompt_ids}")
        print(f"generated_ids={generated_ids}")
    print(tokenizer.decode(generated_ids, skip_special_tokens=True), end="")
    print()


if __name__ == "__main__":
    main()
