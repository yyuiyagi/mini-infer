#!/usr/bin/env python3
"""Measure Qwen2.5 CPU prefill and decode latency without generate()."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import time
from pathlib import Path
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_PROMPT = (
    "请用简洁的中文解释 CPU 上大语言模型推理为什么同时受内存带宽、"
    "矩阵乘法和缓存影响，并举一个例子。"
)


def parse_cpu_list(value: str) -> list[int]:
    cpus: list[int] = []
    for part in value.strip().split(","):
        if not part:
            continue
        if "-" in part:
            start, end = (int(item) for item in part.split("-", maxsplit=1))
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(part))
    return cpus


def physical_cpu_ids(limit: int) -> list[int]:
    """Return one available logical CPU per physical core."""
    if not hasattr(os, "sched_getaffinity"):
        return list(range(limit))

    available = set(os.sched_getaffinity(0))
    groups: dict[tuple[int, int], list[int]] = {}
    for cpu in sorted(available):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = int((topology / "physical_package_id").read_text().strip())
            core = int((topology / "core_id").read_text().strip())
        except (FileNotFoundError, ValueError):
            package, core = 0, cpu
        groups.setdefault((package, core), []).append(cpu)

    result = [sorted(cpus)[0] for cpus in groups.values()]
    return result[:limit]


def make_input_ids(
    tokenizer: AutoTokenizer,
    target_tokens: int,
) -> torch.Tensor:
    text = BASE_PROMPT
    while len(tokenizer(text, add_special_tokens=False)["input_ids"]) < target_tokens:
        text += BASE_PROMPT
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    )
    return encoded["input_ids"][:, :target_tokens]


def run_workload(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> dict[str, object]:
    started = time.perf_counter()
    output = model(input_ids=input_ids, use_cache=True, return_dict=True)
    next_token = output.logits[:, -1:, :].argmax(dim=-1)
    ttft_s = time.perf_counter() - started

    generated = [int(next_token.item())]
    decode_latencies: list[float] = []
    for _ in range(max_new_tokens - 1):
        token_started = time.perf_counter()
        output = model(
            input_ids=next_token,
            past_key_values=output.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        next_token = output.logits[:, -1:, :].argmax(dim=-1)
        decode_latencies.append(time.perf_counter() - token_started)
        generated.append(int(next_token.item()))

    total_s = time.perf_counter() - started
    return {
        "ttft_s": ttft_s,
        "prefill_tokens_per_s": input_ids.shape[1] / ttft_s,
        "decode_tokens_per_s": (max_new_tokens - 1) / sum(decode_latencies),
        "end_to_end_tokens_per_s": max_new_tokens / total_s,
        "p50_decode_ms": 1000 * statistics.median(decode_latencies),
        "p90_decode_ms": 1000
        * sorted(decode_latencies)[math.ceil(0.9 * len(decode_latencies)) - 1],
        "generated_ids": generated,
    }


def warm_up(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    tokens: int,
) -> None:
    output = model(input_ids=input_ids, use_cache=True, return_dict=True)
    next_token = output.logits[:, -1:, :].argmax(dim=-1)
    for _ in range(tokens):
        output = model(
            input_ids=next_token,
            past_key_values=output.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        next_token = output.logits[:, -1:, :].argmax(dim=-1)


def median_metric(trials: Iterable[dict[str, object]], name: str) -> float:
    return statistics.median(float(trial[name]) for trial in trials)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup-tokens", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--no-cpu-pinning",
        action="store_true",
        help="Let the OS schedule threads instead of pinning one CPU per core.",
    )
    args = parser.parse_args()
    if args.prompt_tokens <= 0:
        parser.error("--prompt-tokens must be positive")
    if args.max_new_tokens < 2:
        parser.error("--max-new-tokens must be at least 2")
    if args.trials <= 0:
        parser.error("--trials must be positive")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    selected_cpus: list[int] = []
    if not args.no_cpu_pinning and hasattr(os, "sched_setaffinity"):
        selected_cpus = physical_cpu_ids(args.threads)
        if len(selected_cpus) < args.threads:
            raise RuntimeError(
                f"Only found {len(selected_cpus)} physical CPUs for {args.threads} threads"
            )
        os.sched_setaffinity(0, selected_cpus)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    input_ids = make_input_ids(tokenizer, args.prompt_tokens)

    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    load_s = time.perf_counter() - load_started

    with torch.inference_mode():
        for _ in range(2):
            warm_up(model, input_ids, args.warmup_tokens)
        trials = [
            run_workload(model, input_ids, args.max_new_tokens)
            for _ in range(args.trials)
        ]

    result = {
        "model": str(args.model),
        "dtype": args.dtype,
        "threads": args.threads,
        "cpu_ids": selected_cpus or None,
        "torch": torch.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "load_s": load_s,
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "prompt_tokens": input_ids.shape[1],
        "max_new_tokens": args.max_new_tokens,
        "trials": args.trials,
        "ttft_s": median_metric(trials, "ttft_s"),
        "prefill_tokens_per_s": median_metric(trials, "prefill_tokens_per_s"),
        "decode_tokens_per_s": median_metric(trials, "decode_tokens_per_s"),
        "end_to_end_tokens_per_s": median_metric(
            trials, "end_to_end_tokens_per_s"
        ),
        "p50_decode_ms": median_metric(trials, "p50_decode_ms"),
        "p90_decode_ms": median_metric(trials, "p90_decode_ms"),
        "sample": tokenizer.decode(trials[0]["generated_ids"]),
    }

    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
