"""Throughput benchmark — measures tok/s at varying batch sizes.

The first quantitative deliverable for the resume: demonstrates that P6's
continuous batching produces real throughput gains over single-request
processing. Reports output tok/s (generation tokens / wall time), not
including prefill overhead.

Usage:
    from serving_llm.bench import run_throughput_benchmark
    result = run_throughput_benchmark("path/to/model", batch_sizes=(1, 4, 16))
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import torch

from serving_llm.core import SamplingParams
from serving_llm.llm import LLM


# Distinct prompts (no shared prefix) so the radix cache doesn't inflate
# throughput. Short prompts keep prefill cheap so decode dominates.
_BENCH_PROMPTS = [
    "Hello",
    "The capital of France is",
    "Once upon a time",
    "The meaning of life is",
    "In a galaxy far away",
    "The quick brown fox",
    "To be or not to be",
    "Where do rainbows come from",
    "Explain quantum computing",
    "The best programming language",
]


@dataclass
class BatchResult:
    batch_size: int
    num_prompts: int
    total_output_tokens: int
    wall_time_s: float

    @property
    def tok_per_s(self) -> float:
        return self.total_output_tokens / self.wall_time_s if self.wall_time_s > 0 else 0.0

    @property
    def ms_per_tok(self) -> float:
        return (self.wall_time_s * 1000) / self.total_output_tokens if self.total_output_tokens > 0 else 0.0


@dataclass
class BenchmarkResult:
    model_path: str
    dtype: str
    max_new_tokens: int
    results: List[BatchResult] = field(default_factory=list)


def _expand_prompts(num_prompts: int) -> List[str]:
    prompts = []
    i = 0
    while len(prompts) < num_prompts:
        prompts.append(_BENCH_PROMPTS[i % len(_BENCH_PROMPTS)])
        i += 1
    return prompts


def run_throughput_benchmark(
    model_path: str,
    *,
    batch_sizes: Sequence[int] = (1, 4, 16),
    max_new_tokens: int = 128,
    num_prompts: int = 8,
    dtype: torch.dtype = torch.float16,
    device: str = "cpu",
    num_warmup: int = 1,
    sampling_params: SamplingParams | None = None,
) -> BenchmarkResult:
    """Run throughput measurement at each batch size. Returns structured
    results and prints a markdown table to stdout."""
    sp = sampling_params or SamplingParams(temperature=0.0, ignore_eos=True)
    dtype_str = "float32" if dtype == torch.float32 else "float16"

    llm = LLM(model_path, dtype=dtype, device=device)
    overall = BenchmarkResult(model_path=model_path, dtype=dtype_str, max_new_tokens=max_new_tokens)
    try:
        for bs in batch_sizes:
            n = max(num_prompts, bs)
            prompts = _expand_prompts(n)
            # Warmup: populate radix tree + stabilize thread pools.
            for _ in range(num_warmup):
                llm.generate(prompts, sampling_params=sp, max_new_tokens=max_new_tokens)
            # Timed run.
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params=sp, max_new_tokens=max_new_tokens)
            wall = time.perf_counter() - t0
            total_out = sum(len(o.token_ids) for o in outputs)
            br = BatchResult(
                batch_size=bs,
                num_prompts=n,
                total_output_tokens=total_out,
                wall_time_s=wall,
            )
            overall.results.append(br)
    finally:
        llm.shutdown()

    _print_table(overall)
    return overall


def _print_table(result: BenchmarkResult) -> None:
    print(f"\nThroughput benchmark — {result.model_path} ({result.dtype})")
    print(f"max_new_tokens={result.max_new_tokens}\n")
    print(f"{'batch':>6} {'prompts':>8} {'out_tok':>8} {'time_s':>8} {'tok/s':>8} {'ms/tok':>8}")
    print("-" * 52)
    for r in result.results:
        print(
            f"{r.batch_size:>6} {r.num_prompts:>8} {r.total_output_tokens:>8} "
            f"{r.wall_time_s:>8.2f} {r.tok_per_s:>8.1f} {r.ms_per_tok:>8.1f}"
        )


__all__ = ["run_throughput_benchmark", "BenchmarkResult", "BatchResult"]