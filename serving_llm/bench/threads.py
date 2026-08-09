"""Thread-sweep benchmark — measures tok/s at varying CPU thread counts.

Demonstrates that serving-llm uses the hardware: `torch.set_num_threads(n)` controls
PyTorch's intra-op BLAS thread pool, and the sweep shows how tok/s scales with
thread count. The sweep reuses one `LLM` instance (no weight reload) and just
calls `set_num_threads` before each timed run — the BLAS pool resizes on the
next matmul.

Usage:
    from serving_llm.bench import run_thread_sweep
    result = run_thread_sweep("path/to/model", thread_counts=(1, 2, 4, 8))
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Sequence

import torch

from serving_llm.core import SamplingParams
from serving_llm.llm import LLM

from .throughput import _expand_prompts


@dataclass
class ThreadResult:
    num_threads: int
    total_output_tokens: int
    wall_time_s: float

    @property
    def tok_per_s(self) -> float:
        return self.total_output_tokens / self.wall_time_s if self.wall_time_s > 0 else 0.0


@dataclass
class ThreadSweepResult:
    model_path: str
    dtype: str
    batch_size: int
    max_new_tokens: int
    results: List[ThreadResult] = field(default_factory=list)

    @property
    def baseline_tok_per_s(self) -> float:
        return self.results[0].tok_per_s if self.results else 0.0


def run_thread_sweep(
    model_path: str,
    *,
    thread_counts: Sequence[int] = (1, 2, 4, 8),
    batch_size: int = 4,
    max_new_tokens: int = 64,
    num_prompts: int = 8,
    dtype: torch.dtype = torch.float16,
    device: str = "cpu",
    num_warmup: int = 1,
    sampling_params: SamplingParams | None = None,
) -> ThreadSweepResult:
    """Sweep `torch.set_num_threads` across `thread_counts` and measure tok/s
    at a fixed batch size. Restores the original thread count afterward."""
    sp = sampling_params or SamplingParams(temperature=0.0, ignore_eos=True)
    dtype_str = "float32" if dtype == torch.float32 else "float16"
    prompts = _expand_prompts(max(num_prompts, batch_size))

    original_threads = torch.get_num_threads()
    llm = LLM(model_path, dtype=dtype, device=device)
    sweep = ThreadSweepResult(
        model_path=model_path, dtype=dtype_str, batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    try:
        for n in thread_counts:
            torch.set_num_threads(n)
            for _ in range(num_warmup):
                llm.generate(prompts, sampling_params=sp, max_new_tokens=max_new_tokens)
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params=sp, max_new_tokens=max_new_tokens)
            wall = time.perf_counter() - t0
            total_out = sum(len(o.token_ids) for o in outputs)
            sweep.results.append(
                ThreadResult(num_threads=n, total_output_tokens=total_out, wall_time_s=wall)
            )
    finally:
        torch.set_num_threads(original_threads)
        llm.shutdown()

    _print_thread_table(sweep)
    return sweep


def _print_thread_table(sweep: ThreadSweepResult) -> None:
    baseline = sweep.baseline_tok_per_s
    print(f"\nThread sweep — {sweep.model_path} ({sweep.dtype})")
    print(f"batch_size={sweep.batch_size}, max_new_tokens={sweep.max_new_tokens}\n")
    print(f"{'threads':>8} {'out_tok':>8} {'time_s':>8} {'tok/s':>8} {'speedup':>8}")
    print("-" * 44)
    for r in sweep.results:
        speedup = r.tok_per_s / baseline if baseline > 0 else 0.0
        print(
            f"{r.num_threads:>8} {r.total_output_tokens:>8} "
            f"{r.wall_time_s:>8.2f} {r.tok_per_s:>8.1f} {speedup:>8.2f}x"
        )


__all__ = ["run_thread_sweep", "ThreadSweepResult", "ThreadResult"]