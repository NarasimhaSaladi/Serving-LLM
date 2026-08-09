"""P7 — Throughput benchmark test (slow + integration).

Runs a tiny throughput benchmark and asserts the result structure is correct
and tok/s > 0. The full benchmark (batch sizes 1/4/16, 128 tokens) is the
`serving_llm bench` CLI demo; this test just verifies the harness works.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.bench import BatchResult, BenchmarkResult, run_throughput_benchmark


def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    return (p / "model.safetensors").exists() and (p / "config.json").exists()


REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
pytestmark = [
    pytest.mark.skipif(
        not _model_available(REPO),
        reason=f"{REPO} not downloaded — run `serving_llm download {REPO}`",
    ),
    pytest.mark.slow,
    pytest.mark.integration,
]


def test_throughput_benchmark_runs():
    result = run_throughput_benchmark(
        _model_path(REPO),
        batch_sizes=(1,),
        max_new_tokens=4,
        num_prompts=2,
        dtype=torch.float32,
        num_warmup=0,
    )
    assert isinstance(result, BenchmarkResult)
    assert len(result.results) == 1
    br = result.results[0]
    assert isinstance(br, BatchResult)
    assert br.batch_size == 1
    assert br.num_prompts == 2
    assert br.total_output_tokens > 0
    assert br.wall_time_s > 0
    assert br.tok_per_s > 0