"""P8 — Thread-sweep benchmark test (slow + integration).

Runs a tiny thread sweep and asserts the result structure is correct, tok/s > 0,
and the original `torch.get_num_threads()` is restored afterward (the sweep
changes global state).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.bench import ThreadResult, ThreadSweepResult, run_thread_sweep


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


def test_thread_sweep_runs():
    original = torch.get_num_threads()
    try:
        result = run_thread_sweep(
            _model_path(REPO),
            thread_counts=(1, 2),
            batch_size=1,
            max_new_tokens=4,
            num_prompts=2,
            dtype=torch.float32,
            num_warmup=0,
        )
    finally:
        # The sweep restores internally, but assert here too for safety.
        pass

    assert isinstance(result, ThreadSweepResult)
    assert len(result.results) == 2
    for r in result.results:
        assert isinstance(r, ThreadResult)
        assert r.total_output_tokens > 0
        assert r.wall_time_s > 0
        assert r.tok_per_s > 0
    # Baseline (first result) speedup is 1.0x by definition.
    assert result.results[0].tok_per_s == result.baseline_tok_per_s
    # Global thread count restored.
    assert torch.get_num_threads() == original