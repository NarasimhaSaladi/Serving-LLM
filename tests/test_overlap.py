"""P10 — Overlap scheduling equivalence tests.

The gate: `Scheduler.run_overlap` (two-thread pipeline) must produce identical
greedy decode output to `Scheduler.run_normal` (synchronous) on the same
prompts. This catches data-race bugs from moving `req.complete_one()` to the
scheduler thread and from the two-thread pipeline itself.

Three cases:
  - single req (no batching)
  - multiple reqs with a shared system prefix (exercises prefill batching +
    radix hits + decode batching through the overlap pipeline)
  - chunked prefill (long prompt, small `max_extend_tokens` — exercises the
    ChunkedReq `complete_one` path through the scheduler thread)

Skipped if TinyLlama isn't downloaded locally.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.core import SamplingParams
from serving_llm.engine import Engine, EngineConfig
from serving_llm.scheduler import PendingReq, Scheduler


def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists()


REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
pytestmark = pytest.mark.skipif(
    not _model_available(REPO),
    reason=f"{REPO} not downloaded — run `serving_llm download {REPO}`",
)


def _build_pending(tokenizer, prompts, max_new_tokens):
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    pending = []
    for i, p in enumerate(prompts):
        ids = torch.tensor(tokenizer.encode(p), dtype=torch.int64)
        pending.append(PendingReq(uid=i, input_ids=ids, sampling_params=sp))
    return pending


def test_overlap_matches_normal_single_req():
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32)
    eng = Engine(cfg)
    try:
        prompt = "The capital of France is"
        max_new_tokens = 16
        sched = Scheduler(eng, eng.config)

        pending = _build_pending(eng.tokenizer, [prompt], max_new_tokens)
        normal_out = sched.run_normal(list(pending))

        pending2 = _build_pending(eng.tokenizer, [prompt], max_new_tokens)
        overlap_out = sched.run_overlap(list(pending2))

        assert normal_out == overlap_out, (
            f"single-req overlap divergence: normal={normal_out[0]} "
            f"overlap={overlap_out[0]}"
        )
    finally:
        eng.shutdown()


def test_overlap_matches_normal_multiple_reqs():
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32)
    eng = Engine(cfg)
    try:
        system = "You are a helpful assistant. Answer concisely. "
        prompts = [
            system + "What is the capital of France?",
            system + "What is the capital of Germany?",
            system + "What is the capital of Italy?",
            system + "What is 2 plus 2?",
        ]
        max_new_tokens = 12
        sched = Scheduler(eng, eng.config)

        pending = _build_pending(eng.tokenizer, prompts, max_new_tokens)
        normal_out = sched.run_normal(list(pending))

        pending2 = _build_pending(eng.tokenizer, prompts, max_new_tokens)
        overlap_out = sched.run_overlap(list(pending2))

        assert set(normal_out.keys()) == set(overlap_out.keys())
        for uid in normal_out:
            assert normal_out[uid] == overlap_out[uid], (
                f"multi-req overlap divergence at uid={uid}: "
                f"normal={normal_out[uid]} overlap={overlap_out[uid]}"
            )
    finally:
        eng.shutdown()


def test_overlap_matches_normal_chunked_prefill():
    """Forces chunked prefill (small `max_extend_tokens`) through the overlap
    pipeline. Exercises the ChunkedReq `complete_one` path on the scheduler
    thread — the key data-race fix from P10."""
    cfg = EngineConfig(
        model_path=_model_path(REPO),
        dtype=torch.float32,
        max_extend_tokens=16,  # forces ~3-4 chunks for the long prompt
    )
    eng = Engine(cfg)
    try:
        prompt = (
            "Once upon a time, in a kingdom far away, there lived a wise old king "
            "who ruled with kindness and wisdom. "
        ) * 3
        max_new_tokens = 8
        sched = Scheduler(eng, eng.config)

        pending = _build_pending(eng.tokenizer, [prompt], max_new_tokens)
        normal_out = sched.run_normal(list(pending))

        pending2 = _build_pending(eng.tokenizer, [prompt], max_new_tokens)
        overlap_out = sched.run_overlap(list(pending2))

        assert normal_out == overlap_out, (
            f"chunked-prefill overlap divergence: normal={normal_out[0]} "
            f"overlap={overlap_out[0]}"
        )
    finally:
        eng.shutdown()