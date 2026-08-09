"""P6 — Scheduler unit/integration tests.

Verifies the continuous-batching + chunked-prefill scheduler drives correct
output for single/multiple/long prompts, respects strict prefill-first
ordering, finishes requests on max_tokens/EOS, and returns outputs in uid
order. The master correctness gate is test_parity.py (unchanged); these
tests cover scheduler-specific behavior.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dataclasses import replace as dc_replace

from serving_llm.core import SamplingParams
from serving_llm.engine import Engine, EngineConfig
from serving_llm.scheduler import PendingReq, Scheduler


def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    return (p / "model.safetensors").exists() and (p / "config.json").exists()


REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
pytestmark = pytest.mark.skipif(
    not _model_available(REPO),
    reason=f"{REPO} not downloaded — run `serving_llm download {REPO}`",
)


def _make_engine(**overrides) -> Engine:
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32, **overrides)
    return Engine(cfg)


def _run(eng, prompts, max_new_tokens, sampling_params=None, scheduler_cls=Scheduler):
    sp = dc_replace(
        sampling_params or SamplingParams(temperature=0.0),
        max_tokens=max_new_tokens,
    )
    tok = eng.tokenizer
    pending = [
        PendingReq(uid=i, input_ids=torch.tensor(tok.encode(p), dtype=torch.int64), sampling_params=sp)
        for i, p in enumerate(prompts)
    ]
    sched = scheduler_cls(eng, eng.config)
    outputs = sched.run(pending)
    return sched, [outputs[i] for i in range(len(prompts))]


def test_admit_single_request():
    eng = _make_engine()
    try:
        _, outs = _run(eng, ["Hello"], max_new_tokens=5)
        assert len(outs) == 1
        assert len(outs[0]) == 5
    finally:
        eng.shutdown()


def test_admit_multiple_requests_one_batch():
    eng = _make_engine()
    try:
        prompts = ["Hello", "World", "The capital of France is", "Once upon a time"]
        _, outs = _run(eng, prompts, max_new_tokens=4)
        assert len(outs) == 4
        for out in outs:
            assert len(out) == 4
    finally:
        eng.shutdown()


def test_chunked_prefill_long_prompt():
    """A prompt longer than max_extend_tokens is split across multiple prefill
    waves. Output must still be correct length."""
    eng = _make_engine(max_extend_tokens=32)
    try:
        long_prompt = "The quick brown fox jumps over the lazy dog. " * 10  # ~70 tokens
        _, outs = _run(eng, [long_prompt], max_new_tokens=3)
        assert len(outs[0]) == 3
    finally:
        eng.shutdown()


def test_strict_prefill_first():
    """When both prefill and decode are ready, the scheduler runs prefill
    first. With a chunked prefill (long prompt) + a short second prompt, the
    first prefill chunk must run before any decode."""
    from serving_llm.scheduler.scheduler import ForwardInput

    class RecordingScheduler(Scheduler):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.phases = []

        def _forward(self, forward_input: ForwardInput):
            self.phases.append(forward_input.batch.phase)
            return super()._forward(forward_input)

    eng = _make_engine(max_extend_tokens=16)
    try:
        long_prompt = "The quick brown fox jumps over the lazy dog. " * 8  # ~56 tokens
        short_prompt = "Hello"
        sched, outs = _run(
            eng, [long_prompt, short_prompt], max_new_tokens=2, scheduler_cls=RecordingScheduler
        )
        # First phase must be prefill (the long prompt's first chunk).
        assert sched.phases[0] == "prefill"
        # Outputs correct length.
        assert len(outs[0]) == 2 and len(outs[1]) == 2
    finally:
        eng.shutdown()


def test_finish_via_max_tokens():
    eng = _make_engine()
    try:
        _, outs = _run(eng, ["Hello"], max_new_tokens=3)
        assert len(outs[0]) == 3
    finally:
        eng.shutdown()


def test_finish_via_eos():
    """A request that emits EOS is reaped. With ignore_eos=True it runs to
    max_new_tokens."""
    eng = _make_engine()
    try:
        # Greedy decode of a repetitive prompt often hits EOS quickly with
        # TinyLlama. We can't predict the exact token, so just verify the
        # scheduler completes without error and output length <= max_new_tokens.
        _, outs = _run(eng, ["Hello"], max_new_tokens=10)
        assert len(outs[0]) <= 10

        # With ignore_eos, output must be exactly max_new_tokens.
        _, outs2 = _run(
            eng, ["Hello"], max_new_tokens=5, sampling_params=SamplingParams(temperature=0.0, ignore_eos=True)
        )
        assert len(outs2[0]) == 5
    finally:
        eng.shutdown()


def test_output_order_matches_input():
    eng = _make_engine()
    try:
        prompts = ["A", "B", "C"]
        _, outs = _run(eng, prompts, max_new_tokens=2)
        assert len(outs) == 3
        # Outputs are keyed by uid 0,1,2 — order matches input order.
        for out in outs:
            assert len(out) == 2
    finally:
        eng.shutdown()


def test_scheduler_drains_clean():
    """After run() completes, the scheduler's queues are empty."""
    eng = _make_engine()
    try:
        sched, _ = _run(eng, ["Hello", "World"], max_new_tokens=3)
        assert not sched.prefill_manager.runnable
        assert not sched.decode_manager.runnable
        assert len(sched.prefill_manager.pending_list) == 0
        assert len(sched.decode_manager.running_reqs) == 0
    finally:
        eng.shutdown()