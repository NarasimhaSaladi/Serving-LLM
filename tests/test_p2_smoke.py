"""P2 integration smoke test — verifies the full forward pass works end-to-end.

Skipped (with reason) if TinyLlama isn't downloaded. Marked `integration` so
the CI fast path can skip it; run with `pytest -m integration`.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from serving_llm.engine import Engine, EngineConfig


def _tinyllama_path() -> Path:
    return Path.home() / ".cache" / "huggingface" / "models_flat" / "TinyLlama__TinyLlama-1.1B-Chat-v1.0"


@pytest.fixture(scope="module")
def engine():
    p = _tinyllama_path()
    if not (p / "model.safetensors").exists():
        pytest.skip(f"TinyLlama not downloaded at {p}")
    cfg = EngineConfig(model_path=str(p), dtype=torch.float32)
    eng = Engine(cfg)
    yield eng
    eng.shutdown()


@pytest.mark.integration
def test_engine_generates_one_token(engine):
    out = engine.generate(["Hello"], max_new_tokens=1)
    assert isinstance(out, list) and len(out) == 1
    assert isinstance(out[0], list) and len(out[0]) == 1
    # Token 29892 is ',' in the TinyLlama (Llama) tokenizer — the canonical
    # completion of "Hello" is ", World!" so the first token is ','.
    assert out[0][0] == 29892, f"Expected 29892 (','), got {out[0][0]}"


@pytest.mark.integration
def test_engine_generates_hello_world(engine):
    out = engine.generate(["Hello"], max_new_tokens=8)
    # First token must be ',' (the canonical completion of "Hello").
    # TinyLlama at 1.1B with greedy + no chat template often loops into
    # repetition after that ("Hello hello Hello..."), so we don't assert
    # semantic content beyond the first token — that's P3 (parity) territory.
    assert out[0][0] == 29892, f"first token should be ',' (29892), got {out[0][0]}"
    assert len(out[0]) == 8, f"should generate 8 tokens, got {len(out[0])}"
    text = engine.tokenizer.decode(out[0])
    assert isinstance(text, str) and len(text) > 0


@pytest.mark.integration
def test_engine_handles_multiple_prompts(engine):
    prompts = ["Hello", "The", "Once upon"]
    out = engine.generate(prompts, max_new_tokens=3)
    assert len(out) == 3
    assert all(len(t) == 3 for t in out)