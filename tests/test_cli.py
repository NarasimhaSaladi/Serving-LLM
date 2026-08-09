"""P12 — CLI chat REPL tests.

Tests the `run_turn` helper (the non-interactive core of `chat_repl`) without
driving `prompt_toolkit` — interactive input is not testable from pytest.

Two gates:
  1. `test_run_turn_matches_batcher_non_streaming` — the streaming `run_turn`
     path produces the same token ids as a non-streaming `batcher.submit` on
     the same prompt. Same equivalence pattern as P11's
     `test_streaming_matches_non_streaming`.
  2. `test_run_turn_streams_incrementally` — the streamed text preserves
     spaces (the full-list decode + delta extraction fix; single-token
     `decode([tok_id])` would drop them for BPE tokenizers).

Skipped if TinyLlama isn't downloaded locally.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.cli import run_turn
from serving_llm.core import SamplingParams
from serving_llm.engine import EngineConfig
from serving_llm.llm import LLM
from serving_llm.server import Batcher
from serving_llm.tokenizer.chat_template import apply_chat_template


def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists()


TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

pytestmark = pytest.mark.skipif(
    not _model_available(TINYLLAMA),
    reason=f"{TINYLLAMA} not downloaded — run `serving_llm download {TINYLLAMA}`",
)


@pytest.fixture(scope="module")
def srv():
    """One LLM + Batcher for the whole module. Building the LLM loads weights
    (~10s), so we share it. The Batcher's background thread drives the
    scheduler for both the streaming and non-streaming paths."""
    p = _model_path(TINYLLAMA)
    cfg = EngineConfig(model_path=p, dtype=torch.float32)
    llm = LLM(p, dtype=torch.float32)
    batcher = Batcher(llm, cfg, max_running_req=8)
    yield {"llm": llm, "tokenizer": llm.tokenizer, "batcher": batcher, "model_path": p}
    batcher.shutdown()
    llm.shutdown()


def test_run_turn_matches_batcher_non_streaming(srv):
    """The streaming `run_turn` path produces the same token ids as a
    non-streaming `batcher.submit` on the same rendered prompt."""
    batcher = srv["batcher"]
    tokenizer = srv["tokenizer"]
    model_path = srv["model_path"]

    sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    messages = [{"role": "user", "content": "The capital of France is"}]

    # Non-streaming via the batcher: render once, tokenize, submit.
    prompt_str = apply_chat_template(model_path, messages)
    prompt_ids = torch.tensor(tokenizer.encode(prompt_str), dtype=torch.int64)
    item_ns = batcher.submit(prompt_ids, sp, streaming=False)
    token_ids_ns = item_ns.future.result(timeout=120)

    # Streaming via run_turn (re-renders the template internally → same prompt).
    token_ids_s = run_turn(batcher, tokenizer, model_path, messages, sp)

    assert token_ids_s == token_ids_ns, (
        f"streaming {token_ids_s} != non-streaming {token_ids_ns}\n"
        f"  streamed text: {tokenizer.decode(token_ids_s)!r}\n"
        f"  non-streamed:  {tokenizer.decode(token_ids_ns)!r}"
    )


def test_run_turn_streams_incrementally(srv):
    """The streamed text preserves spaces — the full-list decode + delta
    extraction fix. Single-token decode([tok_id]) would produce
    'Onceuponatime' for BPE tokenizers."""
    batcher = srv["batcher"]
    tokenizer = srv["tokenizer"]
    model_path = srv["model_path"]

    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    messages = [{"role": "user", "content": "Once upon a time, there lived a"}]

    deltas: list[str] = []
    token_ids = run_turn(
        batcher, tokenizer, model_path, messages, sp,
        stream_callback=lambda d: deltas.append(d),
    )

    streamed_text = "".join(deltas)
    full_decode = tokenizer.decode(token_ids)

    # The streamed text must match the full decode (the delta extraction is
    # lossless — we decode the full list each step and emit only the new tail).
    assert streamed_text == full_decode, (
        f"streamed {streamed_text!r} != full decode {full_decode!r}"
    )
    # And the full decode should be non-empty.
    assert len(full_decode) > 0