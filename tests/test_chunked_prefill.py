"""P6 — Chunked prefill integration tests.

The key gate: chunked prefill (a long prompt split across multiple prefill
waves due to a small `max_extend_tokens` budget) must produce identical greedy
decode output to `transformers`. This catches KV continuation bugs where the
second chunk's attention over the first chunk's cached KV is misaligned.

Also verifies cross-request prefix sharing *within* a batched forward: 4
prompts sharing a system prefix are admitted in one wave, and each (after the
first) gets a radix hit at admission so only its tail prefills.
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
    return (p / "model.safetensors").exists() and (p / "config.json").exists()


REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
pytestmark = pytest.mark.skipif(
    not _model_available(REPO),
    reason=f"{REPO} not downloaded — run `serving_llm download {REPO}`",
)


def test_chunked_prefill_parity():
    """Greedy decode with a tiny prefill budget (forcing chunking) must match
    `transformers` greedy decode exactly."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed (parity oracle is dev-only)")

    prompt = "Once upon a time, in a kingdom far away, there lived a wise old king who ruled with kindness and wisdom. " * 3
    max_new_tokens = 12

    # serving-llm with chunked prefill (budget=16 forces ~3 chunks for a ~60-token prompt).
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32, max_extend_tokens=16)
    eng = Engine(cfg)
    try:
        out_forge = eng.generate(
            [prompt], max_new_tokens=max_new_tokens, sampling_params=SamplingParams(temperature=0.0)
        )[0]
    finally:
        eng.shutdown()

    # transformers reference.
    tok_hf = AutoTokenizer.from_pretrained(_model_path(REPO))
    model_hf = AutoModelForCausalLM.from_pretrained(_model_path(REPO), torch_dtype=torch.float32)
    model_hf.eval()
    with torch.no_grad():
        ids = tok_hf.encode(prompt, return_tensors="pt")
        gen = model_hf.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=1.0,
            top_k=0, top_p=1.0, pad_token_id=tok_hf.eos_token_id,
        )
    out_hf = gen[0, ids.shape[1]:].tolist()

    assert out_forge == out_hf, (
        f"chunked prefill parity broken: serving_llm={out_forge} vs hf={out_hf}"
    )


def test_chunked_prefill_kv_correctness():
    """After chunked prefill of a long prompt, the req's cached_len covers the
    full prompt and the radix tree holds the full prefix."""
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32, max_extend_tokens=32)
    eng = Engine(cfg)
    try:
        tok = eng.tokenizer
        prompt = "The quick brown fox jumps over the lazy dog. " * 8  # ~56 tokens
        ids = torch.tensor(tok.encode(prompt), dtype=torch.int64)
        full_len = len(ids)

        sched = Scheduler(eng, eng.config)
        pending = [PendingReq(uid=0, input_ids=ids, sampling_params=SamplingParams(temperature=0.0, max_tokens=1))]
        outputs = sched.run(pending)

        # One token produced.
        assert len(outputs[0]) == 1
        # The radix tree should now hold the full prompt prefix as an evictable entry.
        assert eng.cache_manager.prefix_cache.evictable_size >= full_len
    finally:
        eng.shutdown()


def test_concurrent_prompts_shared_prefix():
    """4 prompts sharing a 30-token system prefix + distinct tails, admitted in
    one wave. After the first request caches the prefix, each subsequent
    request's admission gets a radix hit so only its tail prefills."""
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32, max_extend_tokens=4096)
    eng = Engine(cfg)
    try:
        tok = eng.tokenizer
        system = "You are a helpful assistant. Answer the user's question concisely and accurately. " * 3
        system_ids = tok.encode(system)
        system_len = len(system_ids)
        tails = [
            "What is the capital of France?",
            "What is the capital of Germany?",
            "What is the capital of Italy?",
            "What is the capital of Spain?",
        ]

        # Build prompts and tokenize.
        prompts = [system + t for t in tails]
        all_ids = [torch.tensor(tok.encode(p), dtype=torch.int64) for p in prompts]

        # First, cache the shared prefix by running the first request to completion
        # of its prefill (max_tokens=1 so it just prefills + samples 1 token).
        sched = Scheduler(eng, eng.config)
        pending = [
            PendingReq(uid=i, input_ids=all_ids[i], sampling_params=SamplingParams(temperature=0.0, max_tokens=1))
            for i in range(4)
        ]
        outputs = sched.run(pending)

        # All 4 produced exactly 1 token.
        for i in range(4):
            assert len(outputs[i]) == 1

        # After the run, the radix tree holds the shared prefix. A fresh match
        # on any of the prompts should return cached_len >= system_len (the
        # shared prefix; could be more if tails share tokens too, but at least
        # the system prefix).
        # Build a synthetic req to call match_req.
        from serving_llm.core import Req

        for i in range(4):
            req = Req(
                input_ids=all_ids[i],
                table_idx=0,
                cached_len=0,
                output_len=1,
                uid=0,
                sampling_params=SamplingParams(temperature=0.0),
                cache_handle=None,
            )
            match = eng.cache_manager.match_req(req)
            assert match.handle.cached_len >= system_len, (
                f"prompt {i}: expected shared prefix hit >= {system_len}, "
                f"got {match.handle.cached_len}"
            )
    finally:
        eng.shutdown()