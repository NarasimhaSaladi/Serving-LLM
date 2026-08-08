"""P3 — Parity vs HuggingFace `transformers`.

This is the correctness oracle. For each (model, prompt) pair, we greedy-decode
20 tokens in both serving-llm and `transformers` and assert the token-id sequences match
exactly. Single-token success can hide RoPE/GQA/normalization bugs that compound
over many tokens — this test surfaces them.

Skipped if the model isn't downloaded locally; `transformers` is a dev-only dep.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from serving_llm.engine import Engine, EngineConfig
from serving_llm.core import SamplingParams


# Models to test (paths under the flat HF cache on Windows). Add more as they're
# supported (Qwen2 in P9, Mistral in P9, etc.).
def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    # Multi-shard models use model-00001-of-*.safetensors; single-shard use model.safetensors.
    # Exclude the consolidated checkpoint (full-precision merged file some repos ship alongside shards).
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists()


# (repo_id, is_supported) tuples. P9 adds Qwen2 and Qwen3 (dense, parity-validated).
PARITY_CASES = [
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", True),
    ("Qwen/Qwen2.5-0.5B", True),
    ("Qwen/Qwen3-0.6B", True),
]

# Five prompts of varying length / structure, designed to surface different bugs:
#   - short:      one-word completion
#   - medium:     a few-word context
#   - long:       multi-sentence context (RoPE position >32)
#   - system+user: structured prompt
#   - multi-turn: back-and-forth turns
PROMPTS = [
    "Hello",
    "The capital of France is",
    "Once upon a time, in a kingdom far away, there lived a wise old king who",
    "System: You are a helpful assistant.\nUser: What is 2+2?\nAssistant:",
    "User: Hi\nAssistant: Hello!\nUser: How are you?\nAssistant:",
]

MAX_NEW_TOKENS = 20


def _forge_decode(repo_id: str, prompt: str, max_new_tokens: int) -> list[int]:
    cfg = EngineConfig(model_path=_model_path(repo_id), dtype=torch.float32)
    eng = Engine(cfg)
    try:
        out = eng.generate([prompt], max_new_tokens=max_new_tokens, sampling_params=SamplingParams(temperature=0.0))
        return out[0]
    finally:
        eng.shutdown()


def _transformers_decode(repo_id: str, prompt: str, max_new_tokens: int) -> list[int]:
    """Greedy decode using HuggingFace transformers as the reference oracle."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = _model_path(repo_id)
    tok = AutoTokenizer.from_pretrained(p)
    # device_map requires `accelerate`; on CPU-only hosts the model lands on CPU
    # automatically, so we leave device_map unset.
    model = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        ids = tok.encode(prompt, return_tensors="pt")
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, pad_token_id=tok.eos_token_id)
    # Strip the input tokens — we only compare the generated ones.
    return out[0][ids.shape[-1]:].tolist()


@pytest.fixture(scope="module")
def _ensure_transformers():
    try:
        import transformers  # noqa: F401
    except ImportError:
        pytest.skip("transformers not installed (pip install -e .[dev])")


@pytest.mark.integration
@pytest.mark.parametrize("repo_id,supported", PARITY_CASES)
def test_greedy_parity_matches_transformers(repo_id, supported, _ensure_transformers):
    if not supported:
        pytest.skip(f"Model {repo_id} not supported in P3 (added in a later phase)")
    if not _model_available(repo_id):
        pytest.skip(f"{repo_id} not downloaded locally")

    failures = []
    for prompt in PROMPTS:
        expected = _transformers_decode(repo_id, prompt, MAX_NEW_TOKENS)
        actual = _forge_decode(repo_id, prompt, MAX_NEW_TOKENS)
        if actual != expected:
            # Find first divergence point for the failure message.
            n_match = 0
            for a, b in zip(actual, expected):
                if a == b:
                    n_match += 1
                else:
                    break
            failures.append((prompt, expected, actual, n_match))

    if failures:
        lines = [f"parity failures: {len(failures)}/{len(PROMPTS)} prompts"]
        for prompt, expected, actual, n_match in failures:
            lines.append(f"\n  prompt={prompt!r}")
            lines.append(f"    expected ({len(expected)} tokens, first divergence at {n_match}): {expected}")
            lines.append(f"    actual   ({len(actual)} tokens): {actual}")
        pytest.fail("\n".join(lines))


@pytest.mark.integration
def test_single_token_parity(_ensure_transformers):
    """A weaker check that runs even if the 20-token parity fails: the very
    first sampled token must match transformers exactly. This isolates whether
    a divergence is in the first forward (model/weights/RoPE) or in the decode
    loop (paged KV gather)."""
    repo_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    if not _model_available(repo_id):
        pytest.skip(f"{repo_id} not downloaded locally")
    for prompt in PROMPTS[:3]:  # just the first 3 for speed
        expected = _transformers_decode(repo_id, prompt, 1)
        actual = _forge_decode(repo_id, prompt, 1)
        assert actual == expected, (
            f"first-token mismatch for prompt {prompt!r}: "
            f"serving_llm={actual} transformers={expected}"
        )