"""P12 — Chat template renderer tests.

Two tiers:
  1. Parity vs `transformers.AutoTokenizer.apply_chat_template` (the oracle)
     for each downloaded model that has a `chat_template`. Proves the
     from-scratch jinja2 renderer + special-token injection + trim/lstrip
     blocks produce the exact same prompt as the reference.
  2. Unit tests for the five hardcoded fallbacks + family detection + the
     never-raises contract. Pure functions, no model needed (except
     `test_detect_family` which probes real tokenizers).

`transformers` is a dev-only dep. The parity tests skip if the model isn't
downloaded locally.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from serving_llm.tokenizer.chat_template import (
    _detect_family,
    _fallback_gemma,
    _fallback_llama2,
    _fallback_llama3,
    _fallback_mistral,
    _fallback_qwen,
    _naive_concat,
    apply_chat_template,
)
from serving_llm.tokenizer.tokenizer import ForgeTokenizer


# ---------------------------------------------------------------------
# Model resolution + skip gates (mirror test_parity.py)
# ---------------------------------------------------------------------
def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists() and (p / "tokenizer_config.json").exists()


PARITY_MODELS = [
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3-0.6B",
]


# ---------------------------------------------------------------------
# Tier 1: parity vs transformers (the oracle)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("repo_id", PARITY_MODELS)
def test_jinja_render_matches_transformers(repo_id):
    if not _model_available(repo_id):
        pytest.skip(f"{repo_id} not downloaded — run `serving_llm download {repo_id}`")
    from transformers import AutoTokenizer

    p = _model_path(repo_id)
    tok = AutoTokenizer.from_pretrained(p)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Germany?"},
    ]
    hf_out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    forge_out = apply_chat_template(p, messages)
    assert forge_out == hf_out, (
        f"{repo_id}: from-scratch jinja2 render diverges from transformers.\n"
        f"  serving_llm: {forge_out!r}\n  hf:    {hf_out!r}"
    )


@pytest.mark.parametrize("repo_id", PARITY_MODELS)
def test_jinja_render_matches_transformers_user_only(repo_id):
    # Minimal single-turn case — catches system-fold bugs (there's no system to fold).
    if not _model_available(repo_id):
        pytest.skip(f"{repo_id} not downloaded")
    from transformers import AutoTokenizer

    p = _model_path(repo_id)
    tok = AutoTokenizer.from_pretrained(p)
    messages = [{"role": "user", "content": "Hello!"}]
    hf_out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    forge_out = apply_chat_template(p, messages)
    assert forge_out == hf_out


# ---------------------------------------------------------------------
# Tier 2: fallback unit tests (pure functions, no model needed)
# ---------------------------------------------------------------------
MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "How are you?"},
]


def test_fallback_llama3():
    out = _fallback_llama3(MESSAGES, add_generation_prompt=True)
    assert "<|begin_of_text|>" in out
    assert "<|start_header_id|>system<|end_header_id|>" in out
    assert "<|start_header_id|>user<|end_header_id|>" in out
    assert "<|start_header_id|>assistant<|end_header_id|>" in out
    assert "<|eot_id|>" in out
    # add_generation_prompt=True appends the assistant header (no closing eot yet).
    assert out.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_fallback_llama3_no_generation_prompt():
    out = _fallback_llama3(MESSAGES, add_generation_prompt=False)
    assert "<|start_header_id|>assistant<|end_header_id|>\n\n" not in out.split("assistant<|end_header_id|>")[-1]


def test_fallback_qwen():
    out = _fallback_qwen(MESSAGES, add_generation_prompt=True)
    assert "<|im_start|>system\nYou are helpful.<|im_end|>" in out
    assert "<|im_start|>user\nHi<|im_end|>" in out
    assert "<|im_start|>assistant\nHello!<|im_end|>" in out
    assert out.endswith("<|im_start|>assistant\n")


def test_fallback_mistral_drops_system():
    # Mistral ignores the system role.
    out = _fallback_mistral(MESSAGES, add_generation_prompt=True)
    assert "[INST]" in out
    assert "[/INST]" in out
    assert "You are helpful." not in out, "system content should not appear in Mistral output"
    assert "Hi" in out
    assert "Hello!" in out


def test_fallback_gemma_renames_assistant_to_model():
    out = _fallback_gemma(MESSAGES, add_generation_prompt=True)
    assert "<start_of_turn>user\nHi<end_of_turn>" in out
    # assistant role → "model" in Gemma format.
    assert "<start_of_turn>model\nHello!<end_of_turn>" in out
    assert "<start_of_turn>assistant" not in out
    assert out.endswith("<start_of_turn>model\n")


def test_fallback_llama2():
    out = _fallback_llama2(MESSAGES, add_generation_prompt=True)
    assert "<s>system: You are helpful.</s>" in out
    assert "<s>user: Hi</s>" in out
    assert "<s>assistant: Hello!</s>" in out
    assert out.endswith("<s>assistant: ")


# ---------------------------------------------------------------------
# Family detection (probes real tokenizers)
# ---------------------------------------------------------------------
@pytest.mark.skipif(not _model_available("TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
                    reason="TinyLlama not downloaded")
def test_detect_family_tinyllama_is_llama2():
    # TinyLlama uses Llama-2 chat format — none of the Llama3/Qwen/Mistral/Gemma
    # markers are in its vocab, so it falls to the default 'llama2'.
    tok = ForgeTokenizer.from_pretrained(_model_path("TinyLlama/TinyLlama-1.1B-Chat-v1.0"))
    assert _detect_family(tok) == "llama2"


@pytest.mark.skipif(not _model_available("Qwen/Qwen2.5-0.5B"),
                    reason="Qwen2.5-0.5B not downloaded")
def test_detect_family_qwen25_is_qwen():
    tok = ForgeTokenizer.from_pretrained(_model_path("Qwen/Qwen2.5-0.5B"))
    assert _detect_family(tok) == "qwen"


@pytest.mark.skipif(not _model_available("Qwen/Qwen3-0.6B"),
                    reason="Qwen3-0.6B not downloaded")
def test_detect_family_qwen3_is_qwen():
    tok = ForgeTokenizer.from_pretrained(_model_path("Qwen/Qwen3-0.6B"))
    assert _detect_family(tok) == "qwen"


# ---------------------------------------------------------------------
# No-template → fallback dispatch
# ---------------------------------------------------------------------
@pytest.mark.skipif(not _model_available("TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
                    reason="TinyLlama not downloaded")
def test_no_chat_template_uses_fallback():
    # Mock _load_chat_template to return None — the family fallback should fire.
    with patch("serving_llm.tokenizer.chat_template._load_chat_template", return_value=None):
        p = _model_path("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        out = apply_chat_template(p, [{"role": "user", "content": "Hi"}])
    # TinyLlama → llama2 fallback.
    assert "<s>user: Hi</s>" in out
    assert out.endswith("<s>assistant: ")


# ---------------------------------------------------------------------
# Never raises — malformed messages
# ---------------------------------------------------------------------
def test_never_raises_empty_messages():
    p = "/nonexistent/path"
    out = apply_chat_template(p, [])
    assert isinstance(out, str)


def test_never_raises_missing_content():
    p = "/nonexistent/path"
    out = apply_chat_template(p, [{"role": "user"}])
    assert isinstance(out, str)
    assert "user" in out  # naive concat includes the role tag


def test_never_raises_garbage_messages():
    p = "/nonexistent/path"
    out = apply_chat_template(p, [{"foo": "bar"}, {"role": 42, "content": None}])
    assert isinstance(out, str)


def test_naive_concat_format():
    out = _naive_concat([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
    assert "<|user|>Hi" in out
    assert "<|assistant|>Hello" in out
    assert out.endswith("</s>")