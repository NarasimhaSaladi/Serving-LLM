"""P7 — LLM offline API tests.

Verifies the `LLM.generate()` user-facing API returns `GenerateOutput` with
both `.text` and `.token_ids`, supports per-prompt and broadcast
`SamplingParams`, and respects `max_new_tokens`.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.core import SamplingParams
from serving_llm.llm import GenerateOutput, LLM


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


def test_llm_returns_text_and_token_ids():
    llm = LLM(_model_path(REPO), dtype=torch.float32)
    try:
        outs = llm.generate(["Hello"], max_new_tokens=4, sampling_params=SamplingParams(temperature=0.0, ignore_eos=True))
        assert len(outs) == 1
        assert isinstance(outs[0], GenerateOutput)
        assert len(outs[0].token_ids) == 4
        assert all(isinstance(t, int) for t in outs[0].token_ids)
        assert isinstance(outs[0].text, str)
        assert len(outs[0].text) > 0
    finally:
        llm.shutdown()


def test_llm_per_prompt_sampling_params():
    llm = LLM(_model_path(REPO), dtype=torch.float32)
    try:
        sps = [SamplingParams(temperature=0.0, ignore_eos=True), SamplingParams(temperature=0.0, ignore_eos=True)]
        outs = llm.generate(["Hello", "World"], max_new_tokens=3, sampling_params=sps)
        assert len(outs) == 2
        assert len(outs[0].token_ids) == 3
        assert len(outs[1].token_ids) == 3
    finally:
        llm.shutdown()


def test_llm_broadcast_sampling_params():
    llm = LLM(_model_path(REPO), dtype=torch.float32)
    try:
        outs = llm.generate(
            ["Hello", "World", "Foo"],
            max_new_tokens=2,
            sampling_params=SamplingParams(temperature=0.0, ignore_eos=True),
        )
        assert len(outs) == 3
        for o in outs:
            assert len(o.token_ids) == 2
    finally:
        llm.shutdown()


def test_llm_output_length_respects_max_new_tokens():
    llm = LLM(_model_path(REPO), dtype=torch.float32)
    try:
        outs = llm.generate(["Hello"], max_new_tokens=5, sampling_params=SamplingParams(temperature=0.0, ignore_eos=True))
        assert len(outs[0].token_ids) == 5
    finally:
        llm.shutdown()


def test_llm_per_prompt_length_mismatch_raises():
    llm = LLM(_model_path(REPO), dtype=torch.float32)
    try:
        with pytest.raises(ValueError, match="sampling_params list length"):
            llm.generate(
                ["Hello", "World"],
                max_new_tokens=2,
                sampling_params=[SamplingParams(temperature=0.0)],
            )
    finally:
        llm.shutdown()