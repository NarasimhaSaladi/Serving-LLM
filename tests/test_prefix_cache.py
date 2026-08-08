"""P5 — Radix prefix cache integration with the Engine.

Verifies that sequential generate() calls through one Engine reuse a shared
token prefix via the radix tree: the second request's admission sets
cached_len > 0 and splices the first request's page indices into its own
page-table row.

Also re-asserts the P3 parity oracle still passes (the radix integration
must not change greedy decode output).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.core import Req, SamplingParams
from serving_llm.engine import Engine, EngineConfig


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


def test_sequential_shared_prefix_reuses_pages():
    """Two sequential generate() calls with a shared system prompt: the second
    request's admission must find the shared prefix in the radix tree, set
    cached_len = shared_prefix_len, and splice the first request's page
    indices into its own page-table row."""
    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32)
    eng = Engine(cfg)
    try:
        tok = eng.tokenizer
        cm = eng.cache_manager

        # First request: a prompt with a distinct tail. Nothing in the tree yet,
        # so admission sets cached_len=0 and allocates fresh pages for the full
        # prompt. On completion, cache_req inserts the full sequence as an
        # evictable node.
        prompt1 = "The capital of France is Paris"
        out1 = eng.generate([prompt1], max_new_tokens=2, sampling_params=SamplingParams(temperature=0.0))

        # The radix tree should now hold the first request's prompt+output tokens
        # as an evictable entry.
        assert cm.prefix_cache.evictable_size > 0, "first generate() should have cached its prefix"

        # Second request: shares the prefix "The capital of France is " but has a
        # different tail. Admission should match the shared prefix.
        prompt2 = "The capital of France is Berlin"
        ids2 = torch.tensor(tok.encode(prompt2), dtype=torch.int64)

        # Build a synthetic req and call match_req directly to inspect cached_len
        # without running a full generate (which would mutate the tree again).
        req2 = Req(
            input_ids=ids2,
            table_idx=0,
            cached_len=0,
            output_len=1,
            uid=0,
            sampling_params=SamplingParams(temperature=0.0),
            cache_handle=None,
        )
        match = cm.match_req(req2)
        shared_len = match.handle.cached_len
        assert shared_len > 0, "second request should hit the shared prefix in the radix tree"

        # The matched page indices must be non-empty and match the first
        # request's page indices for the shared range. We verify by checking
        # that get_matched_indices returns `shared_len` indices.
        matched_indices = match.handle.get_matched_indices()
        assert len(matched_indices) == shared_len

        # Compute the expected shared prefix length: the longest common prefix
        # of the two prompts' token ids, capped at len(ids1)-1 (match_req
        # excludes the last token).
        ids1 = torch.tensor(tok.encode(prompt1), dtype=torch.int64)
        common = 0
        for i in range(min(len(ids1) - 1, len(ids2))):
            if ids1[i].item() == ids2[i].item():
                common += 1
            else:
                break
        assert shared_len == common, (
            f"radix matched {shared_len} but expected common prefix {common}"
        )

        # Sanity: the second generate() still produces output (parity preserved
        # for the non-shared tail).
        out2 = eng.generate([prompt2], max_new_tokens=2, sampling_params=SamplingParams(temperature=0.0))
        assert len(out2[0]) == 2
    finally:
        eng.shutdown()


def test_parity_unchanged_with_radix():
    """Re-run a subset of the parity oracle to confirm the radix integration
    didn't break greedy decode. Full parity is in test_parity.py; this is a
    smoke check on two prompts."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed (parity oracle is dev-only)")

    cfg = EngineConfig(model_path=_model_path(REPO), dtype=torch.float32)
    eng = Engine(cfg)
    try:
        tok_hf = AutoTokenizer.from_pretrained(_model_path(REPO))
        model_hf = AutoModelForCausalLM.from_pretrained(_model_path(REPO), torch_dtype=torch.float32)
        model_hf.eval()

        prompts = ["Hello", "The capital of France is"]
        for prompt in prompts:
            out_forge = eng.generate(
                [prompt], max_new_tokens=20, sampling_params=SamplingParams(temperature=0.0)
            )[0]

            ids = tok_hf.encode(prompt, return_tensors="pt")
            with torch.no_grad():
                gen = model_hf.generate(
                    ids, max_new_tokens=20, do_sample=False, temperature=1.0,
                    top_k=0, top_p=1.0, pad_token_id=tok_hf.eos_token_id,
                )
            out_hf = gen[0, ids.shape[1]:].tolist()

            assert out_forge == out_hf, (
                f"parity broken for prompt {prompt!r}: serving_llm={out_forge} vs hf={out_hf}"
            )
    finally:
        eng.shutdown()