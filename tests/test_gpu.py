"""GPU support smoke test (Tier 1 — single-GPU).

Gated on `torch.cuda.is_available()` — skips on CPU-only machines. The CPU
default path is exercised by the rest of the suite (test_parity, test_server,
test_cli, etc.); this test only verifies the `device="cuda"` path builds an
Engine, runs a forward, and returns tokens without exception.

We don't assert exact-match parity vs `transformers` here: fp16 attention on
CUDA can diverge from the fp32 CPU reference (different kernel paths, numerical
drift). The fp32 CPU parity oracle (test_parity.py) is the authoritative
correctness gate; this test is a shape + non-empty + no-exception smoke test
that proves the device plumbing works end-to-end.

Skipped if no CUDA OR if TinyLlama isn't downloaded locally.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from serving_llm.engine import Engine, EngineConfig
from serving_llm.core import SamplingParams


def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists()


TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA — GPU path tested on a GPU machine"),
    pytest.mark.skipif(not _model_available(TINYLLAMA), reason=f"{TINYLLAMA} not downloaded — run `serving_llm download {TINYLLAMA}`"),
    pytest.mark.slow,
    pytest.mark.integration,
]


def test_engine_runs_on_cuda():
    """Engine builds with device='cuda', generate runs, returns tokens.

    Shape + dtype + non-empty + no-exception. Not exact-match parity — fp16
    CUDA may diverge from fp32 CPU; the parity oracle (test_parity.py) gates
    correctness on CPU fp32."""
    p = _model_path(TINYLLAMA)
    cfg = EngineConfig(model_path=p, dtype=torch.float16, device="cuda")
    eng = Engine(cfg)
    try:
        assert eng.device.type == "cuda", f"eng.device={eng.device}, expected cuda"
        # BaseOP isn't nn.Module (no .parameters()), so check the KV pool +
        # page_table devices as proxy evidence that tensors landed on cuda.
        assert eng.kv_cache._kv_buffer.device.type == "cuda", "KV pool not on cuda"
        assert eng.page_table.device.type == "cuda", "page_table not on cuda"

        sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        out = eng.generate(["The capital of France is"], max_new_tokens=8, sampling_params=sp)

        assert isinstance(out, list) and len(out) == 1, f"expected [[...]], got {type(out)}"
        assert isinstance(out[0], list) and len(out[0]) == 8, (
            f"expected 8 token ids, got {len(out[0]) if out and isinstance(out[0], list) else out}"
        )
        assert all(isinstance(t, int) for t in out[0]), f"token ids must be ints, got {out[0]}"
    finally:
        eng.shutdown()