"""EngineConfig — ported from minisgl/engine/config.py, TP=1 (no distributed)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from typing import List

import torch


def _has_config_json(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "config.json"))


def _join(path: str, *parts: str) -> str:
    return os.path.join(path, *parts)


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    dtype: torch.dtype = torch.float16
    # "cpu" (default), "cuda", "cuda:0", "mps". The compute path is PyTorch
    # ops that dispatch per-tensor-device, so single-GPU is tensor placement
    # work — no custom kernels, no CUDA graphs, no TP (deferred to later tiers).
    device: str = "cpu"
    max_running_req: int = 256
    attention_backend: str = "cpu_sdpa"
    page_size: int = 1
    max_seq_len_override: int | None = None
    # Number of pages in the KV pool. None = size from total_mem budget (P5).
    # For P2 we just give it a big enough default.
    num_pages: int | None = None
    # Prefix cache type. "radix" is the only option in P5; the field exists so
    # P6 can plug in a naive/no-reuse ablation without touching EngineConfig.
    cache_type: str = "radix"
    # Per-step prefill token budget (P6 chunked prefill). A prompt longer than
    # this is split across multiple prefill waves.
    max_extend_tokens: int = 4096
    # P10 overlap scheduling: run a two-thread pipeline (compute thread runs
    # model.forward() while the scheduler thread processes the previous step's
    # output + schedules the next batch). Opt-in — the win on CPU is small
    # (~5-15%) because the GIL is still held during the scheduler's Python
    # phases. Default off (normal_loop).
    overlap: bool = False

    @cached_property
    def hf_config(self):
        # Read config.json directly. We avoid `transformers.AutoConfig` so the
        # production install doesn't pull transformers in — it's only used as
        # the parity oracle in tests/test_parity.py.
        import json
        from serving_llm.hf.download import download_model
        from types import SimpleNamespace

        p = self.model_path
        if not _has_config_json(p):
            p = str(download_model(p))
        cfg_path = _join(p, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            return SimpleNamespace(**json.load(f))

    @cached_property
    def model_config(self):
        from serving_llm.models import ModelConfig
        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position


__all__ = ["EngineConfig"]