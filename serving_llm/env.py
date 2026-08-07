"""Environment-variable knobs for serving-llm.

Centralized so tests and CLI can override behavior without code changes.
"""
from __future__ import annotations

import os


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


class ENV:
    """Process-wide env flags. Read at call sites, not cached, so that
    tests can monkeypatch os.environ between runs."""

    # Number of threads PyTorch BLAS uses for matmul. Defaults to os.cpu_count().
    NUM_THREADS: int = _env_int("FORGE_NUM_THREADS", os.cpu_count() or 1)

    # Disable overlap scheduling — useful for ablation / debugging.
    DISABLE_OVERLAP_SCHEDULING: bool = _env_bool("FORGE_DISABLE_OVERLAP_SCHEDULING", False)

    # Force a specific attention backend ("cpu_sdpa" or "auto"). v1 only has
    # cpu_sdpa; the env var exists so the CUDA backend (when added) can be
    # selected without code changes.
    ATTENTION_BACKEND: str | None = os.environ.get("FORGE_ATTENTION_BACKEND")

    # Default cache directory for downloaded models. None → HF default
    # (~/.cache/huggingface on Linux/Mac, %USERPROFILE%\.cache\huggingface on Windows).
    HF_CACHE: str | None = os.environ.get("FORGE_HF_CACHE")

    # KV cache dtype override. None → model dtype (usually fp16/bf16).
    KV_CACHE_DTYPE: str | None = os.environ.get("FORGE_KV_CACHE_DTYPE")

    # Page size for the paged KV cache (tokens per page). 1 = no paging benefit
    # but simplest. 16/32/64 = standard production values.
    PAGE_SIZE: int = _env_int("FORGE_PAGE_SIZE", 1)