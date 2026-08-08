"""Attention backend factory and exports."""
from __future__ import annotations

from .base import BaseAttnBackend, BaseAttnMetadata, HybridBackend
from .cpu_sdpa import CpuSdpaBackend, CpuSdpaMetadata


def create_attention_backend(backend: str, model_config) -> BaseAttnBackend:
    name = backend or "cpu_sdpa"
    if name in ("cpu_sdpa", "auto"):
        return CpuSdpaBackend(model_config)
    raise ValueError(f"Unknown attention backend: {name}")


__all__ = [
    "BaseAttnBackend",
    "BaseAttnMetadata",
    "HybridBackend",
    "CpuSdpaBackend",
    "CpuSdpaMetadata",
    "create_attention_backend",
]