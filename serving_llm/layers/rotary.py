"""Rotary position embedding — from-scratch torch (no flashinfer).

Uses the rotate_half formulation (same as HF transformers):
  freqs = positions * inv_freq
  cos, sin = freqs.cos(), freqs.sin()
  rotate_half(x) = concat(-x[..., d/2:], x[..., :d/2])
  q_rot = q * cos + rotate_half(q) * sin

The cos/sin cache is precomputed up to max_position_embeddings and indexed
by `positions` (an int64 tensor of per-token positions, supplied by the batch).

Supports the same rope_scaling variants as minisgl: default, llama3, yarn.
"""
from __future__ import annotations

import functools
import math
from typing import Any, Callable, Dict, Tuple

import torch

from .base import StateLessOP


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(StateLessOP):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        post_process: "Callable[[torch.Tensor], torch.Tensor] | None" = None,
    ) -> None:
        self.head_size = head_size
        assert rotary_dim == head_size, "serving-llm v1 only supports rotary_dim == head_size"
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        if post_process is not None:
            inv_freq = post_process(inv_freq)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        # _ prefix → not part of state_dict (matches BaseOP convention).
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)
        # Every layer shares this object and one positions tensor per step.
        self._step: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # mini-sglang asserts head_size in [64, 128, 256, 512] for FlashInfer's
        # benefit; the rotate-half formulation serving-llm uses works for any head_size,
        # so we drop that constraint.

    def forward(
        self,
        positions: torch.Tensor,  # [num_tokens], int64
        query: torch.Tensor,      # [num_tokens, num_qo_heads, head_dim]
        key: torch.Tensor,        # [num_tokens, num_kv_heads, head_dim]
    ) -> "Tuple[torch.Tensor, torch.Tensor]":
        if self._step is None or self._step[0] is not positions or self._step[1].device != query.device:
            self._step = (positions, *self._cos_sin(positions, query.device))
        _, cos, sin = self._step

        q_rot = query * cos + _rotate_half(query) * sin
        k_rot = key * cos + _rotate_half(key) * sin
        # The FP32 trig cache promotes both products. Restore the projection
        # dtype before index_copy_ into the KV pool and attention with V.
        return q_rot.to(query.dtype), k_rot.to(key.dtype)

    def _cos_sin(
        self, positions: torch.Tensor, device: torch.device
    ) -> "Tuple[torch.Tensor, torch.Tensor]":
        # positions may be on cpu (scheduler builds it there); keep cache on the
        # same device as the query so indexing + arithmetic don't cross devices.
        cache = self._cos_sin_cache
        if cache.device != device:
            cache = cache.to(device)
            self._cos_sin_cache = cache
        cos_sin = cache[positions.to(cache.device)]  # [num_tokens, head_dim]
        # Cache stores cos in the first half and sin in the second half, each
        # of length head_dim/2. The rotate_half formulation needs cos/sin
        # broadcast to the full head_dim, so we duplicate each half.
        half = self.head_size // 2
        cos_half = cos_sin[..., :half]   # [num_tokens, head_dim/2]
        sin_half = cos_sin[..., half:]
        cos = torch.cat([cos_half, cos_half], dim=-1).unsqueeze(1)  # [num_tokens, 1, head_dim]
        sin = torch.cat([sin_half, sin_half], dim=-1).unsqueeze(1)
        return cos, sin


def _get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: "Dict[str, Any] | None" = None,
) -> RotaryEmbedding:
    if rope_scaling is None:
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)

    match rope_scaling["rope_type"]:
        case "default":
            return RotaryEmbedding(head_dim, rotary_dim, max_position, base)

        case "llama3":
            scaling_factor: float = rope_scaling["factor"]
            low_freq_factor: float = rope_scaling["low_freq_factor"]
            high_freq_factor: float = rope_scaling["high_freq_factor"]
            original_max_position: int = rope_scaling["original_max_position_embeddings"]

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                wave_len = 2 * math.pi / inv_freq
                if low_freq_factor == high_freq_factor:
                    return torch.where(
                        wave_len < original_max_position / high_freq_factor,
                        inv_freq,
                        inv_freq / scaling_factor,
                    )
                delta = high_freq_factor - low_freq_factor
                smooth = (original_max_position / wave_len - low_freq_factor) / delta
                smooth = torch.clamp(smooth, 0, 1)
                factor = (1 - smooth) / scaling_factor + smooth
                return factor * inv_freq

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

        case "yarn":
            factor: float = rope_scaling["factor"]
            beta_fast: float = rope_scaling.get("beta_fast", 32.0)
            beta_slow: float = rope_scaling.get("beta_slow", 1.0)
            orig_max_pos: int = rope_scaling["original_max_position_embeddings"]

            def _find_correction_dim(num_rotations: float) -> float:
                return rotary_dim * math.log(orig_max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

            low = max(math.floor(_find_correction_dim(beta_fast)), 0)
            high = min(math.ceil(_find_correction_dim(beta_slow)), rotary_dim // 2 - 1)

            def post_process(inv_freq: torch.Tensor) -> torch.Tensor:
                ramp = torch.clamp(
                    (torch.arange(rotary_dim // 2, dtype=torch.float32) - low) / max(high - low, 1),
                    0, 1,
                )
                return (inv_freq / factor) * ramp + inv_freq * (1 - ramp)

            return RotaryEmbedding(head_dim, rotary_dim, max_position, base, post_process)

    raise ValueError(f"Unsupported rope_scaling: {rope_scaling}")


@functools.cache
def get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: "Tuple[Tuple[str, Any], ...] | None" = None,
) -> RotaryEmbedding:
    rope_map = dict(rope_scaling) if rope_scaling is not None else None
    return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)


__all__ = ["get_rope", "RotaryEmbedding"]