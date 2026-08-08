"""Activation fusions — from-scratch torch (no flashinfer).

silu_and_mul: x[:, 0] * sigmoid(x[:, 0]) * x[:, 1]   (SwiGLU)
gelu_and_mul: gelu(x[:, 0]) * x[:, 1]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    result = F.silu(gate) * up
    if out is not None:
        out.copy_(result)
        return out
    return result


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    result = F.gelu(gate) * up
    if out is not None:
        out.copy_(result)
        return out
    return result


__all__ = ["silu_and_mul", "gelu_and_mul"]