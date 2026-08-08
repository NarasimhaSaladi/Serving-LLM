"""RMSNorm — from-scratch torch (no flashinfer).

We use a hand-rolled RMSNorm rather than torch.nn.functional.rms_norm so the
formula is explicit and easy to verify against the reference implementation:
  y = x / sqrt(mean(x^2) + eps) * weight

RMSNormFused adds the residual in the same op (matches minisgl's fused_add_rmsnorm
semantics used by LlamaDecoderLayer).
"""
from __future__ import annotations

import torch

from .base import BaseOP


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in fp32 for numerical stability, then cast back.
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(-1, keepdim=True)
        x_f = x_f * torch.rsqrt(var + self.eps)
        return (x_f.to(orig_dtype) * self.weight)

    def forward_inplace(self, x: torch.Tensor) -> None:
        # Used by AttentionLayer for q_norm/k_norm — operates on a [..., head_dim] view.
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(-1, keepdim=True)
        x_f = x_f * torch.rsqrt(var + self.eps)
        x.copy_(x_f.to(orig_dtype) * self.weight)


class RMSNormFused(BaseOP):
    """RMSNorm with an optional residual input.

    forward(x, residual=None):
      if residual is None: returns (rmsnorm(x), x)   — x becomes the new residual
      else: returns (rmsnorm(x + residual), x + residual)
    """

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self._rmsnorm(x), x
        new_residual = x + residual
        return self._rmsnorm(new_residual), new_residual

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(-1, keepdim=True)
        x_f = x_f * torch.rsqrt(var + self.eps)
        return x_f.to(orig_dtype) * self.weight