"""Linear layers — ported from minisgl/layers/linear.py, TP=1 (no sharding, no all_reduce).

With tp_size=1, every "Parallel" variant collapses to a plain F.linear call on the
full weight. We keep the distinct class names so the model code reads the same as
mini-sglang (and a future CUDA/TP backend can swap impls without touching models).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .base import BaseOP


class _LinearImpl(BaseOP):
    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LinearReplicated(_LinearImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        super().__init__(input_size, output_size, input_size, output_size, has_bias)


class LinearColParallelMerged(_LinearImpl):
    """Multiple output sizes concatenated into one fused projection (e.g. qkv)."""
    def __init__(self, input_size: int, output_sizes: List[int], has_bias: bool):
        output_size = sum(output_sizes)
        super().__init__(input_size, output_size, input_size, output_size, has_bias)


class LinearQKVMerged(_LinearImpl):
    """Fused QKV projection. Layout: [q_heads * head_dim, kv_heads * head_dim * 2]."""
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        super().__init__(full_isize, full_osize, full_isize, full_osize, has_bias)


class LinearOProj(_LinearImpl):
    """Output projection. With tp_size=1, identical to LinearReplicated."""
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        super().__init__(input_size, output_size, input_size, output_size, has_bias)


class LinearRowParallel(_LinearImpl):
    """Down projection. With tp_size=1, identical to LinearReplicated."""
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        super().__init__(input_size, output_size, input_size, output_size, has_bias)


__all__ = [
    "LinearReplicated",
    "LinearColParallelMerged",
    "LinearQKVMerged",
    "LinearOProj",
    "LinearRowParallel",
]