"""AttentionLayer — ported from minisgl/layers/attention.py.

Splits the fused qkv output into q/k/v, applies optional q_norm/k_norm, applies
RoPE, then hands off to the active attention backend (which handles the paged
KV pool and the actual SDPA call).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from serving_llm.core import get_global_ctx

from .base import StateLessOP
from .rotary import get_rope

if TYPE_CHECKING:
    from serving_llm.layers import RMSNorm
    from serving_llm.models import RotaryConfig


class AttentionLayer(StateLessOP):
    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: "RotaryConfig",
        q_norm: "RMSNorm | None" = None,
        k_norm: "RMSNorm | None" = None,
    ):
        assert num_qo_heads % num_kv_heads == 0
        self.layer_id = layer_id
        self.head_dim = head_dim
        # tp_size=1, so no div_even.
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.qo_attn_dim = self.num_qo_heads * head_dim
        self.kv_attn_dim = self.num_kv_heads * head_dim
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=tuple(rotary_config.scaling.items()) if rotary_config.scaling else None,
        )
        self.q_norm = q_norm
        self.k_norm = k_norm

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q, k, v = qkv.split([self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim], dim=-1)
        # Reshape q/k/v from flat [num_tokens, num_heads*head_dim] to
        # [num_tokens, num_heads, head_dim]. (mini-sglang passes the flat form
        # to FlashInfer, which handles the reshape internally.)
        q = q.view(-1, self.num_qo_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            self.q_norm.forward_inplace(q)
        if self.k_norm is not None:
            self.k_norm.forward_inplace(k)
        q, k = self.rotary.forward(ctx.batch.positions, q, k)
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.view(-1, self.qo_attn_dim)


__all__ = ["AttentionLayer"]