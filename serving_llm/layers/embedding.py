"""Embedding + LM head — ported from minisgl/layers/embedding.py, TP=1.

With tp_size=1, VocabParallelEmbedding just indexes the full table.
ParallelLMHead, when tie_word_embeddings=True, shares weights with the embedding
(no separate lm_head.weight in the checkpoint).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from serving_llm.core import get_global_ctx

from .base import BaseOP


class VocabParallelEmbedding(BaseOP):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.tp_size = 1
        self.num_embeddings = num_embeddings
        self.weight = torch.empty(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Index into the embedding table. x: int64 [num_tokens].
        return F.embedding(x, self.weight)


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: "VocabParallelEmbedding | None" = None,
    ):
        super().__init__(num_embeddings, embedding_dim)
        self.bias = torch.empty(num_embeddings) if bias else None
        self.tied_embedding = tied_embedding
        assert (tied_embedding is not None) == tie_word_embeddings

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not self.tied_embedding:
            return super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        # Tied weights: drop any separate lm_head.weight/bias from the checkpoint.
        for k in (f"{prefix}.weight", f"{prefix}.bias"):
            state_dict.pop(k, None)

    def state_dict(self, *, prefix: str = "", result: Dict[str, torch.Tensor] | None = None) -> Dict[str, torch.Tensor]:
        if not self.tied_embedding:
            return super().state_dict(prefix=prefix, result=result)
        return {} if result is None else result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        if batch.is_prefill:
            # Only the last token per request contributes to the next-token logits.
            indices = batch.attn_metadata.get_last_indices(batch.size)
            x = x[indices].contiguous()
        module = self.tied_embedding or self
        return F.linear(x, module.weight, self.bias)


__all__ = ["VocabParallelEmbedding", "ParallelLMHead"]