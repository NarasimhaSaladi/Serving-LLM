"""CpuSdpaBackend — from-scratch CPU attention via torch SDPA + paged-KV gather.

This is the heart of serving-llm's "from scratch" claim: no FlashInfer, no FlashAttention,
no Triton, no custom kernel. Just:
  1. store the freshly computed K/V into the paged pool via index_copy_;
  2. gather K/V back out per request using flat indices built from the page table;
  3. run torch.nn.functional.scaled_dot_product_attention per request;
  4. concat the per-request outputs.

GQA is handled by repeat_interleave-ing kv_heads up to q_heads before SDPA.
Causal masking is enabled for prefill (q_len <= k_len with bottom-right alignment).
For decode (q_len == 1) no mask is needed — every query position attends to all keys.

On CUDA, equal-length batches and all decode batches use a single SDPA call.
CPU batches and mixed-length prefill keep the per-request reference path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn.functional as F

from serving_llm.core import Batch, get_global_ctx

from .base import BaseAttnBackend, BaseAttnMetadata


@dataclass
class CpuSdpaMetadata(BaseAttnMetadata):
    # Per-request q (extend) and k (device) lengths.
    q_seq_lens: List[int]
    k_seq_lens: List[int]
    # Flat indices into the kv pool storage view, length = sum(k_seq_lens).
    # For request i, the slice [cu_k_lens[i] : cu_k_lens[i+1]] are the pool slot
    # indices for that request's K/V (positions 0..k_seq_lens[i]-1 in the sequence).
    kv_indices: torch.Tensor  # int64
    cu_q_lens: Sequence[int]
    cu_k_lens: Sequence[int]
    last_indices: torch.Tensor  # int64 [bs] — index of last q token per request in flat q
    is_decode: bool
    # Mixed-length CUDA decode only: pool slots padded to the longest request
    # (flat [bs * max_k_len]) and the mask that hides the padding.
    padded_indices: torch.Tensor | None = None
    padding_mask: torch.Tensor | None = None  # bool [bs, 1, 1, max_k_len]

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class CpuSdpaBackend(BaseAttnBackend):
    def __init__(self, config) -> None:
        self.config = config
        self.kv_cache = get_global_ctx().kv_cache
        # tp_size=1, so no div_even.
        self.num_qo_heads = config.num_qo_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.group_size = self.num_qo_heads // self.num_kv_heads

    def forward(
        self,
        q: torch.Tensor,  # [num_q_tokens, num_qo_heads, head_dim]
        k: torch.Tensor,  # [num_q_tokens, num_kv_heads, head_dim]
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:  # [num_q_tokens, num_qo_heads * head_dim]
        # 1) Store the new K/V into the paged pool at the slots for these tokens.
        self.kv_cache.store_kv(k, v, batch.out_loc, layer_id)

        metadata: CpuSdpaMetadata = batch.attn_metadata
        if metadata.padded_indices is not None:
            bs, idx = len(metadata.q_seq_lens), metadata.padded_indices
            q = q.reshape(bs, self.num_kv_heads, self.group_size, self.head_dim)
            k = self.kv_cache.k_storage(layer_id).index_select(0, idx)
            v = self.kv_cache.v_storage(layer_id).index_select(0, idx)
            k = k.view(bs, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bs, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=metadata.padding_mask)
            return out.reshape(bs, -1)
        if q.is_cuda and len(set(metadata.k_seq_lens)) == len(set(metadata.q_seq_lens)) == 1:
            bs = len(metadata.q_seq_lens)
            q_len, k_len = metadata.q_seq_lens[0], metadata.k_seq_lens[0]
            if q_len == 1:
                # Fold each group of query heads into SDPA's query axis.
                # Every query sees the same keys, so no KV expansion or mask.
                if k_len > 1:
                    idx = metadata.kv_indices
                    k = self.kv_cache.k_storage(layer_id).index_select(0, idx)
                    v = self.kv_cache.v_storage(layer_id).index_select(0, idx)
                q = q.reshape(bs, self.num_kv_heads, self.group_size, self.head_dim)
                k = k.view(bs, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v.view(bs, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                return F.scaled_dot_product_attention(q, k, v).reshape(bs, -1)
            if q_len == k_len:
                # Fresh prefill already has K/V in order; don't gather them back.
                q = q.view(bs, q_len, self.num_qo_heads, self.head_dim).transpose(1, 2)
                k = k.view(bs, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v.view(bs, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                if self.group_size > 1:
                    k = k.repeat_interleave(self.group_size, dim=1)
                    v = v.repeat_interleave(self.group_size, dim=1)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                return out.transpose(1, 2).reshape(bs * q_len, -1)

        out = torch.empty((q.shape[0], self.num_qo_heads, self.head_dim), dtype=q.dtype, device=q.device)

        # 2) Per-request attention. We could batch with a block-diagonal mask, but
        # the per-request loop is simpler and matches the from-scratch intent.
        k_pool = self.kv_cache.k_cache(layer_id).view(self.kv_cache._storage_shape)  # [num_pages*page_size, num_kv_heads, head_dim]  noqa: E501
        v_pool = self.kv_cache.v_cache(layer_id).view(self.kv_cache._storage_shape)
        kv_idx = metadata.kv_indices
        cu_q = metadata.cu_q_lens
        cu_k = metadata.cu_k_lens
        is_decode = metadata.is_decode

        for i in range(len(metadata.q_seq_lens)):
            q_len = metadata.q_seq_lens[i]
            k_len = metadata.k_seq_lens[i]
            q_i = q[cu_q[i] : cu_q[i + 1]]                           # [q_len, num_qo_heads, head_dim]
            kv_slot = kv_idx[cu_k[i] : cu_k[i + 1]]                  # [k_len]
            k_i = k_pool.index_select(0, kv_slot)                   # [k_len, num_kv_heads, head_dim]
            v_i = v_pool.index_select(0, kv_slot)

            # SDPA expects [batch, heads, seq, dim].
            q_i = q_i.transpose(0, 1).unsqueeze(0)                  # [1, num_qo_heads, q_len, head_dim]
            k_i = k_i.transpose(0, 1).unsqueeze(0)                   # [1, num_kv_heads, k_len, head_dim]
            v_i = v_i.transpose(0, 1).unsqueeze(0)                   # [1, num_kv_heads, k_len, head_dim]

            # GQA: expand kv_heads to q_heads via repeat_interleave on dim 1.
            if self.group_size > 1:
                k_i = k_i.repeat_interleave(self.group_size, dim=1)  # [1, num_qo_heads, k_len, head_dim]
                v_i = v_i.repeat_interleave(self.group_size, dim=1)

            # Causal masking. For decode (q_len=1) every key is visible — no mask.
            # For prefill with a cache hit, q_len < k_len: the query at q-position i
            # corresponds to actual position (cached_len + i) and must attend to
            # keys [0, cached_len + i + 1) = [0, i + (k_len - q_len) + 1). That's a
            # bottom-right-aligned causal mask. PyTorch's is_causal=True uses
            # TOP-LEFT alignment for q_len < k_len (query 0 attends to key 0 only),
            # which is wrong for us — so we build the mask explicitly when q_len <
            # k_len. When q_len == k_len (fresh prefill, no cache) top-left ==
            # bottom-right, so is_causal=True is fine.
            if is_decode:
                o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=False)
            elif q_len == k_len:
                o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
            else:
                # Bottom-right causal: query i attends to key j iff j <= i + (k_len - q_len).
                i_idx = torch.arange(q_len, device=q_i.device).unsqueeze(1)  # [q_len, 1]
                j_idx = torch.arange(k_len, device=q_i.device).unsqueeze(0)  # [1, k_len]
                mask = j_idx <= i_idx + (k_len - q_len)  # [q_len, k_len], bool
                o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, attn_mask=mask)
            o_i = o_i.squeeze(0).transpose(0, 1)  # [q_len, num_qo_heads, head_dim]
            out[cu_q[i] : cu_q[i + 1]] = o_i

        return out.view(-1, self.num_qo_heads * self.head_dim)

    def prepare_metadata(self, batch: Batch) -> None:
        # The scheduler builds the metadata (kv_indices, cu_q/cu_k, etc.) and
        # sets it on the batch. In P2 the Engine does this directly — see
        # engine._build_attn_metadata.
        if batch.attn_metadata is not None:
            return


__all__ = ["CpuSdpaBackend", "CpuSdpaMetadata"]