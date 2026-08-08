"""MHAKVCache — CPU torch tensor pool, ported from minisgl/kvcache/mha_pool.py.

The pool is a single tensor of shape [2, num_layers, num_pages, page_size, num_kv_heads, head_dim].
For page_size=1 (v1 default), the storage view is [num_pages, num_kv_heads, head_dim] per layer.

store_kv uses index_copy_ to scatter the freshly computed K/V into the pool at out_loc
(the flat token slots). This is the paged-write side of the paged KV cache — the gather
side lives in the attention backend, where K/V are pulled back out for SDPA.
"""
from __future__ import annotations

import torch

from .base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        # tp_size=1, so local_kv_heads == num_kv_heads.
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, num_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._dtype = dtype
        self._storage_shape = (num_pages * page_size, num_kv_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    @property
    def storage_shape(self) -> tuple[int, ...]:
        """Flat per-layer storage view shape: [num_pages*page_size, num_kv_heads, head_dim]."""
        return self._storage_shape

    def k_storage(self, layer_id: int) -> torch.Tensor:
        """Flat per-layer K view used by attention for index_select/index_copy_."""
        return self._k_buffer[layer_id].view(self._storage_shape)

    def v_storage(self, layer_id: int) -> torch.Tensor:
        return self._v_buffer[layer_id].view(self._storage_shape)

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        # k, v: [num_new_tokens, num_kv_heads, head_dim]
        # out_loc: int64 [num_new_tokens] — flat slot indices into the storage view.
        k_view = self._k_buffer[layer_id].view(self._storage_shape)
        v_view = self._v_buffer[layer_id].view(self._storage_shape)
        idx = out_loc.to(k_view.device).to(torch.long)
        k_view.index_copy_(0, idx, k)
        v_view.index_copy_(0, idx, v)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers


__all__ = ["MHAKVCache"]