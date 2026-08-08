"""KV cache pool factory and exports."""
from __future__ import annotations

import torch

from .base import (
    BaseCacheHandle,
    BaseKVCachePool,
    BasePrefixCache,
    InsertResult,
    MatchResult,
    SizeInfo,
)
from .mha_pool import MHAKVCache
from .radix_cache import RadixCacheHandle, RadixPrefixCache, RadixTreeNode


def create_kvcache_pool(
    *,
    model_config,
    num_pages: int,
    page_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> BaseKVCachePool:
    from serving_llm.distributed.info import get_tp_info  # tp_size=1

    _ = get_tp_info()  # touch so the import path is exercised
    return MHAKVCache(
        num_kv_heads=model_config.num_kv_heads,
        num_layers=model_config.num_layers,
        head_dim=model_config.head_dim,
        num_pages=num_pages,
        page_size=page_size,
        dtype=dtype,
        device=device,
    )


def create_prefix_cache(page_size: int, device: torch.device, type: str = "radix") -> BasePrefixCache:
    if type == "radix":
        return RadixPrefixCache(page_size=page_size, device=device)
    raise ValueError(f"Unknown prefix cache type: {type}")


__all__ = [
    "BaseKVCachePool",
    "BaseCacheHandle",
    "BasePrefixCache",
    "SizeInfo",
    "InsertResult",
    "MatchResult",
    "MHAKVCache",
    "RadixPrefixCache",
    "RadixCacheHandle",
    "RadixTreeNode",
    "create_kvcache_pool",
    "create_prefix_cache",
]