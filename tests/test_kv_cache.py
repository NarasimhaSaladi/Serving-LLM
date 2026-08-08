"""KV cache tests — verifies store_kv + gather round-trips correctly and the
paged allocation maps positions to the right slots.
"""
from __future__ import annotations

import torch

from serving_llm.kvcache import MHAKVCache


def _make_pool(num_pages=8, num_layers=2, num_kv_heads=4, head_dim=8, dtype=torch.float32):
    return MHAKVCache(
        num_kv_heads=num_kv_heads,
        num_layers=num_layers,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=1,
        dtype=dtype,
        device=torch.device("cpu"),
    )


def test_store_and_retrieve_single_token():
    pool = _make_pool()
    k = torch.randn(1, 4, 8)
    v = torch.randn(1, 4, 8)
    loc = torch.tensor([3], dtype=torch.int64)
    pool.store_kv(k, v, loc, layer_id=0)
    k_back = pool.k_storage(0).index_select(0, loc)
    v_back = pool.v_storage(0).index_select(0, loc)
    assert torch.allclose(k_back, k)
    assert torch.allclose(v_back, v)


def test_store_multiple_tokens_roundtrip():
    pool = _make_pool(num_pages=16)
    k = torch.randn(5, 4, 8)
    v = torch.randn(5, 4, 8)
    locs = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)
    pool.store_kv(k, v, locs, layer_id=1)
    k_back = pool.k_storage(1).index_select(0, locs)
    v_back = pool.v_storage(1).index_select(0, locs)
    assert torch.allclose(k_back, k)
    assert torch.allclose(v_back, v)


def test_layers_are_independent():
    pool = _make_pool()
    k = torch.randn(1, 4, 8)
    pool.store_kv(k, torch.randn_like(k), torch.tensor([0]), layer_id=0)
    pool.store_kv(torch.randn_like(k) * 2, torch.randn_like(k) * 2, torch.tensor([0]), layer_id=1)
    # layer 0 and layer 1 should have different Ks at slot 0
    k0 = pool.k_storage(0)[0]
    k1 = pool.k_storage(1)[0]
    assert not torch.allclose(k0, k1)


def test_storage_shape():
    pool = _make_pool(num_pages=8, num_layers=2, num_kv_heads=4, head_dim=8)
    assert pool.storage_shape == (8, 4, 8)
    assert pool.k_storage(0).shape == (8, 4, 8)
    assert pool.num_layers == 2
    assert pool.dtype == torch.float32


def test_overwrite_existing_slot():
    pool = _make_pool()
    pool.store_kv(torch.ones(1, 4, 8), torch.ones(1, 4, 8), torch.tensor([1]), layer_id=0)
    pool.store_kv(torch.zeros(1, 4, 8) + 5, torch.zeros(1, 4, 8) + 5, torch.tensor([1]), layer_id=0)
    k = pool.k_storage(0)[1]
    assert torch.all(k == 5.0), "store_kv should overwrite the existing slot"