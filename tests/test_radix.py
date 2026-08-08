"""P5 — Radix prefix cache unit tests.

Pure tree tests (no Engine, no model). Covers insert/match round-trip,
partial-match split, child creation, LRU eviction, refcount-protected
eviction, lock/unlock size transitions, and ancestor concatenation order
in get_matched_indices.
"""
from __future__ import annotations

import pytest
import torch

from serving_llm.kvcache.radix_cache import RadixPrefixCache


def _cache() -> RadixPrefixCache:
    return RadixPrefixCache(page_size=1)


def test_insert_then_match_roundtrip():
    cache = _cache()
    cache.insert_prefix(torch.tensor([1, 2, 3, 4]), torch.tensor([10, 11, 12, 13]))
    match = cache.match_prefix(torch.tensor([1, 2, 3, 4]))
    assert match.handle.cached_len == 4
    assert match.handle.get_matched_indices().tolist() == [10, 11, 12, 13]


def test_match_partial_splits_node():
    cache = _cache()
    cache.insert_prefix(torch.tensor([1, 2, 3, 4]), torch.tensor([10, 11, 12, 13]))
    # Partial match: first 3 tokens match, 4th differs.
    match = cache.match_prefix(torch.tensor([1, 2, 3, 5]))
    assert match.handle.cached_len == 3
    # Split is invisible to consumers — the original sequence still fully matches.
    match2 = cache.match_prefix(torch.tensor([1, 2, 3, 4]))
    assert match2.handle.cached_len == 4
    assert match2.handle.get_matched_indices().tolist() == [10, 11, 12, 13]


def test_match_no_prefix_returns_zero():
    cache = _cache()
    match = cache.match_prefix(torch.tensor([1, 2, 3]))
    assert match.handle.cached_len == 0


def test_insert_creates_child():
    cache = _cache()
    cache.insert_prefix(torch.tensor([1, 2]), torch.tensor([10, 11]))
    # Insert an extension; the shared prefix [1,2] reuses the existing node,
    # the tail [3,4] becomes a new child with the fresh slot indices.
    cache.insert_prefix(torch.tensor([1, 2, 3, 4]), torch.tensor([20, 21, 22, 23]))
    match = cache.match_prefix(torch.tensor([1, 2, 3, 4]))
    assert match.handle.cached_len == 4
    # Ancestor [10,11] then leaf [22,23] — the [20,21] slots were the caller's
    # input for the shared positions and are NOT stored; the tree keeps [10,11].
    assert match.handle.get_matched_indices().tolist() == [10, 11, 22, 23]


def test_evict_frees_lru_leaf():
    cache = _cache()
    h1 = cache.insert_prefix(torch.tensor([1, 2]), torch.tensor([10, 11])).handle
    h2 = cache.insert_prefix(torch.tensor([3, 4]), torch.tensor([20, 21])).handle
    h3 = cache.insert_prefix(torch.tensor([5, 6]), torch.tensor([30, 31])).handle
    # Force deterministic LRU order: h1 oldest, h3 newest.
    h1.node.timestamp = 100
    h2.node.timestamp = 200
    h3.node.timestamp = 300
    evicted = cache.evict(2)
    assert sorted(evicted.tolist()) == [10, 11]  # oldest evicted first
    assert cache.evictable_size == 4  # 6 - 2
    # h2 and h3 still intact.
    assert h2.node.value.tolist() == [20, 21]
    assert h3.node.value.tolist() == [30, 31]


def test_lock_protects_from_eviction():
    cache = _cache()
    h1 = cache.insert_prefix(torch.tensor([1, 2]), torch.tensor([10, 11])).handle
    h2 = cache.insert_prefix(torch.tensor([3, 4]), torch.tensor([20, 21])).handle
    cache.lock_handle(h1)
    assert h1.node.ref_count == 1
    # Only h2 is evictable now (h1 is protected).
    assert cache.evictable_size == 2
    evicted = cache.evict(cache.evictable_size)
    assert sorted(evicted.tolist()) == [20, 21]
    # h1 survived — its pages are still pinned.
    assert h1.node.ref_count == 1
    assert h1.node.value.tolist() == [10, 11]


def test_unlock_makes_evictable():
    cache = _cache()
    h = cache.insert_prefix(torch.tensor([1, 2]), torch.tensor([10, 11])).handle
    cache.lock_handle(h)
    assert cache.evictable_size == 0
    assert cache.protected_size == 2
    cache.lock_handle(h, unlock=True)
    assert cache.evictable_size == 2
    assert cache.protected_size == 0
    assert h.node.ref_count == 0


def test_get_matched_indices_concatenates_ancestors():
    cache = _cache()
    cache.insert_prefix(torch.tensor([1, 2]), torch.tensor([10, 11]))
    cache.insert_prefix(torch.tensor([1, 2, 3, 4]), torch.tensor([20, 21, 22, 23]))
    match = cache.match_prefix(torch.tensor([1, 2, 3, 4]))
    # Root-first: ancestor [10,11] then leaf [22,23].
    assert match.handle.get_matched_indices().tolist() == [10, 11, 22, 23]


def test_integrity_after_evict_and_insert():
    """After a cycle of insert + evict + insert, the tree stays consistent and
    a re-inserted prefix matches cleanly."""
    cache = _cache()
    h = cache.insert_prefix(torch.tensor([1, 2, 3]), torch.tensor([10, 11, 12])).handle
    cache.evict(3)
    assert cache.evictable_size == 0
    # Re-insert the same prefix with fresh slots.
    cache.insert_prefix(torch.tensor([1, 2, 3]), torch.tensor([40, 41, 42]))
    match = cache.match_prefix(torch.tensor([1, 2, 3]))
    assert match.handle.cached_len == 3
    assert match.handle.get_matched_indices().tolist() == [40, 41, 42]