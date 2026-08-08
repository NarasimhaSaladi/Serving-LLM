"""Radix prefix cache — CPU port of minisgl/kvcache/radix_cache.py.

The tree maps token-id sequences to KV-pool page-slot indices. Each node holds
a run of tokens (`_key`) and the corresponding slot indices (`_value`). The
tree is keyed by `key_fn(node._key)` — the first `page_size` tokens of the
node's key (a single token id when page_size=1, a tuple otherwise).

match_prefix walks the tree page-by-page, splitting a node on partial match.
insert_prefix walks then attaches a new child for the unmatched tail. evict
is LRU over leaf nodes with ref_count == 0. lock/unlock walks node→root
bumping ref_count, transitioning evictable↔protected at the 0/1 boundary.

Differences from mini-sglang:
  - page_size is passed in (no global ctx dependency).
  - `fast_compare_key` (custom kernel) replaced with a plain torch
    first-mismatch scan.
  - No pin_memory / non_blocking / device-side assertions (CPU only).
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import torch

from serving_llm.utils import align_down

from .base import BaseCacheHandle, BasePrefixCache, InsertResult, MatchResult, SizeInfo

KEY_FN = Callable[[torch.Tensor], Any]


def _get_key_fn(page_size: int) -> KEY_FN:
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())


class RadixTreeNode:
    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: Dict[Any, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0
        self.uuid = RadixTreeNode.counter
        RadixTreeNode.counter += 1
        self.timestamp: int = tic or time.monotonic_ns()

        # Set later via set_key_value.
        self._key: torch.Tensor
        self._value: torch.Tensor
        self._length: int

    def set_key_value(self, key: torch.Tensor, value: torch.Tensor) -> None:
        assert len(key) == len(value)
        self._key = key
        self._value = value
        self._length = len(key)

    def set_parent(self, parent: "RadixTreeNode") -> None:
        self._parent = parent
        parent.children[self.key_fn(self._key)] = self

    @property
    def length(self) -> int:
        return self._length

    @property
    def parent(self) -> "RadixTreeNode":
        assert self._parent is not None
        return self._parent

    @property
    def value(self) -> torch.Tensor:
        return self._value

    @property
    def key(self) -> torch.Tensor:
        return self._key

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: torch.Tensor) -> int:
        """First index at which self._key differs from input_ids, or len(self._key)
        if the key is a prefix of input_ids (or input_ids is shorter, in which
        case the caller aligns down)."""
        key = self._key
        n = min(len(key), len(input_ids))
        if n == 0:
            return 0
        diff = (key[:n] != input_ids[:n]).nonzero(as_tuple=False)
        if diff.numel() == 0:
            return n
        return int(diff[0].item())

    def split_at(self, pos: int) -> "RadixTreeNode":
        """Split self into a new parent holding [0:pos] and rewrite self to hold
        [pos:]. The new upper node inherits self.ref_count and self.timestamp so
        a locked region stays locked across the split. Value tensors are sliced
        (not cloned) — the page-slot indices are partitioned, not duplicated."""
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        new_node.ref_count = self.ref_count

        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)

        return new_node

    def __lt__(self, other: "RadixTreeNode") -> bool:
        return self.timestamp < other.timestamp


@dataclass(frozen=True)
class RadixCacheHandle(BaseCacheHandle):
    node: RadixTreeNode

    def get_matched_indices(self) -> torch.Tensor:
        node = self.node
        value_list: List[torch.Tensor] = []
        while not node.is_root():
            value_list.append(node.value)
            node = node.parent
        value_list.reverse()  # root-first order
        if not value_list:
            return torch.empty(0, dtype=torch.int32)
        return torch.cat(value_list)


class RadixPrefixCache(BasePrefixCache):
    def __init__(self, page_size: int, device: torch.device | None = None) -> None:
        self.page_size = page_size
        self.device = device or torch.device("cpu")
        self.key_fn = _get_key_fn(page_size)
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=self.device)
        self._evictable_size: int = 0
        self._protected_size: int = 0
        self.root_node = RadixTreeNode(self.key_fn)
        self.root_node.ref_count = 1  # root is always protected

    @property
    def evictable_size(self) -> int:
        return self._evictable_size

    @property
    def protected_size(self) -> int:
        return self._protected_size

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(
            evictable_size=self._evictable_size,
            protected_size=self._protected_size,
        )

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        assert isinstance(handle, RadixCacheHandle)
        node = handle.node
        if unlock:
            while not node.is_root():
                node.ref_count -= 1
                assert node.ref_count >= 0
                if node.ref_count == 0:
                    self._evictable_size += node.length
                    self._protected_size -= node.length
                node = node.parent
        else:
            while not node.is_root():
                if node.ref_count == 0:
                    self._evictable_size -= node.length
                    self._protected_size += node.length
                node.ref_count += 1
                node = node.parent

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        node, prefix_len = self._tree_walk(input_ids)
        return MatchResult(RadixCacheHandle(prefix_len, node))

    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids = input_ids[:insert_len]
        indices = indices[:insert_len]
        node, prefix_len = self._tree_walk(input_ids)
        if prefix_len != insert_len:  # need a new tail node
            new_node = RadixTreeNode(self.key_fn)
            # Clone the indices slice — the caller's page_table row is reused by
            # the next request, so the tree must own its own copy.
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())
            new_node.set_parent(node)
            self._evictable_size += new_node.length
            node = new_node
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        assert size <= self._evictable_size, (
            f"Cannot evict {size}, only {self._evictable_size} is evictable"
        )

        leave_nodes = self._collect_leave_nodes_for_evict()
        heapq.heapify(leave_nodes)
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert leave_nodes, (
                f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            )
            node = heapq.heappop(leave_nodes)
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()
            evicted_size += node.length
            evicted_indices.append(node.value)
            self._evictable_size -= node.length
            parent = node.parent
            del parent.children[self.key_fn(node._key)]
            # Root is always protected, so it never becomes a candidate here.
            if parent.is_leaf() and parent.ref_count == 0:
                heapq.heappush(leave_nodes, parent)

        return torch.cat(evicted_indices)

    def _collect_leave_nodes_for_evict(self) -> List[RadixTreeNode]:
        nodes: List[RadixTreeNode] = [self.root_node]
        leave_nodes: List[RadixTreeNode] = []
        while nodes:
            node = nodes.pop()
            if node.is_leaf():
                if node.ref_count == 0:
                    leave_nodes.append(node)
            else:
                for child in node.children.values():
                    nodes.append(child)
        return leave_nodes

    def _tree_walk(self, input_ids: torch.Tensor) -> Tuple[RadixTreeNode, int]:
        prefix_len = 0
        indice_len = len(input_ids)
        node = self.root_node
        tic = time.monotonic_ns()

        while prefix_len < indice_len:
            child_node = node.children.get(self.key_fn(input_ids[prefix_len:]))
            if child_node is None:
                return node, prefix_len
            node = child_node

            match_len = node.get_match_len(input_ids[prefix_len:])
            match_len = align_down(match_len, self.page_size)
            prefix_len += match_len

            if match_len != node.length:
                # Partial match — split the node at the page-aligned match point.
                # The new upper node holds the matched prefix; self keeps the tail.
                node = node.split_at(match_len)
                node.timestamp = tic
                return node, prefix_len

            node.timestamp = tic  # full match — bump LRU, descend

        return node, prefix_len


__all__ = [
    "RadixTreeNode",
    "RadixCacheHandle",
    "RadixPrefixCache",
]