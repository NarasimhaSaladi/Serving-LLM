"""CacheManager — ported from minisgl/scheduler/cache.py.

Owns:
  - `free_slots`: a Python list of free page-slot base indices (FIFO queue —
    pop from the front in `_allocate`, append to the back in `_free`).
    With page_size=1 each entry is a single slot; with page_size>1 each entry
    is a page base (page_size consecutive slots).
  - `prefix_cache`: the RadixPrefixCache tree mapping token sequences to
    page-slot indices.
  - a ref to the shared `page_table` tensor (owned by the Engine).

The Engine consults `match_req` at admission to set `req.cached_len` and
splice matched page indices into the req's page-table row, then calls
`allocate_paged` to allocate fresh pages for the suffix. On completion
`cache_req(finished=True)` inserts the request's (tokens, page indices) into
the radix tree, unlocks the old handle, and frees any unaligned tail — the
matched prefix stays in the tree as an evictable entry for reuse by later
requests.

Differences from mini-sglang:
  - `free_slots` is a `List[int]`, not an int32 tensor (CPU; list slicing/
    extend is fine and matches the prior Engine._free_pages).
  - No `lazy_free_region` batching (GPU optimization; not needed on CPU).
  - `match_req` reads `req.input_ids` directly (serving-llm keeps it on CPU).
  - No `pin_memory` / `non_blocking` H2D copies in `_write_page_table`.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

from serving_llm.core import Req
from serving_llm.kvcache import BaseCacheHandle, BasePrefixCache, create_prefix_cache
from serving_llm.utils import div_ceil


class CacheManager:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        page_table: torch.Tensor,
        max_running_req: int,
        cache_type: str = "radix",
    ) -> None:
        self.device = page_table.device
        self.page_size = page_size
        self.num_pages = num_pages
        self.page_table = page_table
        self.prefix_cache: BasePrefixCache = create_prefix_cache(
            page_size=page_size, device=self.device, type=cache_type
        )
        # Free page-slot base indices. Page-aligned: entry i is page_base*page_size.
        # For page_size=1 this is just [0, 1, 2, ..., num_pages-1].
        self.free_slots: List[int] = [
            i * page_size for i in range(num_pages)
        ]
        self._next_table_idx = 0
        self._free_table_idxs: List[int] = []
        self.max_running_req = max_running_req

    # ------------------------------------------------------------------
    # Admission / matching
    # ------------------------------------------------------------------
    def match_req(self, req: Req):
        """Match the request's prefix (excluding the last token, which has no
        KV yet) against the radix tree. Returns the cache handle — caller sets
        `req.cached_len = handle.cached_len`, splices the matched page indices
        into the req's page-table row, and locks the handle."""
        input_len = len(req.input_ids)
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    @property
    def available_size(self) -> int:
        return self.prefix_cache.evictable_size + len(self.free_slots) * self.page_size

    @property
    def free_table_size(self) -> int:
        """Number of free page-table rows (table idxs). Admission bails when 0."""
        return (self.max_running_req - self._next_table_idx) + len(self._free_table_idxs)

    # ------------------------------------------------------------------
    # Page allocation
    # ------------------------------------------------------------------
    def allocate_paged(self, reqs: List[Req]) -> None:
        """Allocate fresh pages for [req.cached_len, req.device_len) of each req
        and write them into the page table. The matched-prefix range
        [0, cached_len) is already populated by the admission path."""
        allocation_info: List[Tuple[int, int, int]] = []
        needed_pages = 0
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages == 0:
            return
        allocated = self._allocate(needed_pages)
        self._write_page_table(allocated, allocation_info)

    def _allocate(self, needed_pages: int) -> List[int]:
        """Pop `needed_pages` page-base indices from free_slots, evicting from
        the radix tree if necessary. Returns page-base indices (one per page).

        FIFO: pop from the front, append to the back (in `_free`). This matches
        mini-sglang's ordering and avoids a latent dangling-page bug in
        `cache_req`: when the radix tree already holds the full prefix being
        inserted (full-hit), `cache_req` frees the redundant tail page but does
        NOT splice the tree's page into `page_table`, so `page_table[pos]`
        dangles at the freed slot. Under LIFO the freed slot is immediately
        re-popped for the same req's next decode position, overwriting the KV
        for `pos` with KV for `pos+1` (attention reads the wrong key). Under
        FIFO the freed slot goes to the back and the next allocation pops a
        different page from the front, so the dangled slot's KV stays intact
        until the req is done with it. The tree's page (correct KV) remains
        referenced by the radix node and is used by later matching reqs."""
        free_pages = len(self.free_slots)
        if needed_pages > free_pages:
            deficit = (needed_pages - free_pages) * self.page_size
            evicted = self.prefix_cache.evict(deficit)  # per-token slot indices
            # Reduce to page bases: every page_size-th index is a page base.
            evicted_list = evicted.tolist()
            new_page_bases = evicted_list[:: self.page_size]
            self.free_slots.extend(new_page_bases)
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        # FIFO pop from the front (del list[0] is O(n), so use a cursor instead).
        allocated = self.free_slots[:needed_pages]
        del self.free_slots[:needed_pages]
        return allocated

    def _write_page_table(
        self, page_bases: List[int], allocation_info: List[Tuple[int, int, int]]
    ) -> None:
        """Expand page bases to per-token slot indices and scatter them into
        page_table[table_idx, first_pos:last_pos] for each req."""
        offset = 0
        for table_idx, first_page, last_page in allocation_info:
            first_pos = first_page * self.page_size
            last_pos = last_page * self.page_size
            length = last_pos - first_pos
            # Expand the next `length//page_size` page bases into per-token slots.
            n_pages = length // self.page_size
            slot_indices: List[int] = []
            for _ in range(n_pages):
                base = page_bases[offset]
                offset += 1
                slot_indices.extend(base + i for i in range(self.page_size))
            self.page_table[table_idx, first_pos:last_pos] = torch.tensor(
                slot_indices, dtype=torch.int32, device=self.device
            )
        assert offset == len(page_bases), "Mismatch in allocated pages and filled slots."

    def _free(self, indices: torch.Tensor) -> None:
        """Return per-token slot indices to the free list at page granularity."""
        if len(indices) == 0:
            return
        idx_list = indices.tolist()
        self.free_slots.extend(idx_list[:: self.page_size])

    # ------------------------------------------------------------------
    # Post-prefill / completion
    # ------------------------------------------------------------------
    def cache_req(self, req: Req, *, finished: bool) -> None:
        """Insert the request's (tokens, page indices) into the radix tree,
        unlock the old admission handle, free the now-redundant tail that
        another request already cached, and (if finished) free the unaligned
        trailing tokens. If not finished, relock the new handle so subsequent
        decodes keep their pages pinned."""
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        self.unlock(old_handle)
        # [old_handle.cached_len, cached_len): allocated by this req but now
        # also in the tree (cached by another req) — free to avoid double-ownership.
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:
            # Unaligned trailing tokens that couldn't form a full page.
            self._free(page_indices[new_handle.cached_len :])
        else:
            req.cache_handle = new_handle
            self.lock(new_handle)

    def free_req_resources(self, req: Req) -> None:
        """Release a finished request: insert its prefix into the tree (so a
        later request can reuse it), unlock, free the table index."""
        self.cache_req(req, finished=True)
        self.free_table_idx(req.table_idx)
        req.cache_handle = None

    # ------------------------------------------------------------------
    # Table-index allocation
    # ------------------------------------------------------------------
    def allocate_table_idx(self) -> int:
        if self._free_table_idxs:
            return self._free_table_idxs.pop()
        idx = self._next_table_idx
        self._next_table_idx += 1
        if idx >= self.max_running_req:
            raise RuntimeError("max_running_req exceeded")
        return idx

    def free_table_idx(self, table_idx: int) -> None:
        # Recycle so repeated generate() calls don't exhaust the table. The
        # page-table row is fully overwritten on the next admission (admission
        # splices [0, cached_len) and allocate_paged writes [cached_len,
        # device_len)), so no need to zero stale entries.
        self._free_table_idxs.append(table_idx)

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------
    def check_integrity(self) -> None:
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)})"
                f" + cache_pages({cache_pages})"
                f" != num_pages({self.num_pages})"
            )


__all__ = ["CacheManager"]