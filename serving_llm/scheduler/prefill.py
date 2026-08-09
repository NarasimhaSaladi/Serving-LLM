"""PrefillManager + PrefillAdder + ChunkedReq — ported from
minisgl/scheduler/prefill.py.

Wave-based admission with a per-step token budget. Requests are admitted
in-order (no skipping); the first request that doesn't fit stops the wave.
Long prompts that exceed the budget are chunked: only `chunk_size` tokens
prefill this step, the rest is deferred via a `ChunkedReq` continuation that
re-admits next wave with the advanced `cached_len`.

Differences from mini-sglang:
  - No `token_pool` — the Req's `input_ids` is a slice of the PendingReq's
    `input_ids` directly (serving-llm gathers via `_populate_batch`, not a token
    pool gather).
  - No `TableManager` — table idx allocation is folded into `CacheManager`
    (`allocate_table_idx` / `free_table_idx` / `free_table_size`).
  - `match_req` returns a `MatchResult` with `.handle` (CPU handle, no
    `.cuda_handle` indirection).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple

import torch

from serving_llm.core import Batch, Req

from .utils import PendingReq

if TYPE_CHECKING:
    from serving_llm.kvcache import BaseCacheHandle

    from .cache import CacheManager
    from .decode import DecodeManager


class ChunkedReq(Req):
    """A Req for a partial prefill chunk. Never sampled, never enters the
    decode set. Its advanced `cached_len` is inherited by the next chunk."""

    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")

    @property
    def can_decode(self) -> bool:
        return False


@dataclass
class PrefillAdder:
    """Per-step admission state. Constructed fresh each `schedule_next_batch`."""

    token_budget: int
    reserved_size: int
    cache_manager: "CacheManager"
    decode_manager: "DecodeManager"
    token_pool: torch.Tensor

    def _try_allocate_one(self, req: PendingReq) -> Tuple["BaseCacheHandle", int] | None:
        if self.cache_manager.free_table_size == 0:
            return None

        handle = self.cache_manager.match_req(req).handle
        cached_len = handle.cached_len
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            self.cache_manager.unlock(handle)
            return None

        table_idx = self.cache_manager.allocate_table_idx()
        if cached_len > 0:
            matched = handle.get_matched_indices()
            self.cache_manager.page_table[table_idx, :cached_len] = matched.to(
                self.cache_manager.page_table.dtype
            )
        return handle, table_idx

    def _add_one_req(
        self,
        pending_req: PendingReq,
        cache_handle: "BaseCacheHandle",
        table_idx: int,
        cached_len: int,
    ) -> Req:
        remain_len = pending_req.input_len - cached_len
        chunk_size = min(self.token_budget, remain_len)
        is_chunked = chunk_size < remain_len
        cls = ChunkedReq if is_chunked else Req
        self.token_budget -= chunk_size
        self.reserved_size += remain_len + pending_req.output_len
        req = cls(
            input_ids=pending_req.input_ids[: cached_len + chunk_size],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,
            sampling_params=pending_req.sampling_params,
        )
        # Seed token_pool with this req's input_ids so _populate_batch can gather
        # batch.input_ids from token_pool (decoupled from req.input_ids). For
        # chunked continuations this also overwrites any stale sampled token
        # the previous chunk's forward wrote at position device_len.
        self.token_pool[req.table_idx, : len(req.input_ids)] = req.input_ids
        return req

    def try_add_one(self, pending_req: PendingReq) -> Req | None:
        if self.token_budget <= 0:
            return None

        if chunked_req := pending_req.chunked_req:
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
            )

        if resource := self._try_allocate_one(pending_req):
            cache_handle, table_idx = resource
            return self._add_one_req(
                pending_req=pending_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
            )

        return None


@dataclass
class PrefillManager:
    cache_manager: "CacheManager"
    decode_manager: "DecodeManager"
    token_pool: torch.Tensor
    pending_list: List[PendingReq] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.pending_list is None:
            self.pending_list = []

    def add_one_req(self, uid: int, input_ids: torch.Tensor, sampling_params) -> None:
        self.pending_list.append(PendingReq(uid, input_ids, sampling_params))

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0:
            return None

        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            cache_manager=self.cache_manager,
            decode_manager=self.decode_manager,
            token_pool=self.token_pool,
        )
        reqs: List[Req] = []
        chunked_list: List[PendingReq] = []
        for pending_req in self.pending_list:
            if req := adder.try_add_one(pending_req):
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
            else:
                break
        if len(reqs) == 0:
            return None
        self.pending_list = chunked_list + self.pending_list[len(reqs) :]
        return Batch(reqs=reqs, phase="prefill")

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0


__all__ = ["ChunkedReq", "PrefillAdder", "PrefillManager"]