"""DecodeManager — ported from minisgl/scheduler/decode.py.

Owns the set of running (decoding) requests. After a prefill req's first
forward, it graduates into `running_reqs`; once it finishes (max_tokens or
EOS) it is removed. `schedule_next_batch` batches ALL running reqs into one
decode forward — the batch size is bounded structurally by `max_running_req`
at admission, not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set

from serving_llm.core import Batch, Req


@dataclass
class DecodeManager:
    page_size: int
    running_reqs: Set[Req] = field(default_factory=set)

    def filter_reqs(self, reqs: Iterable[Req]) -> None:
        self.running_reqs = {req for req in self.running_reqs.union(reqs) if req.can_decode}

    def remove_req(self, req: Req) -> None:
        self.running_reqs.discard(req)

    @property
    def inflight_tokens(self) -> int:
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved

    def schedule_next_batch(self) -> Batch | None:
        if not self.runnable:
            return None
        return Batch(reqs=sorted(self.running_reqs, key=lambda req: req.uid), phase="decode")

    @property
    def runnable(self) -> bool:
        return len(self.running_reqs) > 0


__all__ = ["DecodeManager"]