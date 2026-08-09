"""Scheduler utilities — ported from minisgl/scheduler/utils.py."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from serving_llm.core import SamplingParams

    from .prefill import ChunkedReq


@dataclass
class PendingReq:
    """A request waiting to be admitted to a prefill batch. Carries the full
    prompt token ids and sampling params; once admitted, a (possibly chunked)
    `Req` is built from a slice of `input_ids`."""

    uid: int
    input_ids: torch.Tensor
    sampling_params: "SamplingParams"
    chunked_req: "ChunkedReq | None" = None

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def output_len(self) -> int:
        return self.sampling_params.max_tokens


__all__ = ["PendingReq"]