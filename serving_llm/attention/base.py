"""Attention backend interface — ported from minisgl/attention/base.py.

P2 only needs BaseAttnBackend + BaseAttnMetadata; the graph-capture methods are
declared on the base class as no-ops (CUDA graphs are out of scope for v1).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch
    from serving_llm.core import Batch


@dataclass
class BaseAttnMetadata(ABC):
    @abstractmethod
    def get_last_indices(self, bs: int) -> "torch.Tensor": ...


class BaseAttnBackend(ABC):
    @abstractmethod
    def forward(
        self, q: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor", layer_id: int, batch: "Batch"
    ) -> "torch.Tensor": ...

    @abstractmethod
    def prepare_metadata(self, batch: "Batch") -> None: ...

    # Graph-capture hooks exist on the interface so a future CUDA backend can plug
    # in without rewriting the Engine. The CPU no-op defaults do nothing.
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...
    def prepare_for_capture(self, batch: "Batch") -> None: ...
    def prepare_for_replay(self, batch: "Batch") -> None: ...


class HybridBackend(BaseAttnBackend):
    """Delegates to a prefill or decode backend based on batch.phase."""

    def __init__(self, prefill_backend: BaseAttnBackend, decode_backend: BaseAttnBackend) -> None:
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend

    def forward(self, q, k, v, layer_id, batch):
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.forward(q, k, v, layer_id, batch)

    def prepare_metadata(self, batch):
        backend = self.prefill_backend if batch.is_prefill else self.decode_backend
        return backend.prepare_metadata(batch)


__all__ = ["BaseAttnMetadata", "BaseAttnBackend", "HybridBackend"]