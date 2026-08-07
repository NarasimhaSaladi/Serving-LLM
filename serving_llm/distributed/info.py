"""Distributed-info stub.

serving-llm v1 is single-device only — no tensor parallelism, no NCCL. We keep
the DistributedInfo class from mini-sglang so the rest of the engine (which
references tp_info) compiles, but hardcode rank=0, size=1.

When the CUDA backend is added later, this file gets a real implementation
and the no-op communicator in distributed/impl.py gets a real NCCL one.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistributedInfo:
    rank: int
    size: int

    def is_primary(self) -> bool:
        return self.rank == 0


def get_tp_info() -> DistributedInfo:
    """Singleton TP info — always rank 0, size 1 in v1."""
    return DistributedInfo(rank=0, size=1)