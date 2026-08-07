"""Utility helpers shared across serving_llm modules."""
from __future__ import annotations

import math
import os
import sys
from logging import Logger, getLogger


def div_even(n: int, d: int, *, allow_replicate: bool = False) -> int:
    """Divide n by d, requiring even split. If allow_replicate and n < d,
    return n (replicate across d ranks) — used for GQA where num_kv_heads < tp_size."""
    if d == 1:
        return n
    if n % d != 0:
        if allow_replicate and n < d:
            return n
        raise ValueError(f"Cannot evenly divide {n} by {d}")
    return n // d


def div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_down(a: int, b: int) -> int:
    return (a // b) * b


def align_up(a: int, b: int) -> int:
    return div_ceil(a, b) * b


def init_logger(name: str, tag: str | None = None) -> Logger:
    logger_name = f"serving_llm.{name}" if not name.startswith("serving_llm.") else name
    if tag:
        logger_name = f"{logger_name}:{tag}"
    logger = getLogger(logger_name)
    if not logger.handlers:
        import logging

        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        level = os.environ.get("FORGE_LOG_LEVEL", "INFO").upper()
        logger.setLevel(getattr(logging, level, logging.INFO))
    return logger