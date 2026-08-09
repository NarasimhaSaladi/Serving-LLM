"""Offline LLM API — `from serving_llm.llm import LLM`."""
from __future__ import annotations

from .llm import GenerateOutput, LLM

__all__ = ["LLM", "GenerateOutput"]