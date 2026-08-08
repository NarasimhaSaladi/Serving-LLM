"""Base class for all causal LM model definitions."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from serving_llm.layers import BaseOP


class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...


__all__ = ["BaseLLMModel"]