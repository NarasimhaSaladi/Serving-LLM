"""Model registry — looks up the architecture class by name from HF config.

P9 adds Qwen2 and Qwen3. MoE (Qwen3MoeForCausalLM) and Mistral arrive in a later
phase (need models too large for CPU-laptop fp32 parity).
"""
from __future__ import annotations

import importlib


_MODEL_REGISTRY = {
    "LlamaForCausalLM": (".llama", "LlamaForCausalLM"),
    "Qwen2ForCausalLM": (".qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
}


def get_model_class(model_architecture: str, model_config):
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(
            f"Model architecture {model_architecture!r} not supported. "
            f"Supported: {list(_MODEL_REGISTRY.keys())}"
        )
    module_path, class_name = _MODEL_REGISTRY[model_architecture]
    module = importlib.import_module(module_path, package=__package__)
    model_cls = getattr(module, class_name)
    return model_cls(model_config)


def create_model(model_config, model_architecture: str | None = None) -> "BaseLLMModel":
    arch = model_architecture or model_config.architectures[0]
    return get_model_class(arch, model_config)


__all__ = ["get_model_class", "create_model"]