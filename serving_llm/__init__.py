"""serving-llm — a from-scratch CPU inference engine.

Orchestrator ported from mini-sglang (paged KV cache, continuous batching,
chunked prefill, radix prefix cache, overlap scheduling). Compute written
from scratch in PyTorch CPU ops (custom CPU attention via
torch.nn.functional.scaled_dot_product_attention with paged-KV gather).
"""

__version__ = "0.1.0"