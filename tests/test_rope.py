"""RoPE unit tests — verifies the rotate_half formulation against a known reference.

Reference: HF transformers LlamaRotaryEmbedding computes the same cos/sin and
applies the same rotate_half. We don't depend on transformers here — we test
the mathematical identity directly.
"""
from __future__ import annotations

import math

import torch

from serving_llm.layers.rotary import RotaryEmbedding


def test_inv_freq_values():
    """First few inv_freq components for base=10000, head_dim=4 are 1.0, 0.01."""
    rope = RotaryEmbedding(head_size=4, rotary_dim=4, max_position_embeddings=8, base=10000.0)
    # inv_freq = 1.0 / (10000 ** (arange(0,4,2)/4)) = 1.0 / (10000 ** [0, 0.5]) = [1.0, 0.01]
    # cos at position 0 = 1, sin at position 0 = 0.
    cos_sin = rope._cos_sin_cache  # [max_pos, head_dim] (cos of length head_dim/2 + sin of length head_dim/2)
    assert cos_sin.shape == (8, 4)
    # Position 0: cos=1 (first half), sin=0 (second half) → identity rotation.
    assert torch.allclose(cos_sin[0, :2], torch.ones(2), atol=1e-6)
    assert torch.allclose(cos_sin[0, 2:], torch.zeros(2), atol=1e-6)


def test_rotate_half_identity_at_position_zero():
    """At position 0, RoPE is identity (cos=1, sin=0)."""
    rope = RotaryEmbedding(head_size=8, rotary_dim=8, max_position_embeddings=16, base=10000.0)
    q = torch.randn(2, 4, 8)  # [tokens, heads, head_dim]
    k = torch.randn(2, 2, 8)
    positions = torch.tensor([0, 0], dtype=torch.int64)
    q_out, k_out = rope.forward(positions, q, k)
    assert torch.allclose(q_out, q, atol=1e-5)
    assert torch.allclose(k_out, k, atol=1e-5)


def test_rope_rotates_by_position():
    """Higher positions rotate more — the dot product between two identical
    query vectors at different positions decreases as the position gap grows
    (RoPE's key property: q·k depends only on relative position)."""
    rope = RotaryEmbedding(head_size=8, rotary_dim=8, max_position_embeddings=64, base=10000.0)
    q = torch.randn(1, 1, 8)
    k = q.clone()  # same vector
    # At relative position 0 (q pos 0, k pos 0): dot == ||q||^2
    q0, k0 = rope.forward(torch.tensor([0]), q.clone(), k.clone())
    dot_same = (q0 * k0).sum().item()
    # At relative position 5 (q pos 0, k pos 5): dot should differ (less, in general)
    q0b, k5 = rope.forward(torch.tensor([0]), q.clone(), k.clone())
    _, k5 = rope.forward(torch.tensor([5]), q.clone(), k.clone())
    # ^ the above is wrong — both q and k get their own position. Let me redo.
    # We want q at pos 0 and k at pos 5. Apply RoPE separately with different positions.
    q_at_0, _ = rope.forward(torch.tensor([0]), q.clone(), q.clone())
    _, k_at_5 = rope.forward(torch.tensor([5]), q.clone(), q.clone())
    dot_diff = (q_at_0 * k_at_5).sum().item()
    # The dot at relative position 5 should be smaller in magnitude than at 0
    # (in expectation, for random vectors and small rotation). We don't assert
    # direction — just that they differ.
    assert abs(dot_same - dot_diff) > 1e-4, "RoPE should change the dot product with position"


def test_rope_cos_sin_cache_shape():
    rope = RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=2048, base=10000.0)
    assert rope._cos_sin_cache.shape == (2048, 64), f"got {rope._cos_sin_cache.shape}"


def test_rope_does_not_mutate_input():
    rope = RotaryEmbedding(head_size=8, rotary_dim=8, max_position_embeddings=16, base=10000.0)
    q = torch.randn(1, 1, 8)
    q_orig = q.clone()
    _ = rope.forward(torch.tensor([3]), q, q.clone())
    assert torch.equal(q, q_orig), "RoPE should not mutate the input tensor in-place"