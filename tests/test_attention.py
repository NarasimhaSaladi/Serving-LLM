"""Attention backend tests — verifies CpuSdpaBackend matches a naive attention
implementation, including the GQA expansion and the prefill causal mask.

We build a tiny fake KV pool, a tiny model config, and run the backend directly
(no full Engine — that's the integration test in test_parity.py).
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from serving_llm.attention.cpu_sdpa import CpuSdpaBackend, CpuSdpaMetadata
from serving_llm.core import Context, reset_global_ctx, set_global_ctx
from serving_llm.kvcache import MHAKVCache


class _FakeConfig:
    def __init__(self, num_qo_heads, num_kv_heads, head_dim):
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim


def _naive_attention(q, k, v, is_causal=True):
    """Reference implementation: standard scaled dot product, no batching tricks."""
    # q: [num_q, num_qo, head_dim], k/v: [num_kv, num_kv_heads, head_dim]
    # We expand kv_heads to q_heads via repeat_interleave (matches the backend).
    g = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    # Per-head: [num_qo, num_q, head_dim] x [num_qo, head_dim, num_kv]
    q_h = q.permute(1, 0, 2)  # [num_qo, num_q, head_dim]
    k_h = k.permute(1, 0, 2)  # [num_qo, num_kv, head_dim]
    v_h = v.permute(1, 0, 2)
    scores = torch.matmul(q_h, k_h.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if is_causal:
        # bottom-right aligned causal mask: q_idx attends to k_idx if k_idx - (num_kv - num_q) <= q_idx
        num_q, num_kv = q.shape[0], k.shape[0]
        # mask[q, k] = -inf if k < (num_kv - num_q) + q
        offset = num_kv - num_q
        mask = torch.full((num_q, num_kv), float("-inf"))
        for qi in range(num_q):
            for ki in range(num_kv):
                if ki <= qi + offset:
                    mask[qi, ki] = 0
        scores = scores + mask
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_h)  # [num_qo, num_q, head_dim]
    return out.permute(1, 0, 2)  # [num_q, num_qo, head_dim]


def _setup_engine_ctx(num_pages, num_qo, num_kv, head_dim, num_layers=1):
    cfg = _FakeConfig(num_qo, num_kv, head_dim)
    ctx = Context(page_size=1)
    ctx.kv_cache = MHAKVCache(
        num_kv_heads=num_kv,
        num_layers=num_layers,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    reset_global_ctx()
    set_global_ctx(ctx)
    backend = CpuSdpaBackend(cfg)
    return ctx, backend


def test_attention_prefill_single_request_matches_naive():
    torch.manual_seed(0)
    num_q, num_kv, head_dim = 4, 2, 8
    ctx, backend = _setup_engine_ctx(num_pages=32, num_qo=num_q, num_kv=num_kv, head_dim=head_dim)

    seq_len = 5
    q = torch.randn(seq_len, num_q, head_dim)
    k = torch.randn(seq_len, num_kv, head_dim)
    v = torch.randn(seq_len, num_kv, head_dim)

    # Page table: assign slots 0..seq_len-1 for this request at table_idx 0.
    page_table = torch.zeros((1, seq_len), dtype=torch.int32)
    page_table[0, :seq_len] = torch.arange(seq_len, dtype=torch.int32)
    ctx.page_table = page_table

    # out_loc = same as page_table slice (we're storing at slots 0..seq_len-1).
    out_loc = torch.arange(seq_len, dtype=torch.int64)

    # Build a minimal Batch stand-in.
    from serving_llm.core import Batch
    batch = Batch(reqs=[], phase="prefill")
    batch.out_loc = out_loc
    batch.padded_reqs = []
    batch.attn_metadata = CpuSdpaMetadata(
        q_seq_lens=[seq_len],
        k_seq_lens=[seq_len],
        kv_indices=torch.arange(seq_len, dtype=torch.int64),
        cu_q_lens=torch.tensor([0, seq_len], dtype=torch.int64),
        cu_k_lens=torch.tensor([0, seq_len], dtype=torch.int64),
        last_indices=torch.tensor([seq_len - 1], dtype=torch.int64),
        is_decode=False,
    )

    out = backend.forward(q, k, v, layer_id=0, batch=batch)
    # out shape: [seq_len, num_q*head_dim]
    out = out.view(seq_len, num_q, head_dim)

    expected = _naive_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, expected, atol=1e-5), f"max diff: {(out - expected).abs().max()}"


def test_attention_decode_attends_to_all_keys():
    """Decode: q_len=1, k_len=N, no mask. Should match naive non-causal attention."""
    torch.manual_seed(1)
    num_q, num_kv, head_dim = 4, 2, 8
    ctx, backend = _setup_engine_ctx(num_pages=32, num_qo=num_q, num_kv=num_kv, head_dim=head_dim)

    # Pre-populate pool with N existing keys at slots 0..N-1
    N = 6
    existing_k = torch.randn(N, num_kv, head_dim)
    existing_v = torch.randn(N, num_kv, head_dim)
    ctx.kv_cache.store_kv(existing_k, existing_v, torch.arange(N, dtype=torch.int64), layer_id=0)

    # New token at slot N (decode): just one new q/k/v triple.
    new_k = torch.randn(1, num_kv, head_dim)
    new_v = torch.randn(1, num_kv, head_dim)
    new_q = torch.randn(1, num_q, head_dim)

    out_loc = torch.tensor([N], dtype=torch.int64)

    from serving_llm.core import Batch
    batch = Batch(reqs=[], phase="decode")
    batch.out_loc = out_loc
    batch.padded_reqs = []
    batch.attn_metadata = CpuSdpaMetadata(
        q_seq_lens=[1],
        k_seq_lens=[N + 1],
        kv_indices=torch.arange(N + 1, dtype=torch.int64),
        cu_q_lens=torch.tensor([0, 1], dtype=torch.int64),
        cu_k_lens=torch.tensor([0, N + 1], dtype=torch.int64),
        last_indices=torch.tensor([0], dtype=torch.int64),
        is_decode=True,
    )

    out = backend.forward(new_q, new_k, new_v, layer_id=0, batch=batch)
    out = out.view(1, num_q, head_dim)

    # Naive: q attends to all (N+1) keys, no mask.
    all_k = torch.cat([existing_k, new_k], dim=0)
    all_v = torch.cat([existing_v, new_v], dim=0)
    expected = _naive_attention(new_q, all_k, all_v, is_causal=False)
    assert torch.allclose(out, expected, atol=1e-5), f"max diff: {(out - expected).abs().max()}"


def test_attention_gqa_expansion():
    """With num_qo=8, num_kv=2, group_size=4 — backend should expand correctly."""
    torch.manual_seed(2)
    num_q, num_kv, head_dim = 8, 2, 8
    ctx, backend = _setup_engine_ctx(num_pages=32, num_qo=num_q, num_kv=num_kv, head_dim=head_dim)

    seq_len = 4
    q = torch.randn(seq_len, num_q, head_dim)
    k = torch.randn(seq_len, num_kv, head_dim)
    v = torch.randn(seq_len, num_kv, head_dim)

    from serving_llm.core import Batch
    batch = Batch(reqs=[], phase="prefill")
    batch.out_loc = torch.arange(seq_len, dtype=torch.int64)
    batch.padded_reqs = []
    batch.attn_metadata = CpuSdpaMetadata(
        q_seq_lens=[seq_len],
        k_seq_lens=[seq_len],
        kv_indices=torch.arange(seq_len, dtype=torch.int64),
        cu_q_lens=torch.tensor([0, seq_len], dtype=torch.int64),
        cu_k_lens=torch.tensor([0, seq_len], dtype=torch.int64),
        last_indices=torch.tensor([seq_len - 1], dtype=torch.int64),
        is_decode=False,
    )

    out = backend.forward(q, k, v, layer_id=0, batch=batch).view(seq_len, num_q, head_dim)
    expected = _naive_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, expected, atol=1e-5), f"max diff: {(out - expected).abs().max()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SDPA path")
@pytest.mark.parametrize("lengths", [(3, 3), (3, 5)])
def test_cuda_batched_gqa_then_paged_decode(lengths):
    from serving_llm.core import Batch

    torch.manual_seed(17)
    ctx, backend = _setup_engine_ctx(16, 8, 2, 32)
    ctx.kv_cache = backend.kv_cache = MHAKVCache(
        2, 1, 32, 16, 1, torch.float32, torch.device("cuda")
    )
    slots = torch.randperm(16, device="cuda")
    count = sum(lengths)
    q = torch.randn(count + 2, 8, 32, device="cuda")
    k = torch.randn(count + 2, 2, 32, device="cuda")
    v = torch.randn_like(k)
    for decode in (False, True):
        batch = Batch([], "decode" if decode else "prefill")
        new = slice(count, count + 2) if decode else slice(None, count)
        batch.out_loc = slots[new]
        q_lens = [1, 1] if decode else list(lengths)
        k_lens = [n + int(decode) for n in lengths]
        indices = torch.arange(count, device="cuda").split(lengths)
        if decode:
            indices = [torch.cat((idx, idx.new_tensor([count + i]))) for i, idx in enumerate(indices)]
        batch.attn_metadata = CpuSdpaMetadata(
            q_lens, k_lens, slots[torch.cat(indices)],
            [0, q_lens[0], sum(q_lens)], [0, k_lens[0], sum(k_lens)],
            torch.empty(0), decode,
        )
        actual = backend.forward(q[new], k[new], v[new], 0, batch)
        expected = torch.cat([
            _naive_attention(qi.cpu(), k[idx].cpu(), v[idx].cpu(), is_causal=not decode)
            for qi, idx in zip(q[new].split(q_lens), indices)
        ])
        torch.testing.assert_close(actual.cpu(), expected.flatten(1), atol=1e-5, rtol=1e-5)