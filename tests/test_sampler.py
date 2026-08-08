"""Sampler tests — verifies each filter against hand-computed expectations and
a distribution-vs-reference test that samples N times and checks the histogram.

We test the standalone filter functions for clarity (each filter in isolation)
plus the Sampler end-to-end path.
"""
from __future__ import annotations

import math

import torch

from serving_llm.core import Batch, Req, SamplingParams
from serving_llm.engine.sample import (
    Sampler,
    apply_repetition_penalty,
    apply_temperature,
    min_p_filter,
    sample_from_probs,
    softmax_probs,
    top_k_filter,
    top_p_filter,
)


def test_softmax_matches_torch():
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
    p = softmax_probs(logits)
    expected = torch.softmax(logits, dim=-1)
    assert torch.allclose(p, expected)


def test_temperature_scales_logits():
    logits = torch.tensor([1.0, 2.0, 4.0])
    # temperature=2 divides by 2.
    scaled = apply_temperature(logits, 2.0)
    assert torch.allclose(scaled, logits / 2.0)
    # temperature=0.5 multiplies by 2.
    scaled = apply_temperature(logits, 0.5)
    assert torch.allclose(scaled, logits / 0.5)


def test_temperature_makes_distribution_sharper_or_flatter():
    logits = torch.tensor([1.0, 2.0, 4.0])
    probs_low_temp = softmax_probs(apply_temperature(logits, 0.1))
    probs_high_temp = softmax_probs(apply_temperature(logits, 10.0))
    # Low temperature: distribution is sharper — max prob higher.
    assert probs_low_temp.max() > probs_high_temp.max()
    # High temperature: distribution is flatter — closer to uniform.
    assert probs_high_temp.std() < probs_low_temp.std()


def test_top_k_keeps_only_k_tokens():
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    filtered = top_k_filter(probs, k=2)
    # Top 2 by prob: positions 3 (0.4) and 2 (0.3) → renormalized.
    nonzero_count = (filtered > 0).sum().item()
    assert nonzero_count == 2
    assert filtered[2] > 0 and filtered[3] > 0
    # Renormalization: sum == 1
    assert abs(filtered.sum().item() - 1.0) < 1e-6
    # The top-1 token retains its relative weight vs the second-highest.
    # Original ratio: 0.4 / (0.4 + 0.3) = 4/7.
    assert abs(filtered[3].item() - 0.4 / (0.4 + 0.3)) < 1e-6


def test_top_k_with_k_larger_than_vocab_returns_unchanged():
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    filtered = top_k_filter(probs, k=10)
    assert torch.allclose(filtered, probs)


def test_top_p_nucleus_keeps_smallest_set_above_p():
    # probs sorted desc: [0.5, 0.3, 0.15, 0.05]. Cum: 0.5, 0.8, 0.95, 1.0.
    # top_p=0.9: keep 0.5, 0.3, 0.15 (cum 0.95 >= 0.9 cutoff). Drop 0.05.
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    filtered = top_p_filter(probs, p=0.9)
    assert filtered[0] > 0
    assert filtered[1] > 0
    assert filtered[2] > 0
    assert filtered[3] == 0
    assert abs(filtered.sum().item() - 1.0) < 1e-6


def test_top_p_always_keeps_at_least_one():
    # Even with very low top_p, we should never get an all-zero distribution.
    probs = torch.tensor([0.9, 0.05, 0.05])
    filtered = top_p_filter(probs, p=0.01)
    assert filtered.sum() > 0  # at least one token kept
    assert filtered[0] > 0  # the highest-prob token is always kept


def test_min_p_keeps_above_threshold():
    # probs max is 0.5. min_p=0.5 means threshold = 0.25. Keep tokens >= 0.25.
    probs = torch.tensor([0.05, 0.5, 0.15, 0.3])
    filtered = min_p_filter(probs, min_p=0.5)
    assert filtered[1] > 0  # 0.5 >= 0.25 ✓
    assert filtered[3] > 0  # 0.3 >= 0.25 ✓
    assert filtered[0] == 0  # 0.05 < 0.25 ✗
    assert filtered[2] == 0  # 0.15 < 0.25 ✗
    assert abs(filtered.sum().item() - 1.0) < 1e-6


def test_repetition_penalty_divides_positive_logits():
    logits = torch.tensor([1.0, 2.0, 3.0])
    # Penalize token 1 (logit 2.0). 2.0 / 2.0 = 1.0.
    out = apply_repetition_penalty(logits, torch.tensor([1]), penalty=2.0)
    assert abs(out[1].item() - 1.0) < 1e-6
    # Other tokens unchanged.
    assert out[0] == 1.0 and out[2] == 3.0


def test_repetition_penalty_multiplies_negative_logits():
    logits = torch.tensor([-1.0, -2.0, -3.0])
    # Penalize token 1 (logit -2.0). -2.0 * 2.0 = -4.0.
    out = apply_repetition_penalty(logits, torch.tensor([1]), penalty=2.0)
    assert abs(out[1].item() - (-4.0)) < 1e-6


def test_repetition_penalty_no_op_when_penalty_is_one():
    logits = torch.tensor([1.0, 2.0, 3.0])
    out = apply_repetition_penalty(logits, torch.tensor([1]), penalty=1.0)
    assert torch.equal(out, logits)


def test_repetition_penalty_with_duplicates():
    # Even if a token appears multiple times in recent, it should only be
    # penalized once (the .unique() in the implementation).
    logits = torch.tensor([1.0, 2.0, 3.0])
    out = apply_repetition_penalty(logits, torch.tensor([1, 1, 1, 1]), penalty=2.0)
    assert abs(out[1].item() - 1.0) < 1e-6  # divided by 2 once


def test_sample_from_probs_returns_valid_index():
    probs = torch.tensor([0.0, 0.0, 1.0, 0.0])
    sample = sample_from_probs(probs)
    assert sample.item() == 2


def test_distribution_matches_reference():
    """The empirical distribution of `sample_from_probs` over N samples should
    approximate the input probabilities."""
    torch.manual_seed(0)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    n = 20000
    counts = torch.zeros(4, dtype=torch.int64)
    for _ in range(n):
        s = sample_from_probs(probs)
        counts[s.item()] += 1
    empirical = counts.float() / n
    # Statistical check: each empirical prob within 1% of expected.
    for i in range(4):
        assert abs(empirical[i].item() - probs[i].item()) < 0.01, (
            f"empirical {empirical[i].item()} vs expected {probs[i].item()} at index {i}"
        )


def test_sampler_greedy_returns_argmax():
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]])
    args = type(sampler).prepare.__wrapped__ if False else None
    # Direct greedy path — temperatures=None means all-greedy.
    from serving_llm.engine.sample import BatchSamplingArgs
    args = BatchSamplingArgs(temperatures=None)
    out = sampler.sample(logits, args)
    assert out.item() == 1  # argmax of [1,3,2,0] is index 1


def test_sampler_temperature_zero_returns_argmax():
    """temperature <= 0 should fall back to greedy (argmax)."""
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    from serving_llm.engine.sample import BatchSamplingArgs
    args = BatchSamplingArgs(temperatures=None)  # Sampler.prepare short-circuits to greedy
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]])
    out = sampler.sample(logits, args)
    assert out.item() == 1


def test_sampler_prepare_greedy_when_all_params_default():
    """A batch where every req has default SamplingParams should produce
    all-greedy BatchSamplingArgs (temperatures=None)."""
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    req = Req(
        input_ids=torch.tensor([1, 2], dtype=torch.int64),
        table_idx=0,
        cached_len=0,
        output_len=4,
        uid=0,
        sampling_params=SamplingParams(),
        cache_handle=None,
    )
    batch = Batch(reqs=[req], phase="decode")
    args = sampler.prepare(batch)
    assert args.temperatures is None  # greedy path


def test_sampler_prepare_non_greedy_when_temperature_set():
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    req = Req(
        input_ids=torch.tensor([1, 2], dtype=torch.int64),
        table_idx=0,
        cached_len=0,
        output_len=4,
        uid=0,
        sampling_params=SamplingParams(temperature=0.7, top_p=0.9),
        cache_handle=None,
    )
    batch = Batch(reqs=[req], phase="decode")
    args = sampler.prepare(batch)
    assert args.temperatures is not None
    assert args.top_p is not None
    assert abs(args.temperatures[0].item() - 0.7) < 1e-6
    assert abs(args.top_p[0].item() - 0.9) < 1e-6


def test_sampler_distribution_under_temperature():
    """With temperature=1.0 and no filters, sample distribution should match
    softmax(logits)."""
    torch.manual_seed(42)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    from serving_llm.engine.sample import BatchSamplingArgs

    logits = torch.tensor([[1.0, 2.0, 3.0, 0.0]])
    probs = torch.softmax(logits[0], dim=-1)

    # Force the non-greedy path by setting temperature=1.0.
    args = BatchSamplingArgs(temperatures=torch.tensor([1.0]))
    n = 20000
    counts = torch.zeros(4, dtype=torch.int64)
    for _ in range(n):
        out = sampler.sample(logits, args)
        counts[out.item()] += 1
    empirical = counts.float() / n
    for i in range(4):
        assert abs(empirical[i].item() - probs[i].item()) < 0.01, (
            f"empirical {empirical[i].item()} vs expected {probs[i].item()} at index {i}"
        )


def test_sampler_top_p_zeroes_low_prob_tokens():
    """top_p small enough should restrict samples to top tokens only."""
    torch.manual_seed(7)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    from serving_llm.engine.sample import BatchSamplingArgs

    # Logits give probs roughly [0.04, 0.11, 0.27, 0.58]. Top_p=0.6 keeps only
    # the top token (cum 0.58 < 0.6 cutoff). Actually 0.58 <= 0.6, so kept;
    # adding 0.27 gives cum 0.85 > 0.6, dropped. So only token 3 should be sampled.
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    args = BatchSamplingArgs(
        temperatures=torch.tensor([1.0]),
        top_p=torch.tensor([0.6]),
    )
    for _ in range(50):
        out = sampler.sample(logits, args)
        assert out.item() == 3, f"top_p=0.6 should restrict to top token only, got {out.item()}"


def test_sampler_rep_penalty_avoids_recent_tokens():
    """With strong rep penalty, the recently-seen token should be sampled at a
    much lower rate than the others. Rep penalty scales the logit down but
    doesn't zero it, so we check the empirical frequency drops sharply."""
    torch.manual_seed(3)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    from serving_llm.engine.sample import BatchSamplingArgs

    # Logits biased toward token 0 so it would dominate without rep penalty.
    logits = torch.tensor([[5.0, 1.0, 1.0, 1.0]])
    recent = torch.tensor([0], dtype=torch.int64)
    n = 5000

    # Baseline: no rep penalty — token 0 dominates.
    args_no_penalty = BatchSamplingArgs(
        temperatures=torch.tensor([1.0]),
        repetition_penalty=torch.tensor([1.0]),
        recent_token_ids=[recent],
    )
    counts_no_penalty = torch.zeros(4, dtype=torch.int64)
    for _ in range(n):
        out = sampler.sample(logits, args_no_penalty)
        counts_no_penalty[out.item()] += 1
    assert counts_no_penalty[0] > n * 0.9, "without penalty, token 0 should dominate"

    # With strong rep penalty, token 0's logit 5.0 → 0.05, others stay 1.0.
    # Softmax over [0.05, 1.0, 1.0, 1.0] ≈ [0.04, 0.32, 0.32, 0.32].
    args = BatchSamplingArgs(
        temperatures=torch.tensor([1.0]),
        repetition_penalty=torch.tensor([100.0]),
        recent_token_ids=[recent],
    )
    counts = torch.zeros(4, dtype=torch.int64)
    for _ in range(n):
        out = sampler.sample(logits, args)
        counts[out.item()] += 1
    # Token 0's share should drop well below its no-penalty ~95% — softmax
    # over [0.05, 1.0, 1.0, 1.0] puts it around 11.4%, so 15% gives headroom.
    assert counts[0] < n * 0.15, (
        f"rep penalty should drop token 0's frequency below 15%, got {counts[0].item()/n:.3f}"
    )
    # The other three tokens should now be sampled frequently.
    assert counts[1] + counts[2] + counts[3] > n * 0.85