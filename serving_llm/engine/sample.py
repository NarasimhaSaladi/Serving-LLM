"""Sampler — from-scratch torch implementation of temperature / top-k / top-p / min-p /
repetition-penalty sampling.

P4 expands the P2 greedy stub into a real categorical sampler. All filters are
implemented as plain torch ops — no FlashInfer, no custom kernels. The flow per
request is:

  1. Apply repetition penalty to logits (HF "CTRL" formula: /penalty if logit>0
     else *penalty, scatter back over the recently-generated token ids).
  2. Scale by 1/temperature (with a guard: temperature below MIN_T is greedy).
  3. Compute softmax → probs.
  4. Apply min-p filter (drop tokens with prob < min_p * max_prob).
  5. Apply top-k filter (keep top_k highest probs, zero the rest, renormalize).
  6. Apply top-p filter (nucleus: sort desc, cumulative sum, drop tail above p).
  7. Sample one token via torch.multinomial.

When all params are greedy (temperature=0 or top_k=1, top_p=1, min_p=0, rep=1)
we skip straight to torch.argmax — this preserves P3's exact-match parity
against `transformers` for greedy decoding.

Per-req loop is O(batch_size); we vectorize the per-req filter work. P8 may
batch the filters across reqs if profiling shows the loop dominating.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from serving_llm.core import Batch


# Below this temperature we treat sampling as greedy (matches HF's behavior
# and mini-sglang's MIN_T clamp).
MIN_T = 1e-6
MIN_P = 1e-6


@dataclass
class BatchSamplingArgs:
    """Per-batch sampling parameters. Tensors are [batch_size] on the engine
    device; `recent_token_ids` is a list of int64 tensors (one per req, ragged)
    carrying the input + generated tokens for repetition penalty."""

    temperatures: "torch.Tensor | None" = None  # None ⇒ all-greedy
    top_k: "torch.Tensor | None" = None
    top_p: "torch.Tensor | None" = None
    min_p: "torch.Tensor | None" = None
    repetition_penalty: "torch.Tensor | None" = None
    recent_token_ids: "List[torch.Tensor] | None" = None  # for rep penalty


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def prepare(self, batch: "Batch") -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        min_ps = [max(p.min_p, 0.0) for p in params]
        rep_penalties = [p.repetition_penalty for p in params]

        temperatures = torch.tensor(ts, dtype=torch.float32, device=self.device)
        top_k_t = None if all(k == self.vocab_size for k in top_ks) else torch.tensor(top_ks, dtype=torch.int32, device=self.device)
        top_p_t = None if all(p == 1.0 for p in top_ps) else torch.tensor(top_ps, dtype=torch.float32, device=self.device)
        min_p_t = None if all(p == 0.0 for p in min_ps) else torch.tensor(min_ps, dtype=torch.float32, device=self.device)
        rep_t = None if all(r == 1.0 for r in rep_penalties) else torch.tensor(rep_penalties, dtype=torch.float32, device=self.device)

        recent = None
        if rep_t is not None:
            recent = [r.input_ids.to(torch.int64) for r in batch.reqs]

        return BatchSamplingArgs(
            temperatures=temperatures,
            top_k=top_k_t,
            top_p=top_p_t,
            min_p=min_p_t,
            repetition_penalty=rep_t,
            recent_token_ids=recent,
        )

    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        # logits: [batch_size, vocab_size]
        if args.temperatures is None:
            return torch.argmax(logits, dim=-1).to(torch.int32)

        batch_size = logits.shape[0]
        out = torch.empty(batch_size, dtype=torch.int32, device=logits.device)
        for i in range(batch_size):
            logit_i = logits[i].clone()  # [vocab_size]

            # 1) Repetition penalty — CTRL formula, scatter back over recent tokens.
            if args.repetition_penalty is not None and args.recent_token_ids is not None:
                penalty = float(args.repetition_penalty[i].item())
                if penalty != 1.0:
                    recent = args.recent_token_ids[i].to(logit_i.device).unique()
                    if recent.numel() > 0:
                        scores = logit_i[recent]
                        scores = torch.where(scores < 0, scores * penalty, scores / penalty)
                        logit_i[recent] = scores

            # 2) Temperature scaling.
            temp = float(args.temperatures[i].item())
            logit_i = logit_i / max(temp, MIN_T)

            # 3) Softmax → probs.
            probs = F.softmax(logit_i, dim=-1)

            # 4) Min-p filter.
            if args.min_p is not None:
                min_p = float(args.min_p[i].item())
                if min_p > 0.0:
                    probs = min_p_filter(probs, min_p)

            # 5) Top-k filter.
            if args.top_k is not None:
                k = int(args.top_k[i].item())
                if k > 0 and k < probs.shape[-1]:
                    probs = top_k_filter(probs, k)

            # 6) Top-p filter.
            if args.top_p is not None:
                top_p = float(args.top_p[i].item())
                if top_p < 1.0:
                    probs = top_p_filter(probs, top_p)

            # 7) Sample one token.
            if probs.sum() == 0:
                out[i] = torch.argmax(logits[i]).to(torch.int32)
            else:
                out[i] = torch.multinomial(probs, num_samples=1, replacement=True).to(torch.int32)
        return out


# ---------------------------------------------------------------------------
# Standalone filter functions (exposed for tests and external callers).
# ---------------------------------------------------------------------------

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """logits / max(temperature, MIN_T)."""
    return logits / max(temperature, MIN_T)


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=-1)


def top_k_filter(probs: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the top-k probs (set the rest to zero), renormalize."""
    if k <= 0 or k >= probs.shape[-1]:
        return probs
    topk_vals, topk_idx = torch.topk(probs, k)
    mask = torch.zeros_like(probs)
    mask[topk_idx] = 1.0
    filtered = probs * mask
    s = filtered.sum()
    return filtered / s if s > 0 else probs


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of tokens whose cumulative
    probability >= p. Sort descending, walk the cumulative sum, drop the tail
    *after* the first token that crosses the threshold (so the crossing token
    is included). Always keep at least one token so the distribution never
    collapses to 0. Matches the HF TopPLogitsWarper convention.
    """
    if p >= 1.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    # remove_mask = True where cum > p (these are candidates for removal).
    # Shift right by 1 so the FIRST token to cross the threshold is kept.
    remove_mask = cum > p
    remove_mask[1:] = remove_mask[:-1].clone()
    remove_mask[0] = False  # always keep the highest-prob token
    keep_mask = ~remove_mask
    original_mask = torch.zeros_like(probs).bool()
    original_mask[sorted_idx[keep_mask]] = True
    filtered = probs * original_mask
    s = filtered.sum()
    return filtered / s if s > 0 else probs


def min_p_filter(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    """Keep tokens with prob >= min_p * max_prob."""
    if min_p <= 0.0:
        return probs
    p_max = probs.max()
    threshold = min_p * p_max
    keep = probs >= threshold
    filtered = probs * keep
    s = filtered.sum()
    return filtered / s if s > 0 else probs


def apply_repetition_penalty(logits: torch.Tensor, recent_token_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    """HF CTRL formula: for each unique id in recent_token_ids,
    if logit > 0 divide by penalty, else multiply by penalty."""
    if penalty == 1.0 or recent_token_ids.numel() == 0:
        return logits
    out = logits.clone()
    unique_ids = recent_token_ids.to(logits.device).unique()
    scores = out[unique_ids]
    scores = torch.where(scores < 0, scores * penalty, scores / penalty)
    out[unique_ids] = scores
    return out


def sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Sample one token from a probability distribution. Returns int32 scalar."""
    if probs.sum() == 0:
        return torch.argmax(probs).to(torch.int32)
    return torch.multinomial(probs, num_samples=1, replacement=True).to(torch.int32)


__all__ = [
    "BatchSamplingArgs",
    "Sampler",
    "apply_temperature",
    "softmax_probs",
    "top_k_filter",
    "top_p_filter",
    "min_p_filter",
    "apply_repetition_penalty",
    "sample_from_probs",
]