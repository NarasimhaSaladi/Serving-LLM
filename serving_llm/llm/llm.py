"""LLM — offline batch inference API.

The user-facing entry point for batch generation:

    from serving_llm.llm import LLM
    llm = LLM("path/to/model")
    outputs = llm.generate(["prompt 1", "prompt 2"], max_new_tokens=64)
    print(outputs[0].text)

Wraps `Engine` + `Scheduler.run()` (P6 continuous batching + chunked prefill).
Returns `List[GenerateOutput]` with both `.text` and `.token_ids` per prompt.

Differences from mini-sglang's `LLM`:
  - Wraps `Engine` rather than subclassing `Scheduler` (serving-llm's ownership is
    inverted: Engine owns the KV pool; Scheduler is a transient driver).
  - `max_new_tokens` overrides `sampling_params.max_tokens` (serving-llm convention
    from P2–P6; mini-sglang uses `sampling_params.max_tokens` only).
  - Returns `GenerateOutput` dataclass instead of a dict.
"""
from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
from typing import List, Sequence, Union

import torch

from serving_llm.core import SamplingParams
from serving_llm.engine import Engine, EngineConfig
from serving_llm.scheduler import PendingReq, Scheduler


@dataclass
class GenerateOutput:
    text: str
    token_ids: List[int]


def _broadcast_sampling_params(
    sampling_params: Union[SamplingParams, Sequence[SamplingParams], None],
    num_prompts: int,
    max_new_tokens: int,
) -> List[SamplingParams]:
    if sampling_params is None:
        return [SamplingParams(temperature=0.0, max_tokens=max_new_tokens)] * num_prompts
    if isinstance(sampling_params, SamplingParams):
        return [dc_replace(sampling_params, max_tokens=max_new_tokens)] * num_prompts
    sp_list = list(sampling_params)
    if len(sp_list) != num_prompts:
        raise ValueError(
            f"sampling_params list length ({len(sp_list)}) != num_prompts ({num_prompts})"
        )
    return [dc_replace(sp, max_tokens=max_new_tokens) for sp in sp_list]


class LLM:
    def __init__(self, model_path: str, *, dtype: torch.dtype = torch.float16, **engine_kwargs):
        cfg = EngineConfig(model_path=model_path, dtype=dtype, **engine_kwargs)
        self.engine = Engine(cfg)

    @property
    def tokenizer(self):
        return self.engine.tokenizer

    def generate(
        self,
        prompts: Sequence[str],
        *,
        sampling_params: Union[SamplingParams, Sequence[SamplingParams], None] = None,
        max_new_tokens: int = 128,
    ) -> List[GenerateOutput]:
        sp_list = _broadcast_sampling_params(sampling_params, len(prompts), max_new_tokens)
        tok = self.tokenizer
        pending: List[PendingReq] = []
        for i, prompt in enumerate(prompts):
            input_ids = torch.tensor(tok.encode(prompt), dtype=torch.int64)
            if len(input_ids) == 0:
                raise ValueError(f"Prompt {i} tokenized to zero tokens")
            pending.append(PendingReq(uid=i, input_ids=input_ids, sampling_params=sp_list[i]))

        scheduler = Scheduler(self.engine, self.engine.config)
        outputs = scheduler.run(pending)
        return [
            GenerateOutput(text=tok.decode(outputs[i]), token_ids=outputs[i])
            for i in range(len(prompts))
        ]

    def shutdown(self) -> None:
        self.engine.shutdown()

    def __enter__(self) -> "LLM":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()


__all__ = ["LLM", "GenerateOutput"]