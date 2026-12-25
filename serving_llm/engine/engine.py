"""Engine — ported from minisgl/engine/engine.py, TP=1, no CUDA graphs, no distributed.

The Engine owns:
  - the model (loaded from safetensors),
  - the KV pool (paged CPU tensors),
  - the page table (int32, [max_running_req+1, max_seq_len]),
  - the attention backend,
  - the sampler.

forward_batch(batch, args) is the only path through the model: it sets the
global Context's active batch, runs model.forward() (which pulls input_ids and
positions from ctx.batch), samples, and returns the next tokens.

Engine.generate(prompts, max_new_tokens=...) is the P2 demo entry point. It
builds Reqs, allocates pages, runs one prefill (extend) and N-1 decodes, and
returns the decoded token ids per prompt.
"""
from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
from itertools import accumulate
from typing import List, Sequence

import torch

from serving_llm.attention import create_attention_backend
from serving_llm.attention.cpu_sdpa import CpuSdpaMetadata
from serving_llm.core import Batch, Context, SamplingParams, reset_global_ctx, set_global_ctx
from serving_llm.distributed.info import get_tp_info
from serving_llm.env import ENV
from serving_llm.kvcache import create_kvcache_pool
from serving_llm.layers import get_rope
from serving_llm.models import ModelConfig, create_model, load_weight
from serving_llm.scheduler import CacheManager, PendingReq, Scheduler
from serving_llm.tokenizer import ForgeTokenizer
from serving_llm.utils import init_logger

from .config import EngineConfig
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)

# Default KV pool size (tokens, since page_size=1). 8192 is enough for ~8k
# total cached tokens across all requests — fine for P2. P5 will size from a
# memory budget.
_DEFAULT_NUM_PAGES = 8192


@dataclass
class ForwardOutput:
    next_tokens: torch.Tensor  # int32 [batch_size]


class Engine:
    def __init__(self, config: EngineConfig):
        # Touch TP info (returns DistributedInfo(0, 1)).
        _ = get_tp_info()

        # Apply thread setting (P8 will explore this in detail).
        torch.set_num_threads(ENV.NUM_THREADS)

        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self.config = config
        model_config = config.model_config

        # Build the global Context. We reset it first so multiple engines can be
        # built in one process (mainly tests).
        reset_global_ctx()
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        # Build the model. RoPE needs to be initialized on the real device (it
        # caches cos/sin), so we materialize weights with the real dtype rather
        # than using the meta-device trick.
        torch.manual_seed(42)
        get_rope.cache_clear()
        self.model = create_model(model_config)
        self._load_weights(model_config)
        # BaseOP isn't a torch.nn.Module, so no .eval() — we have no dropout
        # or batchnorm to disable, and forward_batch() wraps in torch.no_grad().

        # KV pool. +1 dummy page for the dummy req (matches mini-sglang convention).
        num_pages = config.num_pages or _DEFAULT_NUM_PAGES
        self.num_pages = num_pages
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=model_config,
            num_pages=num_pages + 1,
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
        )

        # Page table. +1 row for a dummy req whose pages all point at the dummy
        # page index (num_pages). [max_running_req+1, max_seq_len].
        max_seq_len = min(config.max_seq_len, num_pages)
        self.max_seq_len = max_seq_len
        self.max_running_req = config.max_running_req
        self.ctx.page_table = self.page_table = torch.zeros(
            (config.max_running_req + 1, max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        self.page_table[self.max_running_req].fill_(num_pages)  # dummy → dummy page

        # Token pool — decouples batch.input_ids from req.input_ids so the
        # overlap scheduler (P10) can build the next batch's input_ids BEFORE
        # the current forward's sampled token is appended to req.input_ids
        # (append_host runs in _process_last_data, which executes AFTER
        # schedule_next_batch in overlap mode). The sampler writes the new
        # token to token_pool[req.table_idx, req.device_len] at forward time;
        # _populate_batch gathers batch.input_ids from
        # token_pool[req.table_idx, cached_len:device_len]. With complete_one
        # moved to run right after future.result() (before the next schedule),
        # the read slice always includes the just-written token.
        # [max_running_req+1, max_seq_len] int64; row max_running_req is a
        # dummy (matches page_table convention).
        self.token_pool = torch.zeros(
            (config.max_running_req + 1, max_seq_len),
            dtype=torch.int64,
            device=self.device,
        )

        # Attention backend.
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, model_config
        )
        self.ctx.moe_backend = None

        # Sampler.
        self.sampler = Sampler(self.device, model_config.vocab_size)

        # Tokenizer (lazy; only needed for generate()).
        self._tokenizer = None

        # P5: page allocation + radix prefix cache moved into CacheManager.
        # The Engine owns the KV pool and page_table tensor; CacheManager owns
        # the free list, the radix tree, and per-req admission/completion.
        self.cache_manager = CacheManager(
            num_pages=num_pages,
            page_size=config.page_size,
            page_table=self.page_table,
            max_running_req=config.max_running_req,
            cache_type=config.cache_type,
        )

        logger.info(
            "Engine ready: model=%s, layers=%d, kv_pages=%d, dtype=%s, threads=%d",
            model_config.architectures[0],
            model_config.num_layers,
            num_pages,
            str(self.dtype),
            torch.get_num_threads(),
        )

    def _load_weights(self, model_config: ModelConfig) -> None:
        logger.info("Loading weights from %s", self.config.model_path)
        state_dict: dict[str, torch.Tensor] = {}
        for name, tensor in load_weight(self.config.model_path, self.device, dtype=self.dtype):
            state_dict[name] = tensor
        self.model.load_state_dict(state_dict)
        # BaseOP.load_state_dict does setattr(self, name, item) — it REPLACES
        # the placeholder tensor with the loaded one (not copy-in-place). Since
        # load_weight opens safetensors with device=str(self.device), the
        # loaded tensors are already on self.device, so the model's weights
        # end up on self.device with no extra .to() needed. (BaseOP isn't a
        # nn.Module, so it has no .to() method anyway.) Buffers prefixed with
        # '_' (e.g. RotaryEmbedding._cos_sin_cache) are skipped by
        # load_state_dict; RotaryEmbedding.forward migrates that lazily on
        # first call.
        # Drop the model's empty placeholder weights by replacing them — done by load_state_dict.

    @property
    def tokenizer(self) -> ForgeTokenizer:
        if self._tokenizer is None:
            self._tokenizer = ForgeTokenizer.from_pretrained(self.config.model_path)
        return self._tokenizer

    # ------------------------------------------------------------------
    # Batch population: the scheduler creates a Batch(reqs, phase) and hands
    # it here to fill in input_ids/positions/out_loc/attn_metadata.
    # ------------------------------------------------------------------
    def _populate_batch(self, batch: Batch) -> None:
        reqs = batch.reqs
        input_ids_parts = []
        positions_parts = []
        out_loc_parts = []
        for req in reqs:
            # Read from token_pool (not req.input_ids) so the overlap scheduler
            # can build the next batch before append_host extends input_ids.
            ids = self.token_pool[req.table_idx, req.cached_len : req.device_len]
            input_ids_parts.append(ids)
            positions_parts.append(torch.arange(req.cached_len, req.device_len, dtype=torch.int64, device=self.device))
            out_loc_parts.append(self.page_table[req.table_idx, req.cached_len : req.device_len].to(torch.int64))

        batch.input_ids = torch.cat(input_ids_parts).to(torch.int64)
        batch.positions = torch.cat(positions_parts).to(torch.int64)
        batch.out_loc = torch.cat(out_loc_parts)
        batch.padded_reqs = list(reqs)

        self._build_attn_metadata(batch, batch.phase)

    def _build_attn_metadata(self, batch: Batch, phase: str) -> None:
        reqs = batch.padded_reqs
        q_seq_lens = [req.extend_len for req in reqs]
        k_seq_lens = [req.device_len for req in reqs]

        # kv_indices: for each req, the slot indices [0..k_len) of the kv pool
        # we should gather. The page table already maps position -> slot.
        kv_idx_parts = []
        for req in reqs:
            kv_idx_parts.append(self.page_table[req.table_idx, : req.device_len].to(torch.int64))
        kv_indices = torch.cat(kv_idx_parts)

        # Python slices consume host integers. CUDA scalar bounds would synchronize
        # the stream repeatedly for every request in every attention layer.
        cu_q = list(accumulate(q_seq_lens, initial=0))
        cu_k = list(accumulate(k_seq_lens, initial=0))
        last_indices = torch.tensor(
            [end - 1 for end in cu_q[1:]], dtype=torch.int64, device=self.device
        )

        padded_indices = padding_mask = None
        if phase == "decode" and self.device.type == "cuda" and len(set(k_seq_lens)) > 1:
            rows = self.page_table[[req.table_idx for req in reqs], : max(k_seq_lens)]
            lens = torch.tensor(k_seq_lens, device=self.device).unsqueeze(1)
            valid = torch.arange(rows.shape[1], device=self.device) < lens
            # Pad with the request's own first slot: unwritten slots may hold NaN,
            # which would survive a zero attention weight.
            padded_indices = torch.where(valid, rows, rows[:, :1]).to(torch.int64).view(-1)
            padding_mask = valid[:, None, None, :]

        batch.attn_metadata = CpuSdpaMetadata(
            q_seq_lens=q_seq_lens,
            k_seq_lens=k_seq_lens,
            kv_indices=kv_indices,
            cu_q_lens=cu_q,
            cu_k_lens=cu_k,
            last_indices=last_indices,
            is_decode=(phase == "decode"),
            padded_indices=padded_indices,
            padding_mask=padding_mask,
        )

    # ------------------------------------------------------------------
    # forward_batch: the only path through the model.
    # ------------------------------------------------------------------
    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        with torch.no_grad():
            with self.ctx.forward_batch(batch):
                logits = self.model.forward()
        next_tokens = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        # Write sampled tokens to token_pool at position req.device_len (the
        # position each new token occupies). This decouples the next batch's
        # input_ids (read from token_pool in _populate_batch) from req.input_ids
        # (extended by append_host in _process_last_data, AFTER schedule_next_batch
        # in overlap mode). Runs on the compute thread; the next schedule reads
        # token_pool only after future.result() returns, so the write is visible.
        # complete_one (in Scheduler._complete_batch, scheduler thread) advances
        # device_len AFTER this write, so the write targets the pre-advance slot.
        if batch.size > 0:
            table_idxs = torch.tensor([req.table_idx for req in batch.reqs], dtype=torch.int64, device=self.device)
            device_lens = torch.tensor([req.device_len for req in batch.reqs], dtype=torch.int64, device=self.device)
            self.token_pool[table_idxs, device_lens] = next_tokens.to(torch.int64)
        return ForwardOutput(next_tokens=next_tokens)

    # ------------------------------------------------------------------
    # generate(): drive the Scheduler (continuous batching + chunked prefill).
    # ------------------------------------------------------------------
    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 1,
        sampling_params: SamplingParams | None = None,
    ) -> List[List[int]]:
        # `max_new_tokens` controls the Req's output length (preserves P2–P5
        # behavior). Override sampling_params.max_tokens to match so the
        # scheduler's PendingReq.output_len is correct.
        sp = dc_replace(
            sampling_params or SamplingParams(temperature=0.0),
            max_tokens=max_new_tokens,
        )
        tok = self.tokenizer

        pending: List[PendingReq] = []
        for i, prompt in enumerate(prompts):
            input_ids = torch.tensor(tok.encode(prompt), dtype=torch.int64)
            if len(input_ids) == 0:
                raise ValueError(f"Prompt {i} tokenized to zero tokens")
            pending.append(PendingReq(uid=i, input_ids=input_ids, sampling_params=sp))

        scheduler = Scheduler(self, self.config)
        outputs = scheduler.run(pending)
        return [outputs[i] for i in range(len(prompts))]

    def shutdown(self) -> None:
        reset_global_ctx()


__all__ = ["Engine", "EngineConfig", "ForwardOutput"]