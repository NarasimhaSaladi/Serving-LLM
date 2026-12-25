"""Scheduler — ported from minisgl/scheduler/scheduler.py.

Drives a work loop: admit prefill waves from a waiting queue respecting a
per-step token budget, batch all running reqs into one decode forward per
step, graduate newly-prefilled reqs into the decode set, reap finished reqs
(max_tokens or EOS). Strict prefill-first: decode runs only when no prefill
is admitted.

Two loop modes:
  - `run_normal` (default): synchronous schedule → forward → process in one
    Python thread.
  - `run_overlap` (opt-in via `EngineConfig.overlap=True`): two-thread
    pipeline — a compute thread runs `model.forward()` for batch N while the
    scheduler thread runs `_process_last_data(N-1)` + `_schedule_next_batch(N+1)`.
    PyTorch releases the GIL during matmul, so the scheduler's Python work
    overlaps with the compute thread's BLAS work. Expected CPU win is small
    (~5-15%); default off. `run` dispatches based on `config.overlap`.

Differences from mini-sglang:
  - Offline-only (no ZMQ, no async IO pump). `run(pending_reqs)` drains
    synchronously and returns `Dict[uid, List[token_id]]`.
  - `token_pool` (ported from mini-sglang) — a `[max_running_req+1, max_seq_len]`
    int64 tensor that decouples `batch.input_ids` from `req.input_ids`. The
    sampler writes the new token to `token_pool[req.table_idx, device_len]` at
    forward time; `_populate_batch` gathers `batch.input_ids` from
    `token_pool[req.table_idx, cached_len:device_len]`. This lets the overlap
    scheduler build the next batch BEFORE `append_host` extends `req.input_ids`
    (which happens in `_process_last_data`, AFTER `schedule_next_batch`).
  - No `GraphRunner.pad_batch` (no CUDA graphs) — `padded_reqs = reqs`.
  - Overlap uses `ThreadPoolExecutor(max_workers=1)` (no CUDA streams on CPU);
    `future.result()` is the sync point (analog of `copy_done.synchronize()`).
  - No `lazy_free_region` (CPU frees are immediate).
  - `filter_reqs` is replaced by explicit add/remove in `_process_last_data`
    (graduation on prefill, removal on finish).
  - `req.complete_one()` runs in `_complete_batch` (scheduler thread), called
    AFTER `future.result()` and BEFORE `_schedule_next_batch` in overlap mode.
    This advances device_len on the scheduler thread before the next schedule
    reads it (no data race), and before `append_host` extends input_ids.
    `Engine.forward_batch` writes the sampled token to `token_pool` (compute
    thread) but does NOT call `complete_one` — all req mutation stays
    single-threaded on the scheduler thread.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List

import torch

from serving_llm.core import Batch, Req

if TYPE_CHECKING:
    from serving_llm.engine.sample import BatchSamplingArgs

from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager
from .utils import PendingReq


@dataclass
class ForwardInput:
    batch: Batch
    sample_args: BatchSamplingArgs


class Scheduler:
    def __init__(self, engine, config) -> None:
        self.engine = engine
        self.device = engine.device
        self.cache_manager = engine.cache_manager
        self.config = config
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.decode_manager, engine.token_pool
        )
        self.prefill_budget = config.max_extend_tokens
        eos = engine.tokenizer.eos_token_id
        self.eos_token_ids = eos if isinstance(eos, list) else [eos]
        self.outputs: Dict[int, List[int]] = {}
        # Reqs that finished in the previous _process_last_data call. In overlap
        # mode, an in-flight forward may produce a stale token for a req that
        # already finished (the forward was submitted before the finish was
        # detected); we skip re-processing those reqs to avoid double-free and
        # extra output tokens. Ported from mini-sglang's `finished_reqs` set.
        self.finished_reqs: set = set()
        # P11 online-server hooks. Both default to None (no-op) so the offline
        # path (run_normal/run_overlap via Engine.generate / LLM.generate) is
        # unchanged. The Batcher (serving_llm/server/batcher.py) sets them once at
        # startup before driving the persistent serve_forever loop:
        #   - on_token(uid, tok_id): called after outputs[uid].append(tok_id)
        #     and before append_host — routes each streamed token to the
        #     per-uid queue. Pure observer (no mutation).
        #   - on_finish(uid, token_ids): called in the finished branch with a
        #     list() snapshot of outputs[uid] — resolves the per-request
        #     Future and pushes the None sentinel to the streaming queue.
        self.on_token: Callable[[int, int], None] | None = None
        self.on_finish: Callable[[int, list[int]], None] | None = None

    # ------------------------------------------------------------------
    # Main entry: dispatch to normal or overlap loop based on config.overlap.
    # ------------------------------------------------------------------
    def run(self, pending_reqs: List[PendingReq]) -> Dict[int, List[int]]:
        if getattr(self.config, "overlap", False):
            return self.run_overlap(pending_reqs)
        return self.run_normal(pending_reqs)

    # ------------------------------------------------------------------
    # Normal (synchronous) loop: schedule → forward → complete → process.
    # ------------------------------------------------------------------
    def run_normal(self, pending_reqs: List[PendingReq]) -> Dict[int, List[int]]:
        self.outputs = {req.uid: [] for req in pending_reqs}
        self.prefill_manager.pending_list = list(pending_reqs)
        self.decode_manager.running_reqs = set()
        self.finished_reqs = set()

        while True:
            forward_input = self._schedule_next_batch()
            if forward_input is None:
                if self.prefill_manager.runnable or self.decode_manager.runnable:
                    raise RuntimeError(
                        "scheduler deadlock: runnable but no batch scheduled"
                    )
                if self.prefill_manager.pending_list:
                    raise RuntimeError(
                        "request exceeds KV budget — cannot admit"
                    )
                break
            forward_output = self._forward(forward_input)
            # complete_batch advances req.cached_len/device_len on the scheduler
            # thread BEFORE _process_last_data. In normal_loop this is equivalent
            # to the prior in-process ordering (complete_one at top of the per-req
            # loop); the split exists so overlap_loop can run complete_batch
            # between future.result() and schedule_next_batch (see run_overlap).
            self._complete_batch(forward_input.batch)
            self._process_last_data(forward_input.batch, forward_output)

        return self.outputs

    # ------------------------------------------------------------------
    # Overlap loop: forward(N) on compute thread ∥ process(N-1) on scheduler
    # thread. The critical ordering is:
    #   wait forward(N).result() → complete_batch(N) → schedule(N+1)
    #   → submit forward(N+1) → process(N)   [overlaps forward(N+1)]
    #
    # complete_batch(N) advances device_len on the scheduler thread BEFORE
    # schedule(N+1) reads it, so schedule(N+1) sees the advanced state (no
    # staleness). token_pool (written by forward(N) on the compute thread,
    # visible after future.result()) supplies the sampled token for the next
    # batch's input_ids without waiting for append_host. process(N) then
    # overlaps with forward(N+1) — the scheduler's Python work hides behind
    # the compute thread's BLAS work.
    # ------------------------------------------------------------------
    def run_overlap(self, pending_reqs: List[PendingReq]) -> Dict[int, List[int]]:
        self.outputs = {req.uid: [] for req in pending_reqs}
        self.prefill_manager.pending_list = list(pending_reqs)
        self.decode_manager.running_reqs = set()
        self.finished_reqs = set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            # Pipeline state:
            #   `future`     — in-flight forward on the compute thread (or None).
            #   `last_input` — the ForwardInput for that in-flight forward.
            future = None
            last_input = None

            while True:
                # 1. If a forward is in flight, wait for it and advance req state.
                #    forward(N) has written token_pool and KV; complete_batch(N)
                #    advances device_len on the scheduler thread (single-threaded
                #    req mutation — safe under overlap).
                forward_output = None
                if future is not None:
                    forward_output = future.result()
                    self._complete_batch(last_input.batch)

                # 2. Schedule the next batch. Reads token_pool (written by the
                #    forward we just waited for) and the advanced device_len.
                #    No staleness: complete_batch ran before this.
                forward_input = self._schedule_next_batch()
                new_future = None
                if forward_input is not None:
                    new_future = pool.submit(self._forward, forward_input)

                # 3. Process the just-completed forward's output. This overlaps
                #    with new_future (forward(N+1)) running on the compute thread.
                #    No complete_one here — already done in step 1.
                if forward_output is not None:
                    self._process_last_data(last_input.batch, forward_output)

                # 4. Advance pipeline state.
                if new_future is not None:
                    future = new_future
                    last_input = forward_input
                    continue

                # No new forward submitted this iteration.
                if future is not None:
                    # We just processed the in-flight future; it's done now.
                    # process() may have graduated reqs to decode — loop again
                    # to schedule them (with no in-flight future).
                    future = None
                    continue

                # No in-flight future, no new forward. Truly drained.
                self._guard_deadlock_on_empty()
                break

        return self.outputs

    def _guard_deadlock_on_empty(self) -> None:
        """Called when _schedule_next_batch returns None; raise if work remains
        that can never be admitted (deadlock), else return cleanly (drained)."""
        if self.prefill_manager.runnable or self.decode_manager.runnable:
            raise RuntimeError(
                "scheduler deadlock: runnable but no batch scheduled"
            )
        if self.prefill_manager.pending_list:
            raise RuntimeError(
                "request exceeds KV budget — cannot admit"
            )

    # ------------------------------------------------------------------
    # One loop iteration's pieces (shared by normal and overlap loops).
    # ------------------------------------------------------------------
    def _schedule_next_batch(self) -> ForwardInput | None:
        batch = self.prefill_manager.schedule_next_batch(
            self.prefill_budget
        ) or self.decode_manager.schedule_next_batch()
        if batch is None:
            return None
        return self._prepare_batch(batch)

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.cache_manager.allocate_paged(batch.reqs)
        self.engine._populate_batch(batch)
        sample_args = self.engine.sampler.prepare(batch)
        return ForwardInput(batch=batch, sample_args=sample_args)

    def _forward(self, forward_input: ForwardInput):
        return self.engine.forward_batch(forward_input.batch, forward_input.sample_args)

    def _complete_batch(self, batch: Batch) -> None:
        """Advance req.cached_len/device_len for every req in the batch. Runs on
        the scheduler thread. In overlap mode this is called between
        future.result() and _schedule_next_batch so the next schedule sees the
        advanced state. forward_batch already wrote the sampled token to
        token_pool[req.table_idx, device_len] (pre-advance), so the next
        schedule's read slice [cached_len:device_len] includes that token."""
        for req in batch.reqs:
            req.complete_one()

    def _process_last_data(self, batch: Batch, forward_output) -> None:
        # One D2H copy per step (no-op on CPU), then .item() per req on the
        # CPU tensor. Avoids a per-token GPU sync that .item() would trigger
        # on a CUDA tensor. Mirrors mini-sglang's next_tokens_gpu.to("cpu")
        # pattern (minus the CUDA event — serving-llm's overlap sync is
        # future.result(), not an event).
        next_tokens_cpu = forward_output.next_tokens.cpu()
        new_finished: set = set()
        for i, req in enumerate(batch.reqs):
            # complete_one has already run in _complete_batch (before the next
            # schedule). Here we only append the sampled token to req.input_ids
            # and outputs, check finish, and graduate/free as needed.
            if isinstance(req, ChunkedReq):
                continue
            # Overlap-mode guard: an in-flight forward may produce a stale token
            # for a req that already finished in the previous _process_last_data
            # call (the forward was submitted before the finish was detected).
            # Skip re-processing to avoid double-free and extra output tokens.
            # In normal_loop this branch is never taken (finished_reqs is empty).
            if req in self.finished_reqs:
                continue
            tok_id = int(next_tokens_cpu[i].item())
            self.outputs[req.uid].append(tok_id)
            if self.on_token is not None:
                self.on_token(req.uid, tok_id)
            req.append_host(torch.tensor([tok_id], dtype=torch.int64))

            finished = not req.can_decode
            if not req.sampling_params.ignore_eos:
                finished |= tok_id in self.eos_token_ids

            if finished:
                self.decode_manager.remove_req(req)
                self.cache_manager.free_req_resources(req)
                new_finished.add(req)
                if self.on_finish is not None:
                    self.on_finish(req.uid, list(self.outputs[req.uid]))
            elif batch.is_prefill:
                self.cache_manager.cache_req(req, finished=False)
                self.decode_manager.running_reqs.add(req)
        self.finished_reqs = new_finished


__all__ = ["Scheduler", "ForwardInput"]