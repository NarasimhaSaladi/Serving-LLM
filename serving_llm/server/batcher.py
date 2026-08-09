"""Batcher — the bridge between async HTTP and the synchronous scheduler.

Owns the single `LLM`/`Engine` instance, a single long-lived `Scheduler`, and
a `queue.Queue[BatchItem]`. A background daemon thread runs `_serve_forever`
— the persistent continuous-batching loop that faithfully ports
mini-sglang's `normal_loop` (`scheduler/scheduler.py:108-118`) +
`receive_msg` (`scheduler/io.py:79-86`) to a Python `queue.Queue`:

    while not shutdown:
        blocking = not (prefill_manager.runnable or decode_manager.runnable)
        if blocking: block on queue.get(timeout=...)   # idle wait
        while not q.empty(): drain get_nowait()          # in-flight drain
        for msg: prefill_manager.add_one_req(msg)        # admit mid-generation
        forward_input = _schedule_next_batch()           # one step
        if forward_input:
            forward_output = _forward(forward_input)
            _complete_batch(forward_input.batch)
            _process_last_data(forward_input.batch, forward_output)

This is the key architectural difference from a micro-batching server: the
scheduler NEVER returns between batches — it loops forever, and new
requests arriving mid-generation are admitted into the running set at the
next `_schedule_next_batch` boundary. A lone request pays zero artificial
TTFT delay (block on `queue.get()` when idle). Concurrent requests that
arrive while work is in flight get drained via `get_nowait()` and admitted
at the next step. This is the resume headline: continuous batching across
connections, exactly what vLLM/TGI/SGLang do.

The `on_token`/`on_finish` scheduler hooks (P11 additive, default None)
are set once at startup and route tokens/finished reqs back to per-request
`token_queue`s and `Future`s.
"""
from __future__ import annotations

import itertools
import logging
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import torch

from serving_llm.core import SamplingParams
from serving_llm.engine import EngineConfig
from serving_llm.llm import LLM
from serving_llm.scheduler import Scheduler

logger = logging.getLogger(__name__)


@dataclass
class BatchItem:
    """A single request in the batcher's queue. Carries the prompt ids,
    sampling params, and the completion handles (Future + optional
    streaming token_queue) the HTTP handler awaits/streams from."""

    uid: int
    prompt_ids: torch.Tensor           # int64 CPU
    sampling_params: SamplingParams
    streaming: bool
    token_queue: Optional[queue.Queue]  # per-token ids (streaming only); None sentinel = done
    future: Future                      # resolves to List[int] (final token ids)


class Batcher:
    """Persistent continuous-batching loop over a single Engine/LLM.

    Construct once at server startup; `submit()` from HTTP handlers; the
    background `_serve_forever` thread drives the scheduler forever.
    """

    def __init__(
        self,
        llm: LLM,
        config: EngineConfig,
        *,
        max_running_req: Optional[int] = None,
        log_batches: bool = False,
    ) -> None:
        self.llm = llm
        self.engine = llm.engine
        self.config = config
        self.log_batches = log_batches
        # Admission cap — when the running set is at cap, new reqs wait in
        # the queue (admission control, matches mini-sglang's max_running_req).
        self.max_running_req = max_running_req or config.max_running_req

        self.queue: "queue.Queue[BatchItem]" = queue.Queue()
        self._uid = itertools.count()
        self._shutdown = threading.Event()
        # uid -> item, for on_token/on_finish lookup. Accessed from the
        # scheduler thread (callbacks) and HTTP handler threads (submit).
        # Python dict ops are atomic under the GIL.
        self._items: dict[int, BatchItem] = {}
        # Instrumentation for tests/demos — running-set size sampled per step.
        self.running_sizes: list[int] = []

        # One long-lived scheduler. The hooks are set once; the offline
        # `run_normal`/`run_overlap` (used by LLM.generate) never touch them
        # (they construct their own Scheduler with on_token/on_finish=None).
        self.scheduler = Scheduler(self.engine, self.config)
        self.scheduler.on_token = self._on_token
        self.scheduler.on_finish = self._on_finish

        target = self._serve_forever_overlap if getattr(config, "overlap", False) else self._serve_forever
        self._thread = threading.Thread(target=target, name="serving_llm-batcher", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API (called from HTTP handler threads)
    # ------------------------------------------------------------------
    def submit(
        self,
        prompt_ids: torch.Tensor,
        sampling_params: SamplingParams,
        *,
        streaming: bool = False,
    ) -> BatchItem:
        """Enqueue a request. Returns the `BatchItem` immediately; the
        handler awaits `item.future` (non-streaming) or reads
        `item.token_queue` (streaming)."""
        item = BatchItem(
            uid=next(self._uid),
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            streaming=streaming,
            token_queue=queue.Queue() if streaming else None,
            future=Future(),
        )
        self._items[item.uid] = item
        self.queue.put(item)
        return item

    def shutdown(self) -> None:
        self._shutdown.set()
        # Wake the loop if it's blocked on queue.get().
        self.queue.put(None)  # sentinel

    # ------------------------------------------------------------------
    # Scheduler callbacks (run on the batcher thread)
    # ------------------------------------------------------------------
    def _on_token(self, uid: int, tok_id: int) -> None:
        item = self._items.get(uid)
        if item is not None and item.streaming:
            item.token_queue.put(tok_id)

    def _on_finish(self, uid: int, token_ids: list[int]) -> None:
        item = self._items.pop(uid, None)
        if item is None:
            return
        if not item.future.done():
            item.future.set_result(token_ids)
        if item.streaming:
            item.token_queue.put(None)  # sentinel — generator yields [DONE]

    def _fail_item(self, item: BatchItem, exc: BaseException) -> None:
        if not item.future.done():
            item.future.set_exception(exc)
        if item.streaming:
            item.token_queue.put(None)

    # ------------------------------------------------------------------
    # Persistent loop — normal (synchronous) mode.
    # ------------------------------------------------------------------
    def _serve_forever(self) -> None:
        """Faithful port of mini-sglang normal_loop + receive_msg: block on
        the queue when idle, get_nowait() drain when work is in flight,
        admit into the running set, step the scheduler, repeat."""
        sched = self.scheduler
        # One-shot state init (mirrors what run_normal does at entry).
        sched.outputs = {}
        sched.prefill_manager.pending_list = []
        sched.decode_manager.running_reqs = set()
        sched.finished_reqs = set()

        while not self._shutdown.is_set():
            try:
                self._drain_and_step(sched)
            except Exception as exc:
                logger.exception("batcher loop error: %s", exc)
                self._fail_all_pending(exc)
                # Reset scheduler state so the next iteration starts clean.
                sched.outputs = {}
                sched.prefill_manager.pending_list = []
                sched.decode_manager.running_reqs = set()
                sched.finished_reqs = set()

    def _drain_and_step(self, sched: Scheduler) -> None:
        """One iteration of the persistent loop: drain the queue (blocking
        when idle), admit new reqs, step the scheduler once."""
        blocking = not (sched.prefill_manager.runnable or sched.decode_manager.runnable)
        msgs: list[BatchItem] = []
        if blocking:
            try:
                msg = self.queue.get(timeout=0.1)
                if msg is not None:
                    msgs.append(msg)
            except queue.Empty:
                return
        # Non-blocking drain — mini-sglang `while not q.empty()`.
        while True:
            try:
                msg = self.queue.get_nowait()
                if msg is not None:
                    msgs.append(msg)
            except queue.Empty:
                break
        if self._shutdown.is_set():
            return
        for item in msgs:
            if len(sched.decode_manager.running_reqs) + len(sched.prefill_manager.pending_list) >= self.max_running_req:
                # Admission cap reached — put it back at the end of the
                # queue (will be re-drained next iteration when a slot frees).
                self.queue.put(item)
                continue
            sched.outputs[item.uid] = []
            sched.prefill_manager.add_one_req(
                item.uid, item.prompt_ids.clone(), item.sampling_params
            )
        forward_input = sched._schedule_next_batch()
        if forward_input is None:
            # Deadlock guard: a req was just admitted but can't be scheduled.
            if sched.prefill_manager.runnable or sched.decode_manager.runnable:
                raise RuntimeError(
                    "scheduler deadlock: runnable but no batch scheduled"
                )
            return
        self.running_sizes.append(len(sched.decode_manager.running_reqs))
        if self.log_batches:
            logger.info(
                "step: running=%d pending=%d",
                len(sched.decode_manager.running_reqs),
                len(sched.prefill_manager.pending_list),
            )
        forward_output = sched._forward(forward_input)
        sched._complete_batch(forward_input.batch)
        sched._process_last_data(forward_input.batch, forward_output)
        # _process_last_data invokes on_finish for reaped reqs -> futures resolve.

    # ------------------------------------------------------------------
    # Persistent loop — overlap (two-thread pipeline) mode.
    # ------------------------------------------------------------------
    def _serve_forever_overlap(self) -> None:
        """Overlap variant: a `ThreadPoolExecutor(max_workers=1)` submits
        `_forward` on a compute thread while the scheduler thread admits new
        reqs + processes the previous batch's output. Mirrors P10's
        `run_overlap` but with block-on-queue-when-idle replacing the
        loop-exit break, and the queue drain at the top of each iteration.
        """
        sched = self.scheduler
        sched.outputs = {}
        sched.prefill_manager.pending_list = []
        sched.decode_manager.running_reqs = set()
        sched.finished_reqs = set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = None
            last_input = None
            while not self._shutdown.is_set():
                try:
                    forward_output = None
                    if future is not None:
                        forward_output = future.result()
                        sched._complete_batch(last_input.batch)

                    # Drain the queue (block when idle and no in-flight work).
                    self._drain_queue(sched, block=(future is None and not sched.prefill_manager.runnable and not sched.decode_manager.runnable))

                    forward_input = sched._schedule_next_batch()
                    new_future = None
                    if forward_input is not None:
                        new_future = pool.submit(sched._forward, forward_input)
                        if self.log_batches:
                            logger.info(
                                "step: running=%d pending=%d",
                                len(sched.decode_manager.running_reqs),
                                len(sched.prefill_manager.pending_list),
                            )

                    if forward_output is not None:
                        sched._process_last_data(last_input.batch, forward_output)

                    if new_future is not None:
                        future = new_future
                        last_input = forward_input
                        continue

                    if future is not None:
                        # Just processed the in-flight future; it's done now.
                        future = None
                        continue

                    # No in-flight future, no new forward. Loop back to block.
                except Exception as exc:
                    logger.exception("batcher overlap loop error: %s", exc)
                    self._fail_all_pending(exc)
                    sched.outputs = {}
                    sched.prefill_manager.pending_list = []
                    sched.decode_manager.running_reqs = set()
                    sched.finished_reqs = set()
                    future = None
                    last_input = None

    def _drain_queue(self, sched: Scheduler, *, block: bool) -> None:
        """Drain the queue into the prefill manager. When `block`, block on
        `queue.get(timeout=0.1)` if nothing is in flight."""
        if block:
            try:
                msg = self.queue.get(timeout=0.1)
                if msg is not None and self._admit(sched, msg):
                    sched.outputs[msg.uid] = []
                    sched.prefill_manager.add_one_req(
                        msg.uid, msg.prompt_ids.clone(), msg.sampling_params
                    )
            except queue.Empty:
                return
        while True:
            try:
                msg = self.queue.get_nowait()
                if msg is None:
                    continue
                if not self._admit(sched, msg):
                    self.queue.put(msg)
                    break
                sched.outputs[msg.uid] = []
                sched.prefill_manager.add_one_req(
                    msg.uid, msg.prompt_ids.clone(), msg.sampling_params
                )
            except queue.Empty:
                break

    def _admit(self, sched: Scheduler, msg: BatchItem) -> bool:
        """Check the admission cap. Returns True if the req can be admitted
        now, False if it should wait (re-queued)."""
        current = len(sched.decode_manager.running_reqs) + len(sched.prefill_manager.pending_list)
        return current < self.max_running_req

    def _fail_all_pending(self, exc: BaseException) -> None:
        """Fail every item still in `_items` (none have been reaped by
        on_finish). Also drain the queue so re-queued items don't linger."""
        items = list(self._items.values())
        self._items.clear()
        for item in items:
            self._fail_item(item, exc)
        # Drain the queue too.
        while True:
            try:
                msg = self.queue.get_nowait()
                if msg is not None:
                    self._fail_item(msg, exc)
            except queue.Empty:
                break


__all__ = ["Batcher", "BatchItem"]