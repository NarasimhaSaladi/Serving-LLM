"""serving-llm interactive chat REPL.

`serving_llm chat <model>` drops into a multi-turn chat with streaming output.
Reuses the P11 `Batcher` for generation — the CLI and the HTTP server share
the same continuous-batching engine, so a bug in one is a bug in both.

`run_turn` is extracted from the REPL loop for testability: it renders the
chat template, submits a streaming request to the batcher, reads token ids,
and applies the full-list decode + delta extraction (the P11 BPE streaming
fix — single-token `decode([tok_id])` drops leading spaces for BPE
tokenizers). `tests/test_cli.py` calls `run_turn` directly without driving
`prompt_toolkit`.

`chat_repl` wraps `run_turn` in a `prompt_toolkit.PromptSession` loop with
slash commands (`/system`, `/exit`) and clean Ctrl+C/Ctrl+D handling.
"""
from __future__ import annotations

from typing import Callable, List

import torch

from serving_llm.core import SamplingParams
from serving_llm.engine import EngineConfig
from serving_llm.llm import LLM
from serving_llm.server import Batcher
from serving_llm.tokenizer.chat_template import apply_chat_template


def run_turn(
    batcher: Batcher,
    tokenizer,
    model_path: str,
    messages: list[dict],
    sampling_params: SamplingParams,
    *,
    stream_callback: Callable[[str], None] | None = None,
) -> List[int]:
    """Run one chat turn: render the template, submit a streaming request to
    the batcher, read token ids, decode the full list each step and emit
    only the delta (the P11 BPE fix), return the full token id list.

    `stream_callback(delta_text)` is called for each decoded text delta —
    the REPL passes `print(delta, end="", flush=True)`; tests pass a
    collector. If None, no streaming output (silent)."""
    prompt = apply_chat_template(model_path, messages)
    prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.int64)
    item = batcher.submit(prompt_ids, sampling_params, streaming=True)

    all_ids: List[int] = []
    emitted = ""
    while True:
        tok_id = item.token_queue.get()
        if tok_id is None:
            break  # on_finish sentinel
        all_ids.append(tok_id)
        # Full-list decode + delta extraction — preserves spaces that
        # single-token decode([tok_id]) drops for BPE tokenizers.
        full_text = tokenizer.decode(all_ids)
        delta = full_text[len(emitted):]
        emitted = full_text
        if delta and stream_callback is not None:
            stream_callback(delta)

    # Resolve the future (may raise if generation failed).
    return item.future.result()


def chat_repl(
    model_path: str,
    *,
    system: str | None = None,
    dtype: torch.dtype = torch.float32,
    max_new_tokens: int = 128,
    overlap: bool = False,
    max_running_req: int = 8,
    device: str = "cpu",
) -> None:
    """Interactive multi-turn chat. Type a message, press Enter, watch the
    assistant stream a response. `/system <text>` sets the system prompt;
    `/exit` or Ctrl+C/Ctrl+D quits."""
    try:
        from prompt_toolkit import PromptSession
    except ImportError:
        print("prompt_toolkit is required for `serving_llm chat`. Install with: pip install prompt_toolkit")
        return

    cfg = EngineConfig(
        model_path=model_path,
        dtype=dtype,
        overlap=overlap,
        max_running_req=max_running_req,
        device=device,
    )
    llm = LLM(
        model_path,
        dtype=dtype,
        overlap=overlap,
        max_running_req=max_running_req,
        device=device,
    )
    batcher = Batcher(llm, cfg, max_running_req=max_running_req)
    tokenizer = llm.tokenizer
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_new_tokens)

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})

    session = PromptSession()
    print("serving-llm chat. /exit to quit, /system <text> to set the system prompt.")
    print(f"  model: {model_path}")
    print(f"  max_new_tokens: {max_new_tokens}, overlap: {overlap}")
    try:
        while True:
            try:
                user = session.prompt("user> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user.strip():
                continue
            if user.strip() == "/exit":
                break
            if user.startswith("/system "):
                sys_text = user[len("/system "):]
                messages = [m for m in messages if m.get("role") != "system"]
                messages.insert(0, {"role": "system", "content": sys_text})
                print(f"[system prompt set: {sys_text[:60]}{'...' if len(sys_text) > 60 else ''}]")
                continue
            messages.append({"role": "user", "content": user})
            print("assistant> ", end="", flush=True)
            token_ids = run_turn(
                batcher, tokenizer, model_path, messages, sp,
                stream_callback=lambda delta: print(delta, end="", flush=True),
            )
            print()  # newline after the streamed response
            messages.append({"role": "assistant", "content": tokenizer.decode(token_ids)})
    finally:
        batcher.shutdown()
        llm.shutdown()


__all__ = ["chat_repl", "run_turn"]