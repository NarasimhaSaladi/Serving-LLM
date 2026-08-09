"""FastAPI app factory — OpenAI-compatible HTTP server.

`create_app(llm, config, batcher)` returns the ASGI app with routes:
  - `POST /v1/chat/completions` (streaming + non-streaming)
  - `GET /v1/models`
  - `GET /health`

Non-streaming path: handler tokenizes, submits to the batcher, awaits
`item.future` via `asyncio.wrap_future`, builds a `ChatCompletionResponse`.

Streaming path: handler returns `StreamingResponse(sse_stream(item, ...))`
— a sync generator that reads token ids from the per-request `queue.Queue`
(blocking `get()` in Starlette's threadpool), decodes each via
`tokenizer.decode([tok_id])`, runs it through `ThinkStreamFilter`, builds a
`ChatCompletionChunk`, yields an SSE frame. When `on_finish` resolves and
pushes the `None` sentinel, the generator emits the final chunk (with
`finish_reason` and optional tool_calls) and `data: [DONE]`.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import AsyncIterator, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from serving_llm.core import SamplingParams
from serving_llm.engine import EngineConfig
from serving_llm.llm import LLM

from .batcher import Batcher, BatchItem
from .openai_types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    ModelInfo,
    ModelList,
    ToolCallOut,
    ToolCallFunction,
    Usage,
)
from .streaming import SSEEncoder, ThinkStreamFilter
from .tool_calls import detect_tool_calls
from serving_llm.tokenizer.chat_template import apply_chat_template


def create_app(
    llm: LLM,
    config: EngineConfig,
    batcher: Batcher,
) -> FastAPI:
    """Build the FastAPI app. `llm` is used for tokenization + detokenization;
    `batcher` is the persistent scheduler loop that owns the engine."""
    app = FastAPI(title="serving-llm", version="0.1.0")
    tokenizer_path = config.model_path
    tokenizer = llm.tokenizer
    model_id = config.model_path  # or last path component

    def _make_sp(req: ChatCompletionRequest) -> SamplingParams:
        max_tokens = req.max_tokens or req.max_new_tokens or 128
        return SamplingParams(
            temperature=req.temperature if req.temperature is not None else 0.0,
            top_k=req.top_k if req.top_k is not None else -1,
            top_p=req.top_p if req.top_p is not None else 1.0,
            min_p=req.min_p if req.min_p is not None else 0.0,
            repetition_penalty=(
                req.repetition_penalty if req.repetition_penalty is not None else 1.0
            ),
            ignore_eos=bool(req.ignore_eos),
            max_tokens=max_tokens,
        )

    def _error_json(message: str, type_: str, code: str, status: int = 400) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"error": {"message": message, "type": type_, "code": code}},
        )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> ModelList:
        created = int(time.time())
        return ModelList(
            data=[ModelInfo(id=model_id, created=created, owned_by="serving_llm")]
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if req.n is not None and req.n != 1:
            return _error_json("n>1 is not supported", "invalid_request_error", "n_unsupported")
        try:
            prompt = apply_chat_template(tokenizer_path, req.messages, tools=req.tools)
        except Exception as e:  # template failure is a 400, not a 500
            return _error_json(f"chat template failed: {e}", "invalid_request_error", "template_error", 400)
        try:
            prompt_ids_list = tokenizer.encode(prompt)
        except Exception as e:
            return _error_json(f"tokenize failed: {e}", "invalid_request_error", "tokenize_error", 400)
        if not prompt_ids_list:
            return _error_json("prompt tokenized to zero tokens", "invalid_request_error", "empty_prompt", 400)
        prompt_ids = torch.tensor(prompt_ids_list, dtype=torch.int64)
        sp = _make_sp(req)

        item = batcher.submit(prompt_ids, sp, streaming=req.stream)

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(
                _sse_stream(item, req, tokenizer, include_usage),
                media_type="text/event-stream",
            )

        # Non-streaming: await the future.
        try:
            token_ids = await asyncio.wrap_future(item.future)
        except Exception as e:
            return _error_json(f"generation failed: {e}", "internal_error", "engine_error", 500)
        text = tokenizer.decode(token_ids)
        tool_calls = detect_tool_calls(text)
        finish_reason = _finish_reason(token_ids, sp, tool_calls)
        if tool_calls:
            content = None
            tool_calls_out = [
                ToolCallOut(
                    id=tc.id,
                    function=ToolCallFunction(name=tc.name, arguments=tc.arguments),
                )
                for tc in tool_calls
            ]
        else:
            content = text
            tool_calls_out = None
        usage = Usage(
            prompt_tokens=len(prompt_ids_list),
            completion_tokens=len(token_ids),
            total_tokens=len(prompt_ids_list) + len(token_ids),
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=req.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content, tool_calls=tool_calls_out),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )

    def _sse_stream(
        item: BatchItem,
        req: ChatCompletionRequest,
        tok,
        include_usage: bool,
    ) -> AsyncIterator[str]:
        """Sync generator yielding SSE frames. Starlette runs this in a
        threadpool, so the blocking `token_queue.get()` doesn't block the
        event loop."""
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model = req.model

        def _chunk(delta: Delta, finish_reason: Optional[str] = None, usage: Optional[Usage] = None) -> str:
            return SSEEncoder.frame(
                ChatCompletionChunk(
                    id=chat_id,
                    created=created,
                    model=model,
                    choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
                    usage=usage,
                )
            )

        # Initial role chunk.
        yield _chunk(Delta(role="assistant"))

        filt = ThinkStreamFilter()
        content_buf: list[str] = []
        reasoning_buf: list[str] = []
        token_ids: list[int] = []
        # BPE tokenizers (TinyLlama/Qwen) carry leading spaces on the token,
        # so `decode([single_id])` drops them. Decode the full id list each
        # step and feed only the delta through the filter — preserves spaces.
        all_ids: list[int] = []
        emitted_text = ""
        while True:
            tok_id = item.token_queue.get()
            if tok_id is None:
                break  # on_finish sentinel
            token_ids.append(tok_id)
            all_ids.append(tok_id)
            full_text = tok.decode(all_ids)
            delta = full_text[len(emitted_text):]
            emitted_text = full_text
            content_delta, reasoning_delta = filt.feed(delta)
            content_buf.append(content_delta)
            reasoning_buf.append(reasoning_delta)
            if content_delta:
                yield _chunk(Delta(content=content_delta))
            if reasoning_delta:
                yield _chunk(Delta(reasoning=reasoning_delta))

        # Flush the filter's held-back tail.
        content_tail, reasoning_tail = filt.flush()
        if content_tail:
            content_buf.append(content_tail)
            yield _chunk(Delta(content=content_tail))
        if reasoning_tail:
            reasoning_buf.append(reasoning_tail)
            yield _chunk(Delta(reasoning=reasoning_tail))

        full_text = "".join(content_buf) + "".join(reasoning_buf)
        tool_calls = detect_tool_calls(full_text)
        finish_reason = _finish_reason(token_ids, _make_sp(req), tool_calls)
        usage = None
        if include_usage:
            prompt_tok_count = len(prompt_ids_list)
            completion_tok_count = len(token_ids)
            usage = Usage(
                prompt_tokens=prompt_tok_count,
                completion_tokens=completion_tok_count,
                total_tokens=prompt_tok_count + completion_tok_count,
            )
        if tool_calls:
            tool_calls_out = [
                ToolCallOut(
                    id=tc.id,
                    function=ToolCallFunction(name=tc.name, arguments=tc.arguments),
                )
                for tc in tool_calls
            ]
            yield _chunk(Delta(tool_calls=tool_calls_out), finish_reason=finish_reason, usage=usage)
        else:
            yield _chunk(Delta(), finish_reason=finish_reason, usage=usage)
        yield SSEEncoder.done()

    return app


def _finish_reason(token_ids: list[int], sp: SamplingParams, tool_calls) -> str:
    if tool_calls:
        return "tool_calls"
    if len(token_ids) >= sp.max_tokens:
        return "length"
    return "stop"


__all__ = ["create_app"]