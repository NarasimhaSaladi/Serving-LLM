"""serving-llm HTTP server — OpenAI-compatible /v1/chat/completions with streaming,
tool-call detection, and a ThinkStreamFilter for reasoning models.

P11 ships:
  - `create_app(llm, config, batcher)` — FastAPI app factory.
  - `Batcher` — owns the Engine/LLM + a persistent scheduler loop (true
    continuous batching across connections, porting mini-sglang's
    `normal_loop` + `receive_msg` to a `queue.Queue` + a background thread).
  - `ThinkStreamFilter` — kHold=7 partial-tag holdback (ported from
    IFR-Engine).
  - `SSEEncoder` — `data: {json}\\n\\n` framing.
  - `detect_tool_calls` — whole-emit tool_calls parser.

Chat templating uses `transformers.AutoTokenizer.apply_chat_template` as a
stopgap; P12 replaces this with a from-scratch jinja2 renderer + hardcoded
Llama3/Qwen/Mistral/Gemma fallbacks.
"""
from __future__ import annotations

from .batcher import Batcher, BatchItem
from .http_server import create_app
from .openai_types import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelList,
    Usage,
)
from .streaming import SSEEncoder, ThinkStreamFilter
from .tool_calls import ToolCall, detect_tool_calls

__all__ = [
    "Batcher",
    "BatchItem",
    "ChatCompletionChunk",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ModelList",
    "SSEEncoder",
    "ThinkStreamFilter",
    "ToolCall",
    "create_app",
    "detect_tool_calls",
    "Usage",
]