"""Pydantic v2 models for the OpenAI-compatible HTTP API.

Request/response shapes for /v1/chat/completions and /v1/models. Fields
mirror the OpenAI spec; `extra="allow"` on the request so unknown params
(e.g. `frequency_penalty`, `presence_penalty`, `logit_bias`, `user`) are
accepted and ignored rather than 400ing the client — Cursor and the openai
python client send a broad set of optional fields.
"""
from __future__ import annotations

from typing import Any, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------
class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None


class Tool(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["function"] = "function"
    function: FunctionDef


class ToolChoiceString(BaseModel):
    """Tool choice can be a string ("auto"/"none"/"required") or a specific
    tool object. Use a tagged union via the discriminating `type` field."""

    type: Literal["function"] = "function"
    function: dict[str, Any]


ToolChoice = Union[Literal["auto", "none", "required"], ToolChoiceString]


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[Union[str, List[Any]]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: Optional[bool] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[Message]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = Field(default=None, alias="top_k")
    min_p: Optional[float] = Field(default=None, alias="min_p")
    repetition_penalty: Optional[float] = Field(default=None, alias="repetition_penalty")
    max_tokens: Optional[int] = None
    max_new_tokens: Optional[int] = Field(default=None, alias="max_new_tokens")
    n: Optional[int] = 1  # only n=1 supported
    stop: Optional[Union[str, List[str]]] = None
    ignore_eos: Optional[bool] = False
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[ToolChoice] = None
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None


# ---------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------
class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ToolCallFunction(BaseModel):
    name: str
    arguments: str  # JSON string per OpenAI spec


class ToolCallOut(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCallOut]] = None


class Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


# ---------------------------------------------------------------------
# Streaming chunk (SSE)
# ---------------------------------------------------------------------
class Delta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning: Optional[str] = None
    tool_calls: Optional[List[ToolCallOut]] = None


class ChunkChoice(BaseModel):
    index: int
    delta: Delta
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChunkChoice]
    usage: Optional[Usage] = None


# ---------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------
class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "serving_llm"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelInfo]


__all__ = [
    "ChatCompletionChunk",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "Choice",
    "ChunkChoice",
    "Delta",
    "FunctionDef",
    "Message",
    "ModelInfo",
    "ModelList",
    "StreamOptions",
    "Tool",
    "ToolCallOut",
    "Usage",
]