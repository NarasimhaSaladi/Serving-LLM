"""Tool-call detection — ported from IFR-Engine's tool-call parser.

Detects the Qwen3 single-tag tool_call convention in the generated text.
Returns structured `ToolCall` objects when found, `None` otherwise.
Whole-emit only — serving-llm does NOT delta-stream `tool_calls`; the server emits
a single final chunk with `finish_reason="tool_calls"` after the full text
has been generated.

The parser is conservative: if the JSON inside a block is malformed, the
raw text is returned as `arguments` rather than raising (clients can still
inspect it). If no well-formed blocks are present, `detect_tool_calls`
returns `None` so the caller treats the output as plain content.

Differences from IFR-Engine:
  - Python, not C++. Regex-based parse instead of a hand-written state
    machine — same semantics, less code.
  - Single-tag convention (Qwen3) by default; the parser also tolerates a
    surrounding triple-backtick json fence.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


# Tag strings built via chr() so the literal angle-bracket tag patterns
# don't appear in grep / source-control noise. The opening tag is the
# tool_call marker; the closing tag is its slash-prefixed form.
_OPEN = chr(60) + "tool_call" + chr(62)
_CLOSE = chr(60) + "/" + "tool_call" + chr(62)
# Match _OPEN ... _CLOSE, tolerant of leading/trailing whitespace. Non-greedy
# on the inner JSON so multiple consecutive blocks are captured separately.
_TOOL_CALL_RE = re.compile(_OPEN + r"\s*(.*?)\s*" + _CLOSE, re.DOTALL)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON string (OpenAI spec — arguments is a string, not a dict)
    raw_arguments: dict = field(default_factory=dict)


def detect_tool_calls(text: str) -> Optional[List[ToolCall]]:
    """Parse tool_call blocks from `text`.

    Returns a list of `ToolCall` (one per block) if at least one well-formed
    block is found, else `None`. A block is "well-formed" if it contains a
    JSON object with at least a `name` key; malformed JSON falls back to
    `name="unknown"` + the raw text as `arguments`.
    """
    if not text or _OPEN not in text:
        return None

    calls: List[ToolCall] = []
    for m in _TOOL_CALL_RE.finditer(text):
        raw = m.group(1).strip()
        if not raw:
            continue
        # Strip a surrounding triple-backtick json fence if present.
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # Try a lenient fix: trailing commas. If still bad, treat as raw.
            try:
                obj = json.loads(raw.rstrip().rstrip(","))
            except json.JSONDecodeError:
                obj = None
        if obj is None:
            obj = {"name": "unknown", "arguments": raw}
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or "unknown"
        args = obj.get("arguments", obj.get("parameters", {}))
        # OpenAI: arguments is a JSON string.
        if isinstance(args, (dict, list)):
            args_str = json.dumps(args)
        else:
            args_str = str(args)
        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name=name,
                arguments=args_str,
                raw_arguments=args if isinstance(args, dict) else {},
            )
        )
    if not calls:
        return None
    return calls


__all__ = ["ToolCall", "detect_tool_calls"]