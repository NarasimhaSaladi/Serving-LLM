"""SSE encoder + ThinkStreamFilter — ported from IFR-Engine.

`SSEEncoder` builds OpenAI-style `data: {json}\\n\\n` frames and the
`data: [DONE]\\n\\n` terminator.

`ThinkStreamFilter` is the streaming-side reasoning-block filter. It ports
IFR-Engine's `ThinkStreamFilter` state machine with `kHold=7`: buffer the
last 7 characters of each decoded fragment so that ``<think>`` / ``</think>``
tags split across token boundaries are not prematurely emitted as content.
While inside a think block, content is redirected to a `reasoning` delta
(the OpenAI `delta.reasoning` field used by reasoning models). Outside the
block, content goes to `delta.content`.

Tag names are configurable (default ``<think>`` / ``</think>`` for Qwen3;
DeepSeek-R1 uses ``<think>`` / ``</think>`` too — same default. Some models
use ``<reasoning>`` / ``</reasoning>``).
"""
from __future__ import annotations

import json
from typing import Any, Optional


class SSEEncoder:
    """Builds OpenAI-style SSE frames."""

    @staticmethod
    def frame(obj: Any) -> str:
        """Serialize `obj` (pydantic model or dict) to a `data: ...\\n\\n` SSE frame.
        `None` fields are excluded so chunks match the OpenAI wire format
        (which omits null rather than emitting `"usage": null`)."""
        if hasattr(obj, "model_dump_json"):
            body = obj.model_dump_json(exclude_none=True)
        elif isinstance(obj, dict):
            body = json.dumps({k: v for k, v in obj.items() if v is not None})
        else:
            body = json.dumps(obj)
        return f"data: {body}\n\n"

    @staticmethod
    def done() -> str:
        """The OpenAI stream terminator."""
        return "data: [DONE]\n\n"


class ThinkStreamFilter:
    """Streaming-side reasoning-block filter.

    Feed decoded text fragments via `feed()`. Each call returns
    `(content_delta, reasoning_delta)` — the safe-to-emit content and
    reasoning text for this fragment. The filter holds back the last
    `kHOLD` characters of the accumulated buffer to catch partial tags
    split across chunks.

    State:
      - `decoded`: the full accumulated text so far.
      - `print_pos`: how far we've emitted as content.
      - `think_pos`: how far we've emitted as reasoning (inside a think block).
      - `in_think`: whether the cursor is currently inside a think block.
    """

    kHOLD = 7  # IFR-Engine's kHold — covers ``</think>`` (8 chars, hold a bit extra).

    def __init__(self, open_tag: str = "<think>", close_tag: str = "</think>"):
        self.open_tag = open_tag
        self.close_tag = close_tag
        self.decoded = ""
        self.print_pos = 0
        self.think_pos = 0
        self.in_think = False
        # Markers for emit windows. When `in_think` flips, we record where the
        # tag ended so we know where the new section starts.
        self._content_end = 0  # end of last emitted content window
        self._reasoning_start = 0  # start of current reasoning window
        self._content_start = 0  # start of current content window (post-think)

    def feed(self, fragment: str) -> tuple[str, str]:
        if not fragment:
            return "", ""
        self.decoded += fragment
        # We don't scan the entire decoded buffer each time — we scan from the
        # last emit position. With kHOLD=7 and short fragments, the scan cost
        # is negligible.
        content_out: list[str] = []
        reasoning_out: list[str] = []

        # Scan from where we left off, but back up by the tag length to catch
        # a tag that started before our last emit window.
        scan_from = max(self.print_pos, self.think_pos) - max(
            len(self.open_tag), len(self.close_tag)
        )
        if scan_from < 0:
            scan_from = 0

        i = scan_from
        while i < len(self.decoded):
            if self.in_think:
                # Look for close tag.
                idx = self.decoded.find(self.close_tag, i)
                if idx == -1:
                    break
                # Emit reasoning from think_pos to idx.
                reasoning_out.append(self.decoded[self.think_pos : idx])
                self.think_pos = idx + len(self.close_tag)
                self.in_think = False
                self._content_start = self.think_pos
                i = self.think_pos
            else:
                # Look for open tag.
                idx = self.decoded.find(self.open_tag, i)
                if idx == -1:
                    break
                # Emit content from content_start to idx.
                content_out.append(self.decoded[self._content_start : idx])
                self._content_end = idx
                self.print_pos = idx + len(self.open_tag)
                self.in_think = True
                self._reasoning_start = self.print_pos
                self.think_pos = self.print_pos
                i = self.print_pos

        # Hold-back: don't emit the last kHOLD chars of the current section
        # in case a tag boundary is pending there. Compute what's safe to
        # emit from the trailing section.
        if self.in_think:
            # Emit reasoning up to (len - kHOLD).
            end = len(self.decoded) - self.kHOLD
            if end > self.think_pos:
                reasoning_out.append(self.decoded[self.think_pos : end])
                self.think_pos = end
        else:
            end = len(self.decoded) - self.kHOLD
            if end > self._content_start:
                content_out.append(self.decoded[self._content_start : end])
                self._content_start = end
                self.print_pos = end

        return "".join(content_out), "".join(reasoning_out)

    def flush(self) -> tuple[str, str]:
        """Emit any held-back content/reasoning at end of stream."""
        content_out = ""
        reasoning_out = ""
        if self.in_think:
            reasoning_out = self.decoded[self.think_pos :]
            self.think_pos = len(self.decoded)
        else:
            content_out = self.decoded[self._content_start :]
            self._content_start = len(self.decoded)
            self.print_pos = len(self.decoded)
        return content_out, reasoning_out


__all__ = ["SSEEncoder", "ThinkStreamFilter"]