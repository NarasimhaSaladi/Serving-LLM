"""Chat template — from-scratch jinja2 renderer + hardcoded family fallbacks.

P12 replaces the P11 stopgap (which used `transformers.AutoTokenizer.
apply_chat_template`) with a from-scratch renderer that reads
`tokenizer_config.json` directly via `json.loads` and renders the model's
`chat_template` string with the `jinja2` library. This removes `transformers`
from the runtime serving path — `jinja2` is a templating library, not an ML
library, so using it is like using `torch` for matmul: a library, not a
wrapper around an inference engine.

Five hardcoded fallback templates (Llama-3, Qwen, Mistral, Gemma, Llama-2) are
dispatched by probing the tokenizer's vocabulary for family-specific marker
tokens — a direct port of IFR-Engine's `compute/src/compute/model/chat_template.cpp`
dispatch logic. The probe order is Llama-3 → Qwen → Mistral → Gemma → default
Llama-2. Fine-tunes that keep the base tokenizer but change `model_type` are
detected correctly by the vocab probe.

Retry ladder (mirrors IFR-Engine + the P11 stopgap):
  1. Try jinja2 render with `tools` (if any).
  2. If the template rejects `tools`, retry without tools.
  3. If the template rejects the `system` role, retry with system folded into
     the first user message.
  4. If all jinja2 attempts fail (or there's no `chat_template`), use the
     family fallback.
  5. Final fallback: naive concat of role + content.

`apply_chat_template(model_path, messages, tools=None) -> str` never raises.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import jinja2

from serving_llm.tokenizer.tokenizer import ForgeTokenizer

logger = logging.getLogger(__name__)

# Cache the chat_template string per model_path (None = no template / load failed).
_TEMPLATE_CACHE: dict[str, str | None] = {}
# Cache the special-token strings (eos/bos/pad/unk) per model_path.
_SPECIAL_TOKEN_CACHE: dict[str, dict[str, str | None]] = {}
# Cache ForgeTokenizer instances per model_path (light wrapper around tokenizers.Tokenizer).
_TOKENIZER_CACHE: dict[str, ForgeTokenizer] = {}


def _load_chat_template(model_path: str) -> str | None:
    """Read `chat_template` from `tokenizer_config.json` directly. Returns
    None if the file is missing, unreadable, or has no `chat_template` key."""
    if model_path not in _TEMPLATE_CACHE:
        p = Path(model_path) / "tokenizer_config.json"
        tmpl = None
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                tmpl = data.get("chat_template")
            except Exception as e:
                logger.debug("failed to read tokenizer_config.json at %s: %s", p, e)
                tmpl = None
        _TEMPLATE_CACHE[model_path] = tmpl
    return _TEMPLATE_CACHE[model_path]


def _load_special_tokens(model_path: str) -> dict[str, str | None]:
    """Load eos_token/bos_token/pad_token/unk_token strings from
    `tokenizer_config.json`. HF templates reference these as jinja2 vars;
    `transformers` injects them, but vanilla jinja2 doesn't, so we inject
    them ourselves. Values may be None (e.g. Qwen has no bos_token)."""
    if model_path not in _SPECIAL_TOKEN_CACHE:
        p = Path(model_path) / "tokenizer_config.json"
        toks: dict[str, str | None] = {}
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for k in ("eos_token", "bos_token", "pad_token", "unk_token"):
                    v = data.get(k)
                    if isinstance(v, dict):
                        v = v.get("content")
                    if v is not None:
                        toks[k] = v
            except Exception as e:
                logger.debug("failed to load special tokens at %s: %s", p, e)
        _SPECIAL_TOKEN_CACHE[model_path] = toks
    return _SPECIAL_TOKEN_CACHE[model_path]


def _get_tokenizer(model_path: str) -> ForgeTokenizer:
    """Build + cache a ForgeTokenizer for the family-detection probe."""
    if model_path not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[model_path] = ForgeTokenizer.from_pretrained(model_path)
    return _TOKENIZER_CACHE[model_path]


def _render_jinja(
    template: str,
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    special_tokens: Optional[dict[str, str | None]] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render the template with jinja2. Raises on failure (caller catches).

    `special_tokens` (eos_token/bos_token/pad_token/unk_token) are injected
    into the jinja2 context — HF templates reference them but vanilla jinja2
    doesn't provide them (`transformers` injects them when it renders).

    `trim_blocks`/`lstrip_blocks` are enabled to match `transformers`' jinja2
    config — without them, newlines after `{% for %}`/`{% if %}` block tags
    leak into the output and diverge from the reference render."""
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    tmpl = env.from_string(template)
    ctx: dict[str, Any] = {
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        ctx["tools"] = tools
    if special_tokens:
        for k, v in special_tokens.items():
            # Only inject non-None; templates that reference a missing token
            # get jinja2's UndefinedError and we fall through to the retry ladder.
            if v is not None:
                ctx[k] = v
    return tmpl.render(**ctx)


def _detect_family(tokenizer: ForgeTokenizer) -> str:
    """Probe the tokenizer's vocabulary for family-specific marker tokens.
    Returns 'llama3', 'qwen', 'mistral', 'gemma', or 'llama2' (default)."""
    tok = tokenizer._tok
    probes = [
        ("llama3", "<|start_header_id|>"),
        ("qwen", "<|im_start|>"),
        ("mistral", "[INST]"),
        ("gemma", "<start_of_turn>"),
    ]
    for family, marker in probes:
        if tok.token_to_id(marker) is not None:
            return family
    return "llama2"


def _fallback_llama3(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    out = "<|begin_of_text|>"
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        out += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
    if add_generation_prompt:
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return out


def _fallback_qwen(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    out = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"
    return out


def _fallback_mistral(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    # Mistral: [INST] user [/INST] assistant </s>. The system role is ignored.
    out = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "user":
            out += f"[INST] {content} [/INST]"
        elif role == "assistant":
            out += f" {content}</s>"
        # system role dropped
    return out


def _fallback_gemma(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    out = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        gemma_role = "model" if role == "assistant" else role
        out += f"<start_of_turn>{gemma_role}\n{content}<end_of_turn>\n"
    if add_generation_prompt:
        out += "<start_of_turn>model\n"
    return out


def _fallback_llama2(messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    out = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        out += f"<s>{role}: {content}</s>\n"
    if add_generation_prompt:
        out += "<s>assistant: "
    return out


_FALLBACKS = {
    "llama3": _fallback_llama3,
    "qwen": _fallback_qwen,
    "mistral": _fallback_mistral,
    "gemma": _fallback_gemma,
    "llama2": _fallback_llama2,
}


def _naive_concat(messages: list[dict[str, Any]]) -> str:
    """Final fallback: concatenate role + content with simple delimiters."""
    parts = [f"<|{m.get('role', 'user')}|>{m.get('content', '')}" for m in messages]
    return "\n".join(parts) + "\n</s>"


def _messages_to_dicts(messages) -> list[dict[str, Any]]:
    """Convert pydantic Message objects (or plain dicts) to plain dicts."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if hasattr(m, "model_dump"):
            d = m.model_dump(exclude_none=True)
        elif isinstance(m, dict):
            d = dict(m)
        else:
            d = {"role": getattr(m, "role", "user"), "content": getattr(m, "content", "")}
        # Normalize content: list-of-parts (vision) not supported; coerce to str.
        content = d.get("content")
        if isinstance(content, list):
            d["content"] = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        out.append(d)
    return out


def _tools_to_dicts(tools) -> Optional[list[dict[str, Any]]]:
    """Convert pydantic Tool objects to dicts. Returns None if no tools."""
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for t in tools:
        if hasattr(t, "model_dump"):
            d = t.model_dump(exclude_none=True)
        else:
            d = dict(t)
        out.append(d)
    return out


def _fold_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold the system message into the first user message. Returns a new
    list; does not mutate the input."""
    if not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content", "")
    rest = messages[1:]
    if not rest:
        return messages
    folded_user = rest[0].copy()
    folded_user["content"] = f"{sys_text}\n\n{rest[0].get('content', '')}"
    return [folded_user] + rest[1:]


def apply_chat_template(model_path: str, messages, tools=None) -> str:
    """Render `messages` (+ optional `tools`) into a prompt string.

    Never raises. Returns the rendered string with `add_generation_prompt=True`.

    Retry ladder: jinja2 with tools → jinja2 without tools → jinja2 with system
    folded into first user → family fallback → naive concat.
    """
    msgs = _messages_to_dicts(messages)
    tls = _tools_to_dicts(tools)

    tmpl = _load_chat_template(model_path)
    if tmpl:
        special = _load_special_tokens(model_path)
        # Attempt 1: with tools (if any).
        if tls:
            try:
                return _render_jinja(tmpl, msgs, tls, special)
            except Exception as e:
                logger.debug("jinja render with tools failed: %s", e)
        # Attempt 2: without tools.
        try:
            return _render_jinja(tmpl, msgs, None, special)
        except Exception as e:
            logger.debug("jinja render without tools failed: %s", e)
        # Attempt 3: fold system into first user, retry without tools.
        if any(m.get("role") == "system" for m in msgs):
            folded = _fold_system(msgs)
            try:
                return _render_jinja(tmpl, folded, None, special)
            except Exception as e:
                logger.debug("jinja render with folded system failed: %s", e)

    # Family fallback (no tools support in fallbacks — matches IFR-Engine).
    try:
        tok = _get_tokenizer(model_path)
        family = _detect_family(tok)
        fallback = _FALLBACKS[family]
        return fallback(msgs, add_generation_prompt=True)
    except Exception as e:
        logger.debug("family fallback failed: %s", e)

    # Final fallback: naive concat. Never raises.
    return _naive_concat(msgs)


__all__ = ["apply_chat_template"]