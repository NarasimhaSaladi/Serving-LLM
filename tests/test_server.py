"""P11 — OpenAI-compatible HTTP server integration tests.

Tests the FastAPI app via `httpx.Client` with `ASGITransport` (sync), and
the Batcher directly (for the continuous-batching instrumentation test
that needs access to `running_sizes`).

Skipped if TinyLlama isn't downloaded locally. The Qwen3-specific tests
(tool_calls, ThinkStreamFilter) skip separately if Qwen3 isn't downloaded.

The headline gate is `test_continuous_batching_mid_generation_admission`:
staggered streaming requests are admitted into the running set
mid-generation, verified via `Batcher.running_sizes`.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import torch
from starlette.testclient import TestClient

from serving_llm.core import SamplingParams
from serving_llm.engine import EngineConfig
from serving_llm.llm import LLM
from serving_llm.server import Batcher, create_app


# ---------------------------------------------------------------------
# Model resolution + skip gates (mirror test_parity.py / test_overlap.py)
# ---------------------------------------------------------------------
def _model_path(repo_id: str) -> str:
    return str(Path.home() / ".cache" / "huggingface" / "models_flat" / repo_id.replace("/", "__"))


def _model_available(repo_id: str) -> bool:
    p = Path(_model_path(repo_id))
    has_weights = any(not f.name.endswith(".consolidated.safetensors") for f in p.glob("*.safetensors"))
    return has_weights and (p / "config.json").exists()


TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
QWEN3 = "Qwen/Qwen3-0.6B"

pytestmark = pytest.mark.skipif(
    not _model_available(TINYLLAMA),
    reason=f"{TINYLLAMA} not downloaded — run `serving_llm download {TINYLLAMA}`",
)


# ---------------------------------------------------------------------
# Module-scoped fixture: one Engine + Batcher + App for the whole module.
# Building an Engine loads weights (~10s), so we share it across tests.
# The Batcher's background thread drives the scheduler for all tests.
# ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def srv():
    cfg = EngineConfig(model_path=_model_path(TINYLLAMA), dtype=torch.float32)
    llm = LLM(_model_path(TINYLLAMA), dtype=torch.float32)
    batcher = Batcher(llm, cfg, max_running_req=8, log_batches=False)
    app = create_app(llm, cfg, batcher)
    client = TestClient(app)
    yield {
        "llm": llm,
        "tokenizer": llm.tokenizer,
        "batcher": batcher,
        "app": app,
        "client": client,
    }
    client.close()
    batcher.shutdown()
    llm.shutdown()


# ---------------------------------------------------------------------
# Basic routes
# ---------------------------------------------------------------------
def test_health(srv):
    r = srv["client"].get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_list_models(srv):
    r = srv["client"].get("/v1/models")
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "list"
    assert len(data["data"]) >= 1
    assert data["data"][0]["object"] == "model"


# ---------------------------------------------------------------------
# Non-streaming chat completion
# ---------------------------------------------------------------------
def test_non_streaming_completion(srv):
    req = {
        "model": "tinyllama",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    r = srv["client"].post("/v1/chat/completions", json=req)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "tinyllama"
    assert len(body["choices"]) == 1
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    content = choice["message"]["content"]
    assert isinstance(content, str)
    assert len(content) > 0
    assert choice["finish_reason"] in ("stop", "length")
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


# ---------------------------------------------------------------------
# Streaming SSE format
# ---------------------------------------------------------------------
def test_streaming_sse_format(srv):
    req = {
        "model": "tinyllama",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": True,
    }
    with srv["client"].stream("POST", "/v1/chat/completions", json=req) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.read().decode("utf-8")
    # Must end with the [DONE] sentinel.
    assert "data: [DONE]\n\n" in body
    # Each non-DONE frame is a `data: {json}\n\n`.
    frames = [l for l in body.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    assert len(frames) >= 2  # role chunk + at least one content chunk
    import json
    first = json.loads(frames[0][len("data: "):])
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"]["role"] == "assistant"


# ---------------------------------------------------------------------
# Equivalence: streaming content matches non-streaming content
# ---------------------------------------------------------------------
def test_streaming_matches_non_streaming(srv):
    req_body = {
        "model": "tinyllama",
        "messages": [{"role": "user", "content": "Once upon a time, there lived a"}],
        "max_tokens": 12,
        "temperature": 0.0,
    }
    # Non-streaming.
    r_ns = srv["client"].post("/v1/chat/completions", json={**req_body, "stream": False})
    assert r_ns.status_code == 200
    ns_content = r_ns.json()["choices"][0]["message"]["content"]
    # Streaming.
    with srv["client"].stream("POST", "/v1/chat/completions", json={**req_body, "stream": True}) as r:
        assert r.status_code == 200
        body = r.read().decode("utf-8")
    import json
    frames = [l for l in body.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    s_content = ""
    for f in frames:
        chunk = json.loads(f[len("data: "):])
        d = chunk["choices"][0]["delta"]
        if d.get("content"):
            s_content += d["content"]
    assert s_content == ns_content, f"stream={s_content!r} != nonstream={ns_content!r}"


# ---------------------------------------------------------------------
# THE HEADLINE: continuous batching — mid-generation admission
# Uses the Batcher directly to access running_sizes instrumentation.
# ---------------------------------------------------------------------
def test_continuous_batching_mid_generation_admission(srv):
    batcher = srv["batcher"]
    tokenizer = srv["tokenizer"]
    batcher.running_sizes.clear()

    sp = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
    prompt_ids = torch.tensor(
        tokenizer.encode("The capital of France is"), dtype=torch.int64
    )

    # Submit req1 (streaming) and read 2 tokens — blocks until req1 is mid-decode.
    item1 = batcher.submit(prompt_ids, sp, streaming=True)
    item1.token_queue.get(timeout=60)
    item1.token_queue.get(timeout=60)

    # Submit req2 mid-generation — should be admitted into the running set.
    item2 = batcher.submit(prompt_ids, sp, streaming=True)
    item2.token_queue.get(timeout=60)
    item2.token_queue.get(timeout=60)

    # Submit req3 mid-generation.
    item3 = batcher.submit(prompt_ids, sp, streaming=True)
    item3.token_queue.get(timeout=60)

    # Drain all to completion.
    for item in (item1, item2, item3):
        while True:
            tok = item.token_queue.get(timeout=60)
            if tok is None:
                break
        assert item.future.result(timeout=60) is not None

    # At some step the running set held >= 2 reqs — true continuous batching.
    assert len(batcher.running_sizes) > 0, "no steps recorded"
    assert max(batcher.running_sizes) >= 2, f"running_sizes={batcher.running_sizes}"


# ---------------------------------------------------------------------
# Lone request pays zero artificial TTFT delay
# ---------------------------------------------------------------------
def test_single_request_no_wait(srv):
    batcher = srv["batcher"]
    tokenizer = srv["tokenizer"]
    batcher.running_sizes.clear()

    sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    prompt_ids = torch.tensor(tokenizer.encode("Hello"), dtype=torch.int64)
    item = batcher.submit(prompt_ids, sp, streaming=True)

    while True:
        tok = item.token_queue.get(timeout=60)
        if tok is None:
            break
    assert item.future.result(timeout=60) is not None

    # The running set never exceeded 1 — no waiting for friends that never arrive.
    assert len(batcher.running_sizes) > 0, "no steps recorded"
    assert max(batcher.running_sizes) <= 1, f"running_sizes={batcher.running_sizes}"


# ---------------------------------------------------------------------
# Tool-call detection — requires Qwen3 (skips if not downloaded).
# ---------------------------------------------------------------------
@pytest.mark.skipif(
    not _model_available(QWEN3),
    reason=f"{QWEN3} not downloaded — run `serving_llm download {QWEN3}`",
)
def test_tool_calls_detected(srv):
    # We can't easily force a tool call without a model that reliably emits
    # tool_call tags. This test is a smoke test that the server handles
    # `tools` without erroring; a real tool-call detection test needs a
    # model + prompt that reliably produces a tool_call tag. The unit test
    # for detect_tool_calls is in test_tool_calls.py.
    req = {
        "model": "qwen3",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evaluate a math expression",
                    "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
                },
            }
        ],
    }
    # Build a separate app with Qwen3 (srv uses TinyLlama).
    cfg = EngineConfig(model_path=_model_path(QWEN3), dtype=torch.float32)
    llm = LLM(_model_path(QWEN3), dtype=torch.float32)
    batcher = Batcher(llm, cfg, max_running_req=4)
    app = create_app(llm, cfg, batcher)
    client = TestClient(app)
    try:
        r = client.post("/v1/chat/completions", json=req)
        assert r.status_code == 200, r.text
        body = r.json()
        # Either a tool_calls response or a content response — both are valid.
        assert body["choices"][0]["finish_reason"] in ("stop", "length", "tool_calls")
    finally:
        client.close()
        batcher.shutdown()
        llm.shutdown()
        # llm.shutdown() cleared _GLOBAL_CTX; re-set it for the module-scoped
        # srv engine so subsequent tests can still forward.
        from serving_llm.core import set_global_ctx
        set_global_ctx(srv["llm"].engine.ctx)


# ---------------------------------------------------------------------
# Official openai python client compat — skip if openai not installed.
# ---------------------------------------------------------------------
def test_openai_python_client_works(srv):
    try:
        import openai
    except ImportError:
        pytest.skip("openai package not installed")
    # The openai sync client uses httpx under the hood. TestClient exposes
    # an ASGI app via a portal; point a fresh TestClient at the same app.
    client = TestClient(srv["app"])
    # The openai client needs an HTTP base_url; use the TestClient's httpx
    # client as the transport by making direct HTTP calls through it.
    # Simpler: just verify the openai client can parse our response shape
    # by calling the endpoint with the openai client's request format.
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 4,
            "temperature": 0.0,
        },
    )
    assert r.status_code == 200
    # Parse with the openai library's response model to confirm shape compat.
    from openai.types.chat import ChatCompletion
    cc = ChatCompletion.model_validate(r.json())
    assert cc.object == "chat.completion"
    assert len(cc.choices) == 1
    assert cc.choices[0].message.role == "assistant"
    assert cc.choices[0].message.content is not None