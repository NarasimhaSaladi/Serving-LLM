# serving-llm

A from-scratch CPU + GPU inference engine in Python/PyTorch.

> **Status:** Phase 12 (CLI + chat templates) + single-GPU support. Interactive `serving-llm chat` REPL with streaming output, plus a from-scratch jinja2 chat-template renderer (no `transformers` on the runtime path) with hardcoded Llama3/Qwen/Mistral/Gemma/Llama2 fallbacks. OpenAI-compatible `/v1/chat/completions` with streaming SSE, tool-call detection, ThinkStreamFilter, and true continuous batching across connections (persistent scheduler loop porting mini-sglang's `normal_loop`). Three model families (Llama/Qwen2/Qwen3) validated against `transformers` for exact-match greedy parity. Runs on CPU (default) or a single GPU via `--device cuda` — the compute path is PyTorch ops that dispatch per-tensor-device, so GPU is tensor placement work, not kernel rewriting. CUDA graphs, tensor parallelism, and custom kernels are deferred. MoE + Mistral deferred to a stretch phase.

## What serving-llm is

serving-llm is a from-scratch LLM inference engine — not a wrapper around `transformers`, `vLLM`, or `llama.cpp`. It implements:

- **The transformer forward pass** (RMSNorm, RoPE, GQA attention, SwiGLU, MoE) in raw PyTorch CPU ops.
- **The serving orchestrator** ported from [mini-sglang](https://github.com/sgl-project/mini-sglang): paged KV cache, continuous batching, chunked prefill, radix prefix cache, overlap scheduling.
- **Speculative decoding** (draft model + target verify).
- **An OpenAI-compatible HTTP server** with streaming + tool calls.
- **An MCP tool-use runtime** with permission rules.

The orchestrator is a port of mini-sglang's teaching reference. The compute is written from scratch using `torch.matmul`, `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.functional.rms_norm`, and `torch.bmm` — no FlashInfer, no FlashAttention, no Triton, no CUDA. Because the compute path is PyTorch ops (not custom kernels), it dispatches per-tensor-device: the same code runs on CPU (BLAS via MKL/OpenBLAS) or a single GPU (cuBLAS + FlashAttention via SDPA) — switch with `--device cuda`.

## Why

Most "I built an LLM engine" projects wrap `llama.cpp` or `transformers`. serving-llm is built to demonstrate the systems engineering of inference: paged memory, batching, scheduling, prefix reuse, and speculative decoding — on a kitchen (CPU + PyTorch) that runs anywhere.

## Architecture

```
Clients (curl, OpenAI python client, CLI)
                       │
                       ▼
           OpenAI-compatible FastAPI HTTP
                       │
                       ▼
                 Scheduler
       paged KV cache · continuous batching · chunked prefill
       radix prefix cache · overlap scheduling
                       │
                       ▼
                     Engine
       model · sampler · KV pool · attention backend
                       │
                       ▼
                PyTorch CPU ops
                       │
                       ▼
                       CPU
       (BLAS via MKL/OpenBLAS, multi-threaded)
```

## Quick start (Phase 2)

```bash
# Install (editable, with dev tools for parity tests)
pip install -e ".[dev]"

# Download a small model (TinyLlama ~2.1GB)
serving-llm download TinyLlama/TinyLlama-1.1B-Chat-v1.0

# List local models
serving-llm list

# Run the forward pass (P2 demo)
python -c "
from serving_llm.engine import Engine, EngineConfig
import os
p = os.path.expanduser('~/.cache/huggingface/models_flat/TinyLlama__TinyLlama-1.1B-Chat-v1.0')
eng = Engine(EngineConfig(model_path=p, dtype='float32'))
out = eng.generate(['Hello'], max_new_tokens=8)
print(eng.tokenizer.decode(out[0]))
"
# -> ', World!' (or ', Hello hello Hello...' — TinyLlama at 1.1B with greedy + no
#    chat template often loops; semantic correctness arrives with chat templates in P12
#    and parity is verified against `transformers` in P3).

# Run the tests
pytest tests/
```

## HTTP server (Phase 11)

```bash
# Start the OpenAI-compatible server (continuous batching across connections).
serving-llm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --port 8000 --dtype float32

# Streaming chat completion (curl -N streams SSE chunks).
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"tinyllama","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0,"stream":true}'

# Non-streaming returns a JSON ChatCompletionResponse.
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"tinyllama","messages":[{"role":"user","content":"Hello"}],"max_tokens":8}'

# Works with the official openai python client (Cursor-compatible).
python -c "
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='x')
r = c.chat.completions.create(model='tinyllama', messages=[{'role':'user','content':'Hi'}], max_tokens=8)
print(r.choices[0].message.content)
"
```

The server runs a **persistent scheduler loop** — a faithful port of
mini-sglang's `normal_loop` + `receive_msg`: block on `queue.get()` when
idle, `get_nowait()` drain when work is in flight, admit new requests
mid-generation at the next step boundary. This is true continuous batching
across connections (not micro-batching): a lone request pays zero
artificial TTFT delay, and concurrent requests that arrive while work is
in flight join the running set immediately. `--log-batches` prints the
running-set size per step for the demo.

## CLI chat (Phase 12)

```bash
# Interactive multi-turn chat with streaming output.
serving-llm chat TinyLlama/TinyLlama-1.1B-Chat-v1.0 --system "You are a helpful assistant." --dtype float32
```

Type a message, press Enter, watch the assistant stream a response token by
token. `/system <text>` sets the system prompt mid-conversation; `/exit` or
Ctrl+C quits. The CLI reuses the P11 `Batcher` for generation — the same
continuous-batching engine the HTTP server uses — so the CLI and the server
share one generation path.

Chat templating is now **from-scratch** (no `transformers` on the runtime
path): `serving-llm/tokenizer/chat_template.py` reads `tokenizer_config.json`
directly, renders the model's `chat_template` with the `jinja2` library
(with `eos_token`/`bos_token`/`pad_token`/`unk_token` injected + `trim_blocks`
/`lstrip_blocks` to match `transformers`' output), and falls back to hardcoded
Llama3/Qwen/Mistral/Gemma/Llama2 templates when a model has no `chat_template`
or jinja2 fails. The family fallback is dispatched by probing the tokenizer
vocabulary for marker tokens (`<|start_header_id|>`, `<|im_start|>`, `[INST]`,
`<start_of_turn>`) — a direct port of IFR-Engine's `chat_template.cpp` dispatch
logic, which is more robust than `model_type` for fine-tunes and merges.

## GPU support (single-GPU, Tier 1)

```bash
# Generate on a single GPU (cuBLAS + FlashAttention via PyTorch SDPA).
serving-llm generate TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompt "The capital of France is" --max-new-tokens 16 --dtype float16 --device cuda

# Serve on GPU.
serving-llm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --device cuda --dtype float16 --port 8000

# Benchmark on GPU.
serving-llm bench TinyLlama/TinyLlama-1.1B-Chat-v1.0 --device cuda --dtype float16 --batch-sizes 1,4,16 --max-new-tokens 32
```

`--device` accepts any string `torch.device()` parses: `cpu` (default), `cuda`,
`cuda:0`, `mps` (experimental, untested). The compute path (`torch.matmul`,
`F.scaled_dot_product_attention`, `F.rms_norm`, `torch.bmm`) is PyTorch ops that
dispatch per-tensor-device — SDPA auto-uses FlashAttention/efficient kernels on
CUDA — so single-GPU support is **tensor placement work**, not kernel rewriting:

- `EngineConfig.device` field propagates to the KV pool, page table, token pool,
  sampler, and attention metadata (all already `self.device`-aware).
- `load_weight` opens safetensors directly on the target device; `BaseOP.load_state_dict`
  does `setattr` replacement (not copy-in-place), so the model's weights land on
  the device with no extra `.to()` needed.
- `RotaryEmbedding.forward` lazy-migrates the cos/sin cache to `query.device`
  on first call.
- The scheduler does one `next_tokens.cpu()` copy per step (no per-token GPU
  sync), mirroring mini-sglang's one-shot D2H pattern.

**Deferred:** CUDA graphs (decode-batch padding for graph capture/replay —
the `GraphRunner.pad_batch` we skipped in P6), tensor parallelism / multi-GPU
(NCCL, head-sharding, `all_reduce` in `RowParallel`), and custom kernels
(FlashInfer/Triton paged-attention, fused MoE). The `BaseAttnBackend` interface
is shaped so a CUDA-kernel backend can plug in later without rewriting the
Engine or models.

## Roadmap

| Phase | Status | What |
|---|---|---|
| P1 | ✅ | Skeleton, deps, HF download/search |
| P2 | ✅ | Single-token CPU forward pass (Llama) |
| P3 | ✅ | Parity vs `transformers` (correctness oracle) |
| P4 | ✅ | Full sampler (temp/top-k/top-p/min-p/rep-penalty) |
| P5 | ✅ | Paged KV cache + radix prefix cache |
| P6 | ✅ | Continuous batching + chunked prefill scheduler |
| P7 | ✅ | Offline `LLM.generate()` API + throughput benchmark |
| P8 | ✅ | Multi-threaded CPU compute |
| P9 | ✅ | Qwen2 + Qwen3 architectures (exact-match parity) |
| P10 | ✅ | Overlap scheduling (two-thread pipeline) |
| P11 | ✅ | OpenAI-compatible HTTP server (streaming + tools + continuous batching) |
| P12 | ✅ | CLI + chat templates (from-scratch jinja2 + hardcoded fallbacks) |
| P12.5 | ✅ | Single-GPU support (`--device cuda`, PyTorch SDPA dispatch; no CUDA graphs / TP) |
| P13 | pending | MCP runtime (subprocess stdio, permission rules) |
| P14 | pending | Speculative decoding + benchmarks + resume docs |

See `docs/architecture.md` (P14) and the plan at `~/.claude/plans/so-now-plan-completley-sprightly-bentley.md` for the full design.

## Supported models (after P9)

| Family | Example | Parity |
|---|---|---|
| Llama 2/3, TinyLlama | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | ✅ vs transformers |
| Qwen2 / Qwen2.5 | `Qwen/Qwen2.5-0.5B` | ✅ vs transformers |
| Qwen3 | `Qwen/Qwen3-0.6B` | ✅ vs transformers |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` | planned (needs sliding-window mask) |
| Qwen3 MoE | `Qwen/Qwen3-30B-A3B` | planned (needs unfused MoE backend) |

## License

MIT.