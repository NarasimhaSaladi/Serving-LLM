<div align="center">

# Serving-LLM

**A compact LLM inference engine in PyTorch, with an OpenAI-compatible API.**

Continuous batching, a paged KV cache and radix prefix caching, on CPU or a single NVIDIA GPU.

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-single_GPU-76B900?logo=nvidia&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI_compatible-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-111_passing-2EA44F)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Performance](#performance) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Models](#supported-models) · [Tests](#tests) · [Limitations](#limitations)

<img src="docs/vs-hf.svg" width="760" alt="Bar chart of output tokens per second. Serving-LLM is 1.5 to 1.6 times as fast as Hugging Face static batching on four workloads">

</div>

- **Correct:** greedy output matches Hugging Face Transformers token for token in the parity tests for Llama, Qwen2.5 and Qwen3 (CPU, FP32).
- **Measured:** 1.6x the throughput of Hugging Face `generate` with static batching on a 16-request queue, with identical output. [See the results](#performance).
- **Readable:** plain PyTorch, with no custom CUDA kernels. Transformers is used only for tests and benchmarks.

The scheduler, KV cache and model structure are ported from [mini-sglang](https://github.com/sgl-project/mini-sglang) and adapted to run on plain PyTorch operators. See [Acknowledgements](#acknowledgements).

## Features

| Area | What is included |
|---|---|
| Scheduling | Continuous batching, chunked prefill, optional overlap scheduling |
| Memory | Paged KV cache, radix-tree prefix reuse with eviction |
| Models | Llama, Qwen2/Qwen2.5 and Qwen3 with grouped-query attention, RoPE and RMSNorm |
| Sampling | Greedy, temperature, top-k, top-p, min-p, repetition penalty |
| API | `/v1/chat/completions` with streaming (SSE) and tool-call detection, `/v1/models`, `/health` |
| Tools | Command line for downloading models, generating text, chatting and serving |

## Performance

Qwen3-0.6B, FP32, greedy decoding, on an RTX 3050 Laptop GPU (4 GB), with at most 4 requests at once. Figures are output tokens per second including prefill, as the median of 12 timed runs over four rounds.

| Workload | Hugging Face | Serving-LLM | Speedup | Range over 4 rounds |
|---|---:|---:|---:|---:|
| 16 queued requests, 24-101 in, 16-128 out | 48.1 | **77.8** | 1.6x | 1.6x to 2.1x |
| 4 requests, 24/47/64/101 in, 32 out | 60.9 | **92.7** | 1.5x | 1.3x to 1.8x |
| 4 requests, 64 in, 64 out | 71.0 | **113.5** | 1.6x | 1.2x to 1.8x |
| 8 requests sharing a 512-token prefix, 32 out | 49.3 | **74.3** | 1.5x | 1.5x to 1.6x |

Output was identical to Hugging Face on every request. Hugging Face runs static batches of 4 in arrival order with left padding and SDPA attention. Its own continuous batching was not tested, and there is no comparison with vLLM or SGLang. Laptop clocks were not controlled, so the range matters as much as the median.

### Earlier profiling work

These figures compare the engine with its own first version and predate batched mixed-length decode. Each is the median of five timed runs.

| Workload | Before | After | Hugging Face `generate` |
|---|---:|---:|---:|
| 1 request | 22.0 | **25.6** | 22.1 |
| 4 requests, equal length | 47.4 | **93.7** | 82.6 |
| 4 requests, mixed length | 47.2 | **64.5** | not measured |

Equal-length requests use 64 prompt and 16 output tokens. Mixed-length requests use prompts of 24 to 101 tokens and 32 output tokens. Output was identical before and after the changes on every workload.

**What made the difference**

1. **Fewer GPU-to-CPU synchronizations.** Attention slice offsets were stored on the GPU, so every layer waited to read them back. Keeping them on the host cut scalar reads from 10,840 to 88 in a profiled batch.
2. **Batched attention.** Equal-length requests now share one attention call per layer. During decode, query heads are grouped by KV head, which avoids expanding the KV tensors.

Mixed-length requests gained less in this test because they still ran attention one request at a time. Decode for them has since been batched, and the table predates that change. These are small-model results on a laptop GPU with short prompts, and they have not been compared with vLLM or SGLang. The [benchmark notes](benchmarks/README.md) have the method, reruns, raw data and exact commands.

## Quick start

Requires Python 3.10 or later. For GPU use, first install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/NarasimhaSaladi/Serving-LLM.git
cd Serving-LLM
pip install -e .

serving-llm generate Qwen/Qwen3-0.6B --prompt "The capital of France is" --max-new-tokens 16
```

The model downloads on first use. Add `--device cuda` to run on a GPU.

### Serve an OpenAI-compatible API

```bash
serving-llm serve Qwen/Qwen3-0.6B --device cuda --port 8000
```

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "stream": true}'
```

The official OpenAI Python client also works:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=32,
)
print(reply.choices[0].message.content)
```

The server has no authentication and binds to `127.0.0.1` by default.

### Other commands

```bash
serving-llm chat Qwen/Qwen3-0.6B   # interactive chat
serving-llm list                   # downloaded models
serving-llm --help                 # all commands
```

## How it works

```mermaid
flowchart TD
    A["HTTP API · CLI · Python"] --> B["Scheduler<br/>continuous batching, chunked prefill"]
    B <--> C["Radix prefix cache<br/>and page allocator"]
    B --> D["Engine<br/>model and sampler"]
    D <--> E["Paged KV cache"]
    D --> F["PyTorch attention<br/>CPU or CUDA"]
    D -->|new tokens| B

    classDef io fill:#1f3a5f,color:#e6f1ff,stroke:#58a6ff
    classDef sched fill:#4a2a10,color:#ffe8d6,stroke:#f0883e
    classDef mem fill:#33235c,color:#efe6ff,stroke:#a371f7
    classDef gpu fill:#173d24,color:#dcffe4,stroke:#3fb950
    class A io
    class B sched
    class C,E mem
    class D,F gpu
```

1. **Admit.** The scheduler looks up each prompt in the radix tree and reuses any cached prefix.
2. **Prefill.** Remaining prompt tokens are processed within a per-step token budget, so long prompts are split into chunks.
3. **Decode.** Running requests advance one token per step. New requests can join between steps without waiting for the current batch to finish.
4. **Reuse.** Completed prefixes stay in the radix tree until their pages are needed.

| Path | Contents |
|---|---|
| `serving_llm/scheduler/` | Batching, prefill, decode and page allocation |
| `serving_llm/kvcache/` | KV storage and the radix prefix cache |
| `serving_llm/attention/` | Attention backend |
| `serving_llm/engine/` | Model execution and sampling |
| `serving_llm/models/`, `serving_llm/layers/` | Model definitions and building blocks |
| `serving_llm/server/` | OpenAI-compatible HTTP server |
| `benchmarks/` | GPU benchmarks and raw results |

## Supported models

| Family | Tested with |
|---|---|
| Llama | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Qwen2 / Qwen2.5 | `Qwen/Qwen2.5-0.5B` |
| Qwen3 (dense) | `Qwen/Qwen3-0.6B` |

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite covers Hugging Face parity, scheduling, prefix caching, sampling, the HTTP server and CUDA attention. To run the model-based tests, first use `serving-llm download` on the three models above. On Linux and macOS, set `FORGE_FLAT_DOWNLOAD=1` when downloading so the tests can find them.

## Limitations

- Single GPU only, with no tensor parallelism.
- Mixed-length batches share one attention call during decode on CUDA; their prefill still runs per request.
- No quantization, speculative decoding, mixture-of-experts or custom GPU kernels.
- Tool calls are detected and returned, not executed.

**Next:** batched prefill for mixed-length requests, then speculative decoding.

## Acknowledgements

- [mini-sglang](https://github.com/sgl-project/mini-sglang): the scheduler, KV cache, radix cache and model structure are ported from this project.
- IFR-Engine: the fallback chat-template selection is ported from its `chat_template.cpp`.
- [Hugging Face Transformers](https://github.com/huggingface/transformers): the reference for parity tests.

## License

MIT. See [LICENSE](LICENSE), which includes the mini-sglang copyright notice.
