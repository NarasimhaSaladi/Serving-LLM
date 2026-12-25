"""Engine vs Hugging Face generate on four fixed workloads, at most 4 requests at once.

Run each backend in its own process from the checkout root:
    python -m benchmarks.vs_hf MODEL RESULT --backend engine|hf

HF uses static batches of 4 in arrival order with left padding. Only the tokens
each request asked for are counted, for both backends.
"""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import transformers

SLOTS = 4


def workloads():
    g = torch.Generator().manual_seed(42)

    def ids(n):
        return torch.randint(100, 30000, (n,), generator=g)

    def between(low, high):
        return int(torch.randint(low, high + 1, (1,), generator=g))

    shared = ids(512)
    return {
        "equal": [(ids(64), 64) for _ in range(4)],
        "mixed": [(ids(n), 32) for n in (24, 47, 64, 101)],
        "queue": [(ids(between(24, 101)), between(16, 128)) for _ in range(16)],
        "shared_prefix": [(torch.cat([shared, ids(32)]), 32) for _ in range(8)],
    }


def hf_backend(path):
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.generation_config.eos_token_id = None

    def run(requests):
        outputs = []
        for start in range(0, len(requests), SLOTS):
            chunk = requests[start : start + SLOTS]
            width = max(len(p) for p, _ in chunk)
            ids = torch.zeros(len(chunk), width, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, (prompt, _) in enumerate(chunk):
                ids[row, width - len(prompt) :] = prompt
                mask[row, width - len(prompt) :] = 1
            out = model.generate(
                ids.cuda(),
                attention_mask=mask.cuda(),
                max_new_tokens=max(n for _, n in chunk),
                do_sample=False,
                eos_token_id=None,
                pad_token_id=0,
            )[:, width:].tolist()
            outputs += [row[:n] for row, (_, n) in zip(out, chunk)]
        return outputs

    return run, lambda: None


def engine_backend(path):
    from serving_llm.core import SamplingParams
    from serving_llm.engine import Engine, EngineConfig
    from serving_llm.scheduler import PendingReq, Scheduler

    engine = Engine(
        EngineConfig(
            model_path=str(path),
            dtype=torch.float32,
            device="cuda",
            num_pages=2560,
            max_running_req=SLOTS,
        )
    )
    _ = engine.tokenizer

    def reset():
        cm = engine.cache_manager
        cm._free(cm.prefix_cache.evict(cm.prefix_cache.evictable_size))
        cm.check_integrity()

    def run(requests):
        result = Scheduler(engine, engine.config).run(
            [
                PendingReq(i, p, SamplingParams(max_tokens=n, ignore_eos=True))
                for i, (p, n) in enumerate(requests)
            ]
        )
        return [result[i] for i in range(len(requests))]

    return run, reset


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--backend", choices=["engine", "hf"], required=True)
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    run, reset = (hf_backend if args.backend == "hf" else engine_backend)(args.model)
    data = {
        "backend": args.backend,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "workloads": {},
    }
    for name, requests in workloads().items():
        speeds = []
        for n in range(-2, args.runs):
            reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = run(requests)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            assert [len(o) for o in outputs] == [n_out for _, n_out in requests]
            if n >= 0:
                speeds.append(sum(map(len, outputs)) / elapsed)
        data["workloads"][name] = {"tokens_s": speeds, "outputs": outputs}
        print(
            args.backend, name, round(statistics.median(speeds), 2),
            f"[{min(speeds):.2f}-{max(speeds):.2f}]", flush=True,
        )
    args.result.write_text(json.dumps(data) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
