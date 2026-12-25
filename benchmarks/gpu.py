"""Fixed-work CUDA benchmark. Run from the checkout root with python -m benchmarks.gpu."""

import argparse
import hashlib
import itertools
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch
import transformers

from serving_llm.core import SamplingParams
from serving_llm.engine import Engine, EngineConfig
from serving_llm.scheduler import PendingReq, Scheduler


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def measure(run, count, batch, length):
    stamps = []
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    outputs = run(stamps)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    assert len(outputs) == batch and all(len(row) == length for row in outputs)
    assert len(stamps) == length
    return {
        "run": count,
        "batch": batch,
        "elapsed_ms": elapsed,
        "tokens_s": batch * length * 1000 / elapsed,
        "ttft_ms": (stamps[0] - start) / 1e6,
        "itl_ms": [(b - a) / 1e6 for a, b in itertools.pairwise(stamps)],
        "output_sha256": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
    }


class Stream:
    def __init__(self, stamps):
        self.stamps = stamps
        self.prompt = True

    def put(self, ids):
        # generate calls the streamer with the prompt, then CPU tokens for each step.
        if self.prompt:
            self.prompt = False
        else:
            self.stamps.append(time.perf_counter_ns())

    def end(self):
        pass


def workload(args, model, ids, mode):
    if mode == "hf":
        inputs = ids.cuda()
        mask = torch.ones_like(inputs)

        def run(stamps):
            out = model.generate(
                inputs,
                attention_mask=mask,
                max_new_tokens=args.output,
                do_sample=False,
                eos_token_id=None,
                pad_token_id=0,
                streamer=Stream(stamps),
            )
            return out[:, args.prompt :].tolist()
    else:
        params = SamplingParams(max_tokens=args.output, ignore_eos=True)
        _ = model.tokenizer

        def run(stamps):
            scheduler = Scheduler(model, model.config)
            scheduler.on_token = lambda uid, token: (
                stamps.append(time.perf_counter_ns()) if uid == 0 else None
            )
            result = scheduler.run([PendingReq(i, row, params) for i, row in enumerate(ids)])
            return [result[i] for i in range(len(ids))]

    return run


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--backend", choices=["engine", "hf"], default="engine")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float32")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--prompt", type=int, default=64)
    p.add_argument("--output", type=int, default=16)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    dtype = getattr(torch, args.dtype)
    modes = ["hf"] if args.backend == "hf" else ["cold", "warm"]
    data = {
        "args": {**vars(args), "model": args.model.name, "result": args.result.name},
        "git": git("rev-parse", "HEAD"),
        "engine_dirty": bool(git("status", "--porcelain", "serving_llm")),
        "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "rows": [],
    }
    if args.backend == "hf":
        model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=dtype, local_files_only=True
            )
            .eval()
            .cuda()
        )
        model.generation_config.eos_token_id = None
    else:
        model = Engine(
            EngineConfig(
                model_path=str(args.model),
                dtype=dtype,
                device="cuda",
                num_pages=1024,
            )
        )
    for batch in args.batches:
        # Distinct deterministic synthetic prompts, identical across engines and runs.
        ids = torch.randint(
            100, 30000, (batch, args.prompt), generator=torch.Generator().manual_seed(42)
        )
        for mode in modes:
            run = workload(args, model, ids, mode)
            for n in range(-args.warmups, args.runs):
                if mode == "cold":
                    # No native disable switch. Evict outside the timer; insertion stays enabled.
                    cm = model.cache_manager
                    cache = cm.prefix_cache
                    cm._free(cache.evict(cache.evictable_size))
                    cm.check_integrity()
                row = measure(run, n, batch, args.output)
                if n >= 0:
                    data["rows"].append(dict(mode=mode, **row))
                    args.result.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
            rows = data["rows"][-args.runs :]
            print(
                mode,
                batch,
                *(round(statistics.median(r[k] for r in rows), 3) for k in ("tokens_s", "ttft_ms")),
                round(statistics.median(statistics.mean(r["itl_ms"]) for r in rows), 3),
                flush=True,
            )
    if args.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            run([])
            torch.cuda.synchronize()
        data["host_profile"] = [
            {"op": e.key, "calls": e.count, "self_us": e.self_cpu_time_total}
            for e in sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
        ]
        args.result.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
