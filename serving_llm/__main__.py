"""serving-llm CLI entry point: `python -m serving_llm ...` or `serving-llm ...` after install.

P4 adds the `serving-llm generate` subcommand (the sampler demo). Future phases add
`serving-llm chat` (P12), `serving-llm serve` (P11), and `serving-llm mcp` (P13).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from serving_llm import __version__
from serving_llm.hf import download_model, list_local_models, search_models


def _resolve_model_path(repo_or_path: str) -> str:
    """Accept either an HF repo id ("TinyLlama/...") or a local path. Returns the
    local path; downloads if the repo id isn't already cached."""
    p = Path(repo_or_path)
    if p.exists() and (p / "config.json").exists():
        return str(p)
    return str(download_model(repo_or_path))


def _cmd_download(args: argparse.Namespace) -> int:
    path = download_model(args.repo_id)
    print(f"Downloaded to: {path}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    results = search_models(args.query, limit=args.limit)
    if not results:
        print(f"No models matched '{args.query}'")
        return 0
    print(f"{'REPO':<55} {'DOWNLOADS':>12} {'LIKES':>7}")
    print("-" * 78)
    for r in results:
        print(f"{r['id']:<55} {r['downloads']:>12,} {r['likes']:>7,}")
    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    repos = list_local_models()
    if not repos:
        print("No local models. Run `serving_llm download <repo-id>` to get one.")
        return 0
    print("Local models:")
    for r in repos:
        print(f"  {r}")
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"serving_llm {__version__}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    import torch

    from serving_llm.core import SamplingParams
    from serving_llm.engine import Engine, EngineConfig

    model_path = _resolve_model_path(args.model)
    dtype = torch.float32 if args.dtype == "float32" else torch.float16
    cfg = EngineConfig(model_path=model_path, dtype=dtype, overlap=args.overlap, device=args.device)
    eng = Engine(cfg)
    try:
        sp = SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            max_tokens=args.max_new_tokens,
        )
        out = eng.generate([args.prompt], max_new_tokens=args.max_new_tokens, sampling_params=sp)
        text = eng.tokenizer.decode(out[0])
        print(text)
    finally:
        eng.shutdown()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import torch

    from serving_llm.bench import run_throughput_benchmark, run_thread_sweep

    model_path = _resolve_model_path(args.model)
    dtype = torch.float32 if args.dtype == "float32" else torch.float16
    if args.sweep_threads:
        thread_counts = tuple(int(x) for x in args.thread_counts.split(","))
        run_thread_sweep(
            model_path,
            thread_counts=thread_counts,
            batch_size=args.sweep_batch_size,
            max_new_tokens=args.max_new_tokens,
            num_prompts=args.num_prompts,
            dtype=dtype,
            device=args.device,
        )
    else:
        batch_sizes = tuple(int(x) for x in args.batch_sizes.split(","))
        run_throughput_benchmark(
            model_path,
            batch_sizes=batch_sizes,
            max_new_tokens=args.max_new_tokens,
            num_prompts=args.num_prompts,
            dtype=dtype,
            device=args.device,
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import torch
    import uvicorn

    from serving_llm.engine import EngineConfig
    from serving_llm.llm import LLM
    from serving_llm.server import Batcher, create_app

    model_path = _resolve_model_path(args.model)
    dtype = torch.float32 if args.dtype == "float32" else torch.float16
    config = EngineConfig(
        model_path=model_path,
        dtype=dtype,
        overlap=args.overlap,
        max_running_req=args.max_running_req,
        max_extend_tokens=args.max_extend_tokens,
        device=args.device,
    )
    llm = LLM(model_path, dtype=dtype, overlap=args.overlap,
              max_running_req=args.max_running_req, max_extend_tokens=args.max_extend_tokens,
              device=args.device)
    batcher = Batcher(llm, config, max_running_req=args.max_running_req, log_batches=args.log_batches)
    app = create_app(llm, config, batcher)
    print(f"serving_llm serve: {model_path} on http://{args.host}:{args.port} (overlap={args.overlap})")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        batcher.shutdown()
        llm.shutdown()
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    import torch

    from serving_llm.cli import chat_repl

    model_path = _resolve_model_path(args.model)
    dtype = torch.float32 if args.dtype == "float32" else torch.float16
    chat_repl(
        model_path,
        system=args.system,
        dtype=dtype,
        max_new_tokens=args.max_new_tokens,
        overlap=args.overlap,
        max_running_req=args.max_running_req,
        device=args.device,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="serving-llm",
        description="serving-llm — from-scratch CPU + single-GPU inference engine.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    sub = parser.add_subparsers(dest="command", required=False)

    p_download = sub.add_parser("download", help="Download a model from HuggingFace.")
    p_download.add_argument("repo_id", help="e.g. Qwen/Qwen2.5-0.5B")
    p_download.set_defaults(func=_cmd_download)

    p_search = sub.add_parser("search", help="Search HuggingFace for models.")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=20)
    p_search.set_defaults(func=_cmd_search)

    p_list = sub.add_parser("list", help="List locally downloaded models.")
    p_list.set_defaults(func=_cmd_list)

    p_version = sub.add_parser("version", help="Print version.")
    p_version.set_defaults(func=_cmd_version)

    p_generate = sub.add_parser("generate", help="Generate text from a prompt (P4 sampler demo).")
    p_generate.add_argument("model", help="HF repo id or local path")
    p_generate.add_argument("--prompt", required=True, help="Prompt text")
    p_generate.add_argument("--max-new-tokens", type=int, default=32, dest="max_new_tokens")
    p_generate.add_argument("--temperature", type=float, default=0.0)
    p_generate.add_argument("--top-k", type=int, default=-1, dest="top_k")
    p_generate.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    p_generate.add_argument("--min-p", type=float, default=0.0, dest="min_p")
    p_generate.add_argument("--repetition-penalty", type=float, default=1.0, dest="repetition_penalty")
    p_generate.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p_generate.add_argument("--device", default="cpu",
                            help="torch.device string: cpu (default), cuda, cuda:0, mps")
    p_generate.add_argument("--overlap", action="store_true",
                            help="Use the two-thread overlap scheduler (P10). "
                                 "Small CPU win (~5-15%); default off.")
    p_generate.set_defaults(func=_cmd_generate)

    p_bench = sub.add_parser("bench", help="Run a throughput benchmark (P7).")
    p_bench.add_argument("model", help="HF repo id or local path")
    p_bench.add_argument("--batch-sizes", default="1,4,16", dest="batch_sizes",
                         help="Comma-separated batch sizes (default: 1,4,16)")
    p_bench.add_argument("--max-new-tokens", type=int, default=128, dest="max_new_tokens")
    p_bench.add_argument("--num-prompts", type=int, default=8, dest="num_prompts",
                         help="Number of prompts (>= max batch size)")
    p_bench.add_argument("--dtype", choices=["float32", "float16"], default="float16")
    p_bench.add_argument("--device", default="cpu",
                        help="torch.device string: cpu (default), cuda, cuda:0, mps")
    p_bench.add_argument("--sweep-threads", action="store_true", dest="sweep_threads",
                         help="Sweep torch.set_num_threads instead of batch size (P8).")
    p_bench.add_argument("--thread-counts", default="1,2,4,8", dest="thread_counts",
                         help="Comma-separated thread counts for --sweep-threads (default: 1,2,4,8)")
    p_bench.add_argument("--batch-size", type=int, default=4, dest="sweep_batch_size",
                         help="Fixed batch size for --sweep-threads (default: 4)")
    p_bench.set_defaults(func=_cmd_bench)

    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP server (P11).")
    p_serve.add_argument("model", help="HF repo id or local path")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p_serve.add_argument("--device", default="cpu",
                         help="torch.device string: cpu (default), cuda, cuda:0, mps")
    p_serve.add_argument("--overlap", action="store_true",
                         help="Use the two-thread overlap scheduler in the persistent loop (P10).")
    p_serve.add_argument("--max-running-req", type=int, default=256, dest="max_running_req",
                         help="Admission cap for the running set (default: 256).")
    p_serve.add_argument("--max-extend-tokens", type=int, default=4096, dest="max_extend_tokens",
                         help="Per-step prefill token budget (default: 4096).")
    p_serve.add_argument("--log-batches", action="store_true", dest="log_batches",
                         help="Log running/pending counts per step (continuous-batching demo).")
    p_serve.add_argument("--log-level", default="info", dest="log_level",
                         choices=["critical", "error", "warning", "info", "debug"])
    p_serve.set_defaults(func=_cmd_serve)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat REPL (P12).")
    p_chat.add_argument("model", help="HF repo id or local path (best with an instruct/chat-tuned model)")
    p_chat.add_argument("--system", default=None, help="Initial system prompt")
    p_chat.add_argument("--max-new-tokens", type=int, default=128, dest="max_new_tokens",
                        help="Max tokens to generate per turn (default: 128)")
    p_chat.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p_chat.add_argument("--device", default="cpu",
                        help="torch.device string: cpu (default), cuda, cuda:0, mps")
    p_chat.add_argument("--overlap", action="store_true",
                        help="Use the two-thread overlap scheduler (P10).")
    p_chat.add_argument("--max-running-req", type=int, default=8, dest="max_running_req",
                        help="Admission cap for the running set (default: 8).")
    p_chat.set_defaults(func=_cmd_chat)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        return _cmd_version(args)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())