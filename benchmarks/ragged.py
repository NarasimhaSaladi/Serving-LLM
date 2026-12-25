"""Mixed-length batch-4 check. Run from a checkout root: python ragged.py MODEL"""
import hashlib
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import torch

from serving_llm.core import SamplingParams
from serving_llm.engine import Engine, EngineConfig
from serving_llm.scheduler import PendingReq, Scheduler


@torch.inference_mode()
def main():
    eng = Engine(EngineConfig(model_path=sys.argv[1], dtype=torch.float32, device="cuda", num_pages=1024))
    _ = eng.tokenizer
    g = torch.Generator().manual_seed(42)
    prompts = [torch.randint(100, 30000, (n,), generator=g) for n in (24, 47, 64, 101)]
    params = SamplingParams(max_tokens=32, ignore_eos=True)
    speeds, hashes = [], set()
    for n in range(-2, 5):
        cm = eng.cache_manager
        cm._free(cm.prefix_cache.evict(cm.prefix_cache.evictable_size))
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = Scheduler(eng, eng.config).run([PendingReq(i, p, params) for i, p in enumerate(prompts)])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        out = [res[i] for i in range(4)]
        assert all(len(o) == 32 for o in out)
        if n >= 0:
            speeds.append(4 * 32 / dt)
            hashes.add(hashlib.sha256(json.dumps(out).encode()).hexdigest()[:12])
    print("ragged4 median", round(statistics.median(speeds), 2), "range", round(min(speeds), 2), round(max(speeds), 2), hashes)


main()
