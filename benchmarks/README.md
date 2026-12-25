# Single-GPU measurements

Windows, GeForce RTX 3050 Laptop (4 GB), driver 555.99, Python 3.10.16,
PyTorch 2.14.0+cu126, transformers 4.53.3. The CUDA wheel was already cached
for Python 3.10; the larger Python 3.12 environment download was stopped.
No external GPU or custom kernels. These are local measurements, not service
latencies or guarantees for other shapes, drivers, power limits or hardware.

**Full test suite:** `cfd0bf7` had 103 passed, 2 failed, 0 skipped.
The CUDA smoke test failed loading FP16; Qwen2.5's structured arithmetic
prompt produced the expected 13 tokens including EOS 151643, then seven
unwanted tokens. The snapshot had no generation config and the numeric EOS
was only in `config.json`. After the fixes, **110 passed, 0 skipped**,
including unchanged exact CPU FP32 greedy parity for all three families.
Both runs reported one FastAPI telemetry deprecation warning. The EOS fallback
was added after timing; the fixed-length workloads explicitly ignore EOS.

## Comparison with Hugging Face `generate`

Median output tokens/s per round (three timed runs after two warmups), HF / engine:

|Workload|Round 1|Round 2|Round 3|Round 4|
|---|---|---|---|---|
|16 queued requests, 24-101 in, 16-128 out|34.8 / 67.6|48.5 / 76.4|45.8 / 94.2|49.4 / 78.6|
|4 requests, 24/47/64/101 in, 32 out|54.5 / 96.2|61.2 / 78.1|60.6 / 91.0|73.4 / 106.4|
|4 requests, 64 in, 64 out|62.7 / 104.0|71.9 / 83.6|70.7 / 125.9|81.3 / 121.4|
|8 requests sharing a 512-token prefix, 32 out|43.8 / 70.6|44.9 / 68.6|50.7 / 80.3|50.1 / 75.6|

Rounds 1-2 ran the engine first, rounds 3-4 HF first, each in its own process. Other light
work (builds, git) overlapped rounds 3-4. All outputs were identical in every round.
The four workloads were fixed before any result was seen. An earlier engine version lost to
HF on some of them; batched mixed-length decode, shared RoPE values and PyTorch's built-in
RMSNorm were then added. The only benchmark change was a smaller KV pool to fit 4 GB.
Raw data, including output tokens: [vs_hf.json](vs_hf.json). The JSON records the commit
checked out at run time: rounds 1-2 ran the same engine code before it was committed as `46eb3d5`.

```powershell
& $py -m benchmarks.vs_hf $model models\engine.json --backend engine --runs 3
& $py -m benchmarks.vs_hf $model models\hf.json --backend hf --runs 3
```

## Qwen3-0.6B, FP32, 64 input / 16 generated tokens, greedy

Two untimed warmups then five timed runs per cell. Medians; throughput includes
prefill, in aggregate output tokens/s [min–max]. TTFT and ITL are milliseconds.
ITL is the median across runs of each run's mean of 15 consecutive gaps.

|Batch|Prefix|Baseline tok/s [range]|Final tok/s [range]|TTFT before → after|ITL before → after|
|---:|---|---|---|---|---|
|1|cold|13.59 [13.01–13.93]|25.32 [24.14–25.65]|72.80 → 39.80|73.78 → 39.46|
|1|warm|12.97 [12.37–13.10]|25.10 [24.62–25.74]|87.91 → 38.98|76.34 → 39.79|
|2|cold|29.89 [24.99–31.99]|49.09 [46.59–50.22]|74.07 → 49.01|66.41 → 40.12|
|2|warm|29.77 [27.71–33.05]|49.06 [47.31–50.28]|76.16 → 40.20|65.35 → 40.81|
|4|cold|45.87 [44.27–46.52]|93.11 [91.42–93.54]|128.55 → 87.62|83.98 → 39.90|
|4|warm|45.93 [44.24–46.43]|98.03 [95.24–99.94]|103.18 → 40.64|85.95 → 40.73|

|Batch|HF `generate` FP32 tok/s / TTFT / ITL|Final cold FP16 tok/s / TTFT / ITL|
|---:|---|---|
|1|22.16 / 44.39 / 45.15|21.76 / 50.62 / 45.42|
|2|43.66 / 49.91 / 45.41|43.19 / 44.83 / 46.38|
|4|83.55 / 88.46 / 45.12|87.23 / 46.83 / 45.59|

The original FP16 run failed at `model.embed_tokens.weight` (FP32 placeholder
vs FP16 weight). Once repaired, FP16 was **slower** than final FP32 for
throughput at all three sizes, despite lower batch-4 cold TTFT. Do not infer
an FP16 speedup. Nor was prefix reuse a consistent win at batch 1. Exact output
hashes matched across all these workloads at each batch size, including HF;
that is not general FP16 parity.

### Independent rerun and mixed-length requests

Baseline and final code were rerun twice in alternating order. Median cold
output tok/s (run 1 / run 2):

|Workload|Baseline|Final|
|---|---|---|
|Batch 1, equal length|21.97 / 21.18|25.63 / 25.94|
|Batch 2, equal length|34.40 / 33.89|50.36 / 50.13|
|Batch 4, equal length|47.44 / 46.74|93.74 / 93.74|
|Batch 4, prompts of 24/47/64/101 tokens, 32 output|47.21 / 46.84|64.48 / 63.96|

HF `generate` at batch 4, equal length: 82.55 / 82.35. The batch-1 baseline in
the first table was not reproduced: the rerun gain is about 20%, not 86%.
Batch 4 did reproduce. Mixed-length batches gain less (about 37%) because they
keep per-request SDPA. Output hashes matched before and after on every workload.
Mixed-length command, run from each checkout root: `& $py benchmarks/ragged.py $model`
(`ragged.py` is absent from `a1f0230`; pass its absolute path there).

### Method and profile

`gpu.py` generates fixed distinct token-ID rows with a CPU seed of 42. Engine:
1,024 one-token pages, synchronous scheduler, ignore EOS. No cache-off switch
exists: **cold** evicts all radix entries outside timing, **warm** repeats the
same prompts (63 cached positions, final prompt token recomputed). Both include
radix bookkeeping. HF has no cross-request reuse. Model loading and tokenization
are excluded. HF starts with IDs and mask already on device; the engine admits
CPU IDs and includes scheduler work. Each backend runs separately. Elapsed
wall time is CUDA-synchronized at both boundaries. Token times use host delivery
for request 0 (`on_token` or HF's batch streamer) with lockstep batches;
no per-layer timing barriers. The reference includes HF generation/streamer
overheads. This is not an HTTP, concurrent-arrival or long-context test.

The separate PyTorch **host** profile covers one extra warm batch of 4 after
timing. On `cfd0bf7`, `aten::_local_scalar_dense` was the largest self-time
entry (490 ms, 10,840 calls): Python slice bounds read device scalars in each
layer. Keeping bounds as host integers (`5826f08`) cut that to 88 calls;
cold batch-4 throughput reached 60.97 tok/s, with a wide 46.21–62.62 range.
The remaining per-request path issued 1,792 SDPA calls and 3,584
`repeat_interleave` calls. Uniform batching and grouping query heads by KV
head (`573aa68`) cut those counts to 448 and zero respectively on this warm
profile. Fresh multi-token prefill still expands KV heads. Ragged requests
retain per-request SDPA. These are operator counts, not kernel timings.

Raw runs, timestamps as gaps and output hashes: [baseline](baseline.json),
[offsets only](offsets.json), [final](final.json), [HF](hf.json),
[repaired FP16](fp16.json). Laptop activity and clocks were not controlled;
the before/after throughput ranges do not overlap, but small differences
between configurations should not be interpreted as wins.

## Reproduction (PowerShell, checkout root on E:)

Use separate processes as shown. `env.ps1` sets the current shell's
`USERPROFILE` to the ignored `models` folder for tests that hardcode
`Path.home()`, redirects caches and sets four threads. Start a fresh shell
afterward. The setup below is for a clean checkout; reuse the venv and models
if already present.

```powershell
. .\benchmarks\env.ps1
uv venv --python 3.10.16 venv
$py = "$pwd\venv\Scripts\python.exe"
uv pip install --python $py --no-deps torch==2.14.0+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python $py -e '.[dev]' 'transformers==4.53.3' 'torch==2.14.0+cu126'
$env:HF_HUB_OFFLINE = '0'
@'
from pathlib import Path
from huggingface_hub import snapshot_download
for repo, revision in [
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
]:
    snapshot_download(repo, revision=revision,
        local_dir=Path.home()/".cache"/"huggingface"/"models_flat"/repo.replace("/", "__"),
        allow_patterns=["model.safetensors", "config.json", "tokenizer.json", "tokenizer.model",
                        "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"])
'@ | & $py -
$env:HF_HUB_OFFLINE = '1'
```

For baseline, use the benchmark-only commit `a1f0230` (unchanged engine and
tests from `cfd0bf7`) in a separate checkout or worktree. For the offset-only
ablation use `5826f08`. Reuse the same absolute `$py`, `$flat` and environment;
`python -m` imports from the current checkout first.

```powershell
. .\benchmarks\env.ps1
$py = "$pwd\venv\Scripts\python.exe"
$model = "$flat\Qwen__Qwen3-0.6B"
git worktree add --detach .\models\before a1f0230
Push-Location .\models\before
& $py -m pytest -q -ra --tb=short
& $py -m benchmarks.gpu $model rerun-before.json --profile
Pop-Location
& $py -m pytest -q -ra --tb=short
& $py -m benchmarks.gpu $model models\rerun-after.json --profile
& $py -m benchmarks.gpu $model models\rerun-hf.json --backend hf
& $py -m benchmarks.gpu $model models\rerun-fp16.json --dtype float16
```
