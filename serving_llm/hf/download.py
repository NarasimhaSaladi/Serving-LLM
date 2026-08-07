"""HuggingFace model download + search.

Wraps huggingface_hub. serving-llm doesn't ship models — it loads them from
the local HF cache after download.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from huggingface_hub import HfApi, snapshot_download

from serving_llm.env import ENV
from serving_llm.utils import init_logger

logger = init_logger(__name__)


def download_model(
    repo_id: str,
    *,
    revision: str | None = None,
    allow_patterns: List[str] | None = None,
    cache_dir: str | None = None,
) -> Path:
    """Download a model snapshot from HuggingFace.

    Args:
        repo_id: e.g. "Qwen/Qwen2.5-0.5B" or "mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit"
        revision: optional git revision (branch/tag/commit)
        allow_patterns: glob patterns to download (e.g. ["*.safetensors", "config.json"]).
            None = everything (minus large unwanted files like *.pth, *.bin when safetensors exist).
        cache_dir: override cache location. None = FORGE_HF_CACHE or HF default.

    Returns:
        Path to the local snapshot directory.

    Notes on Windows:
        The default HF cache layout uses symlinks, which on Windows requires either
        Developer Mode or admin privileges. serving-llm bypasses the symlink issue by
        downloading into a flat local_dir (no symlinks, no cache deduplication).
        The directory lives under the same root as the HF cache so `serving_llm list`
        still finds it.
    """
    import os
    import platform

    cache = cache_dir or ENV.HF_CACHE or _default_hf_cache()
    cache_root = Path(cache)
    if platform.system() == "Windows" or os.environ.get("FORGE_FLAT_DOWNLOAD"):
        # Flat layout: <cache>/<repo_org>/<repo_name>/  (no symlinks)
        flat_dir = cache_root / "models_flat" / repo_id.replace("/", "__")
        flat_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s (flat dir=%s)", repo_id, flat_dir)
        path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            local_dir=str(flat_dir),
            local_dir_use_symlinks=False,
        )
    else:
        logger.info("Downloading %s (revision=%s, cache=%s)", repo_id, revision, cache)
        path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            cache_dir=cache,
        )
    logger.info("Snapshot at %s", path)
    return Path(path)


def search_models(query: str, *, limit: int = 20) -> List[dict]:
    """Search HuggingFace Hub for models matching the query.

    Returns a list of dicts with keys: id, downloads, likes, tags.
    """
    api = HfApi()
    results = []
    for model in api.list_models(search=query, limit=limit, sort="downloads", direction=-1):
        results.append(
            {
                "id": model.id,
                "downloads": getattr(model, "downloads", 0) or 0,
                "likes": getattr(model, "likes", 0) or 0,
                "tags": list(model.tags) if model.tags else [],
            }
        )
    return results


def list_local_models(cache_dir: str | None = None) -> List[str]:
    """List model repos that have been downloaded to the local cache.

    Looks in both the HF symlink-style cache (models--*) and serving-llm's flat
    download dir (models_flat/*) so `serving_llm list` works on Windows where we
    bypass the symlink cache.
    """
    cache = Path(cache_dir or ENV.HF_CACHE or _default_hf_cache())
    repos: set[str] = set()
    if cache.exists():
        for p in cache.glob("models--*"):
            org_name = p.name.replace("models--", "").replace("--", "/")
            repos.add(org_name)
        flat = cache / "models_flat"
        if flat.exists():
            for p in flat.glob("*"):
                if p.is_dir():
                    repos.add(p.name.replace("__", "/"))
    return sorted(repos)


def _default_hf_cache() -> str:
    """The default HF cache location when neither FORGE_HF_CACHE nor HF_HOME is set."""
    import os

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return hf_home
    return str(Path.home() / ".cache" / "huggingface")