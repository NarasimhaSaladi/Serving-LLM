"""Weight loader — ported from minisgl/models/weight.py, TP=1 (no sharding).

Streaming loader: yields (name, tensor) pairs already merged into the fused
projection layout (qkv_proj, gate_up_proj) the model expects. Peak CPU memory
is one full tensor + a small merge buffer.

P2 scope: dense Llama only. Expert stacking (MoE) arrives in P9.
"""
from __future__ import annotations

import glob
import re
from typing import Dict, Iterator, Tuple

import safetensors
import torch

# With tp_size=1, no shard dims.
_MERGE_GROUPS = {
    ".q_proj": (".qkv_proj", ("q", "k", "v")),
    ".k_proj": (".qkv_proj", ("q", "k", "v")),
    ".v_proj": (".qkv_proj", ("q", "k", "v")),
    ".gate_proj": (".gate_up_proj", ("gate", "up")),
    ".up_proj": (".gate_up_proj", ("gate", "up")),
}
_SLOT_NAMES = {
    ".q_proj": "q",
    ".k_proj": "k",
    ".v_proj": "v",
    ".gate_proj": "gate",
    ".up_proj": "up",
}


def _get_merge_info(key: str):
    for suffix, (fused_suffix, slots) in _MERGE_GROUPS.items():
        if key.count(suffix):
            return key.replace(suffix, fused_suffix), _SLOT_NAMES[suffix], slots
    return None


def load_weight(model_path: str, device: torch.device, *, dtype: torch.dtype | None = None) -> Iterator[Tuple[str, torch.Tensor]]:
    """Streaming weight loader. Yields (name, tensor) pairs.

    Args:
        model_path: HF repo id or local path to the snapshot directory.
        device: target device for the loaded tensors (CPU for v1).
        dtype: optional cast (e.g. torch.float16). None keeps the checkpoint dtype.
    """
    # model_path may be an HF repo id ("TinyLlama/...") or a local dir.
    if not glob.glob(f"{model_path}/*.safetensors"):
        from serving_llm.hf.download import download_model
        model_path = str(download_model(model_path))

    files = [f for f in glob.glob(f"{model_path}/*.safetensors") if not f.endswith("consolidated.safetensors")] or glob.glob(f"{model_path}/*.safetensors")

    merge_buf: Dict[str, Dict[str, torch.Tensor]] = {}
    for file in files:
        with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
            for name in f.keys():
                if name.startswith(("vision_tower.", "multi_modal_projector.")):
                    continue
                raw = f.get_tensor(name)
                if name.startswith("language_model."):
                    name = name.removeprefix("language_model.")
                tensor = raw if dtype is None else raw.to(dtype)
                del raw

                if (info := _get_merge_info(name)) is None:
                    yield name, tensor
                else:
                    merged_key, slot, all_slots = info
                    merge_buf.setdefault(merged_key, {})[slot] = tensor
                    if not all(s in merge_buf[merged_key] for s in all_slots):
                        continue
                    parts = [merge_buf[merged_key][s] for s in all_slots]
                    del merge_buf[merged_key]
                    yield merged_key, torch.cat(parts, dim=0)

    assert not merge_buf, f"Incomplete merge groups in checkpoint: {list(merge_buf.keys())}"


__all__ = ["load_weight"]