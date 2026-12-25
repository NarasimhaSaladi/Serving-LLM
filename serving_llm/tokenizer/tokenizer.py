"""Tokenizer wrapper around the `tokenizers` library.

serving-llm doesn't implement tokenizers from scratch — tokenization is I/O, not
inference. We use the HF fast tokenizer (Rust-backed) loaded from the model
snapshot's tokenizer.json.
"""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


class ForgeTokenizer:
    def __init__(self, tokenizer: Tokenizer, *, eos_token_id: int | list[int] | None = None, pad_token_id: int | None = None):
        self._tok = tokenizer
        self._eos = eos_token_id
        self._pad = pad_token_id

    @classmethod
    def from_pretrained(cls, model_path: str) -> "ForgeTokenizer":
        p = Path(model_path)
        tok_file = p / "tokenizer.json"
        if not tok_file.exists():
            # Fall back to HF hub download.
            from serving_llm.hf.download import download_model
            p = Path(download_model(model_path))
            tok_file = p / "tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"No tokenizer.json in {p}")
        tok = Tokenizer.from_file(str(tok_file))
        eos = None
        # Some snapshots only name the EOS token in tokenizer_config; the
        # numeric ID used by generate then comes from the model config.
        for cfg in ("generation_config.json", "tokenizer_config.json", "config.json"):
            cfg_path = p / cfg
            if cfg_path.exists():
                import json
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if "eos_token_id" in data:
                    eos = data["eos_token_id"]
                    break
        return cls(tok, eos_token_id=eos)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def eos_token_id(self) -> int | list[int] | None:
        return self._eos

    @property
    def pad_token_id(self) -> int | None:
        return self._pad


__all__ = ["ForgeTokenizer"]