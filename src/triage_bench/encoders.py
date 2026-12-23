"""Sentence encoders with an on-disk cache.

``SentenceTransformerEncoder`` is the real one (CPU). ``HashingEncoder`` is a deterministic,
offline stand-in used by tests and CI, selected with ``TRIAGE_ENCODER=hashing``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str], use_cache: bool = True) -> Array: ...


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


class HashingEncoder:
    """Character n-gram hashing into a dense, L2-normalised vector. No network, no model."""

    def __init__(self, dim: int = 384) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-{dim}"
        self._vec = HashingVectorizer(
            n_features=dim, analyzer="char_wb", ngram_range=(3, 4), alternate_sign=False
        )

    def encode(self, texts: list[str], use_cache: bool = True) -> Array:
        m = self._vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        out: Array = m / np.maximum(norms, 1e-12)
        return out


class SentenceTransformerEncoder:
    """sentence-transformers on CPU, with a per-text disk cache under ``.cache/embeddings``."""

    def __init__(self, model_name: str, cache_dir: Path | None) -> None:
        self.name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None
        self._mem: dict[str, Array] = {}
        if cache_dir is not None:
            self._load_cache()

    def _cache_file(self) -> Path:
        assert self.cache_dir is not None
        safe = self.name.replace("/", "__")
        return self.cache_dir / f"{safe}.npz"

    def _load_cache(self) -> None:
        f = self._cache_file()
        if f.exists():
            with np.load(f) as data:
                keys = data["keys"]
                vecs = data["vecs"]
            self._mem = {str(k): v for k, v in zip(keys, vecs, strict=True)}

    def _save_cache(self) -> None:
        if self.cache_dir is None or not self._mem:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._mem))
        vecs = np.stack(list(self._mem.values()))
        np.savez(self._cache_file(), keys=keys, vecs=vecs)

    def _encode_raw(self, texts: list[str]) -> Array:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        out = self._model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        arr: Array = np.asarray(out, dtype=np.float32)
        return arr

    def encode(self, texts: list[str], use_cache: bool = True) -> Array:
        if not use_cache:
            return self._encode_raw(texts)
        keys = [_key(self.name, t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in self._mem}
        if todo:
            vecs = self._encode_raw(list(todo.values()))
            self._mem.update(dict(zip(todo, vecs, strict=True)))
            self._save_cache()
        return np.stack([self._mem[k] for k in keys])


def get_encoder(model_name: str, cache_dir: Path | None) -> Encoder:
    """Pick the encoder: ``TRIAGE_ENCODER=hashing`` forces the offline stand-in."""
    if os.environ.get("TRIAGE_ENCODER", "").lower() == "hashing":
        return HashingEncoder()
    return SentenceTransformerEncoder(model_name, cache_dir)
