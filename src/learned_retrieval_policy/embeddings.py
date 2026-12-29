"""Local embedding providers returning L2-normalized float32 unit vectors.

Supports FastEmbed (BAAI/bge-small-en-v1.5, 384d ONNX CPU) for real document
retrieval and a deterministic zero-download HashEmbedder for offline tests.
"""

from __future__ import annotations

import hashlib
import os
import re
from threading import Lock
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
PREPROCESSING = "title-content-l2-v1"


class Embedder(Protocol):
    dim: int
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe, 0.0).astype(np.float32, copy=False)


class HashEmbedder:
    """Deterministic bag-of-tokens/n-grams projection embedder (no model download)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_name = f"hash-ngram-{dim}d"

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            features: list[str] = list(tokens)
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if (val >> 63) == 0 else -1.0
                out[row_idx, bucket] += sign
        return _l2_normalize(out)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class FastEmbedder:
    """Local CPU ONNX embeddings via fastembed (default: BAAI/bge-small-en-v1.5, 384d)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        supported = {m["model"]: m["dim"] for m in TextEmbedding.list_supported_models()}
        if model_name not in supported:
            raise ValueError(f"Unknown FastEmbed model: {model_name}")
        self.model_name = model_name
        self.dim = int(supported[model_name])
        self._lock = Lock()
        self._model = None

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = list(self._get_model().embed(texts))
        arr = _l2_normalize(np.asarray(vectors, dtype=np.float32))
        if arr.shape != (len(texts), self.dim):
            raise ValueError("Unexpected document embedding shape")
        return arr

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        model = self._get_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed(texts))
        else:
            vectors = list(model.embed(texts))
        arr = _l2_normalize(np.asarray(vectors, dtype=np.float32))
        if arr.shape != (len(texts), self.dim):
            raise ValueError("Unexpected query embedding shape")
        return arr


def create_embedder(
    backend: str | None = None,
    model_name: str | None = None,
) -> Embedder:
    """Create an Embedder from env vars or explicit arguments."""
    chosen = (backend or os.getenv("EMBEDDING_BACKEND", "hash")).lower()
    if chosen == "hash":
        return HashEmbedder(dim=384)
    if chosen == "fastembed":
        name = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        return FastEmbedder(model_name=name)
    raise ValueError(f"Unsupported EMBEDDING_BACKEND: {chosen!r}")
