"""Matryoshka prefix search with optional full-width FP32 rescoring."""

from operator import index

import numpy as np

from .index import DenseIndex, Int8Index, _retrieval, topk

_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.uint8)


class BinaryIndex:
    """Pack nonnegative components as ones, zero-padding the final byte."""

    def __init__(self, documents):
        docs = np.asarray(documents, dtype=np.float32)
        if docs.ndim != 2 or not 0 < docs.shape[1] <= 65536:
            raise ValueError("Expected a matrix of width 1..65536")
        self.width = docs.shape[1]
        self.matrix = np.empty((len(docs), (self.width + 7) // 8), dtype=np.uint8)
        for start in range(0, len(docs), 4096):
            rows = slice(start, start + 4096)
            if not np.isfinite(docs[rows]).all():
                raise ValueError("Expected finite documents")
            self.matrix[rows] = np.packbits(docs[rows] >= 0, axis=1)
        self.matrix.flags.writeable = False

    def search(self, query, k=5, *, backend="auto"):
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.width,) or not np.isfinite(q).all():
            raise ValueError("Expected a finite query vector of matching width")
        k = min(len(self.matrix), max(0, index(k)))
        packed = np.packbits(q >= 0)
        if backend not in ("numpy", "auto", "scalar", "popcnt"):
            raise ValueError(f"Unknown backend: {backend}")
        if backend != "numpy" and _retrieval is not None:
            return _retrieval.search_binary(self.matrix, packed, k, backend)
        if backend not in ("auto", "numpy"):
            raise RuntimeError("Build the retrieval extension with scripts/build_native.py")
        scores = np.empty(len(self.matrix), dtype=np.int32)
        for start in range(0, len(scores), 4096):
            rows = slice(start, start + 4096)
            scores[rows] = -_COUNTS[self.matrix[rows] ^ packed].sum(axis=1, dtype=np.int32)
        return topk(scores, k)


def _unit(values):
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero prefix")
    return values / norms


def rescore(full: DenseIndex, query, ids, k=5):
    """Restore corpus order before breaking ties among the shortlisted rows."""
    ids = np.sort(ids)
    return ids[topk(full.matrix[ids] @ query, k)]


class Cascade:
    def __init__(self, full: DenseIndex, kind: str, width: int):
        self.full = full
        self.width = index(width)
        if not 0 < width <= full.matrix.shape[1]:
            raise ValueError("Invalid prefix width")
        if kind not in ("fp32", "int8", "binary"):
            raise ValueError("Unknown representation")
        self.truncated = width < full.matrix.shape[1]
        if not self.truncated and kind == "fp32":
            self.first = full
            return
        docs = full.matrix
        if self.truncated:
            docs = np.empty((len(docs), width), dtype=np.float32)
            for start in range(0, len(docs), 4096):
                rows = slice(start, start + 4096)
                docs[rows] = _unit(full.matrix[rows, :width])
        self.first = {"fp32": DenseIndex, "int8": Int8Index, "binary": BinaryIndex}[kind](docs)

    def search(self, query, k=5, *, candidates=None, backend="auto"):
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (self.full.matrix.shape[1],) or not np.isfinite(q).all():
            raise ValueError("Expected a finite full-width query")
        prefix = _unit(q[: self.width]) if self.truncated else q
        if candidates is None:
            return self.first.search(prefix, k, backend=backend)
        if index(candidates) < max(0, index(k)):
            raise ValueError("Shortlist must cover k")
        ids = self.first.search(prefix, candidates, backend=backend)
        return rescore(self.full, q, ids, k)
