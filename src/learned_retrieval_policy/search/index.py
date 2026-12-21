"""Exact dense search over a persistent matrix of normalized document vectors."""

from operator import index

import numpy as np

try:
    from . import _retrieval
except ImportError:
    _retrieval = None


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions by descending finite FP32 score, breaking ties in corpus order."""
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    # Include the best excluded element to detect a tie spanning the cutoff.
    partition = np.argpartition(-scores, (k - 1, k))
    best = partition[:k]
    cutoff = scores[best[-1]]
    if cutoff == scores[partition[k]]:
        higher = best[scores[best] > cutoff]
        tied = np.flatnonzero(scores == cutoff)[: k - len(higher)]
        best = np.concatenate((higher, tied))
    return best[np.lexsort((best, -scores[best]))]


class DenseIndex:
    """One owned C-contiguous snapshot. Inputs are already unit-normalized."""

    def __init__(self, documents: np.ndarray):
        matrix = np.array(documents, dtype=np.float32, order="C", copy=True)
        if matrix.ndim != 2 or not matrix.shape[1]:
            raise ValueError("Expected a document matrix with positive width")
        for start in range(0, len(matrix), 4096):
            block = matrix[start : start + 4096]
            if not np.allclose(np.einsum("ij,ij->i", block, block), 1, atol=1e-5):
                raise ValueError("Expected finite normalized document vectors")
        matrix.flags.writeable = False
        self.matrix = matrix

    def search(self, query: np.ndarray, k: int = 5, *, backend: str = "numpy") -> np.ndarray:
        """Return positions. 'auto' permits NumPy fallback; 'scalar' requires the extension."""
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Expected a finite query vector of matching width")
        k = min(len(self.matrix), max(0, index(k)))
        if backend not in ("numpy", "scalar", "avx2", "avx512", "auto"):
            raise ValueError(f"Unknown backend: {backend}")
        if backend != "numpy" and _retrieval is not None:
            return _retrieval.search(
                self.matrix, np.require(query, requirements=["C", "A"]), k, backend
            )
        if backend not in ("numpy", "auto"):
            raise RuntimeError("Build the retrieval extension with scripts/build_native.py")
        return topk(self.matrix @ query, k)


def _quantize(values):
    peak = np.max(np.abs(values), axis=-1, keepdims=True)
    return np.rint(values / np.where(peak == 0, np.float32(1), peak) * 127).astype(np.int8)


class Int8Index:
    """Cosine ranking on symmetrically quantized vectors; unsigned storage for VNNI."""

    def __init__(self, documents: np.ndarray):
        docs = np.asarray(documents, dtype=np.float32)
        if docs.ndim != 2 or not 0 < docs.shape[1] <= 65536:
            raise ValueError("Expected a matrix of width 1..65536")
        self.matrix = np.empty(docs.shape, dtype=np.uint8)
        self.scales = np.empty(len(docs), dtype=np.float32)
        for start in range(0, len(docs), 4096):
            rows = slice(start, start + 4096)
            block = docs[rows]
            if not np.isfinite(block).all() or not block.any(axis=1).all():
                raise ValueError("Expected finite nonzero document vectors")
            codes = _quantize(block)
            self.matrix[rows] = codes.view(np.uint8) ^ 128
            self.scales[rows] = 1 / np.linalg.norm(codes.astype(np.float32), axis=1)
        self.matrix.flags.writeable = self.scales.flags.writeable = False

    def search(self, query, k=5, *, backend="auto"):
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Expected a finite query vector of matching width")
        codes = _quantize(query)
        k = min(len(self.matrix), max(0, index(k)))
        if backend not in ("numpy", "auto", "scalar", "vnni"):
            raise ValueError(f"Unknown backend: {backend}")
        if backend != "numpy" and _retrieval is not None:
            return _retrieval.search_int8(self.matrix, codes, self.scales, k, backend)
        if backend not in ("auto", "numpy"):
            raise RuntimeError("Build the retrieval extension with scripts/build_native.py")
        scores = np.empty(len(self.matrix), dtype=np.float32)
        for start in range(0, len(scores), 4096):
            rows = slice(start, start + 4096)
            scores[rows] = (self.matrix[rows].astype(np.int32) - 128) @ codes
        return topk(scores * self.scales, k)
