"""Exact dense search over a persistent matrix of normalized document vectors."""

import numpy as np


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

    def search(self, query: np.ndarray, k: int = 5) -> np.ndarray:
        """Return positions. Query scaling by a positive constant preserves ranking."""
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Expected a finite query vector of matching width")
        return topk(self.matrix @ query, k)
