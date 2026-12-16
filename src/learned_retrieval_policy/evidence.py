"""Evidence construction bridging document/fact embeddings to 3x2 policy scores.

Supports both a NumPy float32 backend and the optional C++17/Cython kernel from
benchmarks/scores.hpp, with identical [0, 1]-clipped dot-product semantics.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import sysconfig
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from timeit import repeat
from typing import Literal

import numpy as np

BackendChoice = Literal["auto", "numpy", "cpp"]
BackendUsed = Literal["numpy", "cpp"]

_NATIVE_MATCH: Callable[[np.ndarray], np.ndarray] | None = None
_NATIVE_CHECKED = False


def _load_native_match() -> Callable[[np.ndarray], np.ndarray] | None:
    """Locate the optional compiled C++17/Cython scoring extension."""
    global _NATIVE_MATCH, _NATIVE_CHECKED
    if _NATIVE_CHECKED:
        return _NATIVE_MATCH
    _NATIVE_CHECKED = True

    # 1. Packaged extension inside learned_retrieval_policy
    try:
        mod = importlib.import_module("learned_retrieval_policy._native_scores")
        if hasattr(mod, "match"):
            _NATIVE_MATCH = mod.match
            return _NATIVE_MATCH
    except ImportError:
        pass

    # 2. Directly importable native_scores on sys.path
    try:
        mod = importlib.import_module("native_scores")
        if hasattr(mod, "match"):
            _NATIVE_MATCH = mod.match
            return _NATIVE_MATCH
    except ImportError:
        pass

    # 3. Repository benchmarks/ directory (precompiled via cythonize -i)
    repo_root = Path(__file__).resolve().parents[2]
    bench_dir = repo_root / "benchmarks"
    if bench_dir.is_dir():
        candidate = bench_dir / f"native_scores{sysconfig.get_config_var('EXT_SUFFIX')}"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("native_scores", candidate)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["native_scores"] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, "match"):
                    _NATIVE_MATCH = mod.match
                    return _NATIVE_MATCH
    return None


def native_available() -> bool:
    """Return True if the compiled C++17/Cython scoring kernel is importable."""
    return _load_native_match() is not None


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe
    return np.where(norms > 1e-12, normalized, 0.0).astype(np.float32, copy=False)


def pack_unit_vectors(doc_vectors: np.ndarray, fact_vectors: np.ndarray) -> np.ndarray:
    """Pack 3 document vectors and 2 fact vectors into C-contiguous (batch, 5, dim) float32."""
    docs = np.asarray(doc_vectors, dtype=np.float32)
    facts = np.asarray(fact_vectors, dtype=np.float32)

    if docs.ndim == 2:
        docs = docs[np.newaxis, :, :]
    if facts.ndim == 2:
        facts = facts[np.newaxis, :, :]

    if docs.ndim != 3 or docs.shape[1] != 3:
        raise ValueError(f"Expected doc_vectors shape (batch, 3, dim), got {docs.shape}")
    if facts.ndim != 3 or facts.shape[1] != 2:
        raise ValueError(f"Expected fact_vectors shape (batch, 2, dim), got {facts.shape}")
    if docs.shape[0] != facts.shape[0] or docs.shape[2] != facts.shape[2]:
        raise ValueError(
            f"Mismatched batch/dim between docs {docs.shape} and facts {facts.shape}"
        )
    if docs.shape[2] == 0:
        raise ValueError("Embedding dimension must be positive")

    packed = np.concatenate([_normalize_rows(docs), _normalize_rows(facts)], axis=1)
    return np.ascontiguousarray(packed, dtype=np.float32)


def numpy_score(packed: np.ndarray) -> np.ndarray:
    """Compute clipped [0, 1] dot products for (batch, 5, dim) unit vectors in NumPy."""
    dots = packed[:, :3] @ packed[:, 3:].swapaxes(1, 2)
    return np.clip(dots, 0.0, 1.0, out=dots).astype(np.float32, copy=False)


def cpp_score(packed: np.ndarray) -> np.ndarray:
    """Compute clipped [0, 1] dot products via the compiled C++17/Cython kernel."""
    match_fn = _load_native_match()
    if match_fn is None:
        raise RuntimeError(
            "C++17/Cython scoring extension is not compiled. "
            "Run: uv run --extra native python scripts/build_native.py"
        )
    contiguous = np.ascontiguousarray(packed, dtype=np.float32)
    return np.asarray(match_fn(contiguous), dtype=np.float32)


@dataclass(frozen=True)
class EvidenceScoreResult:
    scores: np.ndarray  # shape (batch, 3, 2) float32 in [0, 1]
    backend_used: BackendUsed
    elapsed_us: float
    native_available: bool
    dim: int

    def as_single_matrix(self) -> list[list[float]]:
        if self.scores.shape[0] != 1:
            raise ValueError("Expected single-query batch for as_single_matrix()")
        return [[float(v) for v in row] for row in self.scores[0]]


def score_evidence(
    doc_vectors: np.ndarray,
    fact_vectors: np.ndarray,
    backend: BackendChoice = "auto",
) -> EvidenceScoreResult:
    """Score 3 ranked documents against 2 query facets using NumPy or C++/Cython."""
    packed = pack_unit_vectors(doc_vectors, fact_vectors)
    has_native = native_available()

    if backend == "cpp":
        chosen: BackendUsed = "cpp"
        fn = cpp_score
    elif backend == "numpy":
        chosen = "numpy"
        fn = numpy_score
    elif backend == "auto":
        if has_native and packed.shape[0] <= 16:
            chosen = "cpp"
            fn = cpp_score
        else:
            chosen = "numpy"
            fn = numpy_score
    else:
        raise ValueError(f"Unknown evidence backend: {backend!r}")

    start = time.perf_counter_ns()
    scores = fn(packed)
    elapsed_us = (time.perf_counter_ns() - start) / 1_000.0

    return EvidenceScoreResult(
        scores=scores,
        backend_used=chosen,
        elapsed_us=elapsed_us,
        native_available=has_native,
        dim=int(packed.shape[2]),
    )


def benchmark_backends(
    dim: int = 384,
    batches: tuple[int, ...] = (1, 16, 64, 512, 4096),
    seed: int = 42,
) -> list[dict]:
    """Compare NumPy vs. C++17/Cython scoring kernels across batch sizes."""
    rng = np.random.default_rng(seed)
    has_native = native_available()
    rows: list[dict] = []

    def _median_us(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> float:
        iterations = max(5, min(2000, 4000 // len(x)))
        samples = repeat(lambda: fn(x), number=iterations, repeat=5)
        return float(median(samples) * 1e6 / iterations)

    for batch in batches:
        x = rng.standard_normal((batch, 5, dim), dtype=np.float32)
        x = _normalize_rows(x)
        x = np.ascontiguousarray(x, dtype=np.float32)

        np_out = numpy_score(x)
        np_us = _median_us(numpy_score, x)

        entry: dict = {
            "batch": batch,
            "dim": dim,
            "numpy_us": round(np_us, 3),
            "cpp_us": None,
            "speedup": None,
            "max_abs_diff": None,
            "native_available": has_native,
        }
        if has_native:
            cpp_out = cpp_score(x)
            cpp_us = _median_us(cpp_score, x)
            entry["cpp_us"] = round(cpp_us, 3)
            entry["speedup"] = round(np_us / cpp_us, 3) if cpp_us > 0 else None
            entry["max_abs_diff"] = float(np.max(np.abs(np_out - cpp_out)))
        rows.append(entry)
    return rows
