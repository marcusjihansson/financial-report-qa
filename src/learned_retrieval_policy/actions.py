from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .reasoning.provider import Abstain
from .reranking.base import Reranker
from .reranking.heuristic import joint_coverage
from .search.fusion import fuse
from .search.sparse import bm25
from .store import VectorStore

POOL_SIZE = 10
_rerank_workers = ThreadPoolExecutor(max_workers=2)


def merge(previous, hits, slot: int = 1):
    """Keep the previous top slot-1 passages and place the best unseen hit at rank `slot`.

    The new hit is always inside both the generator context and the three-hit policy view.
    Remaining ranks follow reciprocal-rank fusion of the previous pool and the new hits.
    """
    seen = {d.id for d in previous}
    fresh = next((d for d in hits if d.id not in seen), None)
    if fresh is None:
        raise Abstain("no_new_evidence")
    kept = previous[: slot - 1]
    ranked, details = fuse({"previous": previous, "new": hits}, POOL_SIZE)
    exclude = {d.id for d in kept} | {fresh.id}
    rest = [d for d in ranked if d.id not in exclude]
    merged = [*kept, fresh, *rest][:POOL_SIZE]
    return merged, {**details, "promoted": fresh.id, "slot": slot}


def search(store: VectorStore, query, vector, mode):
    # Hybrid uses a single snapshot so sparse-only hits keep their dense embeddings.
    hits = store.search(vector, store.count_documents() if mode == "hybrid" else POOL_SIZE)
    sources = {"dense": hits[:POOL_SIZE]}
    if mode == "hybrid":
        sources["bm25"] = bm25(query, hits, POOL_SIZE)
    return fuse(sources, POOL_SIZE)


def rerank(query, docs, facets, encoder: Reranker | None, deadline: float, timeout: float):
    details = {}
    if encoder is not None:
        future = _rerank_workers.submit(encoder.rank, query, docs)
        try:
            ranked = future.result(timeout=min(timeout, max(0, deadline - monotonic())))
            if sorted(d.id for d in ranked) != sorted(d.id for d in docs):
                raise ValueError("Reranker changed pool")
            return ranked, {"reranker": encoder.model_id}
        except TimeoutError:
            future.cancel()
            details["fallback"] = "reranker_timeout"
        except Exception:  # noqa: BLE001 - optional ONNX and Hub backends raise vendor-specific errors
            details["fallback"] = "reranker_unavailable"
    if monotonic() >= deadline:
        raise Abstain("timeout")
    return joint_coverage(docs, facets), {"reranker": "joint-coverage", **details}
