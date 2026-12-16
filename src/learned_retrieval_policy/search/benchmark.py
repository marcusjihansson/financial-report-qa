"""Compare retrieval on a fixed corpus, using annotated supporting passages only."""

import argparse
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from ..actions import POOL_SIZE, search
from ..embeddings import create_embedder
from ..reranking.cross_encoder import CrossEncoder
from ..reranking.heuristic import joint_coverage
from ..retrieval import seed_benchmark_corpus
from ..store import InMemoryVectorStore
from ..validation import load_benchmark


def compare(backend: str, include_cross: bool):
    bench = load_benchmark()
    embedder = create_embedder(backend)
    store = InMemoryVectorStore(embedder.dim, embedder.model_name)
    seed_benchmark_corpus(store, embedder)
    encoder = CrossEncoder()
    modes = ["dense", "hybrid", "hybrid+joint"]
    if include_cross:
        modes.append("hybrid+cross")
        _ = encoder.resources  # exclude download and session construction
    results = {}
    for mode in modes:
        times, metrics = [], []
        pairs = 0
        for item in bench["queries"]:
            support = {
                key
                for key, flags in zip(item["doc_ids"], item["present"], strict=True)
                if any(flags)
            }
            query = item["question"]
            start = perf_counter()
            vector = embedder.embed_queries([query])[0]
            hits, _ = search(store, query, vector, mode.split("+")[0])
            if mode == "hybrid+joint":
                facets = embedder.embed_queries([item["fact_a"], item["fact_b"]])
                hits = joint_coverage(hits, facets)
            elif mode == "hybrid+cross":
                pairs += len(hits)
                hits = encoder.rank(query, hits)
            times.append((perf_counter() - start) * 1000)
            if support:
                ranks = [i for i, d in enumerate(hits, 1) if d.external_id in support]
                metrics.append(
                    [sum(i <= k for i in ranks) / len(support) for k in (1, 3, 10)]
                    + [1 / min(ranks) if ranks else 0]
                )
        results[mode] = {
            **dict(
                zip(
                    ("recall@1", "recall@3", "recall@10", "mrr@10"),
                    np.mean(metrics, axis=0),
                    strict=True,
                )
            ),
            "labeled_queries": len(metrics),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "wall_ms": sum(times),
            "cross_encoder_pairs": pairs,
            "query_embeddings": len(times) * (3 if mode == "hybrid+joint" else 1),
            "bm25_documents_scored": store.count_documents() * len(times) if mode != "dense" else 0,
        }
    return {
        "embedding": embedder.model_name,
        "encoder": encoder.model_id if include_cross else None,
        "budget": POOL_SIZE,
        "queries": len(bench["queries"]),
        "benchmark_sha256": sha256(json.dumps(bench, sort_keys=True).encode()).hexdigest(),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    parser.add_argument("--cross", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.embedder, args.cross), indent=2))
