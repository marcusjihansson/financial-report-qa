"""Phase 12a retrieval baseline on open-corpus TAT-QA: dense BGE, BM25 and their fusion.

Development split only: the test split stays closed for the Phase 12b gate.
"""

import json
from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from ..experiments.report import bootstrap
from ..search.sparse import BM25Index
from . import tatqa

KS = (1, 3, 5, 10, 20)
DEPTH = 100
RRF_K = 60
# BGE v1.5's recommended prefix for short queries against passages (optional for v1.5).
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def metrics(ranked: list[str], gold: list[str], doc: str) -> dict[str, float]:
    """Recall of all gold chunks, any-gold hit, right-context hit, nDCG@10 and MRR@10."""
    gold_set = set(gold)
    position = [i for i, chunk in enumerate(ranked[:20], 1) if chunk in gold_set]
    result = {}
    for k in KS:
        found = sum(p <= k for p in position)
        result[f"recall@{k}"] = found / len(gold_set)
        result[f"hit@{k}"] = float(found > 0)
        result[f"doc@{k}"] = float(any(c.split(":")[0] == doc for c in ranked[:k]))
    ideal = sum(1 / log2(i + 1) for i in range(1, min(len(gold_set), 10) + 1))
    result["ndcg@10"] = sum(1 / log2(p + 1) for p in position if p <= 10) / ideal
    result["mrr@10"] = 1 / position[0] if position and position[0] <= 10 else 0.0
    return result


def summarize(rows: list[dict], resamples: int = 10000) -> dict:
    keys = [k for k in rows[0] if k not in ("id", "group")]
    out = {"n": len(rows)}
    for key in keys:
        values = np.array([r[key] for r in rows], dtype=float)
        out[key] = {"mean": float(values.mean()), "ci": bootstrap(values, resamples, 0, 0.95)}
    return out


def embed(embedder, texts: list[str], path: Path, batch: int = 256) -> np.ndarray:
    """Chunk vectors, cached by model and exact text."""
    if path.is_file():
        return np.load(path)
    start = perf_counter()
    vectors = np.concatenate(
        [embedder.embed_documents(texts[i : i + batch]) for i in range(0, len(texts), batch)]
    )
    print(f"Embedded {len(texts)} chunks in {perf_counter() - start:.0f} s", flush=True)
    np.save(path, vectors)
    return vectors


def rrf(*rankings: list[int]) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def run(data: Path, output: Path, split: str = "dev", model: str = "BAAI/bge-small-en-v1.5"):
    from ..embeddings import FastEmbedder

    if split == "test":
        raise ValueError("The test split is reserved for the Phase 12b gate")
    chunks, questions = tatqa.load(data)
    queries = [q for q in questions[split] if q["gold"]]
    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    digest = tatqa.corpus_sha256(chunks)
    embedder = FastEmbedder(model)
    vectors = embed(embedder, texts, data / f"vectors-{model.split('/')[-1]}-{digest[:12]}.npy")
    by_doc = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_doc[chunk["doc"]].append(index)

    timings = {}
    start = perf_counter()
    index = BM25Index(texts)
    timings["bm25_index_s"] = perf_counter() - start
    start = perf_counter()
    sparse = [[i for i, _ in index.search(q["question"], DEPTH)] for q in queries]
    timings["bm25_ms_per_query"] = (perf_counter() - start) * 1000 / len(queries)

    rankings = {"bm25": sparse}
    for name, prefix in (("dense", ""), ("dense+instruction", BGE_INSTRUCTION)):
        start = perf_counter()
        q_vectors = embedder.embed_queries([prefix + q["question"] for q in queries])
        scores = q_vectors @ vectors.T
        top = np.argsort(-scores, axis=1, kind="stable")[:, :DEPTH]
        timings[f"{name}_ms_per_query"] = (perf_counter() - start) * 1000 / len(queries)
        rankings[name] = top.tolist()
        if name == "dense":
            within = []
            for q, row in zip(queries, scores, strict=True):
                local = by_doc[q["doc"]]
                within.append([local[j] for j in np.argsort(-row[local], kind="stable")])
            rankings["dense, own context only"] = within
    rankings["hybrid (dense + bm25, RRF)"] = [
        rrf(d, s) for d, s in zip(rankings["dense"], sparse, strict=True)
    ]

    results, per_query = {}, {}
    for name, ranking in rankings.items():
        rows = []
        for q, ranked in zip(queries, ranking, strict=True):
            row = metrics([ids[i] for i in ranked], q["gold"], q["doc"])
            rows.append({"id": q["id"], "group": q["answer_from"], **row})
        per_query[name] = rows
        results[name] = {
            "all": summarize(rows),
            **{
                group: summarize([r for r in rows if r["group"] == group], 2000)
                for group in ("table", "text", "table-text")
            },
        }
    report = {
        "dataset": "TAT-QA (CC BY 4.0)",
        "commit": tatqa.COMMIT,
        "split": split,
        "corpus": {
            "chunks": len(chunks),
            "contexts": len(by_doc),
            "kinds": Counter(c["kind"] for c in chunks),
            "pooled_splits": sorted({c["split"] for c in chunks}),
            "sha256": digest,
        },
        "queries": len(queries),
        "skipped_without_gold": len(questions[split]) - len(queries),
        "gold_chunks_per_query": float(np.mean([len(q["gold"]) for q in queries])),
        "embedding": model,
        "timings": timings,
        "results": results,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "baseline.json").write_text(json.dumps(report, indent=2))
    with (output / "per-query.jsonl").open("w") as stream:
        for name, rows in per_query.items():
            for q, row, ranked in zip(queries, rows, rankings[name], strict=True):
                top = [ids[i] for i in ranked[:5]]
                stream.write(json.dumps({"method": name, **row, "top5": top}) + "\n")
    (output / "baseline.md").write_text(render(report))
    return report


def render(report: dict) -> str:
    lines = [
        f"# TAT-QA open-corpus retrieval · {report['split']} · {report['queries']} questions",
        "",
        (
            f"Corpus: {report['corpus']['chunks']} chunks from {report['corpus']['contexts']} "
            f"contexts (all splits pooled); {report['gold_chunks_per_query']:.2f} gold chunks per "
            f"question. Embedding `{report['embedding']}`."
        ),
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Right context@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, groups in report["results"].items():
        a = groups["all"]
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{a[k]['mean']:.1%}"
                for k in ("recall@1", "recall@3", "recall@5", "recall@10", "doc@10", "ndcg@10")
            )
            + " |"
        )
    lines += ["", "Recall@3 by answer source:", ""]
    lines += ["| Method | Table | Text | Table + text |", "|---|---:|---:|---:|"]
    for name, groups in report["results"].items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{groups[g]['recall@3']['mean']:.1%}" for g in ("table", "text", "table-text")
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
