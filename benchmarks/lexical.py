"""N6: measure the value and cost of lexical retrieval before writing kernels."""

import argparse
import json
import os
import platform
import resource
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from time import perf_counter, perf_counter_ns, process_time

import bm25s
import numpy as np
from cascades import DEV, summarize
from retrieval import DOCS, SPEC, WORK, conditions, stats
from threadpoolctl import threadpool_info

from learned_retrieval_policy.finance import tatqa
from learned_retrieval_policy.finance.baseline import DEPTH, RRF_K, metrics, rrf
from learned_retrieval_policy.finance.transfer import subset
from learned_retrieval_policy.search.index import DenseIndex, topk
from learned_retrieval_policy.search.sparse import BM25Index, tokens

PLAN = json.loads(
    files("learned_retrieval_policy.experiments")
    .joinpath("protocol-native-lexical.json")
    .read_text()
)


class EagerBM25:
    """Same tokenization, query term frequency and ranking policy as BM25Index."""

    def __init__(self, texts):
        self.index = bm25s.BM25(
            k1=1.2, b=0.75, method="atire", idf_method="lucene", dtype="float64", backend="numpy"
        )
        self.index.index([tokens(text) for text in texts], show_progress=False)

    def scores(self, query):
        terms = list(set(tokens(query)))
        if not terms:
            return np.zeros(self.index.scores["num_docs"])
        return self.index.get_scores(terms)

    @staticmethod
    def rank(scores, limit):
        ids = topk(scores, limit)
        return ids[scores[ids] > 0].tolist()

    def search(self, query, limit):
        return self.rank(self.scores(query), limit)


def timings(dense, python, eager, queries):
    def dense_ids(item):
        return dense.search(item[1], DEPTH).tolist()

    def python_ids(item):
        return [i for i, _ in python.search(item[0], DEPTH)]

    def eager_ids(item):
        return eager.search(item[0], DEPTH)

    prepared = [(text, q, dense_ids((text, q)), eager_ids((text, q))) for text, q in queries]
    methods = {
        "dense": dense_ids,
        "python": python_ids,
        "bm25s": eager_ids,
        "rrf": lambda item: rrf(item[2], item[3]),
        "hybrid_python": lambda item: rrf(dense_ids(item), python_ids(item)),
        "hybrid_bm25s": lambda item: rrf(dense_ids(item), eager_ids(item)),
    }
    samples = {key: [] for key in methods}
    for item in prepared[:8]:
        for method in methods.values():
            method(item)
    for offset, item in enumerate(prepared * 3):
        reverse = (offset + offset // len(prepared)) % 2
        out = {}
        for key in reversed(methods) if reverse else methods:
            method = methods[key]
            start = perf_counter_ns()
            ids = method(item)
            samples[key].append(perf_counter_ns() - start)
            out[key] = ids
        if out["rrf"] != out["hybrid_bm25s"] or out["hybrid_python"] != rrf(
            out["dense"], out["python"]
        ):
            raise ValueError("Inconsistent hybrid ranking")
    return {key: stats(values) for key, values in samples.items()}


def quality(dense, python, eager, questions, vectors, ids):
    rankings = {key: [] for key in ("dense", "python", "bm25s", "hybrid_python", "hybrid_bm25s")}
    matches = {k: 0 for k in (5, DEPTH)}
    max_error = 0.0
    baseline = []
    for q, vector in zip(questions, vectors, strict=True):
        ref = dense.search(vector, DEPTH).tolist()
        pairs = python.search(q["question"], DEPTH)
        py = [i for i, _ in pairs]
        scores = eager.scores(q["question"])
        fast = eager.rank(scores, DEPTH)
        if pairs:
            max_error = max(max_error, float(np.max(np.abs(scores[py] - [s for _, s in pairs]))))
        for k in matches:
            matches[k] += int(py[:k] == fast[:k])
        rankings["dense"].append(ref)
        rankings["python"].append(py)
        rankings["bm25s"].append(fast)
        rankings["hybrid_python"].append(rrf(ref, py))
        rankings["hybrid_bm25s"].append(rrf(ref, fast))
        baseline.append(metrics([ids[i] for i in ref], q["gold"], q["doc"])["recall@5"])
    result = {}
    for name, ranks in rankings.items():
        # Only the first 100 positions define a coverage pool for the fused lists.
        result[name] = summarize(
            ranks,
            [r[:DEPTH] for r in ranks],
            rankings["dense"],
            questions,
            ids,
            np.asarray(baseline),
        )
    return {
        "questions": len(questions),
        "ordered_matches": matches,
        "max_absolute_score_error_on_python_top100": max_error,
        "methods": result,
    }


def decision(quality_rows, times):
    gain = quality_rows["hybrid_bm25s"]["delta_recall@5_ci"][0] > 0
    medians = {k: v["ms"]["p50"] for k, v in times.items()}
    share = medians["rrf"] / medians["hybrid_bm25s"]
    return {
        "hybrid_gain_supported": gain,
        "rrf_to_hybrid_median_ratio": share,
        "native_bm25": gain and medians["bm25s"] > medians["dense"],
        "native_rrf": gain and share > 0.10,
    }


def run():
    if os.getenv("PYTHONHASHSEED") != "0" or any(p["num_threads"] != 1 for p in threadpool_info()):
        raise ValueError("Use PYTHONHASHSEED=0 and one BLAS/OpenMP thread")
    if (DEPTH, RRF_K) != (100, 60) or PLAN["parent"] != SPEC["version"]:
        raise ValueError("Protocol changed")
    info = json.loads((WORK / "inputs.json").read_text())
    chunks, splits = tatqa.load(Path("runs/tatqa"))
    if tatqa.corpus_sha256(chunks) != SPEC["corpus_sha256"]:
        raise ValueError("Unexpected corpus")
    chosen = subset(splits["dev"], 128)
    if sha256(json.dumps([q["id"] for q in chosen]).encode()).hexdigest() != info["ids_sha256"]:
        raise ValueError("Timing questions changed")
    query_path = WORK / "queries.npy"
    for path, key in ((DOCS, "documents_sha256"), (query_path, "queries_sha256")):
        if sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Stale inputs: {path}")
    dev = [q for q in splits["dev"] if q["gold"]]
    texts = [c["text"] for c in chunks]
    vectors = np.load(DEV)
    if vectors.shape != (len(dev), 384):
        raise ValueError("Unexpected dev vectors")
    pairs = [(q["question"], v) for q, v in zip(chosen, np.load(query_path), strict=True)]
    dense = DenseIndex(np.load(DOCS))
    before = conditions()
    cpu = process_time()
    start = perf_counter()
    python = BM25Index(texts)
    python_s = perf_counter() - start
    start = perf_counter()
    eager = EagerBM25(texts)
    eager_s = perf_counter() - start
    timings_result = timings(dense, python, eager, pairs)
    after = conditions()
    quality_result = quality(dense, python, eager, dev, vectors, [c["id"] for c in chunks])
    return {
        "protocol": PLAN["version"],
        "split": "dev",
        "chunks": len(chunks),
        "dev_sha256": sha256(DEV.read_bytes()).hexdigest(),
        **{k: v for k, v in info.items() if k.endswith("_sha256")},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "bm25s": version("bm25s"),
        "cpus": sorted(os.sched_getaffinity(0)),
        "before": before,
        "after_timing": after,
        "build_seconds": {"python": python_s, "bm25s": eager_s},
        "postings": sum(map(len, python.postings.values())),
        "bm25s_array_bytes": sum(
            eager.index.scores[k].nbytes for k in ("data", "indices", "indptr")
        ),
        "timings": timings_result,
        "quality": quality_result,
        "decision": decision(quality_result["methods"], timings_result),
        "cpu_seconds_including_quality": process_time() - cpu,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "lexical.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
