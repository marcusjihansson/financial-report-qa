"""N4: real dev quality and paired single-query timings for prefix cascades."""

import argparse
import json
import resource
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter_ns, process_time

import numpy as np
from retrieval import DOCS, SPEC, WORK, conditions, expand, stats

from learned_retrieval_policy.finance import tatqa
from learned_retrieval_policy.finance.baseline import metrics
from learned_retrieval_policy.search.cascade import Cascade, rescore
from learned_retrieval_policy.search.index import DenseIndex, _retrieval

DEPTHS = (25, 50, 100, 200)
GRID = [(kind, dim) for dim in (384, 256, 128, 64) for kind in ("fp32", "int8", "binary")]
DEV = WORK / "dev.npy"


def dev_data():
    chunks, splits = tatqa.load(Path("runs/tatqa"))
    if tatqa.corpus_sha256(chunks) != SPEC["corpus_sha256"]:
        raise ValueError("Unexpected corpus")
    return [c["id"] for c in chunks], [q for q in splits["dev"] if q["gold"]]


def prepare_dev():
    from learned_retrieval_policy.finance.endtoend import _model

    _, questions = dev_data()
    vectors = _model("tuned").encode(
        [q["question"] for q in questions], batch_size=32, normalize_embeddings=True
    )
    WORK.mkdir(exist_ok=True, parents=True)
    np.save(DEV, vectors)


def summarize(ranks, shortlists, reference, questions, ids, baseline):
    rows = []
    for rank, pool, ref, q in zip(ranks, shortlists, reference, questions, strict=True):
        scores = metrics([ids[i] for i in rank], q["gold"], q["doc"])
        row = {
            key: scores[key] for key in ("recall@1", "recall@3", "recall@5", "recall@10", "ndcg@10")
        }
        row["overlap@5"] = len(set(rank[:5]).intersection(ref[:5])) / 5
        row["fp32_coverage@5"] = len(set(pool).intersection(ref[:5])) / 5
        row["gold_coverage"] = len(set(q["gold"]).intersection(ids[i] for i in pool)) / len(
            q["gold"]
        )
        rows.append(row)
    result = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    delta = np.array([row["recall@5"] for row in rows]) - baseline
    rng = np.random.default_rng(0)
    means = np.concatenate(
        [delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1) for _ in range(100)]
    )
    result["delta_recall@5_ci"] = np.percentile(means, [2.5, 97.5]).tolist()
    return result


def quality(full):
    ids, questions = dev_data()
    queries = np.load(DEV)
    if queries.shape != (len(questions), 384):
        raise ValueError("Unexpected dev query matrix")
    reference = [full.search(q, 10) for q in queries]
    baseline = np.array(
        [
            metrics([ids[i] for i in rank], q["gold"], q["doc"])["recall@5"]
            for rank, q in zip(reference, questions, strict=True)
        ]
    )
    results = {
        "split": "dev",
        "questions": len(questions),
        "dev_sha256": sha256(DEV.read_bytes()).hexdigest(),
        "numpy": summarize(reference, reference, reference, questions, ids, baseline),
    }
    for kind, width in GRID:
        engine = Cascade(full, kind, width)
        pools = np.stack([engine.search(q, max(DEPTHS)) for q in queries])
        for depth in (None, *DEPTHS):
            pool = pools[:, : depth or 10]
            ranks = (
                pool
                if depth is None
                else [rescore(full, q, p, 10) for q, p in zip(queries, pool, strict=True)]
            )
            name = f"{kind}_{width}_{depth or 'direct'}"
            results[name] = summarize(ranks, pool, reference, questions, ids, baseline)
    return results


def timings(full, queries, grid=GRID):
    before = conditions()
    methods = {
        "full": lambda q: np.argsort(-(full.matrix @ q), kind="stable")[:5],
        "numpy": full.search,
    }
    indexes = {}
    for kind, width in grid:
        start = perf_counter_ns()
        engine = Cascade(full, kind, width)
        name = f"{kind}_{width}"
        indexes[name] = {
            "build_ms": (perf_counter_ns() - start) / 1e6,
            "payload_bytes": engine.first.matrix.nbytes,
            "scale_bytes": engine.first.scales.nbytes if kind == "int8" else 0,
            "shares_full": engine.first is full,
        }
        for depth in (None, *DEPTHS):
            methods[f"{name}_{depth or 'direct'}"] = partial(engine.search, candidates=depth)
    # Separate calls over the same matrix to avoid systematically warming it
    # for the larger shortlists. Reverse the complete order on alternate queries.
    order = ["full", "numpy"] + [
        f"{name}_{depth or 'direct'}" for depth in (None, *DEPTHS) for name in indexes
    ]
    for q in queries[:8]:
        for method in methods.values():
            method(q)
    samples = {key: [] for key in methods}
    cpu = process_time()
    for offset, q in enumerate(list(queries) * 3):
        reverse = (offset + offset // len(queries)) % 2
        outputs = {}
        for key in reversed(order) if reverse else order:
            method = methods[key]
            start = perf_counter_ns()
            ids = method(q)
            samples[key].append(perf_counter_ns() - start)
            outputs[key] = ids
        np.testing.assert_array_equal(outputs["numpy"], outputs["full"])
    return {
        "before": before,
        "after": conditions(),
        "indexes": indexes,
        "cpu_seconds_including_checks": process_time() - cpu,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "methods": {key: stats(times) for key, times in samples.items()},
    }


def run(mode):
    from threadpoolctl import threadpool_info

    blas = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not blas or any(p["num_threads"] != 1 for p in blas):
        raise RuntimeError("Set BLAS threads to one")
    info = json.loads((WORK / "inputs.json").read_text())
    for path, key in ((DOCS, "documents_sha256"), (WORK / "queries.npy", "queries_sha256")):
        if sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Stale inputs: {path}")
    full = DenseIndex(np.load(DOCS))
    result = {
        "protocol": SPEC["version"],
        "numpy_version": np.__version__,
        "backends": _retrieval.backends(),
        "binary_backends": _retrieval.binary_backends(),
        **info,
    }
    if mode == "quality":
        result["quality"] = quality(full)
    elif mode == "scale":
        # Bound peak RAM: keep only compact first stages that passed dev at
        # some depth. Discard the mapped source before building those indexes.
        with TemporaryFile(dir=WORK) as tmp:
            source = np.memmap(tmp, dtype="f", mode="w+", shape=(1000000, 384))
            expand(source, full.matrix)
            source.flush()
            large = DenseIndex(source)
            del source
        grid = [("int8", 64), ("int8", 128), ("binary", 256), ("binary", 384)]
        result["1000000"] = timings(large, np.load(WORK / "queries.npy"), grid)
    else:
        queries = np.load(WORK / "queries.npy")
        result["15910"] = timings(full, queries)
        expanded = np.empty((100000, 384), dtype="f")
        expand(expanded, full.matrix)
        large = DenseIndex(expanded)
        del expanded
        result["100000"] = timings(large, queries)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "quality", "timings", "scale"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare_dev()
    else:
        output = args.output or WORK / f"cascade-{args.mode}.json"
        output.write_text(json.dumps(run(args.mode), indent=2, allow_nan=False) + "\n")
