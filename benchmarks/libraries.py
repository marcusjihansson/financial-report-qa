"""N5 development comparison. Run with one BLAS and OpenMP thread."""

import argparse
import json
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from time import perf_counter, perf_counter_ns, process_time

import numpy as np
from cascades import DEV, dev_data, summarize
from retrieval import DOCS, SPEC, WORK, conditions, expand, stats
from threadpoolctl import threadpool_info

from learned_retrieval_policy.finance.baseline import metrics
from learned_retrieval_policy.search.cascade import Cascade
from learned_retrieval_policy.search.index import DenseIndex, _retrieval, topk

PLAN = json.loads(
    files("learned_retrieval_policy.experiments")
    .joinpath("protocol-native-libraries.json")
    .read_text()
)
EFS = (16, 40, 100, 200, 400)


def quality_data(full):
    ids, questions = dev_data()
    queries = np.load(DEV)
    if queries.shape != (len(questions), 384):
        raise ValueError("Invalid dev embeddings")
    reference = [full.search(q, 10) for q in queries]
    baseline = np.array(
        [
            metrics([ids[i] for i in rank], q["gold"], q["doc"])["recall@5"]
            for rank, q in zip(reference, questions, strict=True)
        ]
    )
    return queries, reference, questions, ids, baseline


def quality(search, data):
    queries, reference, questions, ids, baseline = data
    five = np.stack([search(q, 5) for q in queries])
    ten = np.stack([search(q, 10) for q in queries])
    for ranks, k in ((five, 5), (ten, 10)):
        if (
            ranks.shape != (len(queries), k)
            or (ranks < 0).any()
            or (ranks >= len(ids)).any()
            or (np.diff(np.sort(ranks), axis=1) == 0).any()
        ):
            raise ValueError("Incomplete or invalid ranking")
    row = summarize(five, ten, reference, questions, ids, baseline)
    extra = [
        metrics([ids[i] for i in rank], q["gold"], q["doc"])
        for rank, q in zip(ten, questions, strict=True)
    ]
    for key in ("recall@10", "ndcg@10"):
        row[key] = float(np.mean([r[key] for r in extra]))
    row["top10_prefix_matches"] = int(np.all(five == ten[:, :5], axis=1).sum())
    return row


def faiss_batch(engine, full, queries, k, params=None):
    exact = params is None
    scores, ids = engine.search(queries, k + int(exact), params=params)
    if (ids < 0).any():
        raise ValueError("FAISS returned incomplete hits")
    order = np.lexsort((ids, -scores), axis=1)
    result = np.take_along_axis(ids, order[:, :k], axis=1)
    if exact:
        for i in np.flatnonzero(scores[:, k - 1] == scores[:, k]):
            result[i] = full.search(queries[i], k)
    return result


def singles(batch, q, k=5):
    return batch(q[None, :], k)[0]


def in_process(full, work):
    import faiss

    def stable(q, k=5):
        return np.argsort(-(full.matrix @ q), kind="stable")[:k]

    methods = {"full": stable, "numpy": full.search}
    batches = {
        "numpy": lambda qs, k: np.stack([topk(row, k) for row in qs @ full.matrix.T]),
        "full": lambda qs, k: np.argsort(-(qs @ full.matrix.T), axis=1, kind="stable")[:, :k],
    }
    indexes = {}
    for width, depth in ((128, 25), (64, 50)):
        start = perf_counter()
        cascade = Cascade(full, "int8", width)
        name = f"int8_{width}_{depth}"
        indexes[name] = {
            "build_s": perf_counter() - start,
            "extra_bytes": cascade.first.matrix.nbytes + cascade.first.scales.nbytes,
        }
        methods[name] = partial(cascade.search, candidates=depth)
    for name in ("flat", "hnsw"):
        start = perf_counter()
        if name == "flat":
            engine = faiss.IndexFlatIP(384)
        else:
            engine = faiss.IndexHNSWFlat(384, 16, faiss.METRIC_INNER_PRODUCT)
            engine.hnsw.efConstruction = 64
        engine.add(full.matrix)
        elapsed = perf_counter() - start
        faiss.write_index(engine, str(work))
        indexes[name] = {"build_s": elapsed, "serialized_bytes": work.stat().st_size}
        work.unlink()
        for ef in (None,) if name == "flat" else EFS:
            key = name if ef is None else f"hnsw_{ef}"
            params = None if ef is None else faiss.SearchParametersHNSW(efSearch=ef)
            batch = partial(faiss_batch, engine, full, params=params)
            batches[key] = batch
            methods[key] = partial(singles, batch)
    return methods, batches, indexes


def timed(methods, queries, configure=None, full=None):
    samples = {key: [] for key in methods}
    for key, method in methods.items():
        if configure:
            configure(key)
        for q in queries[:8]:
            method(q)
    for offset, q in enumerate(list(queries) * 3):
        reverse = (offset + offset // len(queries)) % 2
        outputs = {}
        for key in reversed(methods) if reverse else methods:
            if configure:
                configure(key)
            method = methods[key]
            start = perf_counter_ns()
            ids = method(q)
            samples[key].append(perf_counter_ns() - start)
            if len(ids) != 5:
                raise ValueError("Incomplete timing result")
            outputs[key] = ids
        if "numpy" in outputs:
            np.testing.assert_array_equal(outputs["numpy"], outputs["full"])
            a, b = outputs["numpy"], outputs["flat"]
            if not np.array_equal(a, b):
                np.testing.assert_allclose(
                    full.matrix[a].astype("d") @ q,
                    full.matrix[b].astype("d") @ q,
                    atol=1e-5,
                    rtol=0,
                )
    return {key: stats(ns) for key, ns in samples.items()}


def throughput(methods, batches, queries):
    results = {}
    with ThreadPoolExecutor(4) as pool:
        for key, search in methods.items():
            row = {}
            for size in (16, 64, 1):

                def run(search=search, size=size, key=key):
                    if size == 1:
                        return list(pool.map(search, queries))
                    return [
                        batches[key](qs, 5) if key in batches else [search(q) for q in qs]
                        for qs in np.split(queries, len(queries) // size)
                    ]

                run()
                start = perf_counter()
                for _ in range(3):
                    run()
                row["workers_4" if size == 1 else f"batch_{size}"] = (
                    len(queries) * 3 / (perf_counter() - start)
                )
            results[key] = row
    return results


def measure(full, queries, real, work, cores, single_ef=None):
    methods, batches, indexes = in_process(full, work)
    if single_ef is not None:
        methods = {
            key: fn
            for key, fn in methods.items()
            if not key.startswith("hnsw_") or key == f"hnsw_{single_ef}"
        }
    row = {"indexes": indexes, "timings": timed(methods, queries, full=full)}
    if real:
        data = quality_data(full)
        row["quality"] = {
            key: quality(method, data) for key, method in methods.items() if key != "full"
        }
        os.sched_setaffinity(0, cores)
        try:
            row["throughput_qps"] = throughput(methods, batches, queries)
        finally:
            os.sched_setaffinity(0, {min(cores)})
    return row


def main(mode, output, single_ef=None):
    from tempfile import TemporaryDirectory

    info = json.loads((WORK / "inputs.json").read_text())
    for path, key in ((DOCS, "documents_sha256"), (WORK / "queries.npy", "queries_sha256")):
        if sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Stale inputs: {path}")
    cores = sorted(os.sched_getaffinity(0))[:4]
    if len(cores) != 4:
        raise ValueError("Provide four CPUs for the throughput test")
    os.sched_setaffinity(0, {min(cores)})
    result = {
        "protocol": PLAN["version"],
        "parent": SPEC["version"],
        "cores": cores,
        "dev_sha256": sha256(DEV.read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        **info,
        "sizes": {},
    }
    if mode == "faiss":
        import faiss

        if single_ef is not None:
            result["single_ef"] = single_ef
        if faiss.omp_get_max_threads() != 1:
            raise ValueError("Set OMP_NUM_THREADS=1")
        result.update(
            faiss=faiss.__version__,
            compile_options=faiss.get_compile_options(),
            native=_retrieval.backends(),
        )
    if any(p["num_threads"] != 1 for p in threadpool_info()):
        raise ValueError("Use one BLAS and OpenMP thread")
    docs, queries = np.load(DOCS), np.load(WORK / "queries.npy")
    for size in (15910, 100000):
        source = docs
        if size != len(docs):
            source = np.empty((size, 384), dtype="f")
            expand(source, docs)
        start = perf_counter()
        full = DenseIndex(source)
        build = perf_counter() - start
        del source
        before = conditions()
        cpu = process_time()
        print(mode, size, flush=True)
        if mode == "faiss":
            with TemporaryDirectory(dir=WORK) as tmp:
                row = measure(full, queries, size == 15910, Path(tmp) / "index", cores, single_ef)
        else:
            from pg_benchmark import measure_pg

            row = measure_pg(full, queries, size == 15910)
        row.update(
            before=before,
            after=conditions(),
            client_cpu_seconds=process_time() - cpu,
            fp32_build_s=build,
            fp32_bytes=full.matrix.nbytes,
            client_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        result["sizes"][size] = row
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        del full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("faiss", "pgvector"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--single-ef", type=int, choices=EFS)
    args = parser.parse_args()
    if args.single_ef and args.mode != "faiss":
        parser.error("--single-ef is for the in-process comparison")
    suffix = f"-{args.single_ef}" if args.single_ef else ""
    main(args.mode, args.output or WORK / f"{args.mode}{suffix}.json", args.single_ef)
