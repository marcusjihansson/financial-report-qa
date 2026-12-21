"""Phase N: prepare dev inputs separately so the encoder leaves RAM before scaling."""

import argparse
import json
import os
import platform
import resource
from functools import partial
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter_ns, process_time

import numpy as np

from learned_retrieval_policy.search.index import (
    DenseIndex,
    Int8Index,
    _retrieval,
    topk,
)

SPEC = json.loads(
    files("learned_retrieval_policy.experiments").joinpath("protocol-native.json").read_text()
)
ROOT = Path("runs/finance")
DOCS = ROOT / f"vectors-st-tuned-s0-{SPEC['corpus_sha256'][:12]}.npy"
WORK = Path("runs/native")


def stats(ns):
    ms = np.asarray(ns) / 1e6
    return {
        "samples": len(ms),
        "ms": dict(
            zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]).tolist(), strict=True)
        ),
        "queries_per_second": 1000 / float(ms.mean()),
    }


def prepare():
    from learned_retrieval_policy.finance import endtoend, tatqa
    from learned_retrieval_policy.finance.transfer import subset

    chunks, questions = tatqa.load(Path("runs/tatqa"))
    if tatqa.corpus_sha256(chunks) != SPEC["corpus_sha256"]:
        raise ValueError("Unexpected corpus")
    model = endtoend._model("tuned")
    if not DOCS.exists():
        np.save(
            DOCS,
            model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True),
        )
    chosen = subset(questions["dev"], 128)
    queries, elapsed = [], []
    for q in chosen[:8] + chosen:
        start = perf_counter_ns()
        vector = model.encode(q["question"], normalize_embeddings=True)
        elapsed.append(perf_counter_ns() - start)
        queries.append(vector)
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "queries.npy", queries[8:])
    info = {
        "encoding": stats(elapsed[8:]),
        "documents_sha256": sha256(DOCS.read_bytes()).hexdigest(),
        "queries_sha256": sha256((WORK / "queries.npy").read_bytes()).hexdigest(),
        "ids_sha256": sha256(json.dumps([q["id"] for q in chosen]).encode()).hexdigest(),
    }
    (WORK / "inputs.json").write_text(json.dumps(info, indent=2))
    print(info)


def expand(target, source):
    rng = np.random.default_rng(42)
    for start in range(0, len(target), 4096):
        block = target[start : start + 4096]
        block[:] = source[rng.integers(len(source), size=len(block))]
        block += 0.01 * rng.standard_normal(block.shape, dtype=np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)


def profile(source, queries, real):
    start = perf_counter_ns()
    index = DenseIndex(source)
    build_ms = (perf_counter_ns() - start) / 1e6
    docs = index.matrix
    samples = {key: [] for key in ("full", "partial", "dot", "sort", "topk", "rescore100")}
    if real:
        records = [{"embedding": row} for row in docs]
        samples["store_stack"] = []

    def full(q):
        return np.argsort(-(docs @ q), kind="stable")[:5]

    for q in queries[:8]:
        full(q)
        index.search(q)
    for offset, q in enumerate(list(queries) * 3):
        methods = [("full", full), ("partial", index.search)]
        if (offset + offset // len(queries)) % 2:
            methods.reverse()
        outputs = []
        for key, method in methods:
            start = perf_counter_ns()
            ids = method(q)
            samples[key].append(perf_counter_ns() - start)
            outputs.append(ids)
        np.testing.assert_array_equal(*outputs)
        # Isolated component times are diagnostics; gate timings above include the whole call.
        start = perf_counter_ns()
        scores = docs @ q
        samples["dot"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        shortlist = np.argsort(-scores, kind="stable")[:100].copy()
        samples["sort"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        topk(scores, 5)
        samples["topk"].append(perf_counter_ns() - start)
        start = perf_counter_ns()
        shortlist[topk(docs[shortlist] @ q, 5)]
        samples["rescore100"].append(perf_counter_ns() - start)
        if real:
            start = perf_counter_ns()
            np.stack([record["embedding"] for record in records])
            samples["store_stack"].append(perf_counter_ns() - start)
    return {
        "build_ms": build_ms,
        "matrix_bytes": docs.nbytes,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "matched_top5": len(samples["full"]),
        **{key: stats(values) for key, values in samples.items()},
    }


def compare_scalar(source, queries):
    """Alternate paired backends. Count near-tie rank changes from FP32 reduction order."""
    index = DenseIndex(source)
    samples = {"partial": [], "scalar": []}
    matches = overlap = 0
    for q in queries[:8]:
        index.search(q)
        index.search(q, backend="scalar")
    for offset, q in enumerate(list(queries) * 3):
        order = ["numpy", "scalar"]
        if (offset + offset // len(queries)) % 2:
            order.reverse()
        outputs = []
        for backend in order:
            start = perf_counter_ns()
            ids = index.search(q, backend=backend)
            elapsed = perf_counter_ns() - start
            samples["partial" if backend == "numpy" else backend].append(elapsed)
            outputs.append(ids)
        a, b = outputs
        overlap += len(set(a) & set(b))
        if np.array_equal(a, b):
            matches += 1
        else:
            # Compare scores in double precision outside the timed section.
            np.testing.assert_allclose(
                index.matrix[a].astype("d") @ q,
                index.matrix[b].astype("d") @ q,
                atol=1e-5,
                rtol=0,
            )
    return {
        "matched_top5": matches,
        "top5_overlap": overlap / (5 * len(samples["scalar"])),
        **{key: stats(values) for key, values in samples.items()},
    }


def conditions():
    return {
        "load": os.getloadavg(),
        "memory_kib": {
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemAvailable:", "SwapFree:"))
        },
        "pressure": {
            name: path.read_text().splitlines()
            for name in ("cpu", "memory")
            if (path := Path("/proc/pressure") / name).exists()
        },
    }


def compare_simd(source, queries):
    before = conditions()
    start = perf_counter_ns()
    fp = DenseIndex(source)
    fp_ms = (perf_counter_ns() - start) / 1e6
    start = perf_counter_ns()
    byte = Int8Index(fp.matrix)
    byte_ms = (perf_counter_ns() - start) / 1e6
    methods = {
        "full": lambda q: np.argsort(-(fp.matrix @ q), kind="stable")[:5],
        "partial": fp.search,
    }
    for backend in _retrieval.backends():
        if backend != "vnni":
            methods[backend] = partial(fp.search, backend=backend)
        if backend in ("scalar", "vnni"):
            methods[f"int8_{backend}"] = partial(byte.search, backend=backend)
    samples = {key: [] for key in methods}
    matches = dict.fromkeys(methods, 0)
    overlap = dict.fromkeys(methods, 0)
    for q in queries[:8]:
        for method in methods.values():
            method(q)
    cpu_start = process_time()
    for offset, q in enumerate(list(queries) * 3):
        order = list(methods)
        if (offset + offset // len(queries)) % 2:
            order.reverse()
        outputs = {}
        for key in order:
            method = methods[key]
            start = perf_counter_ns()
            ids = method(q)
            samples[key].append(perf_counter_ns() - start)
            outputs[key] = ids
        ref = outputs["partial"]
        np.testing.assert_array_equal(outputs["full"], ref)
        for key, ids in outputs.items():
            if key.startswith("int8_"):
                np.testing.assert_array_equal(ids, outputs["int8_scalar"])
            elif not np.array_equal(ids, ref):
                np.testing.assert_allclose(
                    fp.matrix[ref].astype("d") @ q,
                    fp.matrix[ids].astype("d") @ q,
                    atol=1e-5,
                    rtol=0,
                )
            matches[key] += int(np.array_equal(ids, ref))
            overlap[key] += len(set(ids) & set(ref))
    return {
        "cpu_seconds_including_checks": process_time() - cpu_start,
        "before": before,
        "after": conditions(),
        "build_ms": {"fp32": fp_ms, "int8": byte_ms},
        "bytes": {
            "fp32": fp.matrix.nbytes,
            "int8": byte.matrix.nbytes,
            "scales": byte.scales.nbytes,
        },
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "matched_top5": matches,
        "top5_overlap": {key: value / (15 * len(queries)) for key, value in overlap.items()},
        **{key: stats(values) for key, values in samples.items()},
    }


def benchmark(output, scalar=False, simd=False, max_size=1000000):
    from threadpoolctl import threadpool_info

    info = json.loads((WORK / "inputs.json").read_text())
    for path, key in ((DOCS, "documents_sha256"), (WORK / "queries.npy", "queries_sha256")):
        if sha256(path.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"Stale inputs: {path}")
    docs, queries = np.load(DOCS), np.load(WORK / "queries.npy")
    if docs.shape != (15910, 384) or queries.shape != (128, 384):
        raise ValueError("Unexpected vector shapes")
    blas = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not blas or any(p["num_threads"] != 1 for p in blas):
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1")
    cpu = next(
        s.split(":")[1].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if s.startswith("model name")
    )
    results = {
        "protocol": SPEC["version"],
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": [{k: p[k] for k in ("internal_api", "version", "num_threads")} for p in blas],
        **info,
        "sizes": {},
    }
    for size in (len(docs), 100000, 1000000):
        if size > max_size:
            break
        with TemporaryFile(dir=WORK) as tmp:
            if size == len(docs):
                source = docs
            else:
                source = np.memmap(tmp, dtype="f", mode="w+", shape=(size, 384))
                expand(source, docs)
                source.flush()
            if simd:
                row = compare_simd(source, queries)
            elif scalar:
                row = compare_scalar(source, queries)
            else:
                row = profile(source, queries, size == len(docs))
            del source
        results["sizes"][size] = row
        print(size, row["scalar" if scalar else "full"]["ms"], row["partial"]["ms"], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--scalar", action="store_true")
    mode.add_argument("--simd", action="store_true")
    parser.add_argument("--max-size", type=int, choices=(15910, 100000, 1000000), default=1000000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.getenv("OMP_NUM_THREADS") != "1":
        parser.error("Use OMP_NUM_THREADS=1 for both stages")
    if args.prepare:
        prepare()
    else:
        name = "simd" if args.simd else "scalar" if args.scalar else "baseline"
        benchmark(args.output or WORK / f"{name}.json", args.scalar, args.simd, args.max_size)
