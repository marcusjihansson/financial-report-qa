"""N7: verify the frozen selection. Only --test evaluates the reused test split."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from cascades import DEV, summarize
from retrieval import DOCS, SPEC, WORK
from threadpoolctl import threadpool_info

from learned_retrieval_policy.finance import endtoend, tatqa
from learned_retrieval_policy.finance.baseline import metrics
from learned_retrieval_policy.search.cascade import Cascade, rescore
from learned_retrieval_policy.search.index import DenseIndex, _retrieval

RESULTS = Path("results/phaseN")
SELECTION_SHA = "606c134c7f2d7117c97f7ea0aa4d9c5743f164bc2b15463aacd073da6b8cec89"


def verified(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected artifact: {path}")
    return json.loads(data)


def latency(sizes, candidate):
    small = sizes["15910"]["timings"]
    large = sizes["100000"]["timings"]
    speedup = large["numpy"]["ms"]["p50"] / large[candidate]["ms"]["p50"]
    tail = small[candidate]["ms"]["p95"]
    limit = small["numpy"]["ms"]["p95"]
    return {
        "speedup_100k": speedup,
        "p95_ms_15910": tail,
        "numpy_p95_ms_15910": limit,
        "speed_pass": speedup >= 2,
        "tail_pass": tail <= limit,
    }


def preflight():
    selection = verified(RESULTS / "selection.json", SELECTION_SHA)
    if selection["protocol"] != SPEC["version"] or SPEC["weights_sha256"] != endtoend.TUNED_SHA256:
        raise ValueError("Unexpected protocol or encoder")
    if _retrieval is None or "vnni" not in _retrieval.backends():
        raise RuntimeError("The timed native path requires the extension and AVX-512 VNNI")
    if any(p["num_threads"] != 1 for p in threadpool_info()):
        raise RuntimeError("Use one BLAS/OpenMP thread")
    hashes = {
        "documents_sha256": sha256(DOCS.read_bytes()).hexdigest(),
        "dev_sha256": sha256(DEV.read_bytes()).hexdigest(),
    }
    sessions = {}
    for name, digest in selection["timing_evidence"].items():
        run = verified(RESULTS / name, digest)
        if any(run[key] != value for key, value in hashes.items()):
            raise ValueError("Cached vectors differ from N5")
        sessions[name] = latency(run["sizes"], selection["candidate"])
    if not all(s["speed_pass"] and s["tail_pass"] for s in sessions.values()):
        raise RuntimeError("Latency screens failed")
    full = DenseIndex(np.load(DOCS))
    engine = Cascade(full, "int8", 128)
    dev = np.load(DEV)
    for q in dev:
        expected = engine.search(q, 25, backend="numpy")
        for backend in ("scalar", "auto"):
            np.testing.assert_array_equal(engine.search(q, 25, backend=backend), expected)
        np.testing.assert_array_equal(engine.search(q, candidates=25), rescore(full, q, expected))
    return engine, {
        "protocol": SPEC["version"],
        "selection_sha256": SELECTION_SHA,
        "candidate": selection["candidate"],
        "timing_sessions": sessions,
        "ordered_dev_shortlists_matched": len(dev),
        "native_backends": _retrieval.backends(),
        **hashes,
    }


def evaluate(engine, queries, questions, ids):
    reference, shortlists, rankings, baseline = [], [], [], []
    for q, item in zip(queries, questions, strict=True):
        ref = engine.full.search(q, 10)
        pool = engine.search(q, 25)
        ranked = rescore(engine.full, q, pool, 10)
        reference.append(ref)
        shortlists.append(pool)
        rankings.append(ranked)
        baseline.append(metrics([ids[i] for i in ref], item["gold"], item["doc"])["recall@5"])
    args = (reference, questions, ids, np.asarray(baseline))
    base = summarize(reference, reference, *args)
    candidate = summarize(rankings, shortlists, *args)
    for key in ("fp32_coverage@5", "gold_coverage", "delta_recall@5_ci", "overlap@5"):
        del base[key]
    return {
        "questions": len(questions),
        "reference": base,
        "rescored": candidate,
        "delta_recall@5": candidate["recall@5"] - base["recall@5"],
        "quality_pass": candidate["delta_recall@5_ci"][0] >= -0.01,
    }


def test_gate(engine, report):
    chunks, splits = tatqa.load(Path("runs/tatqa"))
    questions = [q for q in splits["test"] if q["gold"]]
    if tatqa.corpus_sha256(chunks) != SPEC["corpus_sha256"] or len(questions) != 1663:
        raise ValueError("Unexpected test inputs")
    model = endtoend._model("tuned")
    queries = model.encode(
        [q["question"] for q in questions], batch_size=32, normalize_embeddings=True
    )
    report.update(
        split="test",
        previously_used_in="Phase 12b and finance answer evaluation",
        versions={name: version(name) for name in ("numpy", "torch", "sentence-transformers")},
        query_vectors_sha256=sha256(queries.tobytes()).hexdigest(),
        test=evaluate(engine, queries, questions, [c["id"] for c in chunks]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    output = WORK / "native-gate.json"
    if args.test and output.exists():
        parser.error(f"Existing evaluation: {output}")
    engine, report = preflight()
    if args.test:
        test_gate(engine, report)
        with output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))
