"""Validate real retrieval score distributions against synthetic policy training features."""

from __future__ import annotations

import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .calibration import CalibrationMode, ScoreCalibratorBundle, atomic_json
from .embeddings import PREPROCESSING, Embedder
from .evaluation import ACTIONS, evaluate
from .evidence import score_evidence
from .store import DocumentInput, InMemoryVectorStore, VectorStore
from .training import load_policy

ACTION_TO_IDX = {name: idx for idx, name in enumerate(ACTIONS)}


def load_benchmark(path: Path | None = None) -> dict[str, Any]:
    """Load the bundled two-fact benchmark or a custom JSON benchmark file."""
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    resource = files(__package__).joinpath("data/two_fact_benchmark.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def identity(embedder: Embedder, bench: dict) -> dict:
    return {
        "model": embedder.model_name,
        "dim": embedder.dim,
        "preprocessing": PREPROCESSING,
        "methods": ["affine", "platt", "isotonic"],
        "benchmark_sha256": sha256(json.dumps(bench, sort_keys=True).encode()).hexdigest(),
    }


def report_path(path: Path) -> Path:
    name = (
        "validation_report.json" if path.name == "calibrator.json" else path.name + ".report.json"
    )
    return path.with_name(name)


def live_retrieval(queries: list[dict], embedder: Embedder, store: VectorStore) -> dict:
    """Compare actual search hits with annotated passages, never reuse action labels."""
    if (store.model_name, store.dim) != (embedder.model_name, embedder.dim):
        raise ValueError("Incompatible validation store")
    vectors = embedder.embed_queries([q["question"] for q in queries])
    rows = []
    for q, vector in zip(queries, vectors, strict=True):
        hits = [d.external_id for d in store.search(vector, top_k=10)]
        reference = q["doc_ids"]
        supporting = {key for key, flags in zip(reference, q["present"], strict=True) if any(flags)}
        rows.append(
            {
                "id": q["id"],
                "same_set": set(hits[:3]) == set(reference),
                "same_order": hits[:3] == reference,
                "overlap_at_3": len(set(hits[:3]) & set(reference)) / len(reference),
                "support_recall_at_10": (
                    len(supporting.intersection(hits)) / len(supporting) if supporting else None
                ),
            }
        )
    recalls = [r["support_recall_at_10"] for r in rows if r["support_recall_at_10"] is not None]
    return {
        "store": store.store_kind,
        "documents": store.count_documents(),
        "queries": len(rows),
        "same_set": sum(r["same_set"] for r in rows),
        "same_order": sum(r["same_order"] for r in rows),
        "mean_overlap_at_3": float(np.mean([r["overlap_at_3"] for r in rows])),
        "support_recall_at_10": float(np.mean(recalls)) if recalls else None,
        "rows": rows,
    }


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _ks_and_wasserstein(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Exact two-sample KS statistic and 1D Wasserstein distance in pure NumPy."""
    a_sorted = np.sort(np.asarray(a, dtype=np.float64))
    b_sorted = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.sort(np.concatenate([a_sorted, b_sorted]))
    cdf_a = np.searchsorted(a_sorted, grid, side="right") / max(len(a_sorted), 1)
    cdf_b = np.searchsorted(b_sorted, grid, side="right") / max(len(b_sorted), 1)
    ks = float(np.max(np.abs(cdf_a - cdf_b))) if len(grid) else 0.0
    if len(grid) >= 2:
        deltas = np.diff(grid)
        w1 = float(np.sum(np.abs(cdf_a[:-1] - cdf_b[:-1]) * deltas))
    else:
        w1 = 0.0
    return ks, w1


def _histogram(values: np.ndarray, bins: int = 10) -> list[int]:
    counts, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return [int(c) for c in counts]


def _confusion_matrix(preds: np.ndarray, labels: np.ndarray) -> list[list[int]]:
    matrix = [[0, 0, 0] for _ in range(3)]
    for y_true, y_pred in zip(labels.tolist(), preds.tolist()):
        matrix[int(y_true)][int(y_pred)] += 1
    return matrix


def run_score_validation(
    checkpoint: Path,
    embedder: Embedder,
    *,
    benchmark_path: Path | None = None,
    output_dir: Path | None = None,
    calibrator_path: Path | None = None,
    store: VectorStore | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure real-vs-synthetic score shift, fit calibrators, and evaluate on held-out families."""
    bench = load_benchmark(benchmark_path)
    cal_families = set(bench["splits"]["calibration"])
    test_families = set(bench["splits"]["test"])
    overlap = cal_families & test_families
    if overlap:
        raise ValueError(f"Topic family leakage between calibration and test: {sorted(overlap)}")
    families = {q["family"] for q in bench["queries"]}
    if not cal_families or not test_families or families != cal_families | test_families:
        raise ValueError("Every query family must belong to exactly one nonempty partition")

    docs_by_id = {doc["id"]: doc for doc in bench["documents"]}
    doc_ids = list(docs_by_id.keys())
    doc_texts = [f"{docs_by_id[d]['title']}. {docs_by_id[d]['content']}" for d in doc_ids]
    doc_embeddings = embedder.embed_documents(doc_texts)
    emb_by_id = {doc_id: doc_embeddings[idx] for idx, doc_id in enumerate(doc_ids)}

    queries = bench["queries"]
    if store is None:
        store = InMemoryVectorStore(embedder.dim, embedder.model_name)
        store.upsert_documents(
            [
                DocumentInput(d["title"], d["content"], external_id=d["id"])
                for d in docs_by_id.values()
            ],
            doc_embeddings,
        )
    live = live_retrieval(queries, embedder, store)
    fact_texts: list[str] = []
    for q in queries:
        fact_texts.append(q["fact_a"])
        fact_texts.append(q["fact_b"])
    fact_embeddings = embedder.embed_queries(fact_texts)

    doc_batch = np.stack(
        [np.stack([emb_by_id[d] for d in q["doc_ids"]], axis=0) for q in queries], axis=0
    )
    fact_batch = fact_embeddings.reshape(len(queries), 2, -1)
    scored = score_evidence(doc_batch, fact_batch, backend="auto")
    raw_scores = scored.scores  # (Q, 3, 2)

    present = np.asarray([q["present"] for q in queries], dtype=np.int64)
    labels = np.asarray([ACTION_TO_IDX[q["action"]] for q in queries], dtype=np.int64)
    cal_mask = np.asarray([q["family"] in cal_families for q in queries], dtype=bool)
    test_mask = np.asarray([q["family"] in test_families for q in queries], dtype=bool)

    # Synthetic reference distributions from dataset.py
    rng = np.random.default_rng(seed)
    syn_present = np.clip(0.8 + rng.normal(0.0, 0.18, size=4096), 0.0, 1.0)
    syn_absent = np.clip(0.2 + rng.normal(0.0, 0.18, size=4096), 0.0, 1.0)

    real_all = raw_scores.reshape(-1)
    present_all = present.reshape(-1)
    real_pos = real_all[present_all == 1]
    real_neg = real_all[present_all == 0]

    ks_pos, w1_pos = _ks_and_wasserstein(real_pos, syn_present)
    ks_neg, w1_neg = _ks_and_wasserstein(real_neg, syn_absent)

    calibrator = ScoreCalibratorBundle.fit(
        raw_scores[cal_mask],
        present[cal_mask],
        embedding_model=embedder.model_name,
        calibration_families=sorted(cal_families),
    )

    calibrator.identity = identity(embedder, bench)
    policy, temperature = load_policy(checkpoint)
    test_labels_t = torch.tensor(labels[test_mask], dtype=torch.long)

    matrices: dict[str, list[list[int]]] = {}
    nlls: dict[str, float] = {}
    modes: tuple[CalibrationMode, ...] = ("raw", "affine", "platt", "isotonic")

    with torch.inference_mode():
        for mode in modes:
            mapped = calibrator.transform(raw_scores[test_mask], mode=mode)
            logits = policy(torch.tensor(mapped, dtype=torch.float32)) / temperature
            preds = logits.argmax(dim=1).numpy()
            matrices[mode] = _confusion_matrix(preds, labels[test_mask])
            nlls[mode] = float(F.cross_entropy(logits, test_labels_t).item())

    results = evaluate(matrices)
    for name, row in results.items():
        recalls = [v for v in row["recall"].values() if v is not None]
        row["macro_recall"] = sum(recalls) / len(recalls) if recalls else None
        if name in nlls:
            row["nll"] = round(nlls[name], 4)

    report = {
        "evaluation": "fixed_passages",
        "live_retrieval": live,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "benchmark": bench["name"],
        "embedding_model": embedder.model_name,
        "scoring_backend": scored.backend_used,
        "calibration_families": sorted(cal_families),
        "test_families": sorted(test_families),
        "calibration_queries": int(cal_mask.sum()),
        "test_queries": int(test_mask.sum()),
        "distribution_shift": {
            "fact_presence_roc_auc": round(_roc_auc(real_all, present_all), 4),
            "real_present_mean": round(float(np.mean(real_pos)), 4),
            "real_present_std": round(float(np.std(real_pos)), 4),
            "real_absent_mean": round(float(np.mean(real_neg)), 4),
            "real_absent_std": round(float(np.std(real_neg)), 4),
            "synthetic_present_mean": 0.8,
            "synthetic_absent_mean": 0.2,
            "ks_present": round(ks_pos, 4),
            "ks_absent": round(ks_neg, 4),
            "wasserstein_present": round(w1_pos, 4),
            "wasserstein_absent": round(w1_neg, 4),
            "hist_bins": [round(i * 0.1, 1) for i in range(11)],
            "hist_real_present": _histogram(real_pos),
            "hist_real_absent": _histogram(real_neg),
            "hist_synthetic_present": _histogram(syn_present),
            "hist_synthetic_absent": _histogram(syn_absent),
        },
        "calibrator": calibrator.to_dict(),
        "matrices": matrices,
        "results": results,
    }

    if calibrator_path is None and output_dir is not None:
        calibrator_path = output_dir / "calibrator.json"
    if calibrator_path is not None:
        atomic_json(report_path(calibrator_path), report)
        calibrator.save(calibrator_path)

    return report
