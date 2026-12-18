"""Phase 12b: contrastive Matryoshka fine-tune of BGE-small on open-corpus TAT-QA.

Training rows are (question, gold chunk, hard negative) from TAT-QA train only. Negatives are
mined with the base model from train contexts, never from the question's own context, and
must score below `MARGIN` times the positive (false-negative filter). Evaluation ranks the full
pooled corpus (every split) exactly as in Phase 12a, at each Matryoshka dimension.
"""

import json
import random
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ..experiments.report import bootstrap
from . import tatqa
from .baseline import embed, metrics

BASE = "BAAI/bge-small-en-v1.5"
BASE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMS = (384, 256, 128, 64)
CANDIDATES = 50  # negatives come from the base model's top 50 train chunks
POOL = 10  # one is drawn from the first 10 that pass the filter
MARGIN = 0.95  # a negative must score below 0.95 x the positive's score
# When the base model scores the positive too low for any candidate to pass, draw instead from
# base ranks 20-70: hard enough to teach, less likely to be an equivalent chunk.
FALLBACK = (20, 70)
GATE_K = 5


def mine(data: Path, output: Path, seed: int = 0) -> dict:
    """Write training triplets and a manifest with their hash. Uses the cached base vectors."""
    from ..embeddings import FastEmbedder

    chunks, questions = tatqa.load(data)
    digest = tatqa.corpus_sha256(chunks)
    embedder = FastEmbedder(BASE)
    vectors = embed(
        embedder, [c["text"] for c in chunks], data / f"vectors-bge-small-en-v1.5-{digest[:12]}.npy"
    )
    position = {c["id"]: i for i, c in enumerate(chunks)}
    train = np.array([i for i, c in enumerate(chunks) if c["split"] == "train"])
    train_vectors = vectors[train]
    queries = questions["train"]
    query_vectors = embedder.embed_queries([q["question"] for q in queries])
    rng = random.Random(seed)
    rows, fallback = [], 0
    for q, vector in zip(queries, query_vectors, strict=True):
        scores = train_vectors @ vector
        top = train[np.argsort(-scores, kind="stable")[: FALLBACK[1]]]
        answers = [
            str(a) for a in (q["answer"] if isinstance(q["answer"], list) else [q["answer"]])
        ]
        # Years ("2019") appear in nearly every chunk; they say nothing about equivalence.
        answers = [a for a in answers if len(a.strip()) >= 4 and not re.fullmatch(r"\d{4}", a)]

        def usable(i, q=q, answers=answers):
            text = chunks[i]["text"]
            return chunks[i]["doc"] != q["doc"] and not any(a in text for a in answers)

        for gold in q["gold"]:
            positive = position[gold]
            ceiling = MARGIN * float(vectors[positive] @ vector)
            eligible = [
                int(i)
                for i in top[:CANDIDATES]
                if usable(i)
                and chunks[i]["text"] != chunks[positive]["text"]
                and float(vectors[i] @ vector) < ceiling
            ][:POOL]
            if not eligible:
                fallback += 1
                eligible = [
                    int(i)
                    for i in top[FALLBACK[0] :]
                    if usable(i) and chunks[i]["text"] != chunks[positive]["text"]
                ] or [int(i) for i in top[FALLBACK[0] :] if chunks[i]["doc"] != q["doc"]]
            negative = rng.choice(eligible)
            rows.append(
                {
                    "qid": q["id"],
                    "anchor": q["question"],
                    "positive": chunks[positive]["text"],
                    "negative": chunks[negative]["text"],
                    "positive_id": gold,
                    "negative_id": chunks[negative]["id"],
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    output.write_text(text)
    manifest = {
        "rows": len(rows),
        "questions": len(queries),
        "sha256": sha256(text.encode()).hexdigest(),
        "corpus_sha256": digest,
        "miner": f"{BASE} (fastembed ONNX)",
        "candidates": CANDIDATES,
        "pool": POOL,
        "margin": MARGIN,
        "seed": seed,
        "fallback": list(FALLBACK),
        "answer_filter": "chunks containing a gold answer string of 4+ characters (years excepted) are never negatives",
        "rows_from_fallback": fallback,
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def train(
    triplets: Path,
    output: Path,
    learning_rate: float,
    seed: int,
    epochs: int = 2,
    batch_size: int = 64,
    max_seq_length: int = 512,
    limit: int | None = None,
    negatives: bool = True,
) -> dict:
    """MultipleNegativesRanking inside MatryoshkaLoss; no-duplicates batches; saves the model."""
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    rows = [json.loads(line) for line in triplets.read_text().splitlines()][:limit]
    dataset = Dataset.from_dict(
        {
            key: [r[key] for r in rows]
            for key in ("anchor", "positive", "negative")[: 3 if negatives else 2]
        }
    )
    model = SentenceTransformer(BASE, revision=BASE_REVISION)
    model.max_seq_length = max_seq_length
    loss = losses.MatryoshkaLoss(model, losses.MultipleNegativesRankingLoss(model), list(DIMS))
    cuda = torch.cuda.is_available()
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=0.1,  # a float is a ratio in Transformers 5
        lr_scheduler_type="linear",
        bf16=cuda and torch.cuda.is_bf16_supported(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        data_seed=seed,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
    )
    start = perf_counter()
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset, loss=loss)
    result = trainer.train()
    seconds = perf_counter() - start
    model.save(str(output / "model"))
    report = {
        "learning_rate": learning_rate,
        "negatives": "mined" if negatives else "in-batch only",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_seq_length": max_seq_length,
        "rows": len(rows),
        "triplets_sha256": sha256(triplets.read_bytes()).hexdigest() if limit is None else None,
        "train_loss": result.training_loss,
        "train_seconds": seconds,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "loss_history": [h for h in trainer.state.log_history if "loss" in h],
    }
    (output / "train.json").write_text(json.dumps(report, indent=2))
    return report


def evaluate(
    model_path: str,
    data: Path,
    split: str,
    revision: str | None = None,
    corpus_limit: int | None = None,
    query_limit: int | None = None,
) -> dict:
    """Per-question metrics at every Matryoshka dimension over the pooled corpus."""
    from sentence_transformers import SentenceTransformer

    chunks, questions = tatqa.load(data)
    queries = [q for q in questions[split] if q["gold"]][:query_limit]
    if corpus_limit is not None:  # smoke runs only: gold chunks plus the first N others
        needed = {g for q in queries for g in q["gold"]}
        chunks = [c for i, c in enumerate(chunks) if c["id"] in needed or i < corpus_limit]
    model = SentenceTransformer(model_path, revision=revision)
    model.max_seq_length = 512
    start = perf_counter()
    corpus = model.encode([c["text"] for c in chunks], batch_size=128, convert_to_numpy=True)
    asked = model.encode([q["question"] for q in queries], batch_size=256, convert_to_numpy=True)
    seconds = perf_counter() - start
    ids = [c["id"] for c in chunks]
    result = {"split": split, "chunks": len(chunks), "encode_seconds": seconds, "dims": {}}
    for dim in DIMS:
        docs = _unit(corpus[:, :dim])
        top = np.argsort(-(_unit(asked[:, :dim]) @ docs.T), axis=1, kind="stable")[:, :20]
        result["dims"][str(dim)] = [
            {"id": q["id"], **metrics([ids[i] for i in row], q["gold"], q["doc"])}
            for q, row in zip(queries, top, strict=True)
        ]
    return result


def _unit(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-12)


def paired(base: list[dict], tuned: list[dict], key: str = f"recall@{GATE_K}", keep=None) -> dict:
    """Paired difference (tuned - base) of one metric, with a 95% bootstrap interval."""
    by_id = {r["id"]: r for r in base}
    rows = [r for r in tuned if keep is None or keep(r["id"])]
    diffs = np.array([r[key] - by_id[r["id"]][key] for r in rows], dtype=float)
    return {
        "n": len(rows),
        "base": float(np.mean([by_id[r["id"]][key] for r in rows])),
        "tuned": float(np.mean([r[key] for r in rows])),
        "delta": float(diffs.mean()),
        "ci": bootstrap(diffs, 10000, 0, 0.95),
    }


def summary(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "id"}
