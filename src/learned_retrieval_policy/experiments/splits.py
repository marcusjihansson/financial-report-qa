"""Question-level partitions for first-decision counterfactuals."""

import hashlib
import json
from pathlib import Path

from .datasets import SUBSETS

TRAIN_SHA = "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"


def canonical(text):
    return " ".join(text.casefold().split())


def partitions(train: Path, validation: Path):
    import pyarrow.parquet as pq

    with train.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("Expected pinned HotpotQA distractor train shard 0")
    data = validation.read_bytes()
    if hashlib.sha256(data).hexdigest() != SUBSETS["v2"]["sha256"]:
        raise ValueError("Expected pinned hotpot-v2")
    held = json.loads(data)
    ids = {c["id"] for c in held["cases"]}
    questions = {canonical(c["question"]) for c in held["cases"]}
    titles = set(map(canonical, held["docs"]))
    remaining = {"bridge": 300, "comparison": 300}
    cases, docs = [], {}
    for batch in pq.ParquetFile(train).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            if not any(remaining.values()):
                return {
                    "train": (docs, cases),
                    "dev": (held["docs"], [c for c in held["cases"] if c["split"] == "dev"]),
                }
            family = row["type"]
            names = row["context"]["title"]
            keys = set(map(canonical, names))
            support = sorted(set(row["supporting_facts"]["title"]))
            query = canonical(row["question"])
            if (
                not remaining[family]
                or row["id"] in ids
                or query in questions
                or len(keys) != 10
                or titles.intersection(keys)
                or len(support) != 2
                or not set(support).issubset(names)
            ):
                continue
            remaining[family] -= 1
            ids.add(row["id"])
            questions.add(query)
            titles.update(keys)
            for name, sentences in zip(names, row["context"]["sentences"], strict=True):
                docs[name] = (name, " ".join(s.strip() for s in sentences))
            cases.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "family": family,
                    "support": support,
                    "answer": row["answer"],
                    "split": "train",
                }
            )
    raise ValueError(f"Incomplete training partition: {remaining}")
