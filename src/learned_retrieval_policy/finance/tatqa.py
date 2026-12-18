"""TAT-QA as an open-corpus retrieval benchmark (Phase 12a).

TAT-QA (CC BY 4.0, Zhu et al., ACL 2021) pairs each question with one context: a table from a
financial report and the paragraphs around it. Searching within that context is trivial (about
six chunks), so every context of every split is pooled into one corpus and each question must
find its own evidence among all of them. Gold chunks come from the annotations: the table when
the answer is drawn from it, plus the paragraphs listed in `rel_paragraphs`.

The data is downloaded at a pinned commit and checked by SHA-256; nothing is committed.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
SOURCE = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{COMMIT}/dataset_raw"
FILES = {
    "train": (
        "tatqa_dataset_train.json",
        "2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69",
    ),
    "dev": (
        "tatqa_dataset_dev.json",
        "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5",
    ),
    "test": (
        "tatqa_dataset_test_gold.json",
        "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597",
    ),
}


def download(directory: Path) -> dict[str, Path]:
    """Fetch the three annotated splits once; refuse any file with an unexpected hash."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, (name, digest) in FILES.items():
        path = directory / name
        if not path.is_file():
            with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected TAT-QA file: {name}")
            path.write_bytes(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected TAT-QA file on disk: {path}")
        paths[split] = path
    return paths


def table_text(rows: list[list[str]]) -> str:
    """One line per row, cells separated by ' | ', empty cells dropped at the ends."""
    lines = []
    for row in rows:
        cells = [" ".join(c.split()) for c in row]
        while cells and not cells[-1]:
            cells.pop()
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def parse(split: str, contexts: list[dict]) -> tuple[list[dict], list[dict]]:
    """Chunks and questions (with gold chunk ids) of one split's contexts."""
    chunks, questions = [], []
    for context in contexts:
        doc = context["table"]["uid"]
        chunks.append(
            {
                "id": f"{doc}:table",
                "doc": doc,
                "split": split,
                "kind": "table",
                "text": table_text(context["table"]["table"]),
            }
        )
        for paragraph in context["paragraphs"]:
            chunks.append(
                {
                    "id": f"{doc}:p{paragraph['order']}",
                    "doc": doc,
                    "split": split,
                    "kind": "paragraph",
                    "text": " ".join(paragraph["text"].split()),
                }
            )
        known = {c["id"] for c in chunks if c["doc"] == doc}
        for q in context["questions"]:
            gold = {f"{doc}:p{int(p)}" for p in q.get("rel_paragraphs") or []}
            if q["answer_from"] in ("table", "table-text"):
                gold.add(f"{doc}:table")
            questions.append(
                {
                    "id": q["uid"],
                    "question": " ".join(q["question"].split()),
                    "doc": doc,
                    "gold": sorted(gold & known),
                    "answer": q["answer"],
                    "answer_type": q["answer_type"],
                    "answer_from": q["answer_from"],
                    "scale": q["scale"],
                    "derivation": q["derivation"],
                }
            )
    return chunks, questions


def load(directory: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """Pooled chunks of all splits, and the questions of each split with their gold chunks."""
    chunks, questions = [], {}
    for split, path in download(directory).items():
        split_chunks, questions[split] = parse(split, json.loads(path.read_text()))
        chunks += split_chunks
    ids = [c["id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk ids")
    return chunks, questions


def corpus_sha256(chunks: list[dict]) -> str:
    return hashlib.sha256(json.dumps([[c["id"], c["text"]] for c in chunks]).encode()).hexdigest()
