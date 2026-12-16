"""Local fixture and deterministic HotpotQA distractor development subset."""

import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path

PROTOCOL = json.loads(files(__package__).joinpath("protocol.json").read_text())


def fixture():
    docs, cases = {}, []
    for i, (name, city, hour) in enumerate(
        (
            ("Cedar", "Oslo", "nine"),
            ("Birch", "Riga", "ten"),
            ("River", "Lima", "eleven"),
            ("Harbor", "Rome", "eight"),
            ("Granite", "Paris", "nine"),
            ("Maple", "York", "ten"),
            ("Azure", "Bern", "eight"),
            ("Coral", "Perth", "eleven"),
        )
    ):
        place = f"{name} Museum"
        question = f"Where is {place} located and when does it open?"
        key = f"museum-{i}"
        docs[key] = (place, f"{place} is in {city}. It opens at {hour}.")
        docs[f"notice-{i}"] = (question if i % 2 else "Notice", f"{place} sells tickets online.")
        cases.append(
            {
                "id": key,
                "question": question,
                "answer": f"{city} {hour}",
                "support": [key],
                "family": "notice" if i % 2 else "direct",
                "split": "fixture",
                "fact_a": f"{place} is in",
                "fact_b": f"{place} opens at",
            }
        )
    return docs, cases


class FixtureProvider:
    """Extract from the provided passage only. No access to the answer key."""

    model = "museum-extractor-v1"
    simulated = True

    def predict(self, program, **inputs):
        place = inputs["question"].split("Where is ")[1].split(" located")[0]
        if program == "ReformulateQuery":
            result = {"query": f"{place} is in city opens at"}
        elif program == "GroundedAnswer":
            match = re.fullmatch(
                r"\[1\] " + re.escape(place) + r" is in (\w+)\. It opens at (\w+)\.",
                inputs["passages"][0],
            )
            result = {
                "claims": [
                    {"text": v, "quote": v, "passage": 1} for v in (match.groups() if match else [])
                ]
            }
        elif program == "VerifyEvidence":
            a, b = inputs["claims"]
            result = {"supported_a": a.text == a.quote, "supported_b": b.text == b.quote}
        else:
            raise ValueError(program)
        return result, dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 0)


def prepare_hotpot(path: Path):
    """Materialize CC BY-SA 4.0 data outside the package. No remote dataset code."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    source = hf_hub_download(
        "hotpotqa/hotpot_qa",
        "distractor/validation-00000-of-00001.parquet",
        revision=PROTOCOL["hotpot_revision"],
        repo_type="dataset",
    )
    with open(source, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PROTOCOL["hotpot_parquet_sha256"]:
            raise ValueError("Unexpected HotpotQA revision")
    cases, docs, seen = [], {}, set()
    counts = {"bridge": 0, "comparison": 0}
    for row in pq.read_table(source).slice(0, 200).to_pylist():
        family = row["type"]
        titles = row["context"]["title"]
        supporting = sorted(set(row["supporting_facts"]["title"]))
        if counts[family] >= 8 or seen.intersection(titles) or len(supporting) != 2:
            continue
        if not set(supporting).issubset(titles) or len(set(titles)) != 10:
            continue
        split = "dev" if counts[family] < 4 else "test"
        counts[family] += 1
        seen.update(titles)
        for title, sentences in zip(titles, row["context"]["sentences"], strict=True):
            docs[title] = (title, " ".join(s.strip() for s in sentences))
        cases.append(
            {
                "id": row["id"],
                "family": family,
                "split": split,
                "support": supporting,
                "question": row["question"],
                "answer": row["answer"],
            }
        )
    if len(cases) != 16:
        raise ValueError("Incomplete subset")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "source": "Yang et al. (2018), https://hotpotqa.github.io/",
            "license": "https://creativecommons.org/licenses/by-sa/4.0/",
            "changes": "16 distractor dev questions; sentences joined; local dev/test split",
            "revision": PROTOCOL["hotpot_revision"],
            "docs": docs,
            "cases": cases,
        },
        ensure_ascii=False,
    ).encode()
    if hashlib.sha256(payload).hexdigest() != PROTOCOL["subset_sha256"]:
        raise ValueError("Subset selection drift")
    with path.open("xb") as stream:
        stream.write(payload)
