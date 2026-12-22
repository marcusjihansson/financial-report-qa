"""Read aggregate artifacts only. Keep each population and metric separate."""

import json
from importlib.resources import files
from pathlib import Path

from ..evaluation import evaluate


def reports(runtime, root=Path("results")):
    cards = []

    def load(name):
        return json.loads((root / name).read_text())

    def add(title, revision, metric, values, n, embedding=None, calibration=None):
        if any(v is not None and not isinstance(v, (float, int)) for v in values.values()):
            raise TypeError("Expected numeric measurements")
        cards.append(
            {
                "title": title,
                "revision": revision,
                "metric": metric,
                "values": values,
                "n": n,
                "embedding": embedding,
                "calibration": calibration,
            }
        )

    def accuracy(title, revision, results, *metadata):
        add(
            title,
            revision,
            "Accuracy",
            {k: v["accuracy"] for k, v in results.items()},
            next(iter(results.values()))["total"],
            *metadata,
        )

    def historical():
        raw = files("learned_retrieval_policy").joinpath("historical-v6.json")
        accuracy("Historical", "v6", evaluate(json.loads(raw.read_text())))

    def synthetic():
        run = json.loads(runtime.checkpoint.with_name("report.json").read_text())
        if run["dataset"] != "synthetic-v1":
            raise ValueError("Unexpected dataset")
        accuracy("Synthetic", run["dataset"], run["results"])

    def fixed():
        r = runtime.validation_report
        accuracy("Fixed passages", r["benchmark"], r["results"], r["embedding_model"], "per row")

    def retrieval():
        r = runtime.validation_report
        live = r["live_retrieval"]
        add(
            "Live retrieval",
            r["benchmark"],
            "Retrieval metrics",
            {
                "Support recall@10": live["support_recall_at_10"],
                "Mean overlap@3": live["mean_overlap_at_3"],
            },
            live["queries"],
            r["embedding_model"],
        )

    def answers(folder, title, calibration=None):
        data = load(folder)["summary"]
        add(
            f"End-to-end · {title}",
            "hotpot-v2 · test",
            "F1",
            {k: v["f1"] for k, v in data.items()},
            next(iter(data.values()))["n"],
            "BAAI/bge-small-en-v1.5",
            calibration,
        )

    def oracle():
        r = load("phase8/report.json")
        dev = r["dev"]
        gap = next(v["gap_vs_stop"] for v in dev["sensitivity"] if v["lambda"] == 0)
        add(
            "Oracle headroom",
            r["version"] + " · dev",
            "F1 gain",
            {"Hindsight vs stop · complete cases": gap},
            dev["complete"],
            r["embedding"],
        )

    def finance():
        r = load("finance/test-report.json")
        add(
            "End-to-end · Finance",
            tatqa,
            "F1",
            {k: v["f1"] for k, v in r["arms"].items()},
            r["questions"],
            "BGE-small · base / tuned / own context",
        )

    def native():
        r = load("phaseN/test.json")
        test = r["test"]
        add(
            "Native retrieval",
            tatqa,
            "Recall@5",
            {k: test[k]["recall@5"] for k in ("reference", "rescored")},
            test["questions"],
            "BGE-small · tuned seed 0",
        )
        add(
            "Native benchmark",
            r["protocol"],
            "Median speedup vs NumPy",
            {k: v["speedup_100k"] for k, v in r["timing_sessions"].items()},
            "100,000 synthetic vectors",
            r["candidate"],
        )

    tatqa = "TAT-QA · 870accc4 · test"
    for label, build in (
        ("Historical", historical),
        ("Synthetic", synthetic),
        ("Fixed passages", fixed),
        ("Live retrieval", retrieval),
        (
            "Policy replay",
            lambda: answers("phase7b/test-top_k/report.json", "Policy replay", "Platt"),
        ),
        ("GEPA", lambda: answers("phase10/test-comparison.json", "GEPA · three draws")),
        ("Oracle headroom", oracle),
        ("Finance", finance),
        ("Native benchmark", native),
    ):
        try:
            build()
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
            cards.append({"title": label, "unavailable": True})
    return cards
