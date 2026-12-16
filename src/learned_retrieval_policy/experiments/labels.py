"""First-action hindsight labels and paired utility gaps. Never consume test rows."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from .counterfactuals import ACTIONS, VERSION
from .report import bootstrap

GRID = (0, 0.01, 0.02, 0.05, 0.1)
FEATURES = {"raw", "platt", "similarity", "redundancy", "round", "remaining"}


def label(row, penalty):
    utilities = {
        a: outcome["f1"] - penalty * (outcome["searches"] - 1)
        for a in ACTIONS
        if (outcome := row["outcomes"][a]) is not None
    }
    best = max(utilities.values())
    winners = [a for a, u in utilities.items() if best - u < 1e-12]
    return {
        "id": row["id"],
        "split": row["split"],
        "features": row["features"],
        "action": winners[0],
        "winners": winners,
        "utility": utilities,
        "regret": {a: best - u for a, u in utilities.items()},
    }


def sensitivity(rows):
    grid = []
    for penalty in GRID:
        labels = [label(r, penalty) for r in rows]
        chosen = [r["outcomes"][l["action"]] for r, l in zip(rows, labels, strict=True)]
        grid.append(
            {
                "lambda": penalty,
                "f1": float(np.mean([m["f1"] for m in chosen])),
                "searches": float(np.mean([m["searches"] for m in chosen])),
                "gap_vs_stop": float(np.mean([l["regret"]["stop"] for l in labels])),
                "ties": sum(len(l["winners"]) > 1 for l in labels),
                "actions": dict(Counter(l["action"] for l in labels)),
            }
        )
    return grid


def select(dev):
    if not dev or any(r["split"] != "dev" for r in dev):
        raise ValueError("Select lambda on complete development states only")
    grid = sensitivity(dev)
    return max(g["lambda"] for g in grid if g["f1"] >= grid[0]["f1"] - 0.002)


def summarize(rows, labels):
    table = {}
    for policy in ("always-stop", "fixed-depth", "heuristic", "rerank", "oracle"):
        gaps, scores, outcomes = [], [], []
        for row, target in zip(rows, labels, strict=True):
            action = {
                "always-stop": "stop",
                "fixed-depth": "retrieve",
                "heuristic": row["heuristic"],
                "rerank": "rerank",
                "oracle": target["action"],
            }[policy]
            gaps.append(target["regret"][action])
            scores.append(target["utility"][action])
            outcomes.append(row["outcomes"][action])
        table[policy] = {
            "utility": float(np.mean(scores)),
            "oracle_gap": float(np.mean(gaps)),
            "gap_ci": bootstrap(np.asarray(gaps), 10000, 0, 0.95),
            **{
                k: float(np.mean([m[k] for m in outcomes]))
                for k in ("f1", "searches", "support_recall")
            },
        }
    return table


def audit(rows, split, seen):
    complete = []
    for row in rows:
        if row["split"] != split or split not in ("train", "dev") or row["id"] in seen:
            raise ValueError("Split leakage or duplicate question")
        seen.add(row["id"])
        if "excluded" in row:
            continue
        if set(row["features"]) != FEATURES:
            raise ValueError("Unexpected pre-decision feature schema")
        if all(row["outcomes"][a] is not None for a in ACTIONS):
            complete.append(row)
    if not complete:
        raise ValueError("No complete states")
    return complete


def build(directory):
    report = json.loads((directory / "manifest.json").read_text())
    seen = set()
    for split in ("dev", "train"):
        rows = [
            json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()
        ]
        complete = audit(rows, split, seen)
        if len(rows) != report[split]["questions"]:
            raise ValueError("Partial collection")
        if split == "dev":
            report["lambda"] = select(complete)
        labels = [label(r, report["lambda"]) for r in complete]
        payload = "".join(json.dumps(l, allow_nan=False) + "\n" for l in labels).encode()
        (directory / f"labels-{split}.jsonl").write_bytes(payload)
        examples = {}
        for r, target in zip(complete, labels, strict=True):
            examples.setdefault(
                target["action"],
                {
                    "id": r["id"],
                    "before": r["before"][:3],
                    "utility": target["utility"],
                    "branches": {
                        a: {k: t[k] for k in ("after", "reason", "forced")}
                        for a, t in r["traces"].items()
                    },
                },
            )
        report[split].update(
            {
                "complete": len(complete),
                "labels_sha256": sha256(payload).hexdigest(),
                "excluded": dict(Counter(r["excluded"] for r in rows if "excluded" in r)),
                "missing": dict(
                    Counter(f"{a}:{v}" for r in rows for a, v in r.get("missing", {}).items())
                ),
                "sensitivity": sensitivity(complete),
                "distribution": dict(Counter(l["action"] for l in labels)),
                "ties": sum(len(l["winners"]) > 1 for l in labels),
                "table": summarize(complete, labels),
                "examples": examples,
            }
        )
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(build(Path("runs") / VERSION), indent=2))
