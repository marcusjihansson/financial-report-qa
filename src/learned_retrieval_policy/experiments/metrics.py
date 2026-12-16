import re
import string
from collections import Counter

import numpy as np


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(prediction, gold):
    pred, target = normalize(prediction), normalize(gold)
    exact = int(pred == target and bool(target))
    if not exact and any(t in (["yes"], ["no"], ["noanswer"]) for t in (pred, target)):
        return 0, 0.0
    overlap = sum((Counter(pred) & Counter(target)).values())
    return exact, 2 * overlap / max(1, len(pred) + len(target))


def measure(case, result, external):
    support = set(case["support"])
    steps = result["steps"]
    pool = (
        steps[-1]["after"]
        if steps
        else [x["id"] for x in result["initial_search"].get("ranks", [])][:10]
    )
    hits = [external[i] for i in pool]
    citations = result["citations"]
    prediction = re.sub(r"\s*\[\d+\]", "", result["answer"] or "")
    em, f1 = score(prediction, case["answer"])
    calls = result["usage"]["calls"]
    # Replace cache-hit time with the original provider time: an uncached-equivalent estimate.
    latency = result["duration_ms"] + sum(
        (c.get("original_ms") or 0) - c["duration_ms"] for c in calls if c.get("cached")
    )
    costs = [c.get("cost") for c in calls if not c.get("failure")]
    return {
        "em": em,
        "f1": f1,
        "answered": int(result["status"] == "answered"),
        # Recall of supporting titles inside the generator's final context.
        "support_recall": len(support.intersection(hits[: result.get("context_size", 1)]))
        / len(support),
        "pool_recall": len(support.intersection(hits)) / len(support),
        "citations": len(citations),
        "support_citations": sum(external[c["document_id"]] in support for c in citations),
        "searches": result["usage"]["search_calls"],
        "latency_ms": latency,
        "tokens": result["usage"]["total_tokens"],
        "cost_usd": sum(costs) if None not in costs else None,
        "lm_calls": result["usage"]["lm_calls"],
    }


def summarize(rows):
    metrics = [r["metrics"] for r in rows]
    out = {
        k: sum(m[k] for m in metrics) / len(rows)
        for k in ("em", "f1", "answered", "support_recall", "pool_recall", "searches", "lm_calls")
    }
    count = sum(m["citations"] for m in metrics)
    latencies = [m["latency_ms"] for m in metrics]
    return {
        **out,
        "n": len(rows),
        "abstention": 1 - out["answered"],
        "citation_support": sum(m["support_citations"] for m in metrics) / count if count else None,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "known_tokens": sum(m["tokens"] or 0 for m in metrics),
        "unknown_usage": sum(m["tokens"] is None for m in metrics),
        "reported_cost_usd": sum(m["cost_usd"] or 0 for m in metrics),
        "unknown_cost": sum(m["cost_usd"] is None for m in metrics),
        "termination": dict(Counter(r["termination_reason"] for r in rows)),
        "forced_stops": dict(Counter(r.get("forced_stop") for r in rows if r.get("forced_stop"))),
        "recommendations": dict(
            Counter(s["recommended"] for r in rows for s in r["steps"] if s["recommended"])
        ),
        "executions": dict(
            Counter(s["executed"] for r in rows for s in r["steps"] if s["executed"])
        ),
    }
