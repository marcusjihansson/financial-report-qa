import json
from math import comb
from pathlib import Path

import numpy as np

from .metrics import summarize

PAIRED = ("em", "f1", "answered", "support_recall", "searches", "latency_ms")


def _groups(rows, protocol):
    groups = {
        policy: {r["id"]: r for r in rows if r["policy_id"] == policy}
        for policy in protocol["policies"]
    }
    baseline = groups[protocol["reference"]]
    if (
        not baseline
        or any(g.keys() != baseline.keys() for g in groups.values())
        or any(r["family"] != baseline[k]["family"] for g in groups.values() for k, r in g.items())
        or len(rows) != len(groups) * len(baseline)
    ):
        raise ValueError("Incomplete or duplicate policy pairs")
    return groups, baseline


def mcnemar(a: list[int], b: list[int]) -> float:
    """Exact two-sided McNemar p-value on discordant pairs."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    if not n:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _mcnemar_or_none(a, b) -> float | None:
    """McNemar needs 0/1 outcomes; draw-averaged EM is not, so it gets no p-value."""
    if all(float(x).is_integer() for x in (*a, *b)):
        return mcnemar([int(x) for x in a], [int(x) for x in b])
    return None


def bootstrap(diffs: np.ndarray, resamples: int, seed: int, interval: float) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), (resamples, len(diffs)))].mean(axis=1)
    tail = (1 - interval) / 2 * 100
    return [float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))]


def compare(rows, protocol):
    groups, baseline = _groups(rows, protocol)
    keys = sorted(baseline)
    stats = protocol.get("statistics", {})
    summary = {p: summarize([g[k] for k in keys]) for p, g in groups.items()}
    tests = {}
    for policy, group in groups.items():
        f1 = np.array([group[k]["metrics"]["f1"] - baseline[k]["metrics"]["f1"] for k in keys])
        tests[policy] = {
            "f1_delta": float(f1.mean()),
            "f1_delta_ci": bootstrap(
                f1,
                stats.get("bootstrap_resamples", 10000),
                stats.get("bootstrap_seed", 0),
                stats.get("interval", 0.95),
            ),
            "em_mcnemar_p": _mcnemar_or_none(
                [group[k]["metrics"]["em"] for k in keys],
                [baseline[k]["metrics"]["em"] for k in keys],
            ),
        }
    paired = {}
    for family in sorted({r["family"] for r in rows}):
        fkeys = [k for k in keys if baseline[k]["family"] == family]
        paired[family] = {
            policy: {
                "n": len(fkeys),
                **{
                    m: sum(group[k]["metrics"][m] - baseline[k]["metrics"][m] for k in fkeys)
                    / len(fkeys)
                    for m in PAIRED
                },
            }
            for policy, group in groups.items()
        }
    return {"summary": summary, "tests_vs_reference": tests, "paired_delta_by_family": paired}


def _pct(value):
    return f"{value:.1%}" if value is not None else "—"


def write_report(output, rows, manifest):
    protocol = manifest["protocol"]
    result = compare(rows, protocol)
    reference = result["summary"][protocol["reference"]]
    cost_reference = result["summary"][protocol["cost_reference"]]["searches"]
    for policy, data in result["summary"].items():
        reported = data["reported_cost_usd"] if not data["unknown_cost"] else None
        tokens = (
            data["known_tokens"] * manifest["usd_per_million_tokens"] / 1e6
            if not data["unknown_usage"]
            else None
        )
        data["estimated_cost_usd"] = reported if reported else tokens
        data["f1_delta"] = data["f1"] - reference["f1"]
        data["search_ratio"] = data["searches"] / cost_reference if cost_reference else None
        data["meets_numeric_targets"] = (
            data["f1_delta"] >= protocol["minimum_paired_f1_delta"]
            and data["search_ratio"] is not None
            and data["search_ratio"] <= protocol["maximum_relative_mean_search_calls"]
        )
        data.update(result["tests_vs_reference"][policy])
    result["held_out_real_run"] = (
        not manifest["simulated"]
        and manifest["split"] == "test"
        and manifest["context"] == protocol["context"]
    )
    result["laya"] = {
        "compatible": 0,
        "questions": len(rows) // len(protocol["policies"]),
        "status": "incompatible",
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    n = reference["n"]
    lines = [
        (
            f"# {manifest['dataset']} / {manifest['split']} · context {manifest['context']} · "
            f"{manifest['cache']} · {manifest['generator']}"
        ),
        "",
        f"{n} questions per policy. "
        + (
            "Held-out run under the frozen protocol."
            if result["held_out_real_run"]
            else "Diagnostic run; cannot qualify a policy."
        ),
        (
            "F1 and EM score the short answer, with zero for abstentions. Support recall counts "
            "supporting titles inside the generator context."
        ),
        "",
        "| Policy | EM | F1 | ΔF1 vs ref [95% CI] | EM McNemar p | Answered | Support | Searches |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, d in result["summary"].items():
        low, high = d["f1_delta_ci"]
        lines.append(
            f"| {policy} | {d['em']:.1%} | {d['f1']:.1%} | {d['f1_delta']:+.3f} "
            f"[{low:+.3f}, {high:+.3f}] | {d['em_mcnemar_p']:.3f} | {d['answered']:.1%} | "
            f"{d['support_recall']:.1%} | {d['searches']:.2f} |"
        )
    lines += [
        "",
        "| Policy | Pool recall | Cited support | p50 ms | p95 ms | Tokens | Est. USD | Targets |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for policy, d in result["summary"].items():
        cost = d["estimated_cost_usd"]
        lines.append(
            f"| {policy} | {d['pool_recall']:.1%} | {_pct(d['citation_support'])} | "
            f"{d['p50_ms']:.0f} | {d['p95_ms']:.0f} | {d['known_tokens']} | "
            f"{f'{cost:.4f}' if cost is not None else '—'} | "
            f"{'met' if d['meets_numeric_targets'] else 'not met'} |"
        )
    lines += [
        "",
        (
            f"Cost: {manifest['cost_basis']}. Latency: {manifest['cache']} pass, with cached "
            "provider time replaced by the original call time."
        ),
        "",
        "## Termination reasons",
    ]
    for policy, d in result["summary"].items():
        forced = ", ".join(f"{k} {v}" for k, v in d["forced_stops"].items()) or "none"
        lines.append(
            f"- {policy}: "
            + ", ".join(f"{k} {v}" for k, v in d["termination"].items())
            + f" (forced stops: {forced})"
        )
    lines += ["", "Laya: incompatible (0% coverage).", "", "## Paired F1 differences by family"]
    for family, policies in result["paired_delta_by_family"].items():
        lines.append(
            f"- {family}: " + ", ".join(f"{p} {d['f1']:+.3f}" for p, d in policies.items())
        )
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text)
    return text


def _load_arm(directories):
    """One or more replay runs of one instruction set; each is an independent draw."""
    if isinstance(directories, Path):
        directories = [directories]
    manifests, draws = [], []
    for directory in directories:
        manifests.append(json.loads((directory / "manifest.json").read_text()))
        rows = [json.loads(line) for line in (directory / "traces.jsonl").read_text().splitlines()]
        draws.append({r["id"]: r for r in rows if r["policy_id"] == "always-stop"})
    if len({m.get("draw", 0) for m in manifests}) != len(manifests):
        raise ValueError("Each run of an arm must be a distinct draw")
    if len({json.dumps(m.get("instructions"), sort_keys=True) for m in manifests}) != 1:
        raise ValueError("Runs of one arm use different instructions")
    if any(d.keys() != draws[0].keys() for d in draws):
        raise ValueError("Draws cover different questions")
    return manifests, draws


def _average(draws, label):
    """Average each question's metrics over draws: one row per question."""
    if len(draws) == 1:
        return [{**row, "policy_id": label} for row in draws[0].values()]
    rows = []
    for key, first in draws[0].items():
        metrics = {
            m: sum(d[key]["metrics"][m] for d in draws) / len(draws)
            for m in first["metrics"]
            if all(d[key]["metrics"][m] is not None for d in draws)
        }
        for m in first["metrics"]:
            metrics.setdefault(m, None)
        termination = [d[key]["termination_reason"] for d in draws]
        rows.append(
            {
                **first,
                "policy_id": label,
                "metrics": metrics,
                "termination_reason": termination[0] if len(set(termination)) == 1 else "mixed",
                "forced_stop": None,
            }
        )
    return rows


def _instability(draws):
    """Share of questions whose F1 differs between draws of the same instructions."""
    if len(draws) < 2:
        return None
    return sum(len({d[k]["metrics"]["f1"] for d in draws}) > 1 for k in draws[0]) / len(draws[0])


def compare_runs(baseline_dirs, candidate_dirs, output=None):
    """Pair instruction sets by question, averaging each question over independent draws."""
    base, base_draws = _load_arm(baseline_dirs)
    cand, cand_draws = _load_arm(candidate_dirs)
    fields = (
        "dataset",
        "split",
        "context",
        "generator",
        "corpus_embeddings_sha256",
        "cases_sha256",
    )
    reference = base[0]
    for m in base + cand:
        if (
            any(m[f] != reference[f] for f in fields)
            or m["protocol"]["version"] != reference["protocol"]["version"]
        ):
            raise ValueError("Runs differ in more than their instructions and draw")
    if base[0].get("instructions") == cand[0].get("instructions"):
        raise ValueError("Runs use the same instructions")
    protocol = reference["protocol"]
    required = protocol.get("draws", 1)
    if "candidate_instructions_sha256" in protocol and (
        base[0].get("instructions") is not None
        or (cand[0].get("instructions") or {}).get("sha256")
        != protocol["candidate_instructions_sha256"]
    ):
        raise ValueError("Arms do not match the protocol's baseline and fixed candidate")
    spec = {"policies": ["baseline", "optimized"], "reference": "baseline"}
    if "statistics" in protocol:
        spec["statistics"] = protocol["statistics"]
    rows_a, rows_b = _average(base_draws, "baseline"), _average(cand_draws, "optimized")
    result = compare(rows_a + rows_b, spec)
    a, b = result["summary"]["baseline"], result["summary"]["optimized"]
    test = result["tests_vs_reference"]["optimized"]
    stats = protocol.get("statistics", {})
    em = np.array(
        [y["metrics"]["em"] - x["metrics"]["em"] for x, y in zip(rows_a, rows_b, strict=True)]
    )
    if test["em_mcnemar_p"] is None:
        test.pop("em_mcnemar_p")  # undefined for per-question averages; use the EM bootstrap
    test["em_delta"] = float(em.mean())
    test["em_delta_ci"] = bootstrap(
        em,
        stats.get("bootstrap_resamples", 10000),
        stats.get("bootstrap_seed", 0),
        stats.get("interval", 0.95),
    )
    support_drop = (a["citation_support"] or 0) - (b["citation_support"] or 0)
    complete = len(base_draws) == len(cand_draws) == required
    result.update(
        split=reference["split"],
        protocol=protocol["version"],
        draws={"baseline": len(base_draws), "optimized": len(cand_draws), "required": required},
        instability={"baseline": _instability(base_draws), "optimized": _instability(cand_draws)},
        instructions={
            "baseline": base[0].get("instructions"),
            "optimized": cand[0].get("instructions"),
        },
        support_drop=support_drop,
        passes_gate=bool(protocol.get("gate"))
        and complete
        and test["f1_delta_ci"][0] > 0
        and support_drop <= 0.02,
        decides=reference["split"] == "test" and complete,
    )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    low, high = test["f1_delta_ci"]
    elow, ehigh = test["em_delta_ci"]
    unstable = result["instability"]
    return (
        "\n".join(
            [
                (
                    f"# Instructions: baseline vs optimized · {reference['dataset']} / "
                    f"{reference['split']} · n={a['n']} · draws {len(base_draws)}+{len(cand_draws)}"
                ),
                "",
                "| Set | EM | F1 | Answered | Cited support | Tokens | USD |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *(
                    f"| {k} | {d['em']:.1%} | {d['f1']:.1%} | {d['answered']:.1%} | "
                    f"{_pct(d['citation_support'])} | {d['known_tokens']:.0f} | "
                    f"{d['reported_cost_usd']:.4f} |"
                    for k, d in (("baseline", a), ("optimized", b))
                ),
                "",
                (
                    f"ΔF1 {test['f1_delta']:+.3f} [{low:+.3f}, {high:+.3f}], "
                    f"ΔEM {test['em_delta']:+.3f} [{elow:+.3f}, {ehigh:+.3f}], "
                    f"cited-support change {-support_drop:+.3f}."
                ),
                (
                    "Questions whose F1 differs across draws: "
                    + ", ".join(f"{k} {v:.1%}" for k, v in unstable.items() if v is not None)
                    if any(v is not None for v in unstable.values())
                    else "Single draw per arm."
                ),
                f"Gate: {'passed' if result['passes_gate'] else 'not passed'}"
                + ("" if result["decides"] else " — diagnostic, cannot promote."),
            ]
        )
        + "\n"
    )
