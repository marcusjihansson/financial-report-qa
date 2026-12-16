import json

from .datasets import PROTOCOL
from .metrics import summarize


def compare(rows):
    groups = {
        policy: {r["id"]: r for r in rows if r["policy_id"] == policy}
        for policy in PROTOCOL["policies"]
    }
    baseline = groups[PROTOCOL["reference"]]
    if (
        not baseline
        or any(g.keys() != baseline.keys() for g in groups.values())
        or any(r["family"] != baseline[k]["family"] for g in groups.values() for k, r in g.items())
        or len(rows) != len(groups) * len(baseline)
    ):
        raise ValueError("Incomplete or duplicate policy pairs")
    summary = {p: summarize(list(g.values())) for p, g in groups.items()}
    paired = {}
    for family in sorted({r["family"] for r in rows}):
        keys = [key for key, r in baseline.items() if r["family"] == family]
        paired[family] = {
            policy: {
                "n": len(keys),
                **{
                    metric: sum(
                        group[k]["metrics"][metric] - baseline[k]["metrics"][metric] for k in keys
                    )
                    / len(keys)
                    for metric in (
                        "em",
                        "f1",
                        "answered",
                        "support_recall",
                        "searches",
                        "latency_ms",
                    )
                },
            }
            for policy, group in groups.items()
        }
    return {"summary": summary, "paired_delta_vs_always_stop": paired}


def write_report(output, rows, manifest):
    result = compare(rows)
    cost_reference = result["summary"][PROTOCOL["cost_reference"]]["searches"]
    for data in result["summary"].values():
        data["estimated_token_cost_usd"] = (
            data["known_tokens"] * manifest["usd_per_million_tokens"] / 1e6
            if not data["unknown_usage"]
            else None
        )
        data["f1_delta"] = data["f1"] - result["summary"][PROTOCOL["reference"]]["f1"]
        data["search_ratio"] = data["searches"] / cost_reference if cost_reference else None
        data["meets_numeric_targets"] = (
            data["f1_delta"] >= PROTOCOL["minimum_paired_f1_delta"]
            and data["search_ratio"] is not None
            and data["search_ratio"] <= PROTOCOL["maximum_relative_mean_search_calls"]
        )
    result["held_out_real_run"] = not manifest["simulated"] and manifest["split"] == "test"
    result["laya"] = {
        "compatible": 0,
        "questions": len(rows) // len(PROTOCOL["policies"]),
        "status": "incompatible",
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = [
        f"# {manifest['dataset']} / {manifest['split']} · {manifest['cache']} · {manifest['generator']}",
        "",
        "Diagnostic only. F1 includes abstentions. Support recall uses final rank one.",
        "",
        "| Policy | EM | F1 | Answered | Support | Searches | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, data in result["summary"].items():
        lines.append(
            f"| {policy} | {data['em']:.1%} | {data['f1']:.1%} | {data['answered']:.1%} | "
            f"{data['support_recall']:.1%} | {data['searches']:.2f} | {data['p50_ms']:.1f} | {data['p95_ms']:.1f} |"
        )
    lines += [
        "",
        "| Policy | Pool recall | Cited support | Tokens (known) | Unknown usage | Est. USD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy, data in result["summary"].items():
        precision = data["citation_support"]
        cited = f"{precision:.1%}" if precision is not None else "—"
        cost = data["estimated_token_cost_usd"]
        estimate = f"{cost:.6f}" if cost is not None else "—"
        lines.append(
            f"| {policy} | {data['pool_recall']:.1%} | {cited} | {data['known_tokens']} | {data['unknown_usage']} | {estimate} |"
        )
    lines += [
        "",
        f"Cost: {manifest['cost_basis']} at ${manifest['usd_per_million_tokens']}/M tokens.",
        "",
        "Laya: incompatible (0% coverage).",
        "",
        "## Paired F1 differences vs always-stop",
    ]
    for family, policies in result["paired_delta_vs_always_stop"].items():
        lines.append(
            f"- {family}: " + ", ".join(f"{p} {d['f1']:+.3f}" for p, d in policies.items())
        )
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text)
    return text
