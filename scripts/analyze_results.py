"""Cross-study analysis over committed `results/` JSON artifacts (stdlib only).

Computes four reproducible diagnostics from the checked-in aggregate reports:
1. Dev vs. test finance F1 gap via exact Kitagawa (coverage vs. quality) decomposition.
2. Search-only vs. encode+search latency via an Amdahl composition of separate medians.
3. Retrieval-to-answer error budget to the own-context ceiling and wrong-report rates.
4. Split-reuse and provenance ledger across Phases 7b through N.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TRACKED_REASONS = (
    "missing_support",
    "cell_mismatch",
    "unsupported_claim",
    "invalid_expression",
    "invalid_output",
)


def _load(results: Path, relative: str) -> dict[str, Any]:
    return json.loads((results / relative).read_text(encoding="utf-8"))


def kitagawa(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Decompose ΔF1 = Δ(answered × f1_when_answered) into coverage + quality effects."""
    p0, q0 = float(baseline["answered"]), float(baseline["f1_when_answered"])
    p1, q1 = float(candidate["answered"]), float(candidate["f1_when_answered"])
    dp, dq = p1 - p0, q1 - q0
    coverage = dp * (q0 + q1) / 2
    quality = dq * (p0 + p1) / 2
    delta = float(candidate["f1"]) - float(baseline["f1"])
    return {
        "baseline_f1": float(baseline["f1"]),
        "candidate_f1": float(candidate["f1"]),
        "delta_f1": delta,
        "delta_answered": dp,
        "delta_f1_when_answered": dq,
        "coverage_effect": coverage,
        "quality_effect": quality,
        "residual": delta - (coverage + quality),
        "delta_gold_retrieved": float(candidate["gold_retrieved"])
        - float(baseline["gold_retrieved"]),
        "delta_wrong_context": float(candidate["wrong_context_when_answered"])
        - float(baseline["wrong_context_when_answered"]),
    }


def reason_rates(arm: dict[str, Any]) -> dict[str, float]:
    """Abstention reason shares over all runs in an arm."""
    reasons = arm["reasons"]
    total = sum(reasons.values())
    return {name: reasons.get(name, 0) / total for name in TRACKED_REASONS}


def analyze_dev_vs_test(results: Path) -> dict[str, Any]:
    """Compare dev (hand, GEPA) and test finance runs to explain the effect-size gap."""
    dev_hand = _load(results, "finance/dev-hand.json")
    dev_gepa = _load(results, "finance/dev-gepa.json")
    test = _load(results, "finance/test-report.json")
    gate = _load(results, "finance/test-gate.json")
    selection = _load(results, "finance/selection.json")

    splits = []
    for label, report, ci in (
        ("dev-hand", dev_hand, selection["dev_tuned_minus_base_hand"]["ci"]),
        ("dev-gepa", dev_gepa, None),
        ("test-gepa", test, gate["gate"]["ci"]),
    ):
        base, tuned = report["arms"]["base"], report["arms"]["tuned"]
        splits.append(
            {
                "label": label,
                "questions": report["questions"],
                "draws": report["draws"],
                "runs_per_arm": report["questions"] * report["draws"],
                "ci": ci,
                **kitagawa(base, tuned),
                "base_reasons": reason_rates(base),
                "tuned_reasons": reason_rates(tuned),
            }
        )
    return {"splits": splits}


def analyze_amdahl_latency(results: Path) -> dict[str, Any]:
    """Compose separate CPU encoding and search medians across corpus scales."""
    baseline = _load(results, "phaseN/baseline.json")
    faiss_200 = _load(results, "phaseN/faiss-200.json")
    scale = _load(results, "phaseN/cascade-scale.json")

    encode_p50 = float(baseline["encoding"]["ms"]["p50"])
    encode_p95 = float(baseline["encoding"]["ms"]["p95"])

    rows = []
    for size, label, source, numpy_ms, vnni_ms in (
        (
            15910,
            "15,910 (real)",
            "phaseN/faiss-200.json",
            float(faiss_200["sizes"]["15910"]["timings"]["numpy"]["ms"]["p50"]),
            float(faiss_200["sizes"]["15910"]["timings"]["int8_128_25"]["ms"]["p50"]),
        ),
        (
            100000,
            "100,000 (synthetic)",
            "phaseN/faiss-200.json",
            float(faiss_200["sizes"]["100000"]["timings"]["numpy"]["ms"]["p50"]),
            float(faiss_200["sizes"]["100000"]["timings"]["int8_128_25"]["ms"]["p50"]),
        ),
        (
            1000000,
            "1,000,000 (synthetic)",
            "phaseN/cascade-scale.json",
            float(scale["1000000"]["methods"]["numpy"]["ms"]["p50"]),
            float(scale["1000000"]["methods"]["int8_128_25"]["ms"]["p50"]),
        ),
    ):
        total_numpy = encode_p50 + numpy_ms
        total_vnni = encode_p50 + vnni_ms
        rows.append(
            {
                "rows": size,
                "label": label,
                "source": source,
                "numpy_search_p50_ms": numpy_ms,
                "vnni_search_p50_ms": vnni_ms,
                "search_speedup": numpy_ms / vnni_ms,
                "numpy_encode_plus_search_ms": total_numpy,
                "vnni_encode_plus_search_ms": total_vnni,
                "encode_plus_search_speedup": total_numpy / total_vnni,
            }
        )

    qps = faiss_200["sizes"]["15910"]["throughput_qps"]
    return {
        "note": (
            "Amdahl composition of separate medians (encoding from phaseN/baseline.json, "
            "search from phaseN/faiss-200.json and phaseN/cascade-scale.json); "
            "excludes LLM generation."
        ),
        "encode_p50_ms": encode_p50,
        "encode_p95_ms": encode_p95,
        "scales": rows,
        "workers_4_qps_15910": {
            "numpy": float(qps["numpy"]["workers_4"]),
            "int8_128_25": float(qps["int8_128_25"]["workers_4"]),
        },
        "storage_per_1m_mb": {
            "fp32_matrix": 1536,
            "int8_128_prefix_and_scales": 132,
            "total_resident": 1668,
        },
    }


def analyze_trust_budget(results: Path) -> dict[str, Any]:
    """Quantify the gap to own-context ceiling and wrong-report citation rates."""
    test = _load(results, "finance/test-report.json")
    gate = _load(results, "finance/test-gate.json")
    dev_spec = _load(results, "phase12a/specificity.json")

    arms = {}
    for name in ("base", "tuned", "own"):
        arm = test["arms"][name]
        answered_runs = int(arm["reasons"]["stop"])
        wrong_runs = round(answered_runs * float(arm["wrong_context_when_answered"]))
        arms[name] = {
            "f1": float(arm["f1"]),
            "answered": float(arm["answered"]),
            "answered_runs": answered_runs,
            "f1_when_answered": float(arm["f1_when_answered"]),
            "wrong_context_runs": wrong_runs,
            "wrong_context_rate": float(arm["wrong_context_when_answered"]),
            "gold_retrieved": float(arm["gold_retrieved"]),
        }

    return {
        "arms": arms,
        "tuned_to_own_ceiling": {
            **kitagawa(test["arms"]["tuned"], test["arms"]["own"]),
            "ci": gate["own_vs_tuned"]["ci"],
        },
        "specificity": {
            "dev_identifying": sum(1 for v in dev_spec["labels"].values() if v),
            "dev_total": len(dev_spec["labels"]),
            "dev_share": float(dev_spec["identifying_share"]),
            "test_identifying": int(gate["identifying"]["n"]),
            "test_total": int(gate["gate"]["n"]),
            "test_share": gate["identifying"]["n"] / gate["gate"]["n"],
            "test_identifying_delta_f1": float(gate["identifying"]["delta"]),
            "test_generic_delta_f1": float(gate["generic"]["delta"]),
        },
        "unmeasured_in_committed_artifacts": [
            "scale_and_unit_accuracy (tatqa_score omits TAT-QA scale labels)",
            "arithmetic_operand_order (VerifyFinance receives evidence, not expression)",
        ],
    }


def analyze_split_reuse(results: Path) -> list[dict[str, Any]]:
    """Audit dataset splits, sample sizes, reuse status, and provenance across phases."""
    p7b_report = _load(results, "phase7b/test-top_k/report.json")
    p7b_manifest = _load(results, "phase7b/test-top_k/manifest.json")
    p8 = _load(results, "phase8/report.json")
    p9 = _load(results, "phase9/report.json")
    p10 = _load(results, "phase10/test-comparison.json")
    p12a = _load(results, "phase12a/baseline.json")
    p12b = _load(results, "phase12b/test.json")
    fin_test = _load(results, "finance/test-report.json")
    fin_gate = _load(results, "finance/test-gate.json")
    phase_n = _load(results, "phaseN/test.json")

    return [
        {
            "phase": "Phase 7b",
            "dataset": p7b_manifest["dataset"],
            "split": p7b_manifest["split"],
            "n": int(p7b_report["summary"]["always-stop"]["n"]),
            "reused_test_split": False,
            "note": "First held-out use of hotpot-v2 test (policy comparison).",
            "protocol": p7b_manifest["protocol"]["version"],
            "result": (
                f"always-stop {p7b_report['summary']['always-stop']['f1']:.1%} F1; "
                f"Transformer {p7b_report['summary']['transformer']['f1']:.1%}"
            ),
        },
        {
            "phase": "Phase 8",
            "dataset": p8["version"],
            "split": "train + dev",
            "n": int(p8["train"]["complete"]) + int(p8["dev"]["complete"]),
            "reused_test_split": False,
            "note": "Complete-case counterfactuals; no test questions touched.",
            "protocol": p8["version"],
            "result": f"train={p8['train']['complete']}, dev={p8['dev']['complete']} complete",
        },
        {
            "phase": "Phase 9",
            "dataset": p9["dataset"],
            "split": "dev (from Phase 8)",
            "n": sum(p9["counts"]["dev"].values()),
            "reused_test_split": False,
            "note": "Dev-only model comparison; nothing promoted to test.",
            "protocol": p9["dataset"],
            "result": f"best={p9['best_learned']}, beats_stop={p9['beats_stop']}",
        },
        {
            "phase": "Phase 10",
            "dataset": "hotpot-v2",
            "split": p10["split"],
            "n": int(p10["summary"]["baseline"]["n"]),
            "reused_test_split": True,
            "note": "Reuses hotpot-v2 test from Phase 7b (3 draws, frozen GEPA candidate).",
            "protocol": p10["protocol"],
            "result": (
                f"F1 {p10['summary']['baseline']['f1']:.1%} → "
                f"{p10['summary']['optimized']['f1']:.1%} "
                f"(gate={'pass' if p10['passes_gate'] else 'fail'})"
            ),
        },
        {
            "phase": "Phase 12a",
            "dataset": f"TAT-QA ({p12a['commit'][:8]})",
            "split": p12a["split"],
            "n": int(p12a["queries"]),
            "reused_test_split": False,
            "note": "Dev-only baseline over pooled 15,910-chunk corpus.",
            "protocol": "finance-12a",
            "result": f"{p12a['corpus']['chunks']:,} pooled chunks",
        },
        {
            "phase": "Phase 12b",
            "dataset": f"TAT-QA ({p12a['commit'][:8]})",
            "split": "test",
            "n": int(p12b["n"]),
            "reused_test_split": False,
            "note": (
                f"First held-out use of TAT-QA test; "
                f"{p12b['train_overlap_excluded']} overlap-check exclusions verified."
            ),
            "protocol": p12b["protocol"],
            "result": (
                f"Recall@5 {p12b['base']['recall@5']:.1%} → "
                f"{p12b['tuned']['lr5e-05-mined-s0']['recall@5']:.1%} (s0)"
            ),
        },
        {
            "phase": "Finance E2E",
            "dataset": f"TAT-QA ({p12a['commit'][:8]})",
            "split": fin_test["split"],
            "n": int(fin_test["questions"]),
            "reused_test_split": True,
            "note": "300-question SHA-256 subset of TAT-QA test (used in Phase 12b), 3 draws.",
            "protocol": "finance-answer-v1",
            "result": (
                f"F1 {fin_gate['gate']['base']:.1%} → {fin_gate['gate']['tuned']:.1%} "
                f"(Δ {fin_gate['gate']['delta']:+.1%})"
            ),
        },
        {
            "phase": "Phase N7",
            "dataset": f"TAT-QA ({p12a['commit'][:8]})",
            "split": phase_n["split"],
            "n": int(phase_n["test"]["questions"]),
            "reused_test_split": True,
            "note": f"Previously used in {phase_n['previously_used_in']}.",
            "protocol": phase_n["protocol"],
            "result": (
                f"Recall@5 {phase_n['test']['reference']['recall@5']:.2%} → "
                f"{phase_n['test']['rescored']['recall@5']:.2%} "
                f"(Δ {phase_n['test']['delta_recall@5']:+.2%})"
            ),
        },
    ]


def build_report(results: Path) -> dict[str, Any]:
    return {
        "dev_vs_test": analyze_dev_vs_test(results),
        "amdahl_latency": analyze_amdahl_latency(results),
        "trust_budget": analyze_trust_budget(results),
        "split_reuse": analyze_split_reuse(results),
    }


def _pp(value: float) -> str:
    return f"{value * 100:+.1f}pp"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Cross-study analysis from committed `results/` artifacts",
        "",
        "## 1. Dev vs. test finance F1 decomposition (`F1 = answered × f1_when_answered`)",
        "",
        "| Split | n × draws | Gold@5 Δ | Wrong ctx Δ | Answered Δ | F1 (ans) Δ | Coverage | Quality | Total ΔF1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["dev_vs_test"]["splits"]:
        lines.append(
            f"| {s['label']} | {s['questions']} × {s['draws']} | "
            f"{_pp(s['delta_gold_retrieved'])} | {_pp(s['delta_wrong_context'])} | "
            f"{_pp(s['delta_answered'])} | {_pp(s['delta_f1_when_answered'])} | "
            f"{_pp(s['coverage_effect'])} | {_pp(s['quality_effect'])} | {_pp(s['delta_f1'])} |"
        )

    lines += [
        "",
        "### Key abstention shifts (% of all runs per arm)",
        "",
        "| Split | `missing_support` (base → tuned) | `cell_mismatch` (base → tuned) | `unsupported_claim` (base → tuned) |",
        "|---|---:|---:|---:|",
    ]
    for s in report["dev_vs_test"]["splits"]:
        b, t = s["base_reasons"], s["tuned_reasons"]
        lines.append(
            f"| {s['label']} | {b['missing_support']:.1%} → {t['missing_support']:.1%} | "
            f"{b['cell_mismatch']:.1%} → {t['cell_mismatch']:.1%} | "
            f"{b['unsupported_claim']:.1%} → {t['unsupported_claim']:.1%} |"
        )

    lat = report["amdahl_latency"]
    lines += [
        "",
        f"## 2. Amdahl retrieval latency model (CPU encode p50 = {lat['encode_p50_ms']:.3f} ms)",
        "",
        "| Corpus rows | NumPy p50 | VNNI p50 | Search speedup | Encode+NumPy | Encode+VNNI | Implied speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in lat["scales"]:
        lines.append(
            f"| {r['label']} | {r['numpy_search_p50_ms']:.3f} ms | "
            f"{r['vnni_search_p50_ms']:.3f} ms | {r['search_speedup']:.2f}× | "
            f"{r['numpy_encode_plus_search_ms']:.3f} ms | "
            f"{r['vnni_encode_plus_search_ms']:.3f} ms | "
            f"{r['encode_plus_search_speedup']:.2f}× |"
        )
    qps = lat["workers_4_qps_15910"]
    mem = lat["storage_per_1m_mb"]
    lines += [
        "",
        (
            f"Four-worker pre-encoded search at 15,910 rows: {qps['numpy']:,.0f} → "
            f"{qps['int8_128_25']:,.0f} qps ({qps['int8_128_25'] / qps['numpy']:.2f}×). "
            f"Resident storage per 1M rows: {mem['fp32_matrix']:,} MB FP32 + "
            f"{mem['int8_128_prefix_and_scales']:,} MB INT8 prefix = "
            f"{mem['total_resident']:,} MB."
        ),
        "",
    ]

    trust = report["trust_budget"]
    ceil = trust["tuned_to_own_ceiling"]
    spec = trust["specificity"]
    lines += [
        "## 3. Fintech trust gap to the own-context ceiling (300 test questions × 3 draws)",
        "",
        "| Arm | F1 | Answered | F1 when answered | Wrong-context answers | Gold in top 5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("base", "tuned", "own"):
        a = trust["arms"][name]
        lines.append(
            f"| {name} | {a['f1']:.1%} | {a['answered']:.1%} ({a['answered_runs']}/900) | "
            f"{a['f1_when_answered']:.1%} | "
            f"{a['wrong_context_runs']}/{a['answered_runs']} ({a['wrong_context_rate']:.1%}) | "
            f"{a['gold_retrieved']:.1%} |"
        )
    lines += [
        "",
        (
            f"Gap `tuned → own`: **{_pp(ceil['delta_f1'])}** "
            f"(coverage {_pp(ceil['coverage_effect'])}, conditional quality "
            f"{_pp(ceil['quality_effect'])}). Report-identifying questions: "
            f"{spec['dev_identifying']}/{spec['dev_total']} ({spec['dev_share']:.1%}) on dev, "
            f"{spec['test_identifying']}/{spec['test_total']} ({spec['test_share']:.1%}) on test."
        ),
        "",
        "Unmeasured in committed artifacts:",
        *(f"- {item}" for item in trust["unmeasured_in_committed_artifacts"]),
        "",
        "## 4. Split-reuse and provenance ledger",
        "",
        "| Phase | Dataset | Split | n | Reused test? | Protocol | Outcome |",
        "|---|---|---|---:|---|---|---|",
    ]
    for row in report["split_reuse"]:
        lines.append(
            f"| {row['phase']} | {row['dataset']} | {row['split']} | {row['n']:,} | "
            f"{'yes' if row['reused_test_split'] else 'no'} | {row['protocol']} | "
            f"{row['result']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    report = build_report(args.results_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report), end="")


if __name__ == "__main__":
    main()
