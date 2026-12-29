"""Verify cross-study results analysis against committed `results/` JSON artifacts."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analyze_results.py"
RESULTS = ROOT / "results"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_results", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResultsAnalysisTests(unittest.TestCase):
    def test_kitagawa_decompositions_are_exact_and_match_gate(self):
        mod = _load_module()
        report = mod.build_report(RESULTS)
        gate = json.loads((RESULTS / "finance/test-gate.json").read_text(encoding="utf-8"))

        splits = {row["label"]: row for row in report["dev_vs_test"]["splits"]}
        self.assertEqual(set(splits), {"dev-hand", "dev-gepa", "test-gepa"})
        for row in splits.values():
            self.assertAlmostEqual(row["residual"], 0.0, places=12)
            self.assertAlmostEqual(
                row["coverage_effect"] + row["quality_effect"], row["delta_f1"], places=12
            )

        self.assertAlmostEqual(splits["test-gepa"]["delta_f1"], gate["gate"]["delta"], places=12)
        self.assertLess(splits["dev-gepa"]["coverage_effect"], 0.0)
        self.assertGreater(splits["test-gepa"]["coverage_effect"], 0.0)

        ceiling = report["trust_budget"]["tuned_to_own_ceiling"]
        self.assertAlmostEqual(ceiling["residual"], 0.0, places=12)
        self.assertAlmostEqual(ceiling["delta_f1"], gate["own_vs_tuned"]["delta"], places=12)

    def test_wrong_context_counts_and_amdahl_bounds(self):
        mod = _load_module()
        report = mod.build_report(RESULTS)

        arms = report["trust_budget"]["arms"]
        self.assertEqual(
            (arms["tuned"]["wrong_context_runs"], arms["tuned"]["answered_runs"]), (272, 659)
        )
        self.assertEqual(
            (arms["base"]["wrong_context_runs"], arms["base"]["answered_runs"]), (313, 559)
        )
        self.assertEqual(arms["own"]["wrong_context_runs"], 0)

        scales = report["amdahl_latency"]["scales"]
        self.assertEqual([row["rows"] for row in scales], [15910, 100000, 1000000])
        for row in scales:
            self.assertGreater(row["encode_plus_search_speedup"], 1.0)
            self.assertLess(row["encode_plus_search_speedup"], row["search_speedup"])
        implied = [row["encode_plus_search_speedup"] for row in scales]
        self.assertLess(implied[0], implied[1])
        self.assertLess(implied[1], implied[2])

    def test_split_reuse_ledger_and_cli_modes(self):
        mod = _load_module()
        report = mod.build_report(RESULTS)
        reused = {row["phase"] for row in report["split_reuse"] if row["reused_test_split"]}
        self.assertEqual(reused, {"Phase 10", "Finance E2E", "Phase N7"})

        md = subprocess.run(
            [sys.executable, str(SCRIPT), "--results-dir", str(RESULTS)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Dev vs. test finance F1 decomposition", md.stdout)
        self.assertIn("Amdahl retrieval latency model", md.stdout)

        raw = subprocess.run(
            [sys.executable, str(SCRIPT), "--results-dir", str(RESULTS), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(raw.stdout)
        self.assertEqual(
            set(parsed), {"dev_vs_test", "amdahl_latency", "trust_budget", "split_reuse"}
        )
