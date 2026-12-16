import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(name) for name in ("torch", "httpx", "pydantic")):
    raise unittest.SkipTest("Requires train and serve extras")

from learned_retrieval_policy.experiments.metrics import measure, score
from learned_retrieval_policy.experiments.replay import replay
from learned_retrieval_policy.experiments.report import compare


class ExperimentTests(unittest.TestCase):
    def test_scoring_and_abstention(self):
        self.assertEqual(score("The City, of Oslo!", "city of Oslo"), (1, 1))
        self.assertEqual(score("yes indeed", "yes"), (0, 0))
        self.assertEqual(score("Oslo Oslo", "Oslo"), (0, 2 / 3))
        result = {
            "status": "abstained",
            "answer": None,
            "citations": [],
            "steps": [{"after": [2, 1], "executed": "retrieve"}],
            "initial_search": {"ranks": [1]},
            "duration_ms": 1,
            "usage": {"total_tokens": None, "lm_calls": 1, "search_calls": 2},
        }
        m = measure({"support": ["a", "b"], "answer": "Paris"}, result, {1: "a", 2: "b"})
        self.assertEqual(
            (m["f1"], m["support_recall"], m["pool_recall"], m["searches"]), (0, 0.5, 1, 2)
        )

    def test_paired_controller_runs(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "replay"
            replay(path, None, None, "dev", "hash", True, 0)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertTrue(manifest["simulated"])
            self.assertEqual(manifest["cache"], "primed")
            rows = [json.loads(line) for line in (path / "traces.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 32)
            self.assertNotIn("Museum", str(rows))
            report = json.loads((path / "report.json").read_text())
            self.assertEqual(report["laya"]["compatible"], 0)
            self.assertFalse(report["held_out_real_run"])
            self.assertEqual(report["summary"]["fixed-depth"]["searches"], 2)
            self.assertEqual(report["summary"]["always-stop"]["searches"], 1)
            with self.assertRaises(ValueError):
                compare(rows[:-1])
            with self.assertRaises(ValueError):
                compare(rows + [rows[0]])
