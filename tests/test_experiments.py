import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(name) for name in ("torch", "httpx", "pydantic")):
    raise unittest.SkipTest("Requires train and serve extras")

import numpy as np

from learned_retrieval_policy.experiments.metrics import measure, score
from learned_retrieval_policy.experiments.replay import Cache, load_protocol, replay
from learned_retrieval_policy.experiments.report import bootstrap, compare, mcnemar
from learned_retrieval_policy.reasoning.provider import Abstain


class Flaky:
    model = "flaky"
    simulated = True

    def __init__(self, failures=0, cost=0.5):
        self.failures, self.cost, self.calls = failures, cost, 0

    def predict(self, program, **inputs):
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("transient")
        return {"value": inputs["x"]}, {"total_tokens": 3, "cost": self.cost}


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
            "duration_ms": 10,
            "context_size": 1,
            "usage": {
                "total_tokens": None,
                "lm_calls": 1,
                "search_calls": 2,
                "calls": [{"cached": True, "duration_ms": 1, "original_ms": 500, "cost": 0.1}],
            },
        }
        case = {"support": ["a", "b"], "answer": "Paris"}
        m = measure(case, result, {1: "a", 2: "b"})
        self.assertEqual(
            (m["f1"], m["support_recall"], m["pool_recall"], m["searches"]), (0, 0.5, 1, 2)
        )
        self.assertEqual((m["latency_ms"], m["cost_usd"]), (509, 0.1))
        self.assertEqual(
            measure(case, {**result, "context_size": 3}, {1: "a", 2: "b"})["support_recall"], 1
        )

    def test_statistics(self):
        self.assertEqual(mcnemar([1, 1, 0], [1, 1, 0]), 1.0)
        self.assertAlmostEqual(mcnemar([1] * 10, [0] * 10), 2 / 2**10)
        self.assertAlmostEqual(mcnemar([1, 0, 1], [0, 1, 1]), 1.0)
        low, high = bootstrap(np.array([0.0, 1.0] * 50), 2000, 0, 0.95)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(bootstrap(np.zeros(5), 100, 0, 0.95), [0.0, 0.0])

    def test_cache_persistence_retry_spend_cap(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "cache.jsonl"
            flaky = Flaky(failures=1)
            cache = Cache(flaky, path, max_usd=0.6)
            output, usage = cache.predict("P", x=1)
            self.assertEqual((output, flaky.calls, cache.spent), ({"value": 1}, 2, 0.5))
            self.assertIn("original_ms", usage)
            self.assertTrue(cache.predict("P", x=1)[1]["cached"])
            cache.predict("P", x=2)
            with self.assertRaisesRegex(Abstain, "spend_cap"):
                cache.predict("P", x=3)
            self.assertTrue(cache.capped)
            reloaded = Cache(Flaky(), path)
            reloaded.frozen = True
            self.assertEqual(reloaded.predict("P", x=2)[0], {"value": 2})
            with self.assertRaisesRegex(Abstain, "cache_miss"):
                reloaded.predict("P", x=9)
            dead = Cache(Flaky(failures=9))
            with self.assertRaises(ConnectionError):
                dead.predict("P", x=1)
            with self.assertRaisesRegex(Abstain, "provider_error"):
                dead.predict("P", x=1)
            self.assertEqual(dead.provider.calls, 3)

    def test_paired_controller_runs(self):
        with TemporaryDirectory() as root:
            for context in ("top_k", "rank_one"):
                path = Path(root) / context
                replay(path, None, None, "dev", "hash", True, 0, context=context, workers=4)
                manifest = json.loads((path / "manifest.json").read_text())
                self.assertTrue(manifest["simulated"])
                self.assertEqual((manifest["cache"], manifest["context"]), ("primed", context))
                rows = [
                    json.loads(line) for line in (path / "traces.jsonl").read_text().splitlines()
                ]
                self.assertEqual(len(rows), 32)
                self.assertEqual([r["id"] for r in rows[:4]], [rows[0]["id"]] * 4)
                self.assertNotIn("Museum", str(rows))
                report = json.loads((path / "report.json").read_text())
                self.assertEqual(report["laya"]["compatible"], 0)
                self.assertFalse(report["held_out_real_run"])
                self.assertEqual(report["summary"]["fixed-depth"]["searches"], 2)
                self.assertEqual(report["summary"]["always-stop"]["searches"], 1)
                self.assertIn("f1_delta_ci", report["summary"]["heuristic"])
            protocol = load_protocol("v2")
            with self.assertRaises(ValueError):
                compare(rows[:-1], protocol)
            with self.assertRaises(ValueError):
                compare(rows + [rows[0]], protocol)
