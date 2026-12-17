import unittest
from importlib.util import find_spec
from pathlib import Path

if not all(find_spec(name) for name in ("torch", "sklearn")):
    raise unittest.SkipTest("Requires train and outcomes extras")

import numpy as np

from learned_retrieval_policy.evaluation import ACTIONS
from learned_retrieval_policy.experiments.outcomes import (
    gains,
    load_rows,
    metrics,
    vector,
)


class OutcomeTests(unittest.TestCase):
    def test_gain_order_ties_and_action_cost(self):
        regret = np.array([[0, 0.1, 0], [0.9, 0, 0.9], [0, 0, 0]])
        weights = gains(regret)
        np.testing.assert_allclose(weights, [[0.1, 0, 0.1], [0, 0.9, 0], [0, 0, 0]])
        result = metrics(np.array([2, 1, 0]), regret, np.array([0, 1, 0]))
        self.assertAlmostEqual(result["gain_vs_stop"], 0.3)
        self.assertEqual(result["regret"], 0)
        self.assertLess(result["accuracy"], 1)

    def test_recover_published_headroom_from_pinned_labels(self):
        rows, card = load_rows(Path(__file__).resolve().parents[1] / "results/phase8")
        self.assertEqual(len(rows["train"]) + len(rows["calibration"]), card["train"]["complete"])
        dev = rows["dev"]
        costs = np.array([[r["regret"][a] for a in ACTIONS] for r in dev])
        self.assertAlmostEqual(
            costs[:, 0].mean(), card["dev"]["table"]["always-stop"]["oracle_gap"]
        )
        state = dev[0]["features"]
        np.testing.assert_allclose(vector(state)[:6], np.ravel(state["platt"]))
        np.testing.assert_array_equal(vector(state), vector({**state, "answer": "leak", "f1": 1}))
