import unittest
from types import SimpleNamespace

from learned_retrieval_policy.policies.base import DecisionContext, PolicyDecision
from learned_retrieval_policy.policies.heuristic import AlwaysStop, JointCoverage
from learned_retrieval_policy.policies.registry import PolicyRegistry, Registration

SPLIT = ((1.0, 0.1), (0.1, 1.0), (0.2, 0.2))


class PolicyTests(unittest.TestCase):
    def test_joint_coverage_uses_mapped_scores_on_one_passage(self):
        joint = (0.5, 0.5)
        for scores, action in (
            (SPLIT, "retrieve"),
            ((joint, joint, SPLIT[2]), "stop"),
            ((SPLIT[0], SPLIT[1], joint), "rerank"),
        ):
            ctx = DecisionContext(SPLIT, scores, calibration_mode="platt")
            result = JointCoverage().decide(ctx, explain=True)
            self.assertEqual(result.action, action)
            self.assertIsNone(result.probabilities)
            self.assertNotIn("attention_matrix", result.explanation)
            self.assertEqual(AlwaysStop().decide(ctx).action, "stop")

    def test_reject_invalid_contracts(self):
        docs = tuple(SimpleNamespace(id=i) for i in range(4))
        with self.assertRaises(ValueError):
            DecisionContext(SPLIT, SPLIT, candidates=docs, selected_ids=(1, 0, 2))
        with self.assertRaises(ValueError):
            DecisionContext(SPLIT, SPLIT[:2])
        with self.assertRaises(ValueError):
            DecisionContext(((float("nan"), 0), *SPLIT[1:]), SPLIT)
        with self.assertRaises(ValueError):
            PolicyDecision("invalid", "search")
        for p in (float("nan"), float("inf"), -0.1, 0.7):
            with self.assertRaises(ValueError):
                PolicyDecision("bad", "stop", {"stop": p, "retrieve": 0.3, "rerank": 0.2})

    def test_shadow_and_incompatible_calibration_are_not_served(self):
        registry = PolicyRegistry(
            Registration("shadow", "Shadow", AlwaysStop(), status="shadow"),
            Registration("raw", "Raw", JointCoverage(), calibration_modes=("raw",)),
        )
        with self.assertRaisesRegex(ValueError, "shadow"):
            registry.decide("shadow", DecisionContext(SPLIT, SPLIT))
        with self.assertRaisesRegex(ValueError, "calibration"):
            registry.decide("raw", DecisionContext(SPLIT, SPLIT, calibration_mode="platt"))
