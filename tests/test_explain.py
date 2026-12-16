import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires train extra")

import torch

from learned_retrieval_policy.explain import explain_decision
from learned_retrieval_policy.model import Policy


class ExplainTests(unittest.TestCase):
    def test_forward_with_attention_matches_forward_exactly(self):
        torch.manual_seed(42)
        policy = Policy().eval()
        x = torch.tensor([[[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]]], dtype=torch.float32)
        with torch.inference_mode():
            logits_ref = policy(x)
            logits_attn, weights = policy.forward_with_attention(x)
        torch.testing.assert_close(logits_attn, logits_ref, atol=1e-6, rtol=1e-6)
        self.assertEqual(tuple(weights.shape), (1, 4, 3, 3))
        torch.testing.assert_close(
            weights.sum(dim=-1), torch.ones((1, 4, 3), dtype=torch.float32), atol=1e-5, rtol=1e-5
        )

    def test_explain_decision_returns_attention_sensitivity_and_warning(self):
        torch.manual_seed(42)
        policy = Policy().eval()
        res = explain_decision(
            policy,
            1.1,
            [[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]],
            calibration_mode="raw",
            is_real_retrieval=True,
        )
        self.assertIn(res["action"], ("stop", "retrieve", "rerank"))
        exp = res["explanation"]
        self.assertEqual(len(exp["attention_matrix"]), 3)
        self.assertEqual(len(exp["sensitivities"]), 6)
        self.assertIsNotNone(exp["calibration_warning"])
