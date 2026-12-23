import unittest

from learned_retrieval_policy.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_rerank_prediction_is_a_miss_even_without_rerank_targets(self):
        result = evaluate({"run": [[3, 1, 0], [1, 2, 1], [0, 0, 0]]})
        self.assertEqual(result["always-stop"]["correct"], 4)
        self.assertEqual(result["run"]["gap_pp"], 12.5)
        self.assertEqual(result["run"]["recall"]["retrieve"], 0.5)
        self.assertIsNone(result["run"]["recall"]["rerank"])

    def test_rejects_different_support_even_with_equal_totals(self):
        with self.assertRaisesRegex(ValueError, "support"):
            evaluate(
                {
                    "a": [[2, 0, 0], [0, 1, 0], [0, 0, 0]],
                    "b": [[1, 0, 0], [0, 2, 0], [0, 0, 0]],
                }
            )

    def test_negative_counts_cannot_cancel_out(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            evaluate({"bad": [[2, -1, 0], [0, 1, 0], [0, 0, 0]]})
