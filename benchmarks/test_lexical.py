"""Offline parity and decision checks for the optional N6 benchmark."""

import unittest
from importlib.util import find_spec

if not find_spec("bm25s"):
    raise unittest.SkipTest("Requires the comparisons extra")

import numpy as np
from lexical import EagerBM25, decision, quality, timings

from learned_retrieval_policy.search.index import DenseIndex
from learned_retrieval_policy.search.sparse import BM25Index


class LexicalTests(unittest.TestCase):
    def test_small_dev_comparison(self):
        docs = ["annual loss", "annual profit", "sales"]
        python, eager = BM25Index(docs), EagerBM25(docs)
        dense = DenseIndex(np.eye(3))
        questions = [{"question": "profit", "gold": ["b"], "doc": "b"}]
        queries = dense.matrix[1:2]
        report = quality(dense, python, eager, questions, queries, list("abc"))
        self.assertEqual(report["ordered_matches"], {5: 1, 100: 1})
        for row in report["methods"].values():
            self.assertEqual(row["recall@1"], 1)
            self.assertEqual(row["delta_recall@5_ci"], [0, 0])
        samples = timings(dense, python, eager, [("profit", queries[0])])
        self.assertEqual(set(samples), set(report["methods"]) | {"rrf"})
        self.assertTrue(all(v["samples"] == 3 for v in samples.values()))

    def test_scoring_and_order(self):
        docs = ["Straße 2025 x", "loss loss 2025", "STRASSE 2025 x", "loss", ""]
        python = BM25Index(docs)
        eager = EagerBM25(docs)
        for query in ("", "?!", "unknown", "x", "straße", "2025 2025 loss", "LOSS x"):
            pairs = python.search(query, len(docs))
            expected = np.zeros(len(docs))
            for i, score in pairs:
                expected[i] = score
            np.testing.assert_allclose(eager.scores(query), expected, rtol=1e-12)
            for k in (0, 1, 3, 100):
                self.assertEqual(eager.search(query, k), [i for i, _ in pairs[:k]])

    def test_quality_and_cost_thresholds_are_strict(self):
        def screen(lower, lexical, rrf):
            quality = {"hybrid_bm25s": {"delta_recall@5_ci": [lower, 0.02]}}
            medians = {"dense": 1, "bm25s": lexical, "rrf": rrf, "hybrid_bm25s": 3}
            result = decision(quality, {k: {"ms": {"p50": t}} for k, t in medians.items()})
            return result["native_bm25"], result["native_rrf"]

        self.assertEqual(screen(0, 2, 0.6), (False, False))
        self.assertEqual(screen(0.01, 1, 0.3), (False, False))
        self.assertEqual(screen(0.01, 2, 0.2), (True, False))
        self.assertEqual(screen(0.01, 0.5, 0.6), (False, True))


if __name__ == "__main__":
    unittest.main()
