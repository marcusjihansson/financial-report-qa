"""Small offline checks: python benchmarks/test_libraries.py."""

import unittest
from importlib.util import find_spec
from unittest.mock import Mock

if not find_spec("faiss"):
    raise unittest.SkipTest("Requires the comparisons extra")

import faiss
import numpy as np
from libraries import faiss_batch, quality

from learned_retrieval_policy.search.index import DenseIndex


class LibraryTests(unittest.TestCase):
    def test_exact_cutoff_ties_and_batches(self):
        docs = np.eye(8, dtype="f")
        db = DenseIndex(docs)
        flat = faiss.IndexFlatIP(8)
        flat.add(docs)
        queries = np.stack([docs[6], -docs[3], np.ones(8, dtype="f")])
        expected = np.stack([db.search(q) for q in queries])
        np.testing.assert_array_equal(faiss_batch(flat, db, queries, 5), expected)

    def test_graph_orders_returned_ties_and_rejects_missing_ids(self):
        graph = Mock()
        scores = np.array([[0.5, 0.5, 0.1]])
        ids = np.array([[3, 1, 2]])
        graph.search.return_value = scores, ids
        query = np.ones((1, 8), dtype="f")
        np.testing.assert_array_equal(faiss_batch(graph, None, query, 3, object()), [[1, 3, 2]])
        ids[0, 2] = -1
        with self.assertRaises(ValueError):
            faiss_batch(graph, None, query, 3, object())

    def test_recall_at_five_uses_actual_five_hit_search(self):
        inputs = (
            [np.zeros(1)],
            [np.arange(10)],
            [{"gold": ["0"], "doc": "0"}],
            list(map(str, range(10))),
            np.ones(1),
        )
        result = quality(lambda q, k: np.arange(1, 6) if k == 5 else np.arange(10), inputs)
        self.assertEqual(result["recall@5"], 0)
        self.assertEqual(result["recall@10"], 1)
        self.assertEqual(result["delta_recall@5_ci"], [-1, -1])
        self.assertEqual(result["top10_prefix_matches"], 0)
        with self.assertRaises(ValueError):
            quality(lambda q, k: np.zeros(k, dtype=int), inputs)


if __name__ == "__main__":
    unittest.main()
