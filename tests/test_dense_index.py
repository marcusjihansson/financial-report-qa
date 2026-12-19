import unittest
from importlib.util import find_spec

if not find_spec("numpy"):
    raise unittest.SkipTest("Requires numpy")

import numpy as np

from learned_retrieval_policy.search.index import DenseIndex, topk


class DenseTests(unittest.TestCase):
    def test_partial_matches_stable_sort(self):
        rng = np.random.default_rng(42)
        for n in (0, 1, 2, 19, 1024):
            for scores in (
                rng.normal(size=n).astype("f"),
                np.ones(n, dtype="f"),
                rng.integers(-2, 3, n).astype("f"),
            ):
                order = np.argsort(-scores, kind="stable")
                for k in (-1, 0, 1, 5, n - 1, n, n + 1):
                    np.testing.assert_array_equal(topk(scores, k), order[: max(0, k)])

    def test_snapshot_and_validation(self):
        docs = np.eye(4, dtype="f")[::-1]
        index = DenseIndex(docs)
        docs[:] = 0
        self.assertTrue(index.matrix.flags.c_contiguous)
        np.testing.assert_array_equal(index.search([1, 0, 0, 0], 2), [3, 0])
        for query in ([1], [np.nan] * 4):
            with self.assertRaises(ValueError):
                index.search(query)
        with self.assertRaises(ValueError):
            DenseIndex(docs)
