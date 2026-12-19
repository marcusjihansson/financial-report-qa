import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("numpy"):
    raise unittest.SkipTest("Requires numpy")

import numpy as np

from learned_retrieval_policy.search import index


class FallbackTests(unittest.TestCase):
    def test_missing_extension(self):
        db = index.DenseIndex(np.eye(3))
        with patch.object(index, "_retrieval", None):
            np.testing.assert_array_equal(db.search([0, 1, 0], backend="auto"), [1, 0, 2])
            with self.assertRaises(RuntimeError):
                db.search([0, 1, 0], backend="scalar")
            with self.assertRaises(ValueError):
                db.search([0, 1, 0], backend="typo")


@unittest.skipIf(index._retrieval is None, "Run scripts/build_native.py")
class NativeTests(unittest.TestCase):
    def test_streaming_matches_sequential_fp32(self):
        rng = np.random.default_rng(42)
        for width in (1, 7, 64, 128, 256, 384, 385):
            docs = rng.standard_normal((97, width), dtype="f")
            docs /= np.linalg.norm(docs, axis=1, keepdims=True)
            docs[::3] = docs[1]
            db = index.DenseIndex(docs)
            for q in (docs[1], -docs[1], docs[2, ::-1], np.zeros(width, dtype="f")):
                scores = np.add.accumulate(docs * q, axis=1)[:, -1]
                expected = np.argsort(-scores, kind="stable")
                for k in (-1, 0, 1, 5, 50, 97, 100):
                    actual = db.search(q, k, backend="scalar")
                    np.testing.assert_array_equal(actual, expected[: max(0, k)])

    def test_buffer_checks(self):
        search = index._retrieval.search
        docs = np.eye(4, dtype="f")
        query = docs[0]
        self.assertEqual(search(docs[:0], query, 5).size, 0)
        for bad in (query[:3], query[::-1], query.astype("d"), np.full(4, np.nan, "f")):
            with self.assertRaises(ValueError):
                search(docs, bad, 3)
        for bad in (docs.T, docs.astype("d"), docs[:, :0]):
            with self.assertRaises(ValueError):
                search(bad, query, 3)
        with self.assertRaises(TypeError):
            search(None, query, 3)

    def test_concurrent_queries_share_snapshot(self):
        db = index.DenseIndex(np.eye(128, dtype="f"))
        with ThreadPoolExecutor(4) as pool:
            ids = list(pool.map(lambda q: db.search(q, 1, backend="scalar")[0], db.matrix))
        self.assertEqual(ids, list(range(128)))
