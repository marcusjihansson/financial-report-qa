import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("numpy"):
    raise unittest.SkipTest("Requires numpy")

import numpy as np

from learned_retrieval_policy.search import cascade
from learned_retrieval_policy.search.index import DenseIndex


class CascadeTests(unittest.TestCase):
    def test_concurrent_queries_share_binary_snapshot(self):
        rng = np.random.default_rng(42)
        docs = rng.standard_normal((97, 384), dtype="f")
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        engine = cascade.Cascade(DenseIndex(docs), "binary", 128)
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(lambda q: engine.search(q, 1, candidates=25)[0], docs)
            self.assertEqual(list(results), list(range(len(docs))))

    def test_packed_matches_unpacked(self):
        rng = np.random.default_rng(42)
        native = cascade._retrieval
        names = native.binary_backends() if native else ()
        for width in (1, 7, 8, 63, 64, 65, 128, 256, 384, 385):
            docs = rng.integers(-1, 2, (225, width))
            db = cascade.BinaryIndex(docs)
            self.assertEqual(db.matrix.nbytes, 225 * ((width + 7) // 8))
            q = docs[1, ::-1]
            expected = np.argsort(((docs >= 0) != (q >= 0)).sum(1), kind="stable")
            for name in ("numpy", "auto", *names):
                for k in (-1, 0, 5, 25, 50, 100, 200, 300):
                    np.testing.assert_array_equal(
                        db.search(q, k, backend=name), expected[: max(0, k)]
                    )

    def test_validation_and_fallback(self):
        db = cascade.BinaryIndex(np.eye(7))
        with patch.object(cascade, "_retrieval", None):
            np.testing.assert_array_equal(db.search(np.ones(7)), np.arange(5))
            with self.assertRaises(RuntimeError):
                db.search(np.ones(7), backend="popcnt")
        for q in (np.ones(8), np.full(7, np.nan)):
            with self.assertRaises(ValueError):
                db.search(q)
        if cascade._retrieval:
            with self.assertRaises(ValueError):
                cascade._retrieval.search_binary(db.matrix, np.zeros(2, dtype="u1"), 1)

    def test_rescore_and_prefix(self):
        rng = np.random.default_rng(7)
        docs = rng.standard_normal((97, 384), dtype="f")
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        docs[13] = docs[1]
        db = DenseIndex(docs)
        query = docs[1]
        np.testing.assert_array_equal(cascade.rescore(db, query, [13, 1], 1), [1])
        for kind in ("fp32", "int8", "binary"):
            for width in (64, 128, 256, 384):
                engine = cascade.Cascade(db, kind, width)
                np.testing.assert_array_equal(
                    engine.search(query, candidates=200), db.search(query)
                )
                ids = engine.search(query, 25)
                expected = sorted(ids, key=lambda i: (-float(docs[i] @ query), i))[:5]
                np.testing.assert_array_equal(engine.search(query, candidates=25), expected)
                with self.assertRaises(ValueError):
                    engine.search(query, candidates=4)
                with self.assertRaises(ValueError):
                    engine.search(query[:64])
