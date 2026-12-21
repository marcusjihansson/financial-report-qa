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
            quantized = index.Int8Index(db.matrix)
            np.testing.assert_array_equal(quantized.search([0, -1, 0]), [0, 2, 1])
            with self.assertRaises(RuntimeError):
                quantized.search([0, 1, 0], backend="vnni")
            np.testing.assert_array_equal(db.search([0, 1, 0], backend="auto"), [1, 0, 2])
            with self.assertRaises(RuntimeError):
                db.search([0, 1, 0], backend="scalar")
            with self.assertRaises(ValueError):
                db.search([0, 1, 0], backend="typo")


@unittest.skipIf(index._retrieval is None, "Run scripts/build_native.py")
class NativeTests(unittest.TestCase):
    def test_simd_and_quantized_rankings(self):
        rng = np.random.default_rng(42)
        for width in (1, 15, 16, 31, 32, 63, 64, 128, 256, 384, 385):
            docs = rng.standard_normal((97, width), dtype="f")
            docs /= np.linalg.norm(docs, axis=1, keepdims=True)
            docs[::3] = docs[1]
            db, quantized = index.DenseIndex(docs), index.Int8Index(docs)
            for q in (docs[1], -docs[1], docs[2, ::-1], np.zeros(width, dtype="f")):
                scores = docs.astype("d") @ q
                for name in (*index._retrieval.backends(), "auto"):
                    if name != "vnni":
                        ids = db.search(q, 50, backend=name)
                        np.testing.assert_allclose(
                            scores[ids], np.sort(scores)[::-1][:50], atol=1e-6
                        )
                        if not q.any():
                            np.testing.assert_array_equal(ids, np.arange(50))
                    if name in ("auto", "vnni", "scalar"):
                        np.testing.assert_array_equal(
                            quantized.search(q, 50, backend=name),
                            quantized.search(q, 50, backend="numpy"),
                        )

    def test_byte_bounds_and_dispatch(self):
        search = index._retrieval.search_int8
        docs = np.full((2, 65536), 255, dtype=np.uint8)
        docs[1] = 0
        query = np.full(65536, -128, dtype=np.int8)
        scales = np.ones(2, dtype="f")
        np.testing.assert_array_equal(search(docs, query, scales, 2), [1, 0])
        for bad in (scales[:1], scales[::-1], scales * np.nan):
            with self.assertRaises(ValueError):
                search(docs, query, bad, 1)
        with self.assertRaises(ValueError):
            search(docs, query, scales, 1, "avx2")
        with self.assertRaises(ValueError):
            index.DenseIndex(np.eye(2)).search([1, 0], backend="vnni")
        for bad in (np.zeros((1, 4)), np.ones((1, 65537)), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                index.Int8Index(bad)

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
            for snapshot in (db, index.Int8Index(db.matrix)):
                ids = list(
                    pool.map(lambda q, db=snapshot: db.search(q, 1, backend="auto")[0], db.matrix)
                )
                self.assertEqual(ids, list(range(128)))
