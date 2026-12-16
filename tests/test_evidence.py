import unittest
from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("Requires numpy")

import numpy as np

from learned_retrieval_policy.evidence import (
    benchmark_backends,
    native_available,
    pack_unit_vectors,
    score_evidence,
)


class EvidenceTests(unittest.TestCase):
    def test_pack_and_score_numpy_and_optional_cpp_agree(self):
        rng = np.random.default_rng(7)
        for dim in (128, 384):
            docs = rng.standard_normal((4, 3, dim)).astype(np.float32)
            facts = rng.standard_normal((4, 2, dim)).astype(np.float32)
            packed = pack_unit_vectors(docs, facts)
            self.assertEqual(packed.shape, (4, 5, dim))
            self.assertTrue(packed.flags["C_CONTIGUOUS"])

            np_res = score_evidence(docs, facts, backend="numpy")
            self.assertEqual(np_res.backend_used, "numpy")
            self.assertEqual(np_res.scores.shape, (4, 3, 2))
            self.assertTrue(((np_res.scores >= 0.0) & (np_res.scores <= 1.0)).all())

            if native_available():
                cpp_res = score_evidence(docs, facts, backend="cpp")
                self.assertEqual(cpp_res.backend_used, "cpp")
                np.testing.assert_allclose(cpp_res.scores, np_res.scores, atol=1e-5)

    def test_benchmark_backends_runs_at_384d(self):
        rows = benchmark_backends(dim=384, batches=(1, 8))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["numpy_us"], 0.0)
            if row["native_available"]:
                self.assertLess(row["max_abs_diff"], 1e-5)
