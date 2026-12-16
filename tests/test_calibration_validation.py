import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(name) for name in ("numpy", "torch")):
    raise unittest.SkipTest("Requires train extra")

import numpy as np

from learned_retrieval_policy.calibration import ScoreCalibratorBundle
from learned_retrieval_policy.embeddings import HashEmbedder
from learned_retrieval_policy.training import experiment
from learned_retrieval_policy.validation import load_benchmark, run_score_validation


class CalibrationValidationTests(unittest.TestCase):
    def test_benchmark_has_disjoint_topic_families(self):
        bench = load_benchmark()
        cal = set(bench["splits"]["calibration"])
        test = set(bench["splits"]["test"])
        self.assertEqual(cal & test, set())
        self.assertGreaterEqual(len(bench["documents"]), 30)
        self.assertGreaterEqual(len(bench["queries"]), 20)

    def test_calibrator_mappers_stay_bounded_and_monotone(self):
        raw = np.array([0.1, 0.2, 0.35, 0.45, 0.65, 0.75, 0.85, 0.95])
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        bundle = ScoreCalibratorBundle.fit(raw, labels, embedding_model="test")
        grid = np.linspace(0.0, 1.0, 21)
        for mode in ("raw", "affine", "platt", "isotonic"):
            out = bundle.transform(grid, mode=mode)
            self.assertTrue(((out >= 0.0) & (out <= 1.0)).all())
            self.assertTrue(np.all(np.diff(out) >= -1e-6), f"{mode} not monotone")

    def test_run_score_validation_end_to_end(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment(root / "train", seed=42, epochs=1)
            report = run_score_validation(
                root / "train" / "policy.pt",
                HashEmbedder(dim=384),
                output_dir=root / "cal",
            )
            self.assertTrue((root / "cal" / "calibrator.json").is_file())
            self.assertTrue((root / "cal" / "validation_report.json").is_file())
            for method in ("always-stop", "raw", "affine", "platt", "isotonic"):
                self.assertIn(method, report["results"])
