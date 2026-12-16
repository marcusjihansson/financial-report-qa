import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "httpx", "pydantic")):
    raise unittest.SkipTest("Requires train and serve extras")

from learned_retrieval_policy.embeddings import HashEmbedder
from learned_retrieval_policy.experiments.counterfactuals import fork
from learned_retrieval_policy.experiments.datasets import FixtureProvider, fixture
from learned_retrieval_policy.experiments.labels import audit, label, select, summarize
from learned_retrieval_policy.experiments.replay import Cache
from learned_retrieval_policy.experiments.spending import MeteredGemma
from learned_retrieval_policy.reasoning.provider import Abstain, DSPyProvider
from learned_retrieval_policy.store import DocumentInput, InMemoryVectorStore


class CounterfactualTests(unittest.TestCase):
    def test_reference_blind_forks(self):
        docs, cases = fixture()
        docs = {k: docs[k] for k in ("museum-0", "notice-0", "notice-1")}
        embedder = HashEmbedder()
        store = InMemoryVectorStore(embedder.dim, embedder.model_name)
        ids = store.upsert_documents(
            [DocumentInput(n, b) for n, b in docs.values()],
            embedder.embed_documents([f"{n}. {b}" for n, b in docs.values()]),
        )
        args = (
            {"store": store, "embedder": embedder, "calibrator": None},
            dict(zip(ids, docs, strict=True)),
            Cache(FixtureProvider()),
            {},
        )
        case = {**cases[0], "split": "dev"}
        first = fork(case, *args)
        other = fork({**case, "answer": "wrong", "support": ["other"]}, *args)
        self.assertEqual(first["features"], other["features"])
        self.assertEqual(first["before"], other["before"])
        self.assertEqual(first["outcomes"]["stop"]["f1"], 1)
        self.assertEqual(other["outcomes"]["stop"]["f1"], 0)
        self.assertEqual(first["outcomes"]["rerank"]["searches"], 1)
        self.assertIsNone(first["outcomes"]["retrieve"])
        self.assertEqual(first["missing"]["retrieve"], "no_new_evidence")
        with self.assertRaises(ValueError):
            fork({**case, "split": "test"}, *args)
        with self.assertRaises(ValueError):
            audit([first, other], "dev", set())
        first["features"]["answer"] = "leak"
        with self.assertRaises(ValueError):
            audit([first], "dev", set())

    def test_tie_cost_missing_and_paired_gaps(self):
        same = {"f1": 0.5, "searches": 1, "support_recall": 1}
        row = {
            "id": "q",
            "split": "dev",
            "features": {},
            "heuristic": "rerank",
            "outcomes": {"stop": same, "rerank": same, "retrieve": None},
        }
        target = label(row, 0)
        self.assertEqual(target["winners"], ["stop", "rerank"])
        self.assertNotIn("retrieve", target["regret"])
        row["outcomes"]["retrieve"] = {**same, "f1": 0.54, "searches": 2}
        self.assertEqual(select([row]), 0.02)
        self.assertEqual(label(row, 0.05)["action"], "stop")
        table = summarize([row], [label(row, 0.02)])
        self.assertAlmostEqual(table["always-stop"]["oracle_gap"], 0.02)
        self.assertEqual(table["fixed-depth"]["gap_ci"], [0, 0])
        with self.assertRaises(ValueError):
            select([{**row, "split": "train"}])

    def test_concurrent_unpriced_attempts_survive_restart(self):
        with (
            TemporaryDirectory() as root,
            patch.object(DSPyProvider, "predict", side_effect=TimeoutError) as call,
        ):
            path = Path(root) / "ledger"
            provider = DSPyProvider(MeteredGemma.model)
            meter = MeteredGemma(provider, path, cap=0.06)

            def attempt(_):
                try:
                    meter.predict("P")
                except (TimeoutError, Abstain) as exc:
                    return type(exc)

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(attempt, range(4))).count(Abstain), 3)
            with self.assertRaisesRegex(Abstain, "spend_cap"):
                MeteredGemma(provider, path, cap=0.06).predict("P")
            self.assertEqual(call.call_count, 1)
