import unittest
from importlib.util import find_spec
from unittest.mock import Mock

if not all(find_spec(name) for name in ("torch", "numpy")):
    raise unittest.SkipTest("Requires train extra")

import numpy as np

from learned_retrieval_policy.embeddings import HashEmbedder
from learned_retrieval_policy.retrieval import RetrievalPipeline, chunk_text
from learned_retrieval_policy.store import DocumentInput, create_store


class RetrievalTests(unittest.TestCase):
    def test_early_word_break_does_not_skip_characters(self):
        text = "a" * 250 + " " + "b" * 100 + "c" * 700
        chunks = chunk_text(text)
        self.assertIn("b" * 100, "".join(chunks))
        self.assertTrue(chunks[-1].endswith("c" * 60))

    def test_short_corpus_does_not_run_policy(self):
        embedder = HashEmbedder(32)
        store = create_store("", dim=32, model_name=embedder.model_name)
        model = Mock()
        pipeline = RetrievalPipeline(
            registry=model,
            store=store,
            embedder=embedder,
            calibrator=None,
        )
        for n in range(3):
            result = pipeline.retrieve_and_decide(query="abc", fact_a="a", fact_b="b")
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertEqual(len(result["documents"]), n)
            store.upsert_documents(
                [DocumentInput("title", "body")], embedder.embed_documents(["abc"])
            )
        model.decide.assert_not_called()
        self.assertEqual(store.recent_decisions(), [])

    def test_cosine_ties_and_dimensions(self):
        store = create_store("", dim=2, model_name="test")
        docs = [DocumentInput(str(i), "text") for i in range(3)]
        store.upsert_documents(docs, np.array([[1, 0], [3, 0], [2, 1]]))
        self.assertEqual([d.id for d in store.search(np.array([1, 0]))], [1, 2, 3])
        with self.assertRaises(ValueError):
            store.upsert_documents(docs, np.ones((3, 4)))
        with self.assertRaises(ValueError):
            store.search(np.ones(4))
