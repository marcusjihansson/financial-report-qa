import unittest
from importlib.util import find_spec
from threading import Event
from unittest.mock import Mock

if not all(find_spec(name) for name in ("torch", "fastapi")):
    raise unittest.SkipTest("Requires train and serve extras")

import numpy as np
from pydantic import ValidationError

from learned_retrieval_policy.controller import AnswerRequest, AnswerRun
from learned_retrieval_policy.policies.heuristic import AlwaysStop, JointCoverage
from learned_retrieval_policy.policies.registry import PolicyRegistry, Registration
from learned_retrieval_policy.retrieval import RetrievalPipeline
from learned_retrieval_policy.store import DocumentInput, InMemoryVectorStore
from tests.test_reasoning import FACETS, QUESTION, TEXT, FakeProvider


class FixtureEmbedder:
    model_name = "fixture"
    dim = 3

    def embed_queries(self, texts):
        vectors = {FACETS[0]: [1, 0, 0], FACETS[1]: [0, 1, 0], QUESTION: [0, 0, 1]}
        matrix = np.array([vectors.get(text, [1, 1, 0]) for text in texts], dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryVectorStore(3, "fixture")
        registry = PolicyRegistry(
            Registration("joint", "Joint", JointCoverage()),
            Registration("stop", "Stop", AlwaysStop()),
            Registration("shadow", "Shadow", AlwaysStop(), status="shadow"),
        )
        self.pipeline = RetrievalPipeline(
            registry=registry, store=self.store, embedder=FixtureEmbedder(), calibrator=None
        )
        self.provider = FakeProvider()
        self.encoder = Mock(model_id="fixture-encoder")

    def seed(self, distractors):
        self.store.upsert_documents(
            [DocumentInput("other", "irrelevant") for _ in range(distractors)]
            + [DocumentInput("museum", TEXT)],
            np.array([[0, 0, 1]] * distractors + [[1, 1, 0]]),
        )

    def answer(self, policy="joint", **kwargs):
        req = AnswerRequest(
            question=QUESTION, policy_id=policy, fact_a=FACETS[0], fact_b=FACETS[1], **kwargs
        )
        return AnswerRun(req, self.pipeline, self.provider, self.encoder).run()

    def test_retrieve_stop_new_evidence_and_private_trace(self):
        self.seed(10)
        result = self.answer()
        # The new hit enters rank three (last context slot); joint coverage then reranks it up.
        self.assertEqual([s["executed"] for s in result["steps"]], ["retrieve", "rerank", "stop"])
        self.assertEqual(result["status"], "answered")
        self.assertIsNone(result["forced_stop"])
        self.assertEqual(result["citations"][0]["document_id"], 11)
        after = result["steps"][0]["after"]
        self.assertEqual(len(set(after)), 10)
        self.assertEqual(after[2], 11)
        self.assertEqual(after[:2], result["steps"][0]["before"][:2])
        self.assertEqual(after, result["steps"][1]["before"])
        self.assertEqual(result["steps"][2]["before"][0], 11)
        rank_one = self.answer(context="rank_one")
        self.assertEqual(rank_one["steps"][0]["after"][0], 11)
        self.assertEqual(rank_one["context_size"], 1)
        trace = self.store.answer_trace(result["request_id"])
        self.assertEqual(trace["steps"], result["steps"])
        for text in (QUESTION, TEXT, FACETS[0], result["answer"]):
            self.assertNotIn(text, str(trace))

    def test_rerank_stop_and_fallback(self):
        self.seed(2)
        for failure, reason in (
            (ImportError(), "reranker_unavailable"),
            (TimeoutError(), "reranker_timeout"),
        ):
            self.encoder.rank.side_effect = failure
            result = self.answer(reranker="cross_encoder")
            self.assertEqual(result["steps"][0]["fallback"], reason)
            self.assertEqual([s["executed"] for s in result["steps"]], ["rerank", "stop"])
            self.assertEqual(result["citations"][0]["document_id"], 3)

    def test_empty_and_complementary_passages_abstain(self):
        self.assertEqual(self.answer()["termination_reason"], "insufficient_evidence")
        self.store.upsert_documents(
            [
                DocumentInput("a", "in Oslo"),
                DocumentInput("b", "opens at 9 am"),
                DocumentInput("c", "irrelevant"),
            ],
            np.eye(3)[[2, 1, 0]],
        )
        result = self.answer("stop")
        self.assertEqual(result["termination_reason"], "quote_mismatch")
        self.assertFalse(result["citations"])

    def test_cycles_and_exhaustion(self):
        self.seed(2)
        self.encoder.rank.side_effect = lambda q, docs: docs
        # Non-executable actions answer from the current context; verification still gates it.
        cycle = self.answer(reranker="cross_encoder")
        self.assertEqual(cycle["forced_stop"], "repeated_state")
        self.assertEqual(len(cycle["steps"]), 1)
        result = self.answer(budget={"policy_calls": 1})
        self.assertEqual(result["forced_stop"], "policy_budget")
        self.assertEqual(result["steps"][0]["executed"], "stop")
        self.assertEqual(result["steps"][0]["recommended"], "rerank")
        # Generation ran on the forced context and the quote check rejected passage one.
        self.assertEqual(result["termination_reason"], "quote_mismatch")
        self.assertIn("GroundedAnswer", [c["program"] for c in result["usage"]["calls"]])
        self.assertEqual(
            self.answer(budget={"lm_calls": 1})["termination_reason"], "lm_call_budget"
        )
        self.assertEqual(
            self.answer(budget={"completion_tokens": 10})["termination_reason"], "token_budget"
        )
        with self.assertRaises(ValidationError):
            self.answer(budget={"policy_calls": 4})
        with self.assertRaisesRegex(ValueError, "shadow"):
            self.answer("shadow")

    def test_repeat_query_and_no_new_hits(self):
        self.seed(3)
        for reason in ("no_new_evidence", "repeated_query"):
            if reason == "repeated_query":
                self.provider.responses["ReformulateQuery"]["query"] = QUESTION.upper()
            result = self.answer()
            self.assertEqual(result["forced_stop"], reason)
            self.assertEqual(result["steps"][0]["executed"], "stop")
            self.assertEqual(result["search_mode"], "dense")
        self.provider.responses["ReformulateQuery"] = {"query": ""}
        self.assertEqual(self.answer()["forced_stop"], "invalid_reformulation")

    def test_reformulation_sees_previous_queries(self):
        self.seed(10)
        seen = []
        original = self.provider.predict

        def spy(program, **inputs):
            if program == "ReformulateQuery":
                seen.append(inputs["previous_queries"])
            return original(program, **inputs)

        self.provider.predict = spy
        self.answer()
        self.assertEqual(seen, [[QUESTION]])

    def test_deadline_limits_blocking_provider(self):
        self.seed(2)
        gate = Event()
        self.provider.predict = lambda *a, **k: gate.wait(2)
        try:
            result = self.answer(budget={"timeout_seconds": 0.1})
            self.assertEqual(result["termination_reason"], "timeout")
            self.assertLess(result["duration_ms"], 1000)
        finally:
            gate.set()
