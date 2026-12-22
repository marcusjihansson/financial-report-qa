import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "httpx", "fastapi")):
    raise unittest.SkipTest("Requires train and serve extras")

import httpx

from learned_retrieval_policy.api import create_app
from learned_retrieval_policy.reasoning.generate import generate
from learned_retrieval_policy.reasoning.planner import plan, reformulate
from learned_retrieval_policy.reasoning.provider import Abstain, Session
from learned_retrieval_policy.training import experiment

QUESTION = "Where is the Cedar Museum and when does it open?"
FACETS = ("Cedar Museum location", "Cedar Museum opening time")
TEXT = "The Cedar Museum is in Oslo. It opens at 9 am."
DOCS = [{"id": 42, "content": TEXT}]


class FakeProvider:
    model = "offline-fixture"
    simulated = True

    def __init__(self):
        self.responses = {
            "DecomposeQuery": {"fits": True, "fact_a": FACETS[0], "fact_b": FACETS[1]},
            "GroundedAnswer": {
                "claims": [
                    {"text": "It is in Oslo.", "passage": 1, "quote": "in Oslo"},
                    {"text": "It opens at 9 am.", "passage": 1, "quote": "opens at 9 am"},
                ],
                "answer": "Oslo, 9 am",
            },
            "VerifyEvidence": {"supported_a": True, "supported_b": True, "answer_follows": True},
            "ReformulateQuery": {"query": "Cedar Museum visiting hours"},
        }

    def predict(self, program, **inputs):
        output = self.responses[program]
        if isinstance(output, Exception):
            raise output
        return output, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeProvider()
        self.session = Session(self.fake)

    def test_planning_overrides_and_reformulation(self):
        self.assertEqual(plan(Session(None), QUESTION, *FACETS), FACETS)
        self.assertEqual(plan(self.session, QUESTION, "City"), ("City", FACETS[1]))
        self.assertEqual(
            reformulate(self.session, QUESTION, FACETS[1]), "Cedar Museum visiting hours"
        )
        for result in ({"fits": False}, {"fits": True, "fact_a": "City?", "fact_b": "city"}):
            self.fake.responses["DecomposeQuery"] = result
            with self.assertRaisesRegex(Abstain, "not_two_facets"):
                plan(self.session, QUESTION)

    def test_reject_invalid_support_before_verifier(self):
        claims = self.fake.responses["GroundedAnswer"]["claims"]
        for changes, reason in (
            ({"passage": 0}, "unknown_citation"),
            ({"passage": 42}, "unknown_citation"),
            ({"text": "It is in Oslo [42]."}, "embedded_citation"),
            ({"quote": "in Paris"}, "quote_mismatch"),
        ):
            with patch.dict(claims[0], changes), self.assertRaisesRegex(Abstain, reason):
                generate(self.session, QUESTION, FACETS, DOCS)
        claims.pop()
        with self.assertRaisesRegex(Abstain, "missing_support"):
            generate(self.session, QUESTION, FACETS, DOCS)
        self.assertEqual({c["program"] for c in self.session.calls}, {"GroundedAnswer"})

    def test_malformed_output_has_explicit_reason(self):
        class AdapterParseError(Exception):
            pass

        self.fake.responses["GroundedAnswer"] = AdapterParseError("raw model text")
        with self.assertRaisesRegex(Abstain, "invalid_output"):
            generate(self.session, QUESTION, FACETS, DOCS)
        self.assertEqual(self.session.calls[-1]["failure"], "invalid_output")
        self.assertNotIn("raw model text", str(self.session.calls))

    def test_exact_quote_does_not_prove_entailment(self):
        self.fake.responses["GroundedAnswer"]["claims"][0]["text"] = "It is in Paris."
        self.fake.responses["VerifyEvidence"]["supported_a"] = False
        with self.assertRaisesRegex(Abstain, "unsupported_claim"):
            generate(self.session, QUESTION, FACETS, DOCS)
        offline = generate(self.session, QUESTION, FACETS, DOCS, verify_support=False)
        self.assertEqual(offline["status"], "unverified")


class ReasoningAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_question_only_grounding_and_failure_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment(root, 42, 1)
            with patch.dict(
                os.environ,
                DSPY_MODEL="",
                EMBEDDING_BACKEND="hash",
                DATABASE_URL="",
                POLICY_CHECKPOINT=str(root / "policy.pt"),
                CALIBRATOR_PATH=str(root / "cal.json"),
            ):
                app = create_app()
            runtime = app.state.runtime
            first = runtime.pipeline.ingest_document(QUESTION, TEXT)[0]
            for other in ("oceans", "forests", "mountains"):
                runtime.pipeline.ingest_document(other, other)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:

                async def request(**extra):
                    response = await client.post(
                        "/v1/retrieve-and-decide",
                        json={"question": QUESTION, "generate_answer": True, "top_k": 4, **extra},
                    )
                    return response.raise_for_status().json()

                self.assertEqual((await request())["reasoning"]["failure"], "provider_disabled")
                runtime.provider = fake = FakeProvider()
                answer = await client.post(
                    "/v1/answer",
                    json={
                        "question": QUESTION,
                        "policy_id": "always-stop",
                        "search_mode": "hybrid",
                    },
                )
                body = answer.raise_for_status().json()
                self.assertEqual(body["status"], "answered")
                self.assertEqual(body["steps"][0]["before"][0], first)
                self.assertEqual(body["citations"][0]["document_id"], first)
                request_id = answer.headers["x-request-id"]
                self.assertEqual(request_id, body["request_id"])
                trace = (await client.get(f"/v1/traces/{request_id}")).raise_for_status().json()
                self.assertEqual(trace["citation_ids"], [first, first])
                self.assertEqual(trace["steps"], body["steps"])
                self.assertIn("heuristic", trace["steps"][0]["shadow"])
                self.assertNotIn("Oslo", str(trace))
                self.assertNotIn(QUESTION, str(trace))
                if find_spec("jinja2"):
                    page = await client.get(f"/traces?run={request_id}")
                    self.assertIn(f"Cited document IDs:</strong> {first}", page.text)
                    self.assertIn("Reported cost:\n    unavailable", page.text)
                self.assertEqual(body["initial_search"]["ranks"][0]["bm25"], 1)
                self.assertEqual(len(body["usage"]["calls"]), 3)
                rejected = await client.post(
                    "/v1/answer", json={"question": QUESTION, "policy_id": "laya"}
                )
                self.assertEqual(rejected.status_code, 422)
                result = await request()
                self.assertEqual(result["generation"]["status"], "answered")
                self.assertEqual(result["generation"]["citations"][0]["document_id"], first)
                self.assertTrue(result["reasoning"]["simulated"])
                self.assertEqual(
                    [c["total_tokens"] for c in result["reasoning"]["calls"]], [30] * 3
                )
                fake.responses["GroundedAnswer"]["claims"][0]["passage"] = 4
                result = await request()
                self.assertEqual(result["reasoning"]["failure"], "unknown_citation")
                self.assertIsNone(result["generation"]["answer"])
                fake.responses["DecomposeQuery"] = TimeoutError("private details")
                result = await request()
                self.assertEqual(result["status"], "abstained")
                self.assertEqual(result["reasoning"]["failure"], "provider_timeout")
                self.assertNotIn("private details", str(result))
                manual = await request(fact_a=FACETS[0], fact_b=FACETS[1], generate_answer=False)
                self.assertEqual(manual["reasoning"]["calls"], [])
                self.assertEqual(manual["status"], "decided")
