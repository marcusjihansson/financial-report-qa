import asyncio
import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "httpx", "fastapi", "jinja2")):
    raise unittest.SkipTest("Requires train and app extras")

import httpx

from learned_retrieval_policy.api import create_app
from learned_retrieval_policy.training import experiment
from learned_retrieval_policy.web.reports import reports
from learned_retrieval_policy.web.traces import comparison


class OperationsTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        experiment(cls.root / "train", seed=42, epochs=1)

    def app(self, **overrides):
        with patch.dict(
            os.environ,
            {
                "POLICY_CHECKPOINT": str(self.root / "train/policy.pt"),
                "CALIBRATOR_PATH": str(self.root / "calibrator.json"),
                "DATABASE_URL": "",
                "EMBEDDING_BACKEND": "hash",
                "FINANCE_LIVE": "0",
                "FINANCE_SEARCH_DIR": "",
                "REPLAY_TRACES": "",
                "EXPENSIVE_RPM": "1",
                "CORPUS_READ_ONLY": "1",
                **overrides,
            },
        ):
            return create_app()

    def client(self, app):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def test_public_sample(self):
        from learned_retrieval_policy.finance.demo import SAMPLE_QUESTIONS

        with patch.dict(
            os.environ, {"FINANCE_SAMPLE": "1", "FINANCE_LIVE": "0", "FINANCE_SEARCH_DIR": ""}
        ):
            app = self.app(EXPENSIVE_RPM="10")
            async with app.router.lifespan_context(app), self.client(app) as c:
                self.assertIn("Synthetic example", (await c.get("/finance")).text)
                for label, expected in (
                    ("Calculate", "2420"),
                    ("Look up", "$182"),
                    ("Missing year", None),
                ):
                    response = await c.post(
                        "/v1/finance/answer",
                        json={"mode": "guided", "question": SAMPLE_QUESTIONS[label]},
                    )
                    result = response.raise_for_status().json()
                    self.assertEqual(result["backend"], "sample_hash")
                    self.assertEqual(result.get("answer"), expected)
                    if not expected:
                        self.assertEqual(result["reason"], "missing_year")
                self.assertFalse((await c.get("/health")).json()["finance_live"])

    async def test_corpus_and_admission(self):
        app = self.app()
        async with app.router.lifespan_context(app), self.client(app) as c:
            self.assertEqual((await c.get("/health")).json()["documents"], 0)
            self.assertNotIn('id="doc-form"', (await c.get("/corpus")).text)
            self.assertEqual(
                (
                    await c.post("/v1/documents", json={"title": "Test", "content": "Private"})
                ).status_code,
                403,
            )
            self.assertEqual((await c.delete("/v1/documents/1")).status_code, 403)
            with patch("learned_retrieval_policy.operations.monotonic", return_value=10) as clock:
                responses = await asyncio.gather(
                    *(c.post("/v1/finance/search", json={"question": "Private"}) for _ in range(6))
                )
                self.assertEqual(sorted(r.status_code for r in responses), [429] * 5 + [503])
                self.assertEqual(
                    next(r for r in responses if r.status_code == 429).headers["Retry-After"], "60"
                )
                clock.return_value = 70
                self.assertEqual(
                    (await c.post("/v1/finance/search", json={"question": "Other"})).status_code,
                    503,
                )
            self.assertEqual((await c.get("/v1/telemetry?limit=-1")).status_code, 422)

    async def test_replay_and_concurrent_reads(self):
        path = self.root / "traces.jsonl"
        row = {
            "id": "example",
            "request_id": "r",
            "status": "abstained",
            "context": "top_k",
            "termination_reason": "missing_support",
            "embedding_model": "fixture",
            "calibration_status": "unfitted",
            "duration_ms": 1,
            "citation_ids": [],
            "usage": {"cost": None, "lm_calls": 1},
            "steps": [],
        }
        rows = []
        for action in ("stop", "retrieve"):
            step = {
                "round": 1,
                "before": [1, 2],
                "after": [1, 2],
                "recommended": action,
                "executed": "stop",
                "duration_ms": 1,
                "calibration_mode": "raw",
            }
            rows.append({**row, "policy_id": action, "steps": [step]})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        app = self.app(REPLAY_TRACES=str(path))
        async with app.router.lifespan_context(app), self.client(app) as c:
            with self.assertLogs("uvicorn.error", level="INFO") as events:
                responses = await asyncio.gather(*(c.get("/traces?case=example") for _ in range(8)))
            self.assertEqual(len({r.headers["x-request-id"] for r in responses}), 8)
            self.assertTrue(all("Disagreement" in r.text for r in responses))
            self.assertNotIn("example", str(events.output))
            self.assertIn("No live requests", (await c.get("/traces")).text)
            self.assertIn("Trace unavailable", (await c.get("/traces?case=missing")).text)
        rows[1]["steps"][0]["before"].reverse()
        self.assertEqual(comparison(rows), [])
        path.write_text("invalid")
        restarted = self.app(REPLAY_TRACES=str(path))
        async with restarted.router.lifespan_context(restarted), self.client(restarted) as c:
            self.assertIn("Could not read", (await c.get("/traces")).text)

    def test_artifact_values_and_missing_reports(self):
        runtime = self.app().state.runtime
        self.addCleanup(runtime.store.close)
        cards = {c["title"]: c for c in reports(runtime)}
        data = json.loads(Path("results/finance/test-report.json").read_text())
        card = cards["End-to-end · Finance"]
        self.assertEqual(card["n"], data["questions"])
        self.assertEqual(card["values"]["tuned"], data["arms"]["tuned"]["f1"])
        self.assertEqual(cards["Oracle headroom"]["n"], 79)
        self.assertTrue(cards["Live retrieval"]["unavailable"])
        self.assertTrue(any(c.get("unavailable") for c in reports(runtime, self.root)))
