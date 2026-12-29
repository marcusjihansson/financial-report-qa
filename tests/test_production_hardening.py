"""Production hardening tests: finance-only boot, thread safety, WAL ledger, pool isolation."""

from __future__ import annotations

import os
import sqlite3
import sys
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, BoundedSemaphore, Event, Lock
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

from learned_retrieval_policy import deadline
from learned_retrieval_policy.embeddings import FastEmbedder
from learned_retrieval_policy.experiments.spending import Ledger
from learned_retrieval_policy.reasoning.provider import Abstain, Session
from learned_retrieval_policy.store import (
    DecisionLogEntry,
    DocumentInput,
    InMemoryVectorStore,
)


class InMemoryStoreConcurrencyTests(unittest.TestCase):
    def test_concurrent_mutations_and_bounded_telemetry(self):
        store = InMemoryVectorStore(dim=4, model_name="test", max_decisions=15, max_answers=10)
        rng = np.random.default_rng(7)
        base_vecs = rng.standard_normal((16, 4)).astype(np.float32)
        base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True)
        store.upsert_documents(
            [DocumentInput(f"seed-{i}", f"body {i}") for i in range(8)], base_vecs[:8]
        )

        created_doc_ids: list[int] = []
        created_decision_ids: list[int] = []
        id_lock = Lock()

        def worker(worker_id: int) -> None:
            for step in range(12):
                vec = base_vecs[(worker_id + step) % len(base_vecs)]
                doc_ids = store.upsert_documents(
                    [DocumentInput(f"w{worker_id}-{step}", f"text {step}")], vec[None, :]
                )
                with id_lock:
                    created_doc_ids.extend(doc_ids)
                hits = store.search(vec, top_k=3)
                self.assertLessEqual(len(hits), 3)
                if step % 3 == 0:
                    store.delete_document(doc_ids[0])
                dec_id = store.log_decision(
                    DecisionLogEntry(
                        mode="document_retrieval",
                        backend="numpy",
                        calibration_mode="raw",
                        raw_scores=[[0.5, 0.5]] * 3,
                        policy_scores=[[0.5, 0.5]] * 3,
                        action="stop",
                        probabilities=None,
                        model_id="test",
                    )
                )
                with id_lock:
                    created_decision_ids.append(dec_id)
                store.save_answer_trace(f"req-{worker_id}-{step}", {"status": "abstained"}, [])
                store.decision_summary()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

        self.assertEqual(len(created_doc_ids), len(set(created_doc_ids)))
        self.assertEqual(len(created_decision_ids), len(set(created_decision_ids)))
        self.assertEqual(len(store.recent_decisions(limit=100)), 15)
        self.assertEqual(store.decision_summary()["total_decisions"], 15)
        self.assertEqual(len(store._answers), 10)
        self.assertEqual(len(store.recent_answers()), 10)


class FastEmbedderConcurrencyTests(unittest.TestCase):
    def test_lazy_model_init_runs_once_under_concurrency(self):
        calls = 0
        calls_lock = Lock()

        class SlowFakeTextEmbedding:
            def __init__(self, model_name: str):
                nonlocal calls
                sleep(0.03)
                with calls_lock:
                    calls += 1
                self.model_name = model_name

        fake_module = types.ModuleType("fastembed")
        fake_module.TextEmbedding = SlowFakeTextEmbedding

        embedder = object.__new__(FastEmbedder)
        embedder.model_name = "BAAI/bge-small-en-v1.5"
        embedder.dim = 384
        embedder._lock = Lock()
        embedder._model = None

        barrier = Barrier(8)
        with patch.dict(sys.modules, {"fastembed": fake_module}):

            def fetch(_):
                barrier.wait(timeout=2)
                return embedder._get_model()

            with ThreadPoolExecutor(max_workers=8) as pool:
                models = list(pool.map(fetch, range(8)))

        self.assertEqual(calls, 1)
        self.assertEqual(len({id(m) for m in models}), 1)


class DeadlineIsolationTests(unittest.TestCase):
    def test_saturated_io_pool_fails_fast_without_starving_local_pool(self):
        release = Event()
        started = Barrier(2)

        def slow_io():
            started.wait(timeout=2)
            release.wait(timeout=2)
            return "done"

        small_slots = BoundedSemaphore(2)
        with (
            patch.object(deadline, "_io_slots", small_slots),
            ThreadPoolExecutor(max_workers=2) as small_io_pool,
            patch.object(deadline, "_io_workers", small_io_pool),
            ThreadPoolExecutor(max_workers=2) as callers,
        ):
            try:
                in_flight = [
                    callers.submit(deadline.bounded_io, monotonic() + 5, slow_io) for _ in range(2)
                ]
                # Wait until both I/O slots are occupied by slow upstream calls.
                while small_slots.acquire(blocking=False):
                    small_slots.release()
                    sleep(0.005)

                # Local CPU pool stays responsive while I/O pool is saturated.
                self.assertEqual(deadline.bounded(monotonic() + 1, lambda x: x + 1, 41), 42)

                # Excess remote I/O call fails fast instead of blocking behind hung threads.
                t0 = monotonic()
                with self.assertRaises(deadline.PoolSaturatedError):
                    deadline.bounded_io(monotonic() + 5, lambda: "never")
                self.assertLess(monotonic() - t0, 0.2)

                # Session translates saturation into an explicit Abstain reason code.
                class DummyProvider:
                    model = "dummy"
                    simulated = True

                    def predict(self, program, **inputs):
                        return {}, {}

                session = Session(DummyProvider(), deadline=monotonic() + 5)
                with self.assertRaisesRegex(Abstain, "provider_overloaded"):
                    session.call("Plan")
            finally:
                release.set()
            self.assertEqual([f.result(timeout=2) for f in in_flight], ["done", "done"])


class LedgerHardeningTests(unittest.TestCase):
    def test_wal_mode_concurrent_cap_and_busy_translation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.sqlite"
            ledger = Ledger(path, cap=0.10)
            with sqlite3.connect(path) as db:
                mode = db.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(mode.lower(), "wal")

            def reserve_one(_):
                try:
                    attempt = ledger.reserve("PlanFinance", 0.04)
                    ledger.settle(attempt, 0.04, {"cost": 0.04}, None)
                    return "ok"
                except Abstain as exc:
                    return str(exc)

            with ThreadPoolExecutor(max_workers=8) as pool:
                outcomes = list(pool.map(reserve_one, range(8)))
            self.assertEqual(outcomes.count("ok"), 2)
            self.assertEqual(outcomes.count("spend_cap"), 6)
            self.assertAlmostEqual(ledger.total(), 0.08, places=6)

            with (
                patch.object(
                    ledger,
                    "_connect",
                    side_effect=sqlite3.OperationalError("database is locked"),
                ),
                self.assertRaisesRegex(Abstain, "ledger_busy"),
            ):
                ledger.reserve("PlanFinance", 0.01)


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "httpx", "fastapi", "jinja2")),
    "Requires train and app extras",
)
class FinanceOnlyBootTests(unittest.IsolatedAsyncioTestCase):
    async def test_finance_sample_boots_without_policy_checkpoint(self):
        import httpx

        from learned_retrieval_policy.api import create_app
        from learned_retrieval_policy.finance.demo import SAMPLE_QUESTIONS

        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist.pt"
            base_env = {
                "POLICY_CHECKPOINT": str(missing),
                "CALIBRATOR_PATH": str(Path(tmp) / "calibrator.json"),
                "DATABASE_URL": "",
                "EMBEDDING_BACKEND": "hash",
                "FINANCE_LIVE": "0",
                "FINANCE_SEARCH_DIR": "",
                "REPLAY_TRACES": "",
            }
            with (
                patch.dict(os.environ, {**base_env, "FINANCE_SAMPLE": "0"}),
                self.assertRaises(FileNotFoundError),
            ):
                create_app()

            with patch.dict(os.environ, {**base_env, "FINANCE_SAMPLE": "1"}):
                app = create_app()
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://test"
                    ) as client,
                ):
                    health = (await client.get("/health")).raise_for_status().json()
                    self.assertEqual(health["model_id"], "finance-only")
                    self.assertFalse(health["policy_configured"])
                    self.assertEqual(health["finance_search_backend"], "sample_hash")
                    self.assertEqual(health["calibration_status"], "unconfigured")

                    self.assertIn("finance-only mode", (await client.get("/")).text)
                    self.assertEqual((await client.get("/reports")).status_code, 200)
                    self.assertIn("Synthetic example", (await client.get("/finance")).text)

                    ans = (
                        (
                            await client.post(
                                "/v1/finance/answer",
                                json={"mode": "guided", "question": SAMPLE_QUESTIONS["Calculate"]},
                            )
                        )
                        .raise_for_status()
                        .json()
                    )
                    self.assertEqual(ans["answer"], "2420")

                    payload = {"documents": [[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]]}
                    self.assertEqual(
                        (await client.post("/v1/decide", json=payload)).status_code, 503
                    )
                    self.assertEqual(
                        (await client.post("/v1/decide/explain", json=payload)).status_code, 503
                    )
                    self.assertEqual(
                        (
                            await client.post(
                                "/v1/retrieve-and-decide",
                                json={"query": "q", "fact_a": "a", "fact_b": "b"},
                            )
                        ).status_code,
                        503,
                    )
                    self.assertEqual(
                        (await client.post("/v1/answer", json={"question": "q"})).status_code, 503
                    )
                    self.assertEqual((await client.post("/v1/validation/run")).status_code, 503)
                    self.assertEqual((await client.get("/v1/policies")).json()["policies"], [])
