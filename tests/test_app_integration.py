import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "httpx", "fastapi", "numpy")):
    raise unittest.SkipTest("Requires train and serve extras")

import httpx
from filelock import FileLock

from learned_retrieval_policy.api import create_app
from learned_retrieval_policy.training import experiment


class AppIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_validation_corpus_and_dashboard_endpoints(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment(root / "train", seed=42, epochs=1)
            env = {
                "POLICY_CHECKPOINT": str(root / "train" / "policy.pt"),
                "CALIBRATOR_PATH": str(root / "cal" / "custom.json"),
                "EMBEDDING_BACKEND": "hash",
                "DATABASE_URL": "",
                "SEED_CORPUS_ON_START": "1",
            }
            with patch.dict(os.environ, env, clear=False):
                app = create_app()

            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    health = (await client.get("/health")).json()
                    self.assertEqual(health["status"], "ready")
                    self.assertEqual(health["store"], "in-memory")
                    self.assertGreaterEqual(health["documents"], 30)

                    # 1. Direct explain
                    exp_res = await client.post(
                        "/v1/decide/explain",
                        json={"documents": [[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]]},
                    )
                    self.assertEqual(exp_res.status_code, 200)
                    self.assertIn("explanation", exp_res.json())

                    # 2. Real document retrieval + policy decision
                    ret_res = await client.post(
                        "/v1/retrieve-and-decide",
                        json={
                            "query": "How does pgvector perform cosine similarity search?",
                            "fact_a": "pgvector cosine distance operator <=>",
                            "fact_b": "HNSW index with vector_cosine_ops",
                            "backend": "numpy",
                            "calibration_mode": "platt",
                        },
                    )
                    self.assertEqual(ret_res.status_code, 200)
                    ret_body = ret_res.json()
                    self.assertEqual(ret_body["requested_calibration_mode"], "platt")
                    self.assertEqual(ret_body["calibration_mode"], "raw")
                    self.assertEqual(ret_body["calibration_status"], "unfitted")
                    self.assertEqual(len(ret_body["documents"]), 3)
                    self.assertIn(ret_body["action"], ("stop", "retrieve", "rerank"))
                    with patch(
                        "learned_retrieval_policy.policies.transformer.explain_decision"
                    ) as explain:
                        for policy_id in ("transformer", "heuristic", "always-stop"):
                            body = {k: ret_body[k] for k in ("query", "fact_a", "fact_b")}
                            body.update(
                                policy_id=policy_id, backend="numpy", explain=False, top_k=10
                            )
                            result = (
                                await client.post("/v1/retrieve-and-decide", json=body)
                            ).json()
                            self.assertEqual(result["policy_id"], policy_id)
                            self.assertEqual(result["documents"], ret_body["documents"])
                            self.assertEqual(result["policy_scores"], ret_body["policy_scores"])
                            self.assertEqual(len(result["candidates"]), 10)
                            self.assertIsNone(result["explanation"])
                            if policy_id == "transformer":
                                self.assertEqual(result["action"], ret_body["action"])
                            else:
                                self.assertIsNone(result["probabilities"])
                        explain.assert_not_called()
                    latest = (await client.get("/v1/telemetry")).json()["recent"][0]
                    self.assertEqual(latest["model_id"], "always-stop:v1")
                    self.assertIsNone(latest["probabilities"])

                    # 3. Document ingestion + deletion
                    create_res = await client.post(
                        "/v1/documents",
                        json={
                            "title": "Custom Test Doc",
                            "content": "Custom passage about adaptive retrieval policies.",
                        },
                    )
                    self.assertEqual(create_res.status_code, 201)
                    doc_id = create_res.json()["inserted_ids"][0]
                    del_res = await client.delete(f"/v1/documents/{doc_id}")
                    self.assertEqual(del_res.status_code, 200)

                    # 4. Score calibration validation
                    with FileLock(env["CALIBRATOR_PATH"] + ".lock"):
                        busy = await client.post("/v1/validation/run")
                        self.assertEqual(busy.status_code, 409)
                    val_res = await client.post("/v1/validation/run")
                    self.assertEqual(val_res.status_code, 200)
                    self.assertEqual(val_res.json()["status"], "ready")
                    self.assertTrue(Path(env["CALIBRATOR_PATH"]).is_file())
                    report = val_res.json()["report"]
                    self.assertNotIn("lora-adapted", report["results"])
                    self.assertEqual(report["live_retrieval"]["queries"], 24)
                    self.assertNotIn("accuracy", report["live_retrieval"])
                    with patch.dict(os.environ, env):
                        reloaded = create_app()
                        self.assertEqual(reloaded.state.runtime.validation_report, report)
                        reloaded.state.runtime.store.close()
                    with (
                        patch.dict(os.environ, env),
                        patch("learned_retrieval_policy.api.create_embedder") as embed,
                    ):
                        embed.return_value.model_name = "another-384d-model"
                        embed.return_value.dim = 384
                        incompatible = create_app().state.runtime
                        self.assertEqual(incompatible.pipeline.calibration, (None, "incompatible"))
                        self.assertIsNone(incompatible.validation_report)
                        incompatible.store.close()

                    # 5. Experiments, telemetry, and live kernel benchmark
                    self.assertEqual((await client.get("/v1/experiments")).status_code, 200)
                    tel = (await client.get("/v1/telemetry")).json()
                    self.assertGreaterEqual(tel["summary"]["total_decisions"], 2)
                    bench_res = await client.post(
                        "/v1/benchmarks/scoring", json={"dim": 384, "batches": [1, 8]}
                    )
                    self.assertEqual(bench_res.status_code, 200)

                    # 6. HTML UI routes (when jinja2 is installed)
                    if find_spec("jinja2") is not None:
                        for route in (
                            "/",
                            "/validation",
                            "/dashboard",
                            "/corpus",
                            "/traces",
                            "/reports",
                        ):
                            page = await client.get(route)
                            self.assertEqual(page.status_code, 200, route)
                        self.assertIn(f"n = {report['test_queries']}", page.text)
                        recall = report["live_retrieval"]["support_recall_at_10"]
                        self.assertIn(f"{recall:.2%}", page.text)
