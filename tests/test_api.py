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
from learned_retrieval_policy.training import experiment, predict_scores


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_loaded_once_and_scores_match_cli(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pt"
            experiment(Path(directory), 42, 1)
            scores = [0.1, 0.1, 0.9, 0.95, 0.2, 0.3]
            expected = predict_scores(checkpoint, scores)
            with patch.dict(os.environ, POLICY_CHECKPOINT=str(checkpoint)):
                app = create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = (await client.get("/health")).json()
            payload = {"documents": [scores[:2], scores[2:4], scores[4:]]}
            response = await client.post("/v1/decide", json=payload)
            self.assertEqual(response.json(), dict(expected, model_id=health["model_id"]))
            catalog = (await client.get("/v1/policies")).json()
            policies = {p["policy_id"]: p for p in catalog["policies"]}
            self.assertEqual(catalog["default"], "transformer")
            self.assertEqual(policies["transformer"]["model_id"], health["model_id"])
            self.assertEqual(len(policies["transformer"]["checkpoint_sha256"]), 64)
            explained = (await client.post("/v1/decide/explain", json=payload)).json()
            self.assertEqual(explained["action"], expected["action"])
            for name, value in expected["probabilities"].items():
                self.assertAlmostEqual(explained["probabilities"][name], value, places=5)
            for policy_id, action in (("always-stop", "stop"), ("heuristic", "rerank")):
                body = dict(payload, policy_id=policy_id)
                for route in ("/v1/decide", "/v1/decide/explain"):
                    decision = (await client.post(route, json=body)).json()
                    self.assertEqual(decision["model_id"], policies[policy_id]["model_id"])
                    self.assertEqual(decision["action"], action)
                    self.assertIsNone(decision["probabilities"])
                    self.assertNotIn("attention_matrix", decision.get("explanation", {}))
            for name in ("laya", "dspy", "unknown"):
                rejected = await client.post("/v1/decide", json=dict(payload, policy_id=name))
                self.assertEqual(rejected.status_code, 422)
            for invalid in ([], [[-1, 0]] * 3, [[1, 2]] * 3, [[0.4]] * 3):
                response = await client.post("/v1/decide", json={"documents": invalid})
                self.assertEqual(response.status_code, 422)
