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
            for invalid in ([], [[-1, 0]] * 3, [[1, 2]] * 3, [[0.4]] * 3):
                response = await client.post("/v1/decide", json={"documents": invalid})
                self.assertEqual(response.status_code, 422)
