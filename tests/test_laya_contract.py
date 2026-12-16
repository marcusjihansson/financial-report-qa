import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("httpx"):
    raise unittest.SkipTest("Requires serve extra")

import json
from hashlib import sha256

import httpx

from learned_retrieval_policy.policies.laya import LayaShadow, compare_archive, mask
from learned_retrieval_policy.policies.laya_state import OPTIONS, question


class LayaTests(unittest.TestCase):
    def test_wire_and_temperature(self):
        criteria = dict.fromkeys(OPTIONS, "fixture")
        digest = sha256(json.dumps(["test", criteria]).encode()).hexdigest()

        def respond(req):
            if req.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "model_id": "test",
                        "fitted": True,
                        "temperature": 2,
                        "backend": "torch",
                    },
                )
            self.assertEqual((req.method, req.url.path), ("POST", "/v1/systemone"))
            body = json.loads(req.content)
            self.assertEqual(body["state"], "archived")
            self.assertEqual(list(body["questions"]["next_action"]["criteria"]), list(OPTIONS))
            distribution = {
                "stop": 0.1,
                "escalate": 0.5,
                "retrieve": 0.2,
                "traverse": 0.15,
                "rerank": 0.05,
            }
            return httpx.Response(
                200,
                json={
                    "model": "test",
                    "answers": {"next_action": {"type": "choice", "distribution": distribution}},
                },
            )

        with (
            patch("learned_retrieval_policy.policies.laya_state.PROMPT_SHA256", digest),
            httpx.Client(
                base_url="http://127.0.0.1", transport=httpx.MockTransport(respond)
            ) as client,
        ):
            shadow = LayaShadow(
                client,
                "test",
                dict(reversed(list(criteria.items()))),
                checkpoint_sha256="a" * 64,
                temperature=2,
            )
            result = shadow.probe("archived", "stop")
            self.assertTrue(result["disagreement"])
            self.assertAlmostEqual(result["probabilities"]["retrieve"], 4 / 7)
            rows = [
                {
                    "state_rich": "archived",
                    "probs": {"retrieve": 16 / 21, "rerank": 1 / 21, "stop": 4 / 21},
                }
            ]
            replay = next(compare_archive(shadow, rows, 1))
            self.assertTrue(replay["parity"])
            self.assertNotIn("archived", str(replay))
            with patch.object(client, "get", side_effect=httpx.ReadTimeout("private")):
                failure = shadow.probe("archived", "stop")
                self.assertEqual(failure["failure"], "ReadTimeout")
                self.assertNotIn("private", str(failure))

    def test_reject_wrong_prompt_and_mass(self):
        rounded = dict.fromkeys(OPTIONS, 0.2)
        rounded["stop"] = 0.1999
        self.assertAlmostEqual(sum(mask(rounded).values()), 1)
        with self.assertRaises(ValueError):
            question("unknown", dict.fromkeys(OPTIONS, "placeholder"))
        for value in (0, -1, float("nan"), float("inf"), "1"):
            distribution = dict.fromkeys(OPTIONS, 0)
            distribution.update(retrieve=value, escalate=1)
            with self.assertRaises(ValueError):
                mask(distribution)
