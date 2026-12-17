"""Offline checks of the DSPy 3 boundary: routing, JSON mode and reported cost."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("dspy"):
    raise unittest.SkipTest("Requires the dspy extra")

import dspy
from dspy.lm15 import Message, Response, Usage

from learned_retrieval_policy.reasoning import signatures
from learned_retrieval_policy.reasoning.provider import DSPyProvider

RAW = {
    "provider": "ExampleHost",
    "model": "google/gemma-4-31b-it",
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 1.5e-05},
}


class DSPyBoundaryTests(unittest.TestCase):
    def test_routing_travels_per_call_without_litellm(self):
        seen = {}

        class Capture:
            def __init__(self, signature):
                pass

            def __call__(self, **inputs):
                seen.update(inputs)
                raise RuntimeError("stop before any network call")

        provider = DSPyProvider("openrouter/google/gemma-4-31b-it", max_price=(0.2, 0.4))
        with patch.object(dspy, "Predict", Capture), self.assertRaises(RuntimeError):
            provider.predict("DecomposeQuery", question="q", overrides={})
        self.assertEqual(
            seen["config"],
            {
                "provider": {
                    "require_parameters": True,
                    "max_price": {"prompt": 0.2, "completion": 0.4},
                }
            },
        )

    def test_json_mode_is_forced(self):
        lm_kwargs = {}
        lm = dspy.LM("openrouter/google/gemma-4-31b-it")
        signatures.SingleCallJSON()._prepare_response_format(
            lm, lm_kwargs, signatures.GroundedAnswer
        )
        self.assertEqual(lm_kwargs["response_format"], {"type": "json_object"})

    def test_reported_cost_and_serving_provider(self):
        response = Response(
            id="r",
            model="google/gemma-4-31b-it",
            message=Message.assistant('{"fact_a": "a", "fact_b": "b", "fits": true}'),
            finish_reason="stop",
            usage=Usage(input_tokens=10, output_tokens=5),
            provider_data=RAW,
        )
        lm = signatures.TracedLM("openrouter/google/gemma-4-31b-it", cache=False)
        with patch("dspy.clients.execution._attempt") as attempt:

            def fill(lm_, candidate, backend, provider, state, results):
                from dspy.clients.call_result import CallResult

                state.result = CallResult.native(response)
                results.append(state.result)

            attempt.side_effect = fill
            lm("hello")
        self.assertEqual(lm.served["served_by"], "ExampleHost")
        self.assertEqual(lm.served["cost"], 1.5e-05)
