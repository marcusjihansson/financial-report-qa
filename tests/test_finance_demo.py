import os
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

if not all(find_spec(name) for name in ("numpy", "pydantic")):
    raise unittest.SkipTest("Requires numpy and pydantic")

from learned_retrieval_policy.finance import demo


def fixture():
    search = Mock()
    search.search.return_value = {
        "backend": "numpy_fp32",
        "passages": [
            {"id": "other:p1", "text": "Other report"},
            {
                "id": demo.TABLE,
                "text": (
                    "Fiscal years\n | 2017 | 2018\nUSD in thousands\n"
                    "Total net revenue | $100 | $175\nCosts\nFees\nBitcoin costs | 0 | 50"
                ),
            },
        ],
    }
    return search


class DemoTests(unittest.TestCase):
    def test_guided_resolves_retrieved_values_by_year_without_provider(self):
        provider = Mock()
        for label, expected in (("Calculate", "75"), ("Look up", "50")):
            response = demo.respond(fixture(), demo.EXAMPLES[label], "guided", provider)
            self.assertEqual(response["answer"], expected)
            self.assertEqual(response["evidence"][0]["passage"], 2)
            self.assertEqual(response["evidence"][0]["chunk"], demo.TABLE)
        provider.assert_not_called()

    def test_missing_year_and_missing_report(self):
        search = fixture()
        result = demo.respond(search, demo.EXAMPLES["Missing year"], "guided")
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["reason"], "missing_year")
        search.search.return_value["passages"].pop()
        result = demo.respond(search, demo.EXAMPLES["Calculate"], "guided")
        self.assertEqual(result["reason"], "missing_support")
        self.assertNotIn("answer", result)

    def test_no_implicit_live_calls(self):
        search = fixture()
        with self.assertRaises(ValueError):
            demo.respond(search, "Other question", "guided", Mock())
        with self.assertRaises(RuntimeError):
            demo.respond(search, "Other question", "live")
        search.search.assert_not_called()
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}), self.assertRaises(ValueError):
            demo.live_program()

    def test_live_preserves_citations_and_distinguishes_budget_failure(self):
        with patch.object(demo.endtoend, "_run_one") as run:
            run.return_value.toDict.return_value = {
                "status": "answered",
                "answer": "50",
                "evidence": [{"chunk": demo.TABLE}],
            }
            result = demo.respond(fixture(), "Question", "live", Mock())
            self.assertEqual(result["evidence"][0]["chunk"], demo.TABLE)
            self.assertEqual([c["kind"] for c in run.call_args.args[2]], ["paragraph", "table"])
            run.return_value.toDict.return_value = {"status": "abstained", "reason": "spend_cap"}
            result = demo.respond(fixture(), "Question", "live", Mock())
            self.assertEqual(result["status"], "error")
            self.assertNotIn("answer", result)
