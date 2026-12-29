"""Offline checks for the finance answer path: cells, quotes, calculator, end-to-end logic."""

import unittest

from learned_retrieval_policy.finance import answer as fa
from learned_retrieval_policy.reasoning.provider import Abstain

TABLE = {
    "id": "t1:table",
    "kind": "table",
    "text": " | 2019 | 2018\nTotal sales | $1,496.5 | $1,202.9\nOther | (44.1) | 56.7",
}
TEXT = {"id": "t1:p1", "kind": "paragraph", "text": "Sales were strong in Europe and Asia."}
CHUNKS = [TABLE, TEXT]


class FakeSession:
    def __init__(self, plan, output, supported=True):
        self.outputs = {
            "PlanFinance": plan,
            "FinanceAnswer": output,
            "VerifyFinance": {"supported": supported},
        }
        self.seen = []

    def call(self, program, **inputs):
        self.seen.append((program, inputs))
        return self.outputs[program]


def cell(requirement, row, text, passage=1):
    return {"requirement": requirement, "passage": passage, "row": row, "text": text}


class FinanceAnswerTests(unittest.TestCase):
    def test_render_numbers_table_rows(self):
        text = fa.render(CHUNKS)
        self.assertIn("[1] (table)\nrow 1:  | 2019 | 2018\nrow 2: Total sales | $1,496.5", text[0])
        self.assertTrue(text[1].startswith("[2] (text) Sales"))

    def test_plan_checks(self):
        self.assertEqual(fa.check_plan({"requirements": [" a "], "kind": "span"}), (["a"], "span"))
        for bad in (
            {"requirements": [], "kind": "span"},
            {"requirements": ["a"] * 4, "kind": "span"},
            {"requirements": ["a"], "kind": "essay"},
        ):
            with self.assertRaisesRegex(Abstain, "invalid_plan"):
                fa.check_plan(bad)

    def test_evidence_checks(self):
        reqs = ["Total sales 2019", "Total sales 2018"]
        ok = [cell(1, 2, "$1,496.5"), cell(2, 2, "$1,202.9")]
        self.assertEqual(len(fa.check_evidence(ok, CHUNKS, reqs)), 2)
        cases = {
            "cell_mismatch": [cell(1, 2, "$1,496"), cell(2, 2, "$1,202.9")],
            "unknown_cell": [cell(1, 9, "$1,496.5"), cell(2, 2, "$1,202.9")],
            "unknown_citation": [cell(1, 2, "$1,496.5", passage=3), cell(2, 2, "$1,202.9")],
            "uncovered_requirement": [cell(1, 2, "$1,496.5")],
            "quote_mismatch": [cell(1, None, "Sales were weak", passage=2), cell(2, 2, "$1,202.9")],
            "missing_support": [],
            "invalid_evidence": [{"requirement": 1, "passage": "1", "text": "x"}],
        }
        for reason, raw in cases.items():
            with self.assertRaisesRegex(Abstain, reason):
                fa.check_evidence(raw, CHUNKS, reqs)
        zero_based = fa.check_evidence(
            [cell(0, 2, "$1,496.5"), cell(1, 2, "$1,202.9")], CHUNKS, reqs
        )
        self.assertEqual([i.requirement for i in zero_based], [1, 2])
        # A quote may span whitespace differences; cells in a text passage are unknown.
        quote = [cell(1, None, "strong in  Europe", passage=2)]
        self.assertEqual(len(fa.check_evidence(quote, CHUNKS, ["x"])), 1)
        with self.assertRaisesRegex(Abstain, "unknown_cell"):
            fa.check_evidence([cell(1, 1, "Sales", passage=2)], CHUNKS, ["x"])

    def test_calculator_is_closed(self):
        values = {"e1": 1496.5, "e2": 1202.9}
        self.assertAlmostEqual(fa.evaluate("(e1 - e2) / e2 * 100", values), 24.4076, places=3)
        self.assertEqual(fa.evaluate("-(e1 + e2) / 2", values), -1349.7)
        for bad in ("__import__('os')", "e1.real", "e1 ** 2", "e3", "[e1]", "", "e1 if 1 else 2"):
            with self.assertRaisesRegex(Abstain, "invalid_expression"):
                fa.evaluate(bad, values)
        with self.assertRaisesRegex(Abstain, "math_error"):
            fa.evaluate("e1 / (e2 - e2)", values)
        self.assertEqual(fa.format_number(24.40768), "24.41")
        self.assertEqual(fa.format_number(-293.0), "-293")

    def test_answers(self):
        items = fa.check_evidence(
            [cell(1, 3, "(44.1)"), cell(2, 3, "56.7")], CHUNKS, ["Other 2019", "Other 2018"]
        )
        text, value = fa.check_answer("arithmetic", {"expression": "e1 - e2"}, items)
        self.assertEqual((text, round(value, 1)), ("-100.8", -100.8))
        with self.assertRaisesRegex(Abstain, "non_numeric_evidence"):
            fa.check_answer("arithmetic", {"expression": "e1 - e3"}, items)
        quote = fa.check_evidence([cell(1, None, "Europe and Asia", passage=2)], CHUNKS, ["r"])
        self.assertEqual(
            fa.check_answer("multi-span", {"answer": "Europe; Asia"}, quote)[0], "Europe; Asia"
        )
        with self.assertRaisesRegex(Abstain, "answer_not_in_evidence"):
            fa.check_answer("span", {"answer": "Africa"}, quote)
        self.assertEqual(fa.check_answer("count", {"answer": "2"}, quote)[0], "2")
        self.assertEqual(fa.check_answer("count", {"answer": "0"}, quote)[0], "0")
        self.assertEqual(fa.check_answer("count", {"answer": "1,200"}, quote)[0], "1,200")
        for bad_count in ("banana", "-1", "2.5", "2%", "2 items"):
            with self.assertRaisesRegex(Abstain, "invalid_answer"):
                fa.check_answer("count", {"answer": bad_count}, quote)
        # A year answer is grounded by the cited cell's header row.
        year = fa.check_evidence([cell(1, 2, "$1,496.5")], CHUNKS, ["r"])
        self.assertEqual(fa.check_answer("span", {"answer": "2019"}, year, CHUNKS)[0], "2019")
        with self.assertRaisesRegex(Abstain, "answer_not_in_evidence"):
            fa.check_answer("span", {"answer": "2019"}, year)
        self.assertEqual(fa.number_in("1,027 employees"), 1027.0)
        self.assertEqual(fa.number_in("$ (1,234)"), -1234.0)
        self.assertIsNone(fa.number_in("49% (53%) of receivables"))

    def test_pipeline_end_to_end(self):
        plan = {"requirements": ["Total sales 2019", "Total sales 2018"], "kind": "arithmetic"}
        output = {
            "evidence": [cell(1, 2, "$1,496.5"), cell(2, 2, "$1,202.9")],
            "answer": "",
            "expression": "(e1 - e2) / e2 * 100",
        }
        session = FakeSession(plan, output)
        result = fa.answer(session, "Percentage change in total sales?", CHUNKS)
        self.assertEqual((result["answer"], result["kind"]), ("24.41", "arithmetic"))
        self.assertEqual(result["evidence"][0]["chunk"], "t1:table")
        verifier = session.seen[-1][1]["evidence"][0]
        self.assertIn('row "Total sales | $1,496.5 | $1,202.9"', verifier)
        self.assertIn('headers " | 2019 | 2018"', verifier)
        with self.assertRaisesRegex(Abstain, "unsupported_claim"):
            fa.answer(FakeSession(plan, output, supported=False), "q", CHUNKS)
