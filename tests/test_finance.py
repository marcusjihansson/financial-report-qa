"""Offline checks for Phase 12a: TAT-QA parsing, indexed BM25, retrieval metrics and scoring."""

import unittest
from importlib.util import find_spec

from learned_retrieval_policy.finance import tatqa
from learned_retrieval_policy.search.sparse import BM25Index, bm25
from learned_retrieval_policy.store import RetrievedDocument

CONTEXT = {
    "table": {"uid": "t1", "table": [["", "2019", ""], ["Revenue", "$ 1,496.5", ""], ["", "", ""]]},
    "paragraphs": [
        {"uid": "a", "order": 1, "text": "Sales  were\nstrong."},
        {"uid": "b", "order": 2, "text": "Amounts in millions."},
    ],
    "questions": [
        {
            "uid": "q1",
            "question": "What was revenue in 2019?",
            "answer": ["$ 1,496.5"],
            "derivation": "",
            "answer_type": "span",
            "answer_from": "table-text",
            "rel_paragraphs": ["2"],
            "scale": "million",
        },
        {
            "uid": "q2",
            "question": "How were sales?",
            "answer": ["strong"],
            "derivation": "",
            "answer_type": "span",
            "answer_from": "text",
            "rel_paragraphs": ["1", "9"],
            "scale": "",
        },
    ],
}


class FinanceTests(unittest.TestCase):
    def test_parse_chunks_and_gold(self):
        chunks, questions = tatqa.parse("dev", [CONTEXT])
        self.assertEqual([c["id"] for c in chunks], ["t1:table", "t1:p1", "t1:p2"])
        self.assertEqual(chunks[0]["text"], " | 2019\nRevenue | $ 1,496.5")
        self.assertEqual(chunks[1]["text"], "Sales were strong.")
        self.assertEqual(questions[0]["gold"], ["t1:p2", "t1:table"])
        # Gold paragraphs that do not exist are dropped; text answers have no table.
        self.assertEqual(questions[1]["gold"], ["t1:p1"])

    def test_indexed_bm25_matches_reference(self):
        texts = [
            "interest income rose",
            "income tax",
            "interest expense and interest income",
            "unrelated words",
            "tax tax tax income",
        ]
        docs = [
            RetrievedDocument(i, str(i), "", t, "test", {}, 0.0, None) for i, t in enumerate(texts)
        ]
        index = BM25Index(texts)
        for query in ("interest income", "tax", "nothing here"):
            self.assertEqual(
                [i for i, _ in index.search(query, 3)], [d.id for d in bm25(query, docs, 3)]
            )

    @unittest.skipUnless(find_spec("numpy"), "Requires numpy")
    def test_retrieval_metrics_and_fusion(self):
        from learned_retrieval_policy.finance.baseline import metrics, rrf

        m = metrics(["x:p1", "t1:p2", "t1:table"], ["t1:p2", "t1:table"], "t1")
        self.assertEqual((m["recall@1"], m["recall@3"], m["hit@3"]), (0.0, 1.0, 1.0))
        self.assertEqual((m["doc@1"], m["doc@3"], m["mrr@10"]), (0.0, 1.0, 0.5))
        self.assertLess(m["ndcg@10"], 1.0)
        self.assertEqual(rrf([1, 2], [2, 3]), [2, 1, 3])

    @unittest.skipUnless(find_spec("numpy"), "Requires numpy")
    def test_tatqa_scoring_and_subset(self):
        from learned_retrieval_policy.finance.transfer import (
            subset,
            tatqa_score,
            to_number,
        )

        self.assertEqual(to_number("$(1,234.5)"), -1234.5)
        self.assertEqual(to_number("($1,234.5)"), -1234.5)
        self.assertEqual(to_number("$-100"), -100.0)
        self.assertEqual(to_number("-$100"), -100.0)
        self.assertEqual(to_number("€1,200"), 1200.0)
        self.assertEqual(to_number("(12%)"), -12.0)
        self.assertEqual(to_number("1,200 thousands"), 1200.0)
        self.assertEqual(to_number("1.5 millions"), 1.5)
        for bad in ("(100", "100)", "$($100)", "12%%", "(-100)", "1,027 employees"):
            self.assertIsNone(to_number(bad))
        self.assertEqual(tatqa_score("1496.5", ["$1,496.5"]), (1, 1.0))
        self.assertEqual(tatqa_score("-2088", ["(2,088)"]), (1, 1.0))
        self.assertEqual(tatqa_score("-1234.5", ["$(1,234.5)"]), (1, 1.0))
        self.assertEqual(tatqa_score("-4049.06%", "-4049.06"), (1, 1.0))
        self.assertEqual(tatqa_score("2018", ["2019"]), (0, 0.0))
        self.assertEqual(tatqa_score("", ["2019"]), (0, 0.0))
        self.assertGreater(tatqa_score("EBIT and NPAT", ["EBIT", "NPAT"])[1], 0.5)
        rows = [{"id": str(i)} for i in range(10)]
        self.assertEqual(subset(rows, 4), subset(list(reversed(rows)), 4))


@unittest.skipUnless(find_spec("numpy"), "Requires numpy")
class FinetuneHelperTests(unittest.TestCase):
    def test_paired_gate_statistic_and_truncation(self):
        import numpy as np

        from learned_retrieval_policy.finance.finetune import _unit, paired

        base = [{"id": str(i), "recall@5": 0.0} for i in range(20)]
        tuned = [{"id": str(i), "recall@5": float(i % 2)} for i in range(20)]
        result = paired(base, list(reversed(tuned)))
        self.assertEqual((result["n"], result["delta"]), (20, 0.5))
        self.assertGreater(result["ci"][0], 0)
        only = paired(base, tuned, keep=lambda i: int(i) < 4)
        self.assertEqual((only["n"], only["tuned"]), (4, 0.5))
        truncated = _unit(np.array([[3.0, 4.0, 12.0], [0.0, 0.0, 0.0]])[:, :2])
        self.assertTrue(np.allclose(truncated[0], [0.6, 0.8]))
        self.assertTrue(np.all(np.isfinite(truncated)))
