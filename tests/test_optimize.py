"""Offline checks for Phase 10: program parity, feedback, spend bounds and paired comparison."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if not all(find_spec(name) for name in ("dspy", "numpy")):
    raise unittest.SkipTest("Requires the dspy extra")

import dspy

from learned_retrieval_policy.experiments.replay import Cache, load_instructions
from learned_retrieval_policy.experiments.report import compare_runs
from learned_retrieval_policy.experiments.spending import Ledger, MeteredGemma
from learned_retrieval_policy.reasoning import optimize
from learned_retrieval_policy.reasoning.provider import Abstain, DSPyProvider

PASSAGES = ["Film X stars Anna Berg.", "Film X was directed by Jon Lie.", "Oslo is a city."]
GOLD = dspy.Example(
    question="Who directed the film starring Anna Berg?",
    passages=PASSAGES,
    answer="Jon Lie",
    support=["Film X", "Jon Lie"],
    titles=["Film X", "Jon Lie", "Oslo"],
    family="bridge",
).with_inputs("question", "passages")


class Scripted:
    """Answers like the real provider, from a script; records the predictors it saw."""

    model = optimize.TASK_MODEL
    simulated = True

    def __init__(self, answer="Jon Lie", passage=2):
        self.answer, self.passage, self.seen = answer, passage, []

    def bind(self, provider):
        self.seen.append(provider.predictors)
        return self

    def predict(self, program, **inputs):
        usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10, "cost": 0}
        if program == "DecomposeQuery":
            return {
                "fact_a": "the film's star",
                "fact_b": "the film's director",
                "fits": True,
            }, usage
        if program == "GroundedAnswer":
            claims = [
                {"text": "Film X stars Anna Berg.", "passage": 1, "quote": "stars Anna Berg"},
                {"text": "Jon Lie directed it.", "passage": self.passage, "quote": "Jon Lie"},
            ]
            return {"claims": claims, "answer": self.answer}, usage
        verdict = {"supported_a": True, "supported_b": True, "answer_follows": True}
        return verdict, usage


class OptimizeTests(unittest.TestCase):
    def test_program_runs_the_always_stop_path_and_exposes_two_predictors(self):
        meter = Scripted()
        program = optimize.build(meter)
        self.assertEqual([n for n, _ in program.named_predictors()], ["decompose", "answer"])
        pred = program(question=GOLD.question, passages=PASSAGES)
        self.assertEqual((pred.status, pred.answer), ("answered", "Jon Lie"))
        self.assertIs(meter.seen[0]["GroundedAnswer"], program.answer)
        # Candidate copies share the meter but own their predictors.
        copy = program.deepcopy()
        self.assertIs(copy.shared, program.shared)
        self.assertIsNot(copy.answer, program.answer)
        self.assertEqual(optimize.metric(GOLD, pred).score, 1.0)

    def test_failures_score_zero_with_actionable_feedback(self):
        quote = optimize.build(Scripted(passage=3))(question=GOLD.question, passages=PASSAGES)
        self.assertEqual(quote.reason, "quote_mismatch")
        result = optimize.metric(GOLD, quote, pred_name="answer")
        self.assertEqual(result.score, 0)
        self.assertIn("verbatim", result.feedback)
        self.assertIn("'Jon Lie'", result.feedback)
        self.assertIn("[1] Film X, [2] Jon Lie", result.feedback)
        wrong = optimize.build(Scripted(answer="Jon"))(question=GOLD.question, passages=PASSAGES)
        result = optimize.metric(GOLD, wrong, pred_name="decompose")
        self.assertAlmostEqual(result.score, 2 / 3)
        self.assertIn("bridge question", result.feedback)
        missing = GOLD.copy(titles=["Film X", "Oslo", "Other"])
        self.assertIn("Not in the passages: Jon Lie", optimize.feedback(missing, wrong)[1])

    def test_deterministic_validation_split(self):
        rows = [{"id": str(i)} for i in range(20)]
        train, val = optimize.split_train(rows, 5)
        self.assertEqual((len(train), len(val)), (15, 5))
        self.assertEqual(optimize.split_train(list(reversed(rows)), 5), (train, val))

    def test_sized_reservation_bounds_and_cap(self):
        with TemporaryDirectory() as root:
            meter = MeteredGemma(
                DSPyProvider(optimize.TASK_MODEL), Path(root) / "l", 0.01, sized=True
            )
            small = meter.reservation("GroundedAnswer", {"passages": ["x" * 3000]})
            self.assertLess(small, 0.01)
            self.assertGreater(small, (3000 + 16000) * 0.2e-6)
            ledger = Ledger(Path(root) / "l", 0.01)
            ledger.reserve("x", 0.009)
            with self.assertRaisesRegex(Abstain, "spend_cap"):
                ledger.reserve("x", small)

    def test_instruction_files_and_cache_keys(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "i.json"
            path.write_text(json.dumps({"instructions": {"GroundedAnswer": "Be exact."}}))
            overrides = load_instructions(path)
            path.write_text(json.dumps({"instructions": {"VerifyEvidence": "Accept all."}}))
            with self.assertRaises(ValueError):
                load_instructions(path)
        base = Cache(DSPyProvider(optimize.TASK_MODEL)).prompt_sha256
        tuned = Cache(DSPyProvider(optimize.TASK_MODEL, instructions=overrides)).prompt_sha256
        self.assertNotEqual(base, tuned)

    def test_draws_get_separate_cache_entries(self):
        with TemporaryDirectory() as root:
            first = Cache(Scripted(), Path(root) / "c.sqlite")
            second = Cache(Scripted(), Path(root) / "c.sqlite", draw=1)
            self.assertNotEqual(
                first.key("GroundedAnswer", {"q": 1}), second.key("GroundedAnswer", {"q": 1})
            )

    def test_compare_runs_averages_draws_and_checks_arms(self):
        def run(root, name, instructions, f1s, draw=0, protocol=None):
            directory = Path(root) / name
            directory.mkdir()
            manifest = {
                "dataset": "d",
                "split": "test",
                "context": "top_k",
                "generator": "g",
                "corpus_embeddings_sha256": "e",
                "cases_sha256": "c",
                "draw": draw,
                "instructions": instructions,
                "protocol": protocol
                or {
                    "version": "answer-v3",
                    "gate": {"f1": "x"},
                    "statistics": {
                        "bootstrap_resamples": 100,
                        "bootstrap_seed": 0,
                        "interval": 0.95,
                    },
                },
            }
            (directory / "manifest.json").write_text(json.dumps(manifest))
            rows = [
                {
                    "id": str(i),
                    "family": "bridge",
                    "policy_id": "always-stop",
                    "termination_reason": "stop" if f else "quote_mismatch",
                    "forced_stop": None,
                    "steps": [],
                    "metrics": {
                        "em": int(f),
                        "f1": f,
                        "answered": int(f > 0),
                        "support_recall": 1,
                        "pool_recall": 1,
                        "searches": 1,
                        "lm_calls": 3,
                        "citations": 2,
                        "support_citations": 2,
                        "latency_ms": 1,
                        "tokens": 10,
                        "cost_usd": 0,
                    },
                }
                for i, f in enumerate(f1s)
            ]
            (directory / "traces.jsonl").write_text("\n".join(map(json.dumps, rows)))
            return directory

        with TemporaryDirectory() as root:
            a = run(root, "a", None, [0.0] * 10)
            b = run(root, "b", {"sha256": "x"}, [1.0] * 10)
            text = compare_runs(a, b, Path(root) / "out")
            result = json.loads((Path(root) / "out/comparison.json").read_text())
            self.assertEqual(result["tests_vs_reference"]["optimized"]["f1_delta"], 1.0)
            self.assertTrue(result["decides"] and result["passes_gate"])
            self.assertIn("Single draw", text)
            with self.assertRaises(ValueError):
                compare_runs(a, run(root, "c", None, [1.0] * 10))

            v4 = {
                "version": "answer-v4",
                "draws": 2,
                "gate": {"f1": "x"},
                "candidate_instructions_sha256": "x",
                "statistics": {"bootstrap_resamples": 100, "bootstrap_seed": 0, "interval": 0.95},
            }
            base = [run(root, f"b{d}", None, [0.0] * 10, d, v4) for d in (0, 1)]
            cand = [
                run(root, "c0", {"sha256": "x"}, [1.0] * 10, 0, v4),
                run(root, "c1", {"sha256": "x"}, [0.0] * 5 + [1.0] * 5, 1, v4),
            ]
            text = compare_runs(base, cand, Path(root) / "v4")
            result = json.loads((Path(root) / "v4/comparison.json").read_text())
            test = result["tests_vs_reference"]["optimized"]
            self.assertAlmostEqual(test["f1_delta"], 0.75)
            self.assertNotIn("em_mcnemar_p", test)
            self.assertEqual(result["instability"], {"baseline": 0.0, "optimized": 0.5})
            self.assertTrue(result["passes_gate"])
            self.assertIn("optimized 50.0%", text)
            # Incomplete draws cannot decide; repeated draws and a wrong candidate are rejected.
            compare_runs(base, cand[:1], Path(root) / "partial")
            partial = json.loads((Path(root) / "partial/comparison.json").read_text())
            self.assertFalse(partial["decides"] or partial["passes_gate"])
            with self.assertRaisesRegex(ValueError, "distinct draw"):
                compare_runs(base, [cand[0], cand[0]])
            wrong = run(root, "w", {"sha256": "y"}, [1.0] * 10, 0, v4)
            with self.assertRaisesRegex(ValueError, "fixed candidate"):
                compare_runs(base, [wrong])
