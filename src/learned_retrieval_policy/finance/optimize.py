"""GEPA on the finance answer path (dev-only selection; never a test hypothesis).

Trains on TAT-QA train questions with the five chunks the *base* embedder retrieves from the
pooled corpus: the fine-tuned model was trained on these questions, so its retrieval of them is
optimistic. Only PlanFinance and FinanceAnswer instructions change; the verifier, the cell,
quote and answer checks and the calculator stay fixed.
"""

import json
from hashlib import sha256
from pathlib import Path

from . import tatqa
from .answer import OPTIMIZABLE
from .endtoend import build, retrieve
from .transfer import tatqa_score

REASONS = {
    "invalid_plan": "The plan was malformed: it needs 1 to 3 requirements and one of the kinds "
    "span, multi-span, arithmetic, count.",
    "insufficient_evidence": "No passages were available.",
    "missing_support": "The answer step returned no evidence and abstained.",
    "invalid_evidence": "An evidence item was malformed (requirement, passage, row, text).",
    "unknown_citation": "An evidence item cited a passage number that does not exist.",
    "unknown_cell": "A cell citation named a row that does not exist, or a row in a text passage.",
    "cell_mismatch": "A cited cell's text is not exactly one cell of the cited row.",
    "quote_mismatch": "A quote was not copied verbatim from the cited passage.",
    "uncovered_requirement": "Some requirement had no evidence item.",
    "non_numeric_evidence": "The expression used an evidence item that does not hold exactly one "
    "number.",
    "invalid_expression": "The expression was missing or used something other than evidence ids, "
    "numbers, + - * / and parentheses.",
    "math_error": "The expression divided by zero.",
    "missing_answer": "The answer was empty.",
    "invalid_answer": "The answer was too long.",
    "answer_not_in_evidence": "The answer text does not appear in the cited evidence (or the "
    "header rows of cited cells).",
    "unsupported_claim": "The verifier judged that the evidence is the wrong line item, period or "
    "context for the question.",
    "invalid_output": "The output could not be parsed into the required JSON fields.",
}


def feedback(gold, pred) -> tuple[float, str]:
    f1 = tatqa_score(pred.answer, gold.answer)[1] if pred.status == "answered" else 0.0
    reference = (
        "; ".join(map(str, gold.answer)) if isinstance(gold.answer, list) else str(gold.answer)
    )
    lines = []
    if pred.status == "answered":
        if f1 == 1:
            lines.append("Correct.")
        else:
            lines.append(f"The answer {pred.answer!r} does not match the reference {reference!r}.")
            if pred.get("expression"):
                lines.append(f"Expression used: {pred.expression}.")
    else:
        why = REASONS.get(pred.reason, f"The run stopped with reason {pred.reason!r}.")
        lines.append(f"No answer was given. {why} The reference answer is {reference!r}.")
    lines.append(f"The question's answer type is {gold.answer_type}.")
    if gold.derivation:
        lines.append(f"Reference derivation: {gold.derivation}.")
    if gold.scale:
        lines.append(f"The reference is in {gold.scale}s as reported; give the reported figure.")
    if gold.gold_passages:
        lines.append(f"The needed evidence is in passage(s) {gold.gold_passages}.")
    else:
        lines.append(
            "The needed evidence is not among the passages; they come from other companies' "
            "reports, so an answer drawn from them is wrong."
        )
    return f1, " ".join(lines)


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    import dspy

    f1, text = feedback(gold, pred)
    return dspy.Prediction(score=f1, feedback=text)


def prepare(data: Path, output: Path, size: int = 600) -> dict:
    """The `size` train questions with the lowest SHA-256 of uid, with base top-five chunks."""
    from .transfer import subset

    chunks, questions = tatqa.load(data)
    by_id = {c["id"]: c for c in chunks}
    chosen = subset([q for q in questions["train"] if q["gold"]], size)
    ranked = retrieve(data, "base", chosen, data.parent / "finance")
    rows = []
    for q in chosen:
        context = [by_id[c] for c in ranked[q["id"]]]
        rows.append(
            {
                **{
                    k: q[k]
                    for k in ("id", "question", "answer", "answer_type", "derivation", "scale")
                },
                "chunks": [{k: c[k] for k in ("id", "kind", "text")} for c in context],
                "gold_passages": [i for i, c in enumerate(context, 1) if c["id"] in q["gold"]],
            }
        )
    payload = {
        "version": "finance-gepa-v1",
        "retrieval": "base top 5, pooled corpus",
        "train": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False))
    return {"rows": len(rows), "sha256": sha256(output.read_bytes()).hexdigest()}


def examples(rows):
    import dspy

    return [
        dspy.Example(
            question=r["question"],
            chunks=r["chunks"],
            answer=r["answer"],
            answer_type=r["answer_type"],
            derivation=r["derivation"],
            scale=r["scale"],
            gold_passages=r["gold_passages"],
        ).with_inputs("question", "chunks")
        for r in rows
    ]


def optimize(
    data: Path,
    output: Path,
    ledger: Path,
    cap: float,
    max_metric_calls: int,
    threads: int = 8,
    val_size: int = 150,
    train_size: int | None = None,
):
    import dspy

    from ..experiments.spending import Ledger, MeteredGemma, metered_lm
    from ..reasoning.optimize import (
        REFLECTION_MODEL,
        REFLECTION_PRICE,
        TASK_MODEL,
        split_train,
    )
    from ..reasoning.provider import DSPyProvider
    from ..reasoning.signatures import TracedLM

    rows = json.loads(data.read_text())["train"]
    train, val = split_train(rows, val_size)
    train = train[:train_size] if train_size else train
    meter = MeteredGemma(DSPyProvider(TASK_MODEL, timeout=60), ledger, cap, sized=True)
    reflection = metered_lm(TracedLM, Ledger(ledger, cap), REFLECTION_PRICE)(
        REFLECTION_MODEL, temperature=1.0, max_tokens=16000, cache=True, num_retries=2, timeout=300
    )
    student = build(meter, cache=True)
    output.mkdir(parents=True, exist_ok=True)
    gepa = dspy.GEPA(
        metric=metric,
        max_metric_calls=max_metric_calls,
        reflection_lm=reflection,
        reflection_minibatch_size=3,
        candidate_selection_strategy="pareto",
        component_selector="round_robin",
        use_merge=True,
        num_threads=threads,
        log_dir=str(output / "gepa"),
        track_stats=True,
        seed=0,
        warn_on_score_mismatch=False,
    )
    optimized = gepa.compile(student, trainset=examples(train), valset=examples(val))
    names = {"PlanFinance": "plan", "FinanceAnswer": "answer"}
    changed = {
        name: getattr(optimized, attr).signature.instructions
        for name, attr in names.items()
        if getattr(optimized, attr).signature.instructions
        != getattr(student, attr).signature.instructions
    }
    results = optimized.detailed_results
    report = {
        "version": "finance-gepa-v1",
        "task_model": TASK_MODEL,
        "reflection_model": REFLECTION_MODEL,
        "dspy": dspy.__version__,
        "data_sha256": sha256(data.read_bytes()).hexdigest(),
        "train": len(train),
        "val": len(val),
        "max_metric_calls": max_metric_calls,
        "total_metric_calls": getattr(results, "total_metric_calls", None),
        "candidates": len(results.candidates),
        "best_idx": results.best_idx,
        "val_aggregate_scores": list(results.val_aggregate_scores),
        "baseline_val_f1": results.val_aggregate_scores[0],
        "best_val_f1": results.val_aggregate_scores[results.best_idx],
        "parents": results.parents,
        "changed": sorted(changed),
        "spend": meter.stats(),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (output / "candidates.json").write_text(
        json.dumps(
            [
                {n: p.signature.instructions for n, p in c.named_predictors()}
                for c in results.candidates
            ],
            indent=2,
        )
    )
    if changed:
        assert set(changed) <= set(OPTIMIZABLE)
        (output / "instructions.json").write_text(
            json.dumps({"source": report["version"], "instructions": changed}, indent=2)
        )
    return report
