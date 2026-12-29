"""Phase 12a diagnostics that need the task model: question specificity and prompt transfer.

1. Specificity: TAT-QA questions were written beside their context, so many ("What was the change
   in the Total amount in 2019 from 2018?") cannot single out one excerpt in a pooled corpus.
   Gemma labels each question once; retrieval is then reported on both subsets.
2. Transfer: the Phase 10 always-stop program answers TAT-QA development questions with the
   baseline and the GEPA instructions, three independent draws each. Passages are the dense top
   three within the question's own context, which isolates generation from open-corpus recall.
   Diagnostic only: nothing here can promote a prompt set.
"""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..experiments.metrics import score
from ..experiments.report import bootstrap
from . import tatqa

SCALE_WORD = re.compile(r"\s*(?:millions?|billions?|thousands?|percent)\b", re.IGNORECASE)
UNSIGNED_NUMBER = re.compile(r"\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+")


def to_number(text: str) -> float | None:
    """'$(1,234.5)' -> -1234.5, '12%' -> 12.0; None when the text is not a single number."""
    text = SCALE_WORD.sub("", text.strip().rstrip(".")).strip()
    if not text:
        return None
    has_currency = text[0] in "$€£¥"
    if has_currency:
        text = text[1:].strip()
    has_percent = text.endswith("%")
    if has_percent:
        text = text[:-1].strip()
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1].strip()
        if not has_percent and text.endswith("%"):
            text = text[:-1].strip()
    elif text.startswith("-"):
        negative, text = True, text[1:].strip()
    else:
        negative = False
    if not has_currency and text[:1] in "$€£¥":
        text = text[1:].strip()
    if not UNSIGNED_NUMBER.fullmatch(text):
        return None
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    return -value if negative and value else value


def tatqa_score(prediction: str, answer) -> tuple[int, float]:
    """EM and F1 in the spirit of the official TAT-QA metric, without the scale term.

    Numbers match when equal after rounding to two decimals (sign included); spans use the
    project's token F1. Multi-span answers are compared as one joined string.
    """
    gold = answer if isinstance(answer, list) else [answer]
    gold_text = " ".join(str(g) for g in gold)
    if len(gold) == 1:
        target = to_number(str(gold[0]))
        if target is not None:
            value = to_number(prediction or "")
            exact = int(value is not None and round(value, 2) == round(target, 2))
            return exact, float(exact)
    return score(prediction or "", gold_text)


def subset(questions: list[dict], size: int) -> list[dict]:
    """The `size` questions with the lowest SHA-256 of their uid: fixed, order-free."""
    return sorted(questions, key=lambda q: sha256(q["id"].encode()).hexdigest())[:size]


def own_context_passages(data: Path, questions: list[dict], model: str) -> dict[str, list[str]]:
    """Dense top three among the chunks of each question's own context."""
    from ..embeddings import FastEmbedder
    from .baseline import embed

    chunks, _ = tatqa.load(data)
    digest = tatqa.corpus_sha256(chunks)
    embedder = FastEmbedder(model)
    vectors = embed(
        embedder,
        [c["text"] for c in chunks],
        data / f"vectors-{model.split('/')[-1]}-{digest[:12]}.npy",
    )
    by_doc: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        by_doc.setdefault(chunk["doc"], []).append(index)
    query_vectors = embedder.embed_queries([q["question"] for q in questions])
    passages = {}
    for q, vector in zip(questions, query_vectors, strict=True):
        local = by_doc[q["doc"]]
        order = np.argsort(-(vectors[local] @ vector), kind="stable")[:3]
        passages[q["id"]] = [chunks[local[j]]["text"] for j in order]
    return passages


def specificity_signature():
    import dspy

    class QuestionSpecificity(dspy.Signature):
        """A search index holds thousands of short excerpts (tables and paragraphs) from the
        annual reports of many different companies. Decide whether this question, read on its
        own, could single out the excerpt it was written about. Answer true when it names a
        company, product, brand, person, lawsuit, plan, segment or another term particular to
        one company's report. Answer false when it asks about a generic line item or concept
        (revenue, total, operating expenses, interest income, cash equivalents) with nothing
        tying it to one company; years alone do not identify a report."""

        question: str = dspy.InputField()
        identifies_source: bool = dspy.OutputField()

    return QuestionSpecificity


def label_specificity(data: Path, output: Path, ledger: Path, cap: float, split: str = "dev"):
    """One Gemma label per question; written to specificity.json.

    Labels describe the question text only (no answers or retrieval), so protocol finance-12b
    labels the test questions too, before any test scoring.
    """
    import dspy

    from ..experiments.spending import MeteredGemma
    from ..reasoning.optimize import TASK_MODEL
    from ..reasoning.provider import Abstain, DSPyProvider

    _, questions = tatqa.load(data)
    predictor = dspy.Predict(specificity_signature())
    meter = MeteredGemma(
        DSPyProvider(TASK_MODEL, timeout=60, max_tokens=64), ledger, cap, sized=True
    )
    provider = meter.bind(
        DSPyProvider(TASK_MODEL, timeout=60, max_tokens=64, predictors={"Spec": predictor})
    )
    labels, failures = {}, Counter()

    def one(q):
        failure = None
        for _ in range(2):  # one retry: empty or unparseable responses are provider noise
            try:
                out, _ = provider.predict("Spec", question=q["question"])
                return q["id"], bool(out["identifies_source"])
            except Abstain as exc:
                failure = str(exc)
            except Exception as exc:  # noqa: BLE001 - counted in the report, never dropped
                failure = type(exc).__name__
        return q["id"], failure

    with ThreadPoolExecutor(8) as pool:
        for uid, value in pool.map(one, questions[split]):
            if isinstance(value, bool):
                labels[uid] = value
            else:
                failures[value] += 1
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "split": split,
        "model": TASK_MODEL,
        "instructions": specificity_signature().instructions,
        "labels": labels,
        "failures": dict(failures),
        "identifying_share": sum(labels.values()) / max(len(labels), 1),
        "spend": meter.stats(),
    }
    (output / "specificity.json").write_text(json.dumps(report, indent=2))
    return report


def transfer(
    data: Path,
    output: Path,
    instructions: Path,
    ledger: Path,
    cap: float,
    size: int = 150,
    draws: int = 3,
    threads: int = 8,
    model: str = "BAAI/bge-small-en-v1.5",
):
    """Baseline vs optimized instructions on TAT-QA dev, `draws` fresh samples per arm."""
    import dspy

    from ..experiments.replay import load_instructions
    from ..experiments.spending import MeteredGemma
    from ..reasoning import optimize
    from ..reasoning.provider import DSPyProvider

    _, questions = tatqa.load(data)
    chosen = subset(questions["dev"], size)
    passages = own_context_passages(data, chosen, model)
    overrides = dict(load_instructions(instructions))
    meter = MeteredGemma(DSPyProvider(optimize.TASK_MODEL, timeout=60), ledger, cap, sized=True)
    examples = [
        dspy.Example(question=q["question"], passages=passages[q["id"]]).with_inputs(
            "question", "passages"
        )
        for q in chosen
    ]
    rows = []
    for arm in ("baseline", "optimized"):
        for draw in range(draws):
            program = optimize.build(meter, cache=False)
            if arm == "optimized":
                for name, predictor in (
                    ("DecomposeQuery", program.decompose),
                    ("GroundedAnswer", program.answer),
                ):
                    if name in overrides:
                        predictor.signature = predictor.signature.with_instructions(overrides[name])
            with ThreadPoolExecutor(threads) as pool:
                predictions = list(pool.map(lambda e, p=program: _run(p, e), examples))
            for q, pred in zip(chosen, predictions, strict=True):
                em, f1 = (
                    tatqa_score(pred.answer, q["answer"]) if pred.status == "answered" else (0, 0.0)
                )
                rows.append(
                    {
                        "id": q["id"],
                        "arm": arm,
                        "draw": draw,
                        "status": pred.status,
                        "reason": pred.reason,
                        "answer": pred.answer,
                        "em": em,
                        "f1": f1,
                        "answer_type": q["answer_type"],
                        "answer_from": q["answer_from"],
                    }
                )
            print(
                f"{arm} draw {draw}: F1 {np.mean([r['f1'] for r in rows if r['arm'] == arm and r['draw'] == draw]):.3f}",
                flush=True,
            )
    report = summarize_transfer(rows, chosen, draws)
    report.update(
        questions=len(chosen),
        draws=draws,
        passages="dense top three within the question's own context",
        instructions_sha256=sha256(instructions.read_bytes()).hexdigest(),
        spend=meter.stats(),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "transfer.json").write_text(json.dumps(report, indent=2))
    with (output / "transfer-rows.jsonl").open("w") as stream:
        stream.writelines(json.dumps(r) + "\n" for r in rows)
    return report


def _run(program, example):
    """One forward pass; unexpected errors count as abstentions with their type recorded."""
    import dspy

    try:
        return program(**example.inputs())
    except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
        return dspy.Prediction(status="error", answer="", reason=type(exc).__name__)


def summarize_transfer(rows: list[dict], questions: list[dict], draws: int) -> dict:
    def mean_by_question(arm, key, keep=lambda q: True):
        return np.array(
            [
                np.mean([r[key] for r in rows if r["id"] == q["id"] and r["arm"] == arm])
                for q in questions
                if keep(q)
            ]
        )

    result = {"arms": {}, "by_answer_type": {}}
    for arm in ("baseline", "optimized"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        result["arms"][arm] = {
            "em": float(np.mean([r["em"] for r in arm_rows])),
            "f1": float(np.mean([r["f1"] for r in arm_rows])),
            "answered": float(np.mean([r["status"] == "answered" for r in arm_rows])),
            "f1_per_draw": [
                float(np.mean([r["f1"] for r in arm_rows if r["draw"] == d])) for d in range(draws)
            ],
            "reasons": dict(Counter(r["reason"] for r in arm_rows).most_common()),
        }
    delta = mean_by_question("optimized", "f1") - mean_by_question("baseline", "f1")
    result["f1_delta"] = float(delta.mean())
    result["f1_delta_ci"] = bootstrap(delta, 10000, 0, 0.95)
    for kind in ("span", "multi-span", "arithmetic", "count"):
        keep = lambda q, kind=kind: q["answer_type"] == kind
        base = mean_by_question("baseline", "f1", keep)
        if len(base):
            result["by_answer_type"][kind] = {
                "n": len(base),
                "baseline": float(base.mean()),
                "optimized": float(mean_by_question("optimized", "f1", keep).mean()),
            }
    return result
