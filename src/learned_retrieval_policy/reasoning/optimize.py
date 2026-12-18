"""Phase 10: GEPA instruction optimization of the always-stop answer path.

The program reproduces the controller's always-stop path exactly: plan, the precomputed
dense top three for the question, grounded answer, independent verification. Only the
DecomposeQuery and GroundedAnswer instructions are optimizable; the verifier, quote checks
and retrieval stay frozen, so abstention cannot fall by loosening grounding. The result is
an instruction file that `replay --instructions` scores through the real controller.
"""

import json
from hashlib import sha256
from pathlib import Path

OPTIMIZABLE = ("DecomposeQuery", "GroundedAnswer")
TASK_MODEL = "openrouter/google/gemma-4-31b-it"
REFLECTION_MODEL = "openrouter/deepseek/deepseek-v4-flash-0731"
# Highest per-million price across this model's OpenRouter endpoints on 2026-12-18
# was $0.22 input / $0.66 output; reservations use a bound above both.
REFLECTION_PRICE = (0.25, 0.70)
BUDGET = {"lm_calls": 5, "completion_tokens": 4096}

REASONS = {
    "not_two_facets": "The planner rejected the question as not having two distinct "
    "requirements, so no answer was attempted.",
    "invalid_requirements": "The planner returned empty or overlong requirements.",
    "insufficient_evidence": "Retrieval returned fewer than three passages.",
    "missing_support": "The answer step returned fewer than two claims and abstained.",
    "quote_mismatch": "A claim's quote was not copied verbatim from the cited passage.",
    "unknown_citation": "A claim cited a passage number that does not exist.",
    "embedded_citation": "A claim's text contained a bracketed citation, which is not allowed.",
    "invalid_claim": "A claim was malformed; each needs text, a passage number and a quote.",
    "unsupported_claim": "The independent verifier judged that a quote does not entail its "
    "claim, or that the claim does not answer its requirement.",
    "unsupported_answer": "The verifier judged that the short answer does not follow from "
    "the two claims.",
    "missing_answer": "The short answer was empty.",
    "invalid_answer": "The short answer was malformed or too long.",
    "invalid_output": "The output could not be parsed into the required JSON fields.",
}


def feedback(gold, pred, pred_name=None):
    """Explain one outcome using the recorded reason, the reference and support titles."""
    from ..experiments.metrics import score

    f1 = score(pred.answer, gold.answer)[1] if pred.status == "answered" else 0.0
    found = [f"[{i}] {t}" for i, t in enumerate(gold.titles, 1) if t in gold.support]
    missing = [t for t in gold.support if t not in gold.titles]
    lines = []
    if pred.status == "answered":
        if f1 == 1:
            lines.append("Correct, grounded answer.")
        else:
            lines.append(
                f"The answer {pred.answer!r} does not match the reference {gold.answer!r} "
                f"(token F1 {f1:.2f}). Answers are scored by token overlap with the reference: "
                "give only the entity, number, date or yes/no."
            )
    else:
        reason = REASONS.get(pred.reason, f"The run stopped with reason {pred.reason!r}.")
        lines.append(f"No answer was given. {reason} The reference answer is {gold.answer!r}.")
    lines.append(f"Passages holding the needed facts: {', '.join(found) or 'none'}.")
    if missing:
        lines.append(
            f"Not in the passages: {', '.join(missing)}. Abstaining is correct when a fact is "
            "missing; never guess."
        )
    if pred_name == "decompose":
        lines.append(f"This is a {gold.family} question. Requirements produced: {pred.facets}.")
        if pred.reason == "not_two_facets":
            lines.append(
                "Bridge questions have two requirements: identify the intermediate entity, "
                "then ask for its property by role. Comparison questions need one requirement "
                "per compared item."
            )
    return f1, " ".join(lines)


def build(meter, cache: bool = True):
    """Construct the student module. `meter.bind(provider)` returns a metered provider.

    `cache` enables DSPy's response cache (optimization); turn it off for independent draws.
    """
    import dspy

    from . import signatures
    from .generate import generate
    from .planner import plan
    from .provider import Abstain, DSPyProvider, Session

    class Shared:
        """Shared by every GEPA candidate copy (deepcopy returns the same object)."""

        def __init__(self, value):
            self.value = value

        def __deepcopy__(self, memo):
            return self

    class AlwaysStop(dspy.Module):
        def __init__(self):
            super().__init__()
            self.decompose = dspy.Predict(signatures.DecomposeQuery)
            self.answer = dspy.Predict(signatures.GroundedAnswer)
            self.shared = Shared(meter)

        def forward(self, question, passages):
            provider = self.shared.value.bind(
                DSPyProvider(
                    TASK_MODEL,
                    timeout=60,
                    cache=cache,
                    predictors={"DecomposeQuery": self.decompose, "GroundedAnswer": self.answer},
                )
            )
            session = Session(
                provider,
                remaining_calls=BUDGET["lm_calls"],
                remaining_tokens=BUDGET["completion_tokens"],
            )
            facets = None
            try:
                facets = plan(session, question)
                if len(passages) < 3:
                    raise Abstain("insufficient_evidence")
                docs = [{"id": i, "content": text} for i, text in enumerate(passages[:3])]
                out = generate(session, question, facets, docs)
                return dspy.Prediction(
                    status="answered", answer=out["answer"], reason="stop", facets=facets
                )
            except Abstain as exc:
                return dspy.Prediction(
                    status="abstained", answer="", reason=str(exc), facets=facets
                )

    return AlwaysStop()


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    import dspy

    f1, text = feedback(gold, pred, pred_name)
    return dspy.Prediction(score=f1, feedback=text)


def examples(rows):
    import dspy

    return [
        dspy.Example(
            question=r["question"],
            passages=r["passages"],
            answer=r["answer"],
            support=r["support"],
            titles=r["titles"],
            family=r["family"],
        ).with_inputs("question", "passages")
        for r in rows
    ]


def split_train(rows, val_size):
    """Deterministic: the lowest SHA-256 of the question ID form the validation set."""
    ordered = sorted(rows, key=lambda r: sha256(r["id"].encode()).hexdigest())
    return ordered[val_size:], ordered[:val_size]


def prepare(root: Path, output: Path):
    """Precompute the dense top three per question; always-stop searches the question only."""
    from ..embeddings import create_embedder
    from ..experiments.replay import _corpus_vectors
    from ..experiments.splits import partitions
    from ..store import DocumentInput, InMemoryVectorStore

    embedder = create_embedder("fastembed")
    splits = partitions(root / "train-0.parquet", root / "hotpot-v2.json")
    payload = {"version": "phase10-always-stop-v1", "embedding": embedder.model_name}
    for split, (docs, cases) in splits.items():
        store = InMemoryVectorStore(embedder.dim, embedder.model_name)
        inputs = [DocumentInput(n, b, external_id=k) for k, (n, b) in docs.items()]
        matrix = _corpus_vectors(
            embedder, [f"{d.title}. {d.content}" for d in inputs], root / "cache-v2"
        )
        store.upsert_documents(inputs, matrix)
        queries = embedder.embed_queries([c["question"] for c in cases])
        rows = []
        for case, vector in zip(cases, queries, strict=True):
            hits = store.search(vector, 10)[:3]
            rows.append(
                {
                    **{k: case[k] for k in ("id", "family", "question", "answer", "support")},
                    "split": split,
                    "titles": [h.external_id for h in hits],
                    "passages": [h.content for h in hits],
                }
            )
        payload[split] = rows
        payload[f"{split}_cases_sha256"] = sha256(json.dumps(cases).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False))
    return {k: len(v) for k, v in payload.items() if isinstance(v, list)}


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
    from .provider import DSPyProvider
    from .signatures import TracedLM

    rows = json.loads(data.read_text())["train"]
    train, val = split_train(rows, val_size)
    train = train[:train_size] if train_size else train
    meter = MeteredGemma(DSPyProvider(TASK_MODEL, timeout=60), ledger, cap, sized=True)
    reflection = metered_lm(TracedLM, Ledger(ledger, cap), REFLECTION_PRICE)(
        REFLECTION_MODEL, temperature=1.0, max_tokens=16000, cache=True, num_retries=2, timeout=300
    )
    student = build(meter)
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
    stats = meter.stats()
    capped = stats["including_reservations_usd"] >= cap - 0.06
    baseline = {"DecomposeQuery": student.decompose, "GroundedAnswer": student.answer}
    chosen = {"DecomposeQuery": optimized.decompose, "GroundedAnswer": optimized.answer}
    changed = {
        name: chosen[name].signature.instructions
        for name in OPTIMIZABLE
        if chosen[name].signature.instructions != baseline[name].signature.instructions
    }
    results = optimized.detailed_results
    report = {
        "version": "phase10-gepa-v1",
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
        "discovery_eval_counts": results.discovery_eval_counts,
        "num_full_val_evals": results.num_full_val_evals,
        "changed": sorted(changed),
        "spend": stats,
        "spend_cap_reached": capped,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (output / "candidates.json").write_text(
        json.dumps(
            [
                {name: p.signature.instructions for name, p in c.named_predictors()}
                for c in results.candidates
            ],
            indent=2,
        )
    )
    variants = {"instructions.json": changed}
    if "GroundedAnswer" in changed and len(changed) > 1:
        variants["instructions-answer.json"] = {"GroundedAnswer": changed["GroundedAnswer"]}
    for name, instructions in variants.items():
        if instructions:
            (output / name).write_text(
                json.dumps({"source": report["version"], "instructions": instructions}, indent=2)
            )
    return report
