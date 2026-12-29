"""End-to-end finance answers: retrieval arm x answer program, repeated draws, paired comparison.

Arms differ only in which five chunks the answer program sees:
- `base`: top five of the pooled corpus by bge-small-en-v1.5 (sentence-transformers, pinned);
- `tuned`: top five by the Phase 12b fine-tuned model (seed 0);
- `own`: top five (base model) within the question's own context, a generation ceiling.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from ..experiments.report import bootstrap
from . import artifacts, tatqa
from .answer import BUDGET, OPTIMIZABLE, answer, signatures
from .finetune import BASE, BASE_REVISION
from .transfer import subset, tatqa_score

K = 5
TASK_MODEL = "openrouter/google/gemma-4-31b-it"
TUNED = Path("runs/finance/tuned-s0")
TUNED_SHA256 = "0a49be6fb0ff228472678d54fc3a7de3538ec3a8c314db5943d38b5fc618dba0"


def _model(arm: str):
    from sentence_transformers import SentenceTransformer

    if arm == "tuned":
        if artifacts.PUBLIC["files"][artifacts.WEIGHTS] != TUNED_SHA256:
            raise ValueError("Unexpected fine-tuned weights")
        artifacts.download(TUNED)
        model = SentenceTransformer(str(TUNED), device="cpu", local_files_only=True)
    else:
        model = SentenceTransformer(BASE, revision=BASE_REVISION, device="cpu")
    model.max_seq_length = 512
    return model


def retrieve(data: Path, arm: str, queries: list[dict], cache: Path) -> dict[str, list[str]]:
    """Top-K chunk ids per question for one arm; corpus vectors cached per model."""
    chunks, _ = tatqa.load(data)
    model = _model("base" if arm == "own" else arm)
    name = "tuned-s0" if arm == "tuned" else "base"
    path = cache / f"vectors-st-{name}-{tatqa.corpus_sha256(chunks)[:12]}.npy"
    if path.is_file():
        vectors = np.load(path)
    else:
        vectors = model.encode(
            [c["text"] for c in chunks], batch_size=64, normalize_embeddings=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
    asked = model.encode([q["question"] for q in queries], normalize_embeddings=True)
    ids = [c["id"] for c in chunks]
    out = {}
    for q, vector in zip(queries, asked, strict=True):
        scores = vectors @ vector
        if arm == "own":
            local = [i for i, c in enumerate(chunks) if c["doc"] == q["doc"]]
            order = sorted(local, key=lambda i: (-scores[i], i))[:K]
        else:
            order = np.argsort(-scores, kind="stable")[:K].tolist()
        out[q["id"]] = [ids[i] for i in order]
    return out


def build(meter, cache: bool = False, *, trace: bool = False, timeout: float | None = 120.0):
    """DSPy module: plan and answer predictors are optimizable; the verifier is frozen."""
    import dspy

    from ..reasoning.provider import Abstain, DSPyProvider, Session

    sigs = signatures()

    class Shared:
        """Shared by every candidate copy; holds the meter and the frozen verifier."""

        def __init__(self, meter, verifier):
            self.meter, self.verifier = meter, verifier

        def __deepcopy__(self, memo):
            return self

    class FinanceProgram(dspy.Module):
        def __init__(self):
            super().__init__()
            self.plan = dspy.Predict(sigs["PlanFinance"])
            self.answer = dspy.Predict(sigs["FinanceAnswer"])
            self.shared = Shared(meter, dspy.Predict(sigs["VerifyFinance"]))

        def forward(self, question, chunks):
            provider = self.shared.meter.bind(
                DSPyProvider(
                    TASK_MODEL,
                    timeout=60,
                    cache=cache,
                    predictors={
                        "PlanFinance": self.plan,
                        "FinanceAnswer": self.answer,
                        "VerifyFinance": self.shared.verifier,
                    },
                )
            )
            session = Session(
                provider,
                deadline=monotonic() + timeout if timeout is not None else None,
                remaining_calls=BUDGET["lm_calls"],
                remaining_tokens=BUDGET["completion_tokens"],
            )
            try:
                out = answer(session, question, chunks)
                result = {"status": "answered", "reason": "stop", **out}
            except Abstain as exc:
                result = {"status": "abstained", "answer": "", "reason": str(exc)}
            if trace:
                result["calls"] = session.calls
            return dspy.Prediction(**result)

    return FinanceProgram()


def apply_instructions(program, instructions: dict[str, str] | None):
    for name, predictor in (("PlanFinance", program.plan), ("FinanceAnswer", program.answer)):
        if instructions and name in instructions:
            predictor.signature = predictor.signature.with_instructions(instructions[name])
    return program


def load_instructions(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    data = json.loads(path.read_text())["instructions"]
    if not set(data) <= set(OPTIMIZABLE):
        raise ValueError(f"Only {OPTIMIZABLE} can be overridden")
    return data


def _run_one(program, question, chunks):
    import dspy

    try:
        return program(question=question, chunks=chunks)
    except Exception as exc:  # noqa: BLE001 - recorded as an abstention with its type
        return dspy.Prediction(status="error", answer="", reason=type(exc).__name__)


def run(
    data: Path,
    output: Path,
    arms: list[str],
    split: str,
    size: int,
    draws: int,
    ledger: Path,
    cap: float,
    instructions: Path | None = None,
    cache: bool = False,
    threads: int = 8,
) -> dict:
    """Score each arm `draws` times on the first `size` questions by SHA-256 of uid."""
    from ..experiments.spending import MeteredGemma
    from ..reasoning.provider import DSPyProvider

    chunks, questions = tatqa.load(data)
    by_id = {c["id"]: c for c in chunks}
    chosen = subset([q for q in questions[split] if q["gold"]], size)
    overrides = load_instructions(instructions)
    meter = MeteredGemma(DSPyProvider(TASK_MODEL, timeout=60), ledger, cap, sized=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    retrieved = {arm: retrieve(data, arm, chosen, data.parent / "finance") for arm in arms}
    for arm in arms:
        for draw in range(draws):
            program = apply_instructions(build(meter, cache=cache), overrides)
            jobs = [(q, [by_id[c] for c in retrieved[arm][q["id"]]]) for q in chosen]
            with ThreadPoolExecutor(threads) as pool:
                preds = list(
                    pool.map(lambda job, p=program: _run_one(p, job[0]["question"], job[1]), jobs)
                )
            for (q, context), pred in zip(jobs, preds, strict=True):
                em, f1 = (
                    tatqa_score(pred.answer, q["answer"]) if pred.status == "answered" else (0, 0.0)
                )
                docs = sorted({e["chunk"].split(":")[0] for e in pred.get("evidence") or []})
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
                        "kind": pred.get("kind"),
                        "expression": pred.get("expression"),
                        "answer_type": q["answer_type"],
                        "answer_from": q["answer_from"],
                        "gold_retrieved": bool(set(q["gold"]) & {c["id"] for c in context}),
                        "context_retrieved": any(c["doc"] == q["doc"] for c in context),
                        "wrong_context": pred.status == "answered" and docs != [q["doc"]],
                    }
                )
            done = [r for r in rows if r["arm"] == arm and r["draw"] == draw]
            print(
                f"{arm} draw {draw}: F1 {np.mean([r['f1'] for r in done]):.3f}, "
                f"answered {np.mean([r['status'] == 'answered' for r in done]):.2f}",
                flush=True,
            )
    with (output / "rows.jsonl").open("w") as stream:
        stream.writelines(json.dumps(r) + "\n" for r in rows)
    report = {
        "split": split,
        "questions": len(chosen),
        "draws": draws,
        "arms": {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in arms},
        "instructions_sha256": sha256(instructions.read_bytes()).hexdigest()
        if instructions
        else None,
        "spend": meter.stats(),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def summarize(rows: list[dict]) -> dict:
    answered = [r for r in rows if r["status"] == "answered"]
    return {
        "f1": float(np.mean([r["f1"] for r in rows])),
        "em": float(np.mean([r["em"] for r in rows])),
        "answered": len(answered) / len(rows),
        "f1_when_answered": float(np.mean([r["f1"] for r in answered])) if answered else None,
        "wrong_context_when_answered": (
            float(np.mean([r["wrong_context"] for r in answered])) if answered else None
        ),
        "gold_retrieved": float(np.mean([r["gold_retrieved"] for r in rows])),
        "reasons": dict(Counter(r["reason"] for r in rows).most_common()),
        "by_answer_type": {
            t: float(np.mean([r["f1"] for r in rows if r["answer_type"] == t]))
            for t in sorted({r["answer_type"] for r in rows})
        },
    }


def paired(rows: list[dict], baseline: str, candidate: str, keep=None) -> dict:
    """Per-question F1 averaged over draws, then a paired bootstrap of candidate - baseline."""

    def means(arm):
        acc: dict[str, list[float]] = {}
        for r in rows:
            if r["arm"] == arm and (keep is None or keep(r["id"])):
                acc.setdefault(r["id"], []).append(r["f1"])
        return {k: float(np.mean(v)) for k, v in acc.items()}

    a, b = means(baseline), means(candidate)
    keys = sorted(a.keys() & b.keys())
    diffs = np.array([b[k] - a[k] for k in keys])
    return {
        "n": len(keys),
        baseline: float(np.mean([a[k] for k in keys])),
        candidate: float(np.mean([b[k] for k in keys])),
        "delta": float(diffs.mean()),
        "ci": bootstrap(diffs, 10000, 0, 0.95),
    }
