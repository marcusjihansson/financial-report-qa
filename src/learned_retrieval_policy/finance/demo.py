"""Guided local checks and explicitly enabled, metered finance answers."""

import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from ..reasoning.provider import Abstain
from . import endtoend
from .answer import check_answer, check_evidence, rows

EXAMPLES = {
    "Calculate": "How much did total net revenue increase from 2017 to 2018 in the adjusted revenue reconciliation that lists Starbucks and bitcoin costs? Use thousands of dollars.",
    "Look up": "In the adjusted revenue reconciliation with Starbucks and bitcoin costs, what were bitcoin costs in 2018, in thousands?",
    "Missing year": "What were the 2035 bitcoin costs in the adjusted revenue reconciliation with Starbucks?",
}
TABLE = "bb0dbe68ed92d4dccf6674b82b976f98:table"
SAMPLE_TABLE = "sample:payments:table"
SAMPLE_QUESTIONS = {
    "Calculate": "How much did total net revenue from payments increase from 2017 to 2018, in thousands of dollars?",
    "Look up": "What were bitcoin costs in the 2018 payments report, in thousands of dollars?",
    "Missing year": "What were bitcoin costs in the 2035 payments report?",
}
INSTRUCTIONS_SHA = "8a13b45f71b23600d0f2815da28e03845b1f5325b5d84b3cc0dccc710ea0fec6"


def budget():
    try:
        cap = float(os.getenv("FINANCE_MAX_USD", "5"))
    except ValueError:
        raise ValueError("FINANCE_MAX_USD must be a dollar amount") from None
    if not 0 < cap <= 5:
        raise ValueError("FINANCE_MAX_USD must be in (0, 5]")
    return cap


def live_program():
    """Keep live generation independent of the general playground's provider."""
    from ..experiments.spending import MeteredGemma
    from ..reasoning.provider import DSPyProvider

    if not os.getenv("OPENROUTER_API_KEY", "").strip():
        raise ValueError("FINANCE_LIVE=1 requires OPENROUTER_API_KEY")
    path = Path("results/finance/instructions.json")
    if sha256(path.read_bytes()).hexdigest() != INSTRUCTIONS_SHA:
        raise ValueError("Unexpected finance planner instructions")
    ledger = Path("runs/finance-demo/ledger.sqlite")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    meter = MeteredGemma(DSPyProvider(endtoend.TASK_MODEL, timeout=60), ledger, cap=budget())
    return endtoend.apply_instructions(
        endtoend.build(meter, trace=True), endtoend.load_instructions(path)
    )


def sample_search():
    """Fictional data for the public walkthrough. No trained encoder required."""
    from ..embeddings import HashEmbedder
    from .search import FinanceSearch

    class Encoder(HashEmbedder):
        def encode(self, question, *, normalize_embeddings):
            return self.embed_queries([question])[0]

    passages = [
        {
            "id": SAMPLE_TABLE,
            "text": (
                "Payments report | Year ended | December 31\n"
                "Line item | 2018 | 2017\n"
                "USD in thousands |  | \n"
                "Total net revenue | $8,740 | $6,320\n"
                "Processing fees | $940 | $680\n"
                "Network fees | $315 | $275\n"
                "Bitcoin costs | $182 | $154"
            ),
        },
        {
            "id": "sample:payments:p1",
            "text": "Payments include online purchases and card transactions.",
        },
        {"id": "sample:cards:p1", "text": "Card issuance expanded to three new markets."},
        {"id": "sample:fees:p1", "text": "Network fees depend on transaction volume."},
        {"id": "sample:savings:p1", "text": "Savings accounts accrue interest daily."},
        {"id": "sample:loans:p1", "text": "Loan balances are reported after loss allowances."},
    ]
    model = Encoder()
    matrix = model.embed_documents([p["text"] for p in passages])
    search = FinanceSearch(model, passages, matrix, "numpy")
    search.backend = "sample_hash"
    return search


def examples(search):
    return SAMPLE_QUESTIONS if getattr(search, "backend", None) == "sample_hash" else EXAMPLES


def guided(question, chunks, questions=EXAMPLES):
    """Hand-reviewed cell selections. Resolve values only from a retrieved table."""
    table_id = SAMPLE_TABLE if questions is SAMPLE_QUESTIONS else TABLE
    position = next((i for i, c in enumerate(chunks, 1) if c["id"] == table_id), None)
    if not position:
        raise Abstain("missing_support")
    table = rows(chunks[position - 1])
    arithmetic = question == questions["Calculate"]
    years = (
        ["2018", "2017"]
        if arithmetic
        else ["2035" if question == questions["Missing year"] else "2018"]
    )
    row = 4 if arithmetic else 7
    label = "Total net revenue" if arithmetic else "Bitcoin costs"
    requirements = [f"{label} in {year}" for year in years]
    if not table or len(table) < row or label.casefold() not in table[row - 1][0].casefold():
        raise Abstain("missing_support")
    raw = []
    for requirement, year in enumerate(years, 1):
        if year not in table[1]:
            raise Abstain("missing_year")
        col = table[1].index(year)
        if col >= len(table[row - 1]):
            raise Abstain("missing_support")
        raw.append(
            {
                "passage": position,
                "row": row,
                "requirement": requirement,
                "text": table[row - 1][col],
            }
        )
    items = check_evidence(raw, chunks, requirements)
    kind = "arithmetic" if arithmetic else "span"
    expression = "e1 - e2" if arithmetic else None
    text, value = check_answer(
        kind, {"expression": expression, "answer": items[0].text}, items, chunks
    )
    return {
        "status": "answered",
        "answer": text,
        "kind": kind,
        "requirements": requirements,
        "expression": expression,
        "value": value,
        "unit": "thousand USD",
        "evidence": [{**i.model_dump(), "chunk": table_id} for i in items],
    }


def respond(search, question, mode, program=None):
    questions = examples(search)
    if mode == "guided" and question not in questions.values():
        raise ValueError("Choose one of the guided questions")
    if mode == "live" and program is None:
        raise RuntimeError("Live finance answers are disabled")
    result = search.search(question)
    chunks = result["passages"]
    for c in chunks:
        c["kind"] = "table" if c["id"].endswith(":table") else "paragraph"
    start = perf_counter()
    if mode == "guided":
        try:
            response = guided(question, chunks, questions)
        except Abstain as exc:
            response = {"status": "abstained", "reason": str(exc)}
    elif mode == "live":
        prediction = endtoend._run_one(program, question, chunks)
        response = prediction.toDict()
        if response["status"] == "error":
            response = {"status": "error", "reason": "provider_error"}
        elif response.get("reason") in {
            "provider_error",
            "provider_timeout",
            "provider_overloaded",
            "timeout",
            "ledger_busy",
            "usage_unavailable",
            "dspy_unavailable",
            "spend_cap",
        }:
            response = {
                "status": "error",
                "reason": response["reason"],
                "calls": response.get("calls", []),
            }
        ledger = program.shared.meter.ledger
        response["budget"] = {"cap_usd": ledger.cap, "charged_usd": ledger.total()}
    else:
        raise ValueError("Unknown demo mode")
    return {**result, **response, "mode": mode, "answer_ms": (perf_counter() - start) * 1000}
