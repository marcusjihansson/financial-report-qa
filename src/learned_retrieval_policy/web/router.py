"""Jinja2 HTML routes for the Adaptive Retrieval Web Application and Dashboard."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..evidence import native_available
from ..finance.demo import examples
from ..policies.registry import DEFAULT_POLICY
from .reports import reports
from .traces import comparison, load_replay

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))

PRESET_QUERIES = [
    {
        "label": "Stop · pgvector HNSW",
        "query": "How does pgvector perform fast cosine similarity search in PostgreSQL?",
        "fact_a": "pgvector cosine distance operator <=>",
        "fact_b": "HNSW index with vector_cosine_ops",
    },
    {
        "label": "Rerank · Transformer Attention",
        "query": "Which row of the attention matrix explains the policy's decision?",
        "fact_a": "classification head reads only the rank-1 output state",
        "fact_b": "row zero of the 3x3 attention matrix shows attention to ranks 1, 2, and 3",
    },
    {
        "label": "Retrieve · Missing Fact (FlashAttention)",
        "query": "How does LoRA combine with cosine decay and FlashAttention?",
        "fact_a": "AdamW with cosine learning rate decay",
        "fact_b": "FlashAttention memory-efficient fused CUDA kernel",
    },
]


def _base_context(request: Request, active: str) -> dict:
    runtime = request.app.state.runtime
    return {
        "request": request,
        "active": active,
        "model_id": runtime.model_id,
        "store_kind": runtime.store.store_kind,
        "doc_count": runtime.store.count_documents(),
        "embedding_model": runtime.embedder.model_name,
        "native_available": native_available(),
        "read_only": runtime.read_only,
    }


def build_web_router() -> tuple[APIRouter, Callable[[FastAPI], None]]:
    router = APIRouter(include_in_schema=False)
    replay = {}
    replay_error = None
    if path := os.getenv("REPLAY_TRACES"):
        try:
            replay = load_replay(path)
        except (OSError, ValueError, TypeError, KeyError):
            replay_error = "Could not read the configured replay file."

    @router.get("/reports", response_class=HTMLResponse)
    def reports_page(request: Request):
        runtime = request.app.state.runtime
        return TEMPLATES.TemplateResponse(
            request,
            "reports.html",
            {
                **_base_context(request, "reports"),
                "cards": reports(runtime),
                "calibration": (
                    runtime.pipeline.calibration[1]
                    if runtime.pipeline is not None
                    else "unconfigured"
                ),
            },
        )

    @router.get("/traces", response_class=HTMLResponse)
    def traces_page(request: Request, run: UUID | None = None, case: str | None = None):
        store = request.app.state.runtime.store
        recent = store.recent_answers()
        rows = []
        if case is not None:
            rows = replay.get(case, [])
        elif run is not None or recent:
            trace = store.answer_trace(str(run) if run else recent[0]["request_id"])
            if trace:
                rows = [trace]
        return TEMPLATES.TemplateResponse(
            request,
            "traces.html",
            {
                **_base_context(request, "traces"),
                "recent": recent,
                "rows": rows,
                "cases": list(replay),
                "case": case,
                "run": run,
                "error": replay_error,
                "comparisons": comparison(rows) if case is not None else [],
            },
        )

    @router.get("/", response_class=HTMLResponse)
    def playground_page(request: Request):
        runtime = request.app.state.runtime
        ctx = _base_context(request, "playground")
        ctx["presets"] = PRESET_QUERIES
        ctx["policies"] = runtime.pipeline.registry.describe() if runtime.pipeline else []
        ctx["policy_configured"] = runtime.pipeline is not None
        ctx["default_policy"] = DEFAULT_POLICY
        ctx["reasoning"] = runtime.provider is not None
        return TEMPLATES.TemplateResponse(request, "playground.html", ctx)

    @router.get("/finance", response_class=HTMLResponse)
    def finance_page(request: Request):
        runtime = request.app.state.runtime
        return TEMPLATES.TemplateResponse(
            request,
            "finance.html",
            {
                **_base_context(request, "finance"),
                "examples": examples(runtime.finance),
                "sample": runtime.finance is not None and runtime.finance.backend == "sample_hash",
                "finance": runtime.finance,
                "live": runtime.finance_program is not None,
                "cap": runtime.finance_program.shared.meter.ledger.cap
                if runtime.finance_program
                else None,
                "provenance": getattr(runtime.finance, "provenance", {}),
            },
        )

    @router.get("/validation", response_class=HTMLResponse)
    def validation_page(request: Request):
        ctx = _base_context(request, "validation")
        return TEMPLATES.TemplateResponse(request, "validation.html", ctx)

    @router.get("/dashboard", response_class=HTMLResponse)
    def dashboard_page(request: Request):
        ctx = _base_context(request, "dashboard")
        return TEMPLATES.TemplateResponse(request, "dashboard.html", ctx)

    @router.get("/corpus", response_class=HTMLResponse)
    def corpus_page(request: Request):
        ctx = _base_context(request, "corpus")
        return TEMPLATES.TemplateResponse(request, "corpus.html", ctx)

    def mount_static(app: FastAPI) -> None:
        app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    return router, mount_static
