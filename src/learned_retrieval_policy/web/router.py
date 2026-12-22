"""Jinja2 HTML routes for the Adaptive Retrieval Web Application and Dashboard."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..evidence import native_available
from ..finance.demo import EXAMPLES
from ..policies.registry import DEFAULT_POLICY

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
    }


def build_web_router() -> tuple[APIRouter, Callable[[FastAPI], None]]:
    router = APIRouter(include_in_schema=False)

    @router.get("/", response_class=HTMLResponse)
    def playground_page(request: Request):
        ctx = _base_context(request, "playground")
        ctx["presets"] = PRESET_QUERIES
        ctx["policies"] = request.app.state.runtime.pipeline.registry.describe()
        ctx["default_policy"] = DEFAULT_POLICY
        ctx["reasoning"] = request.app.state.runtime.provider is not None
        return TEMPLATES.TemplateResponse(request, "playground.html", ctx)

    @router.get("/finance", response_class=HTMLResponse)
    def finance_page(request: Request):
        runtime = request.app.state.runtime
        return TEMPLATES.TemplateResponse(
            request,
            "finance.html",
            {
                **_base_context(request, "finance"),
                "examples": EXAMPLES,
                "finance": runtime.finance,
                "live": runtime.finance_program is not None,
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
