"""FastAPI inference, retrieval, validation, telemetry, and web UI service."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from filelock import FileLock, Timeout
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .calibration import CalibrationMode, ScoreCalibratorBundle
from .controller import AnswerRequest, AnswerRun
from .embeddings import Embedder, create_embedder
from .evaluation import evaluate
from .evidence import BackendChoice, benchmark_backends, native_available
from .finance import demo as finance_demo
from .finance.search import FinanceSearch
from .operations import Limits, record_request
from .policies.base import Action, DecisionContext, PolicyDecision
from .policies.registry import DEFAULT_POLICY, build_registry
from .policies.transformer import TransformerPolicy
from .reasoning.generate import generate
from .reasoning.planner import plan
from .reasoning.provider import Abstain, Provider, Session, configured_provider
from .reranking.cross_encoder import CrossEncoder
from .retrieval import RetrievalPipeline, seed_benchmark_corpus
from .store import DecisionLogEntry, VectorStore, create_store
from .training import load_policy
from .validation import identity, load_benchmark, report_path, run_score_validation

Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Hit = tuple[Score, Score]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_id: str = DEFAULT_POLICY
    documents: tuple[Hit, Hit, Hit] = Field(
        description="Three ranked documents, each with match scores for two facts.",
        examples=[[[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]]],
    )


class Decision(BaseModel):
    model_id: str
    action: Action
    probabilities: dict[Action, Score] | None


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(
        min_length=1, max_length=1000, validation_alias=AliasChoices("query", "question")
    )
    fact_a: str | None = Field(default=None, max_length=500)
    fact_b: str | None = Field(default=None, max_length=500)
    generate_answer: bool = False
    backend: BackendChoice = "auto"
    policy_id: str = DEFAULT_POLICY
    explain: bool = True
    calibration_mode: CalibrationMode = "platt"
    top_k: int = Field(default=3, ge=3, le=10)


class FinanceSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)


class FinanceAnswerRequest(FinanceSearchRequest):
    mode: Literal["guided", "live"]


class DocumentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)
    source: str = Field(default="manual", max_length=64)


class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dim: int = Field(default=384, ge=16, le=2048)
    batches: list[int] = Field(default_factory=lambda: [1, 16, 64, 512])


@dataclass
class AppRuntime:
    checkpoint: Path | None
    model_id: str
    store: VectorStore
    embedder: Embedder
    calibrator_path: Path
    pipeline: RetrievalPipeline | None
    provider: Provider | None
    read_only: bool = False
    finance: FinanceSearch | None = None
    finance_program: Any = None
    validation_report: dict[str, Any] | None = None


def _load_or_init_calibrator(
    cal_path: Path, checkpoint: Path, embedder: Embedder
) -> tuple[ScoreCalibratorBundle | None, str, dict[str, Any] | None]:
    if not cal_path.is_file():
        return None, "unfitted", None
    calibrator = ScoreCalibratorBundle.load(cal_path)
    if calibrator.embedding_model != embedder.model_name or calibrator.identity != identity(
        embedder, load_benchmark()
    ):
        return None, "incompatible", None
    path = report_path(cal_path)
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if report and (
        report.get("checkpoint_sha256") != sha256(checkpoint.read_bytes()).hexdigest()
        or report.get("calibrator") != calibrator.to_dict()
    ):
        report = None
    return calibrator, "fitted", report


def _collect_experiments(store: VectorStore) -> dict[str, Any]:
    historical_raw = json.loads(
        files(__package__).joinpath("historical-v6.json").read_text(encoding="utf-8")
    )
    historical = evaluate(historical_raw)

    local_runs: list[dict[str, Any]] = []
    runs_dir = Path(os.getenv("RUNS_DIR", "runs"))
    if runs_dir.is_dir():
        for report_file in sorted(runs_dir.rglob("report.json")):
            try:
                data = json.loads(report_file.read_text(encoding="utf-8"))
                local_runs.append(
                    {
                        "path": str(report_file.parent),
                        "dataset": data.get("dataset"),
                        "seed": data.get("seed"),
                        "epochs": data.get("epochs"),
                        "temperature": data.get("temperature"),
                        "training": data.get("training"),
                        "matrices": data.get("matrices"),
                        "results": data.get("results"),
                    }
                )
            except (OSError, ValueError, AttributeError):
                continue

    return {
        "historical_v6": historical,
        "local_runs": local_runs,
        "logged_runs": store.list_experiment_runs(),
    }


def create_app() -> FastAPI:
    checkpoint_env = os.getenv("POLICY_CHECKPOINT")
    checkpoint_path = Path(checkpoint_env) if checkpoint_env else Path("runs/example/policy.pt")
    finance_mode = os.getenv("FINANCE_SAMPLE") == "1" or bool(os.getenv("FINANCE_SEARCH_DIR"))

    embedder = create_embedder()
    cal_path = Path(os.getenv("CALIBRATOR_PATH", "runs/calibration/calibrator.json"))
    store = create_store(dim=embedder.dim, model_name=embedder.model_name)

    checkpoint: Path | None
    checkpoint_digest: str | None
    pipeline: RetrievalPipeline | None
    if checkpoint_path.is_file() or not finance_mode:
        checkpoint = checkpoint_path
        policy, temperature = load_policy(checkpoint)
        checkpoint_digest = sha256(checkpoint.read_bytes()).hexdigest()
        model_id = "synthetic-v1:" + checkpoint_digest[:16]
        calibrator, status, validation_report = _load_or_init_calibrator(
            cal_path, checkpoint, embedder
        )
        registry = build_registry(
            TransformerPolicy(policy, temperature, model_id), checkpoint_digest
        )
        pipeline = RetrievalPipeline(
            registry=registry,
            store=store,
            embedder=embedder,
            calibrator=calibrator,
            calibration_status=status,
        )
    else:
        checkpoint = None
        checkpoint_digest = None
        model_id = "finance-only"
        validation_report = None
        pipeline = None

    runtime = AppRuntime(
        checkpoint=checkpoint,
        model_id=model_id,
        store=store,
        embedder=embedder,
        calibrator_path=cal_path,
        pipeline=pipeline,
        provider=configured_provider(),
        read_only=os.getenv("CORPUS_READ_ONLY") == "1",
        validation_report=validation_report,
    )

    def require_pipeline() -> RetrievalPipeline:
        if runtime.pipeline is None:
            raise HTTPException(503, "Decision policy checkpoint is not configured")
        return runtime.pipeline

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            if os.getenv("FINANCE_SAMPLE") == "1":
                if os.getenv("FINANCE_SEARCH_DIR") or os.getenv("FINANCE_LIVE") == "1":
                    raise ValueError("FINANCE_SAMPLE requires offline mode without a snapshot")
                runtime.finance = finance_demo.sample_search()
            elif root := os.getenv("FINANCE_SEARCH_DIR"):
                runtime.finance = FinanceSearch.load(
                    Path(root),
                    os.getenv("FINANCE_SEARCH_BACKEND", "auto"),
                    model_sha256=os.getenv("FINANCE_MODEL_SHA256") or None,
                )
            if os.getenv("FINANCE_LIVE") == "1":
                if runtime.finance is None:
                    raise ValueError("FINANCE_LIVE=1 requires FINANCE_SEARCH_DIR")
                runtime.finance_program = finance_demo.live_program()
            if (
                runtime.pipeline is not None
                and not runtime.read_only
                and os.getenv("SEED_CORPUS_ON_START", "1") == "1"
                and runtime.store.count_documents() == 0
            ):
                seed_benchmark_corpus(runtime.store, runtime.embedder)
            yield
        finally:
            runtime.finance_program = None
            runtime.finance = None
            runtime.store.close()

    app = FastAPI(
        title="Learned Retrieval Policy · Adaptive Retrieval Service",
        version="2.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.middleware("http")(record_request)
    limits = Limits()
    limited = [Depends(limits.check)]
    encoder = CrossEncoder()

    @app.get("/v1/traces/{request_id}")
    def trace(request_id: UUID):
        result = store.answer_trace(str(request_id))
        if not result:
            raise HTTPException(404, "Trace unavailable")
        return result

    @app.post("/v1/answer", dependencies=limited)
    def answer(req: AnswerRequest, request: Request) -> dict[str, Any]:
        active_pipeline = require_pipeline()
        try:
            return AnswerRun(req, active_pipeline, runtime.provider, encoder).run(
                request_id=request.state.request_id, shadow=True
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/v1/finance/search", dependencies=limited)
    def finance_search(req: FinanceSearchRequest) -> dict[str, Any]:
        if runtime.finance is None:
            raise HTTPException(503, "Finance search is not configured")
        return runtime.finance.search(req.question)

    @app.post("/v1/finance/answer", dependencies=limited)
    def finance_answer(req: FinanceAnswerRequest) -> dict[str, Any]:
        if runtime.finance is None:
            raise HTTPException(503, "Finance search is not configured")
        if req.mode == "live" and runtime.finance_program is None:
            raise HTTPException(503, "Live finance answers are disabled")
        if (
            req.mode == "guided"
            and req.question not in finance_demo.examples(runtime.finance).values()
        ):
            raise HTTPException(422, "Choose one of the guided questions")
        return finance_demo.respond(
            runtime.finance, req.question, req.mode, runtime.finance_program
        )

    @app.get("/health")
    def health():
        provenance = getattr(runtime.finance, "provenance", {})
        return {
            "status": "ready",
            "model_id": runtime.model_id,
            "store": runtime.store.store_kind,
            "documents": runtime.store.count_documents(),
            "embedding_model": runtime.embedder.model_name,
            "embedding_dim": runtime.embedder.dim,
            "policy_configured": runtime.pipeline is not None,
            "calibration_status": (
                runtime.pipeline.calibration[1] if runtime.pipeline is not None else "unconfigured"
            ),
            "native_available": native_available(),
            "finance_search_backend": runtime.finance.backend if runtime.finance else None,
            "finance_live": runtime.finance_program is not None,
            "finance_encoder": provenance.get("revision") or provenance.get("source"),
            "reasoning_configured": runtime.provider is not None,
            "corpus_read_only": runtime.read_only,
            "expensive_rpm": limits.rpm,
        }

    @app.get("/v1/policies")
    def list_policies() -> dict[str, Any]:
        if runtime.pipeline is None:
            return {
                "default": DEFAULT_POLICY,
                "calibration_status": "unconfigured",
                "policies": [],
            }
        return {
            "default": DEFAULT_POLICY,
            "calibration_status": runtime.pipeline.calibration[1],
            "policies": runtime.pipeline.registry.describe(),
        }

    def manual_decision(evidence: Evidence, *, explain: bool) -> PolicyDecision:
        active_pipeline = require_pipeline()
        state = DecisionContext(raw_scores=evidence.documents, policy_scores=evidence.documents)
        try:
            return active_pipeline.registry.decide(evidence.policy_id, state, explain=explain)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/v1/decide")
    def predict(evidence: Evidence) -> Decision:
        result = manual_decision(evidence, explain=False)
        return Decision(
            model_id=result.model_id, action=result.action, probabilities=result.probabilities
        )

    @app.post("/v1/decide/explain")
    def predict_explain(evidence: Evidence) -> dict[str, Any]:
        matrix = [[float(pair[0]), float(pair[1])] for pair in evidence.documents]
        t0 = time.perf_counter_ns()
        result = manual_decision(evidence, explain=True)
        inf_ms = (time.perf_counter_ns() - t0) / 1e6
        runtime.store.log_decision(
            DecisionLogEntry(
                mode="manual_scores",
                backend="direct",
                calibration_mode="raw",
                raw_scores=matrix,
                policy_scores=matrix,
                action=result.action,
                probabilities=result.probabilities,
                model_id=result.model_id,
                inference_ms=round(inf_ms, 3),
            )
        )
        return {
            "policy_id": evidence.policy_id,
            "model_id": result.model_id,
            "inference_ms": round(inf_ms, 3),
            "action": result.action,
            "probabilities": result.probabilities,
            "explanation": result.explanation,
        }

    @app.post("/v1/retrieve-and-decide", dependencies=limited)
    def retrieve_and_decide(req: RetrieveRequest) -> dict[str, Any]:
        active_pipeline = require_pipeline()
        session = Session(runtime.provider)
        try:
            active_pipeline.registry.active(req.policy_id)
            facets = plan(session, req.query, req.fact_a, req.fact_b)
            result = active_pipeline.retrieve_and_decide(
                query=req.query,
                fact_a=facets[0],
                fact_b=facets[1],
                backend=req.backend,
                calibration_mode=req.calibration_mode,
                top_k=req.top_k,
                policy_id=req.policy_id,
                explain=req.explain,
            )
        except Abstain as exc:
            return {"status": "abstained", "reasoning": session.trace(str(exc))}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        failure = None
        if req.generate_answer:
            try:
                if result["status"] != "decided":
                    raise Abstain("insufficient_evidence")
                result["generation"] = generate(session, req.query, facets, result["documents"])
            except Abstain as exc:
                failure = str(exc)
                result["generation"] = {"status": "abstained", "answer": None, "citations": []}
        result["reasoning"] = session.trace(failure)
        return result

    @app.get("/v1/documents")
    def list_documents(
        limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)
    ) -> dict[str, Any]:
        docs = runtime.store.list_documents(limit=limit, offset=offset)
        return {
            "total": runtime.store.count_documents(),
            "store": runtime.store.store_kind,
            "documents": [
                {
                    "id": d.id,
                    "external_id": d.external_id,
                    "title": d.title,
                    "content": d.content,
                    "source": d.source,
                    "metadata": d.metadata,
                    "created_at": d.created_at,
                }
                for d in docs
            ],
        }

    @app.post("/v1/documents", status_code=201, dependencies=limited)
    def create_document(payload: DocumentCreate) -> dict[str, Any]:
        if runtime.read_only:
            raise HTTPException(403, "Corpus is read-only")
        active_pipeline = require_pipeline()
        try:
            ids = active_pipeline.ingest_document(
                payload.title, payload.content, source=payload.source
            )
            return {"inserted_ids": ids, "chunks": len(ids)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/v1/documents/{doc_id}")
    def delete_document(doc_id: int) -> dict[str, Any]:
        if runtime.read_only:
            raise HTTPException(403, "Corpus is read-only")
        if not runtime.store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": True, "id": doc_id}

    @app.get("/v1/validation")
    def get_validation() -> dict[str, Any]:
        if runtime.validation_report is None:
            return {
                "status": "not_run",
                "calibration_status": (
                    runtime.pipeline.calibration[1]
                    if runtime.pipeline is not None
                    else "unconfigured"
                ),
                "report": None,
            }
        return {
            "status": "ready",
            "calibration_status": "fitted",
            "report": runtime.validation_report,
        }

    @app.post("/v1/validation/run", dependencies=limited)
    def trigger_validation() -> dict[str, Any]:
        active_pipeline = require_pipeline()
        assert runtime.checkpoint is not None
        try:
            with FileLock(str(runtime.calibrator_path) + ".lock", timeout=0):
                if sha256(runtime.checkpoint.read_bytes()).hexdigest() != checkpoint_digest:
                    raise HTTPException(409, "Checkpoint changed; restart the application")
                report = run_score_validation(
                    runtime.checkpoint,
                    runtime.embedder,
                    calibrator_path=runtime.calibrator_path,
                    store=runtime.store,
                )
                active_pipeline.calibration = (
                    ScoreCalibratorBundle.from_dict(report["calibrator"]),
                    "fitted",
                )
                runtime.validation_report = report
                runtime.store.save_experiment_run(
                    f"score-validation:{runtime.embedder.model_name}:{model_id}",
                    "fixed_passages",
                    report["results"],
                )
        except Timeout as exc:
            raise HTTPException(409, "Validation already running") from exc
        return {"status": "ready", "report": report}

    @app.get("/v1/experiments", dependencies=limited)
    def get_experiments() -> dict[str, Any]:
        return _collect_experiments(runtime.store)

    @app.get("/v1/telemetry")
    def get_telemetry(limit: int = Query(30, ge=1, le=100)) -> dict[str, Any]:
        return {
            "summary": runtime.store.decision_summary(),
            "recent": runtime.store.recent_decisions(limit=limit),
        }

    @app.post("/v1/benchmarks/scoring", dependencies=limited)
    def run_scoring_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        batches = tuple(max(1, min(b, 4096)) for b in req.batches[:6])
        return {
            "dim": req.dim,
            "native_available": native_available(),
            "results": benchmark_backends(dim=req.dim, batches=batches),
        }

    if find_spec("jinja2") is not None:
        from .web.router import build_web_router

        web_router, mount_static = build_web_router()
        mount_static(app)
        app.include_router(web_router)

    return app
