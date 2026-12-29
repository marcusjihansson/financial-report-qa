"""Bounded answer orchestration. Only a stop decision can authorize generation."""

import re
from time import monotonic
from typing import Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .actions import merge, rerank, search
from .deadline import bounded
from .evidence import score_evidence
from .policies.base import DecisionContext
from .policies.laya_state import LIVE
from .policies.registry import DEFAULT_POLICY
from .reasoning.generate import generate
from .reasoning.planner import plan, reformulate
from .reasoning.provider import Abstain, Provider, Session
from .reranking.base import Reranker
from .retrieval import RetrievalPipeline, check_store

CONTEXT_SIZE = 3
# Limits that make further generation impossible or disallowed; everything else falls back.
HARD_LIMITS = {
    "lm_call_budget",
    "token_budget",
    "timeout",
    "spend_cap",
    "cache_miss",
    "provider_overloaded",
    "ledger_busy",
}


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_calls: int = Field(3, ge=1, le=3)
    lm_calls: int = Field(5, ge=0, le=5)
    completion_tokens: int = Field(4096, ge=0, le=8192)
    timeout_seconds: float = Field(45, gt=0, le=120)
    rerank_seconds: float = Field(3, gt=0, le=15)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    fact_a: str | None = Field(None, max_length=500)
    fact_b: str | None = Field(None, max_length=500)
    policy_id: str = DEFAULT_POLICY
    search_mode: Literal["dense", "hybrid"] = "dense"
    reranker: Literal["heuristic", "cross_encoder"] = "heuristic"
    # top_k: the generator sees the final top three; rank_one is the Phase 4 ablation.
    context: Literal["top_k", "rank_one"] = "top_k"
    budget: Budget = Field(default_factory=Budget)


def _key(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def _ids(docs):
    return [d.id for d in docs]


class AnswerRun:
    def __init__(
        self,
        request: AnswerRequest,
        pipeline: RetrievalPipeline,
        provider: Provider | None,
        encoder: Reranker,
    ):
        self.req = request
        self.pipeline = pipeline
        self.encoder = encoder if request.reranker == "cross_encoder" else None
        self.model_id = pipeline.registry.active(request.policy_id).model_id
        self.calibrator, self.calibration_status = pipeline.calibration
        self.started = monotonic()
        budget = request.budget
        self.deadline = self.started + budget.timeout_seconds
        self.session = Session(
            provider,
            deadline=self.deadline,
            remaining_calls=budget.lm_calls,
            remaining_tokens=budget.completion_tokens,
        )
        self.steps = []
        self.initial_search = {}
        self.search_calls = 0
        self.forced = None
        self.context_size = CONTEXT_SIZE if request.context == "top_k" else 1

    def fetch(self, query):
        vector = bounded(self.deadline, self.pipeline.embedder.embed_queries, [query])[0]
        self.search_calls += 1
        return bounded(
            self.deadline, search, self.pipeline.store, query, vector, self.req.search_mode
        )

    def remaining(self):
        return {
            "policy_calls": self.req.budget.policy_calls - len(self.steps),
            "lm_calls": self.session.remaining_calls,
            "completion_tokens": max(0, self.session.remaining_tokens),
            "ms": max(0, round((self.deadline - monotonic()) * 1000)),
        }

    def run(self, *, request_id=None, shadow=False):
        self.shadow = shadow
        request_id = request_id or str(uuid4())
        try:
            output = self.loop()
            reason = "stop"
        except (Abstain, TimeoutError) as exc:
            reason = str(exc) if isinstance(exc, Abstain) else "timeout"
            output = {"status": "abstained", "answer": None, "explanation": None, "citations": []}
        if self.steps:
            self.steps[-1]["termination_reason"] = reason
        usage = self.session.trace(None if reason == "stop" else reason)
        usage["policy_calls"] = len(self.steps)
        usage["search_calls"] = self.search_calls
        usage["lm_calls"] = len(self.session.calls)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
            values = [call.get(key) for call in self.session.calls]
            usage[key] = sum(values) if None not in values else None
        metadata = {
            "citation_ids": [c["document_id"] for c in output["citations"]],
            "request_id": request_id,
            "status": output["status"],
            "termination_reason": reason,
            "policy_id": self.req.policy_id,
            "model_id": self.model_id,
            "forced_stop": self.forced,
            "context": self.req.context,
            "context_size": self.context_size,
            "budget": self.req.budget.model_dump(),
            "remaining": self.remaining(),
            "duration_ms": round((monotonic() - self.started) * 1000, 2),
            "search_mode": self.req.search_mode,
            "reranker": self.req.reranker,
            "embedding_model": self.pipeline.embedder.model_name,
            "calibration_status": self.calibration_status,
            "initial_search": self.initial_search,
            "usage": usage,
            "laya": LIVE,
        }
        self.pipeline.store.save_answer_trace(request_id, metadata, self.steps)
        return {**metadata, **output, "steps": self.steps}

    def loop(self):
        req = self.req
        check_store(self.pipeline.store, self.pipeline.embedder)
        facets = plan(self.session, req.question, req.fact_a, req.fact_b)
        docs, self.initial_search = self.fetch(req.question)
        if len(docs) < 3:
            raise Abstain("insufficient_evidence")
        vectors = bounded(self.deadline, self.pipeline.embedder.embed_queries, list(facets))
        queries = {_key(req.question)}
        history = [req.question]
        seen = set()

        def answer(forced=None):
            # A non-executable action falls back to answering from the current context.
            # Verification still abstains when that context is inadequate.
            self.forced = forced
            context = docs[: self.context_size]
            return generate(
                self.session,
                req.question,
                facets,
                [{"id": d.id, "content": d.content} for d in context],
            )

        for number in range(1, req.budget.policy_calls + 1):
            ids = tuple(_ids(docs[:3]))
            if ids in seen:
                return answer("repeated_state")
            seen.add(ids)
            started = monotonic()
            raw = bounded(
                self.deadline, score_evidence, np.stack([d.embedding for d in docs[:3]]), vectors
            ).scores[0]
            mapped = self.calibrator.transform(raw, mode="platt") if self.calibrator else raw
            context = DecisionContext(
                query=req.question,
                facets=facets,
                candidates=tuple(docs),
                selected_ids=ids,
                raw_scores=tuple(map(tuple, raw.tolist())),
                policy_scores=tuple(map(tuple, mapped.tolist())),
                calibration_mode="platt" if self.calibrator else "raw",
                round_number=number,
                previous_actions=tuple(s["executed"] for s in self.steps),
                remaining_budget=req.budget.policy_calls - number,
            )
            step = {
                "round": number,
                "model_id": self.model_id,
                "before": _ids(docs),
                "recommended": None,
                "executed": None,
                "calibration_mode": context.calibration_mode,
            }
            self.steps.append(step)
            try:
                decision = bounded(
                    self.deadline, self.pipeline.registry.decide, req.policy_id, context
                )
                step["recommended"] = decision.action
                if self.shadow:
                    step["shadow"] = {
                        name: self.pipeline.registry.decide(name, context).action
                        for name in ("always-stop", "heuristic")
                        if name != req.policy_id
                    }
                if decision.action == "stop":
                    step["executed"] = "stop"
                    return answer()
                if not context.remaining_budget:
                    step.update(executed="stop", forced="policy_budget")
                    return answer("policy_budget")
                if decision.action == "retrieve":
                    try:
                        missing = facets[int(mapped[0].argmin())]
                        query = reformulate(self.session, req.question, missing, history)
                        if _key(query) in queries:
                            raise Abstain("repeated_query")
                        queries.add(_key(query))
                        history.append(query)
                        hits, search_trace = self.fetch(query)
                        docs, step["merge"] = merge(docs, hits, self.context_size)
                    except Abstain as exc:
                        if str(exc) in HARD_LIMITS:
                            raise
                        step.update(executed="stop", forced=str(exc))
                        return answer(str(exc))
                    step.update(search=search_trace, executed="retrieve")
                else:
                    docs, details = rerank(
                        req.question,
                        docs,
                        vectors,
                        self.encoder,
                        self.deadline,
                        req.budget.rerank_seconds,
                    )
                    step.update(details, executed="rerank")
            finally:
                step.update(
                    after=_ids(docs),
                    duration_ms=round((monotonic() - started) * 1000, 2),
                    remaining=self.remaining(),
                )
