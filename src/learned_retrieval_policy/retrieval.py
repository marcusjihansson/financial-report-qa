"""End-to-end document ingestion, pgvector retrieval, evidence construction, and policy inference."""

from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

import numpy as np

from .calibration import CalibrationMode, ScoreCalibratorBundle
from .embeddings import Embedder
from .evidence import BackendChoice, score_evidence
from .policies.base import DecisionContext
from .policies.registry import DEFAULT_POLICY, PolicyRegistry
from .store import DecisionLogEntry, DocumentInput, RetrievedDocument, VectorStore
from .validation import load_benchmark


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks respecting word boundaries."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space = cleaned.rfind(" ", start, end)
            if space > start + max(overlap, chunk_size // 2):
                end = space
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = end - overlap
    return [c for c in chunks if c]


def check_store(store: VectorStore, embedder: Embedder) -> None:
    if (store.model_name, store.dim) != (embedder.model_name, embedder.dim):
        raise ValueError("Store and embedding model do not match")


def seed_benchmark_corpus(store: VectorStore, embedder: Embedder) -> int:
    """Idempotently seed the bundled two-fact benchmark passages into the vector store."""
    check_store(store, embedder)
    bench = load_benchmark()
    docs = [
        DocumentInput(
            external_id=item["id"],
            title=item["title"],
            content=item["content"],
            source="benchmark",
            metadata={"family": item["family"]},
        )
        for item in bench["documents"]
    ]
    texts = [f"{d.title}. {d.content}" for d in docs]
    embeddings = embedder.embed_documents(texts)
    store.upsert_documents(docs, embeddings)
    return len(docs)


class RetrievalPipeline:
    """Connects Embedder -> VectorStore -> Evidence Bridge -> Calibrator -> Policy -> Explainer."""

    def __init__(
        self,
        *,
        registry: PolicyRegistry,
        store: VectorStore,
        embedder: Embedder,
        calibrator: ScoreCalibratorBundle | None,
        calibration_status: str = "unfitted",
    ) -> None:
        self.registry = registry
        self.store = store
        self.embedder = embedder
        self.calibration = (calibrator, calibration_status)

    def ingest_document(
        self,
        title: str,
        content: str,
        *,
        source: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> list[int]:
        check_store(self.store, self.embedder)
        chunks = chunk_text(content)
        if not chunks:
            raise ValueError("Document content cannot be empty")
        parent = uuid4().hex
        inputs = [
            DocumentInput(
                title=title if len(chunks) == 1 else f"{title} (part {i + 1}/{len(chunks)})",
                content=chunk,
                source=source,
                metadata=dict(
                    metadata or {}, parent_id=parent, chunk_index=i, total_chunks=len(chunks)
                ),
            )
            for i, chunk in enumerate(chunks)
        ]
        embeddings = self.embedder.embed_documents([f"{d.title}. {d.content}" for d in inputs])
        return self.store.upsert_documents(inputs, embeddings)

    def retrieve_and_decide(
        self,
        *,
        query: str,
        fact_a: str,
        fact_b: str,
        backend: BackendChoice = "auto",
        calibration_mode: CalibrationMode = "platt",
        top_k: int = 3,
        policy_id: str = DEFAULT_POLICY,
        explain: bool = True,
    ) -> dict[str, Any]:
        policy = self.registry.active(policy_id)
        check_store(self.store, self.embedder)
        calibrator, status = self.calibration
        requested = calibration_mode
        if calibrator is None:
            calibration_mode = "raw"
        # 1. Embed query + 2 facts
        t0 = time.perf_counter_ns()
        q_embs = self.embedder.embed_queries([query, fact_a, fact_b])
        embed_ms = (time.perf_counter_ns() - t0) / 1e6
        query_vec = q_embs[0]
        fact_vecs = q_embs[1:3]  # (2, dim)

        # 2. Vector retrieval from PostgreSQL + pgvector (or in-memory store)
        t1 = time.perf_counter_ns()
        retrieved: list[RetrievedDocument] = self.store.search(query_vec, top_k=max(3, top_k))
        retrieval_ms = (time.perf_counter_ns() - t1) / 1e6

        top3 = retrieved[:3]
        candidates = [
            {
                "id": doc.id,
                "parent_id": doc.metadata.get("parent_id", doc.external_id or doc.id),
                "rank": i,
                "similarity": doc.similarity,
                "title": doc.title,
            }
            for i, doc in enumerate(retrieved, 1)
        ]
        context = {
            "candidates": candidates,
            "model_id": policy.model_id,
            "policy_id": policy_id,
            "requested_calibration_mode": requested,
            "calibration_status": status,
            "calibration_mode": calibration_mode,
            "insufficient_corpus": len(top3) < 3,
        }
        if len(top3) < 3:
            return {**context, "status": "insufficient_evidence", "documents": candidates}
        doc_vecs = np.stack([doc.embedding for doc in top3])

        # 3. Evidence construction (NumPy or C++17/Cython)
        scored = score_evidence(doc_vecs, fact_vecs, backend=backend)
        raw_matrix = scored.as_single_matrix()

        # 4. Real-to-synthetic score calibration
        calibrated_arr = (
            calibrator.transform(scored.scores[0], mode=calibration_mode)
            if calibrator
            else scored.scores[0]
        )
        policy_matrix = [[float(v) for v in row] for row in calibrated_arr.tolist()]

        state = DecisionContext(
            query=query,
            facets=(fact_a, fact_b),
            candidates=tuple(retrieved),
            selected_ids=tuple(doc.id for doc in top3),
            raw_scores=tuple(tuple(row) for row in raw_matrix),
            policy_scores=tuple(tuple(row) for row in policy_matrix),
            calibration_mode=calibration_mode,
        )
        t2 = time.perf_counter_ns()
        decision = self.registry.decide(policy_id, state, explain=explain)
        inference_ms = (time.perf_counter_ns() - t2) / 1e6

        # 6. Persist telemetry log
        self.store.log_decision(
            DecisionLogEntry(
                mode="document_retrieval",
                query=query,
                fact_a=fact_a,
                fact_b=fact_b,
                backend=scored.backend_used,
                requested_calibration_mode=requested,
                calibration_mode=calibration_mode,
                raw_scores=raw_matrix,
                policy_scores=policy_matrix,
                action=decision.action,
                probabilities=decision.probabilities,
                model_id=decision.model_id,
                embed_ms=round(embed_ms, 3),
                retrieval_ms=round(retrieval_ms, 3),
                scoring_us=round(scored.elapsed_us, 3),
                inference_ms=round(inference_ms, 3),
                retrieved_doc_ids=[d.id for d in top3],
            )
        )

        return {
            **context,
            "status": "decided",
            "query": query,
            "fact_a": fact_a,
            "fact_b": fact_b,
            "action": decision.action,
            "probabilities": decision.probabilities,
            "explanation": decision.explanation,
            "raw_scores": raw_matrix,
            "policy_scores": policy_matrix,
            "backend_used": scored.backend_used,
            "native_available": scored.native_available,
            "timings": {
                "embed_ms": round(embed_ms, 3),
                "retrieval_ms": round(retrieval_ms, 3),
                "scoring_us": round(scored.elapsed_us, 3),
                "inference_ms": round(inference_ms, 3),
            },
            "documents": [
                {
                    **candidates[i],
                    "id": doc.id,
                    "external_id": doc.external_id,
                    "title": doc.title,
                    "content": doc.content,
                    "source": doc.source,
                    "similarity": round(doc.similarity, 4),
                    "raw_fact_scores": [round(raw_matrix[i][0], 4), round(raw_matrix[i][1], 4)],
                    "policy_fact_scores": [
                        round(policy_matrix[i][0], 4),
                        round(policy_matrix[i][1], 4),
                    ],
                }
                for i, doc in enumerate(top3)
            ],
        }
