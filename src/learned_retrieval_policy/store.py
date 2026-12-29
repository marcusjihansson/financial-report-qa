"""Vector storage and telemetry persistence (PostgreSQL + pgvector or in-memory)."""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.resources import files
from itertools import islice
from threading import RLock
from typing import Any, Protocol

import numpy as np

from .embeddings import PREPROCESSING


def _vectors(values: np.ndarray, count: int, dim: int) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (count, dim) or not np.isfinite(vectors).all():
        raise ValueError(f"Expected {count} finite vectors of width {dim}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms <= 1e-12).any() or not np.isfinite(norms).all():
        raise ValueError("Cosine search requires nonzero vectors")
    return vectors / norms


@dataclass(frozen=True)
class DocumentInput:
    title: str
    content: str
    external_id: str | None = None
    source: str = "manual"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StoredDocument:
    id: int
    external_id: str | None
    title: str
    content: str
    source: str
    metadata: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class RetrievedDocument:
    id: int
    external_id: str | None
    title: str
    content: str
    source: str
    metadata: dict[str, Any]
    similarity: float
    embedding: np.ndarray


@dataclass(frozen=True)
class DecisionLogEntry:
    mode: str
    backend: str
    calibration_mode: str
    raw_scores: list[list[float]]
    policy_scores: list[list[float]]
    action: str
    probabilities: dict[str, float] | None
    model_id: str
    query: str | None = None
    fact_a: str | None = None
    fact_b: str | None = None
    embed_ms: float | None = None
    retrieval_ms: float | None = None
    scoring_us: float | None = None
    inference_ms: float | None = None
    retrieved_doc_ids: list[int] | None = None
    requested_calibration_mode: str | None = None


class VectorStore(Protocol):
    store_kind: str
    model_name: str
    dim: int

    def init_schema(self) -> None: ...
    def close(self) -> None: ...
    def count_documents(self) -> int: ...
    def upsert_documents(self, docs: list[DocumentInput], embeddings: np.ndarray) -> list[int]: ...
    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]: ...
    def list_documents(self, limit: int = 100, offset: int = 0) -> list[StoredDocument]: ...
    def delete_document(self, doc_id: int) -> bool: ...
    def log_decision(self, entry: DecisionLogEntry) -> int: ...
    def save_answer_trace(self, request_id: str, metadata: dict, steps: list[dict]) -> None: ...
    def answer_trace(self, request_id: str) -> dict | None: ...
    def recent_answers(self) -> list[dict]: ...
    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def decision_summary(self) -> dict[str, Any]: ...
    def save_experiment_run(self, run_key: str, kind: str, metrics: dict[str, Any]) -> None: ...
    def list_experiment_runs(self) -> list[dict[str, Any]]: ...


class InMemoryVectorStore:
    """Thread-safe, bounded NumPy vector store for offline tests and local dev without Postgres."""

    store_kind = "in-memory"
    DEFAULT_MAX_DECISIONS = 1000
    DEFAULT_MAX_ANSWERS = 500

    def __init__(
        self,
        dim: int = 384,
        model_name: str = "unknown",
        *,
        max_decisions: int = DEFAULT_MAX_DECISIONS,
        max_answers: int = DEFAULT_MAX_ANSWERS,
    ) -> None:
        if max_decisions < 1 or max_answers < 1:
            raise ValueError("Telemetry limits must be positive")
        self.dim = dim
        self.model_name = model_name
        self._lock = RLock()
        self._next_doc_id = 1
        self._next_decision_id = 1
        self._max_answers = max_answers
        self._docs: list[dict[str, Any]] = []
        self._decisions: deque[dict[str, Any]] = deque(maxlen=max_decisions)
        self._answers: dict[str, dict] = {}
        self._experiments: dict[str, dict[str, Any]] = {}

    def init_schema(self) -> None:
        return None

    def close(self) -> None:
        return None

    def count_documents(self) -> int:
        with self._lock:
            return len(self._docs)

    def upsert_documents(self, docs: list[DocumentInput], embeddings: np.ndarray) -> list[int]:
        ids: list[int] = []
        embeddings = _vectors(embeddings, len(docs), self.dim)
        now = datetime.now(UTC).isoformat()
        with self._lock:
            for doc, emb in zip(docs, embeddings):
                vec = np.asarray(emb, dtype=np.float32)
                existing = None
                if doc.external_id is not None:
                    for row in self._docs:
                        if row["external_id"] == doc.external_id:
                            existing = row
                            break
                if existing is not None:
                    existing["title"] = doc.title
                    existing["content"] = doc.content
                    existing["source"] = doc.source
                    existing["metadata"] = dict(doc.metadata)
                    existing["embedding"] = vec
                    ids.append(existing["id"])
                else:
                    doc_id = self._next_doc_id
                    self._next_doc_id += 1
                    self._docs.append(
                        {
                            "id": doc_id,
                            "external_id": doc.external_id,
                            "title": doc.title,
                            "content": doc.content,
                            "source": doc.source,
                            "metadata": dict(doc.metadata),
                            "embedding": vec,
                            "created_at": now,
                        }
                    )
                    ids.append(doc_id)
        return ids

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]:
        q = _vectors(np.asarray(query_embedding)[None, :], 1, self.dim)[0]
        if top_k <= 0:
            return []
        with self._lock:
            if not self._docs:
                return []
            snapshot = list(self._docs)
            matrix = np.stack([row["embedding"] for row in snapshot], axis=0)
        sims = matrix @ q
        order = np.argsort(-sims, kind="stable")[:top_k]
        results: list[RetrievedDocument] = []
        for idx in order:
            row = snapshot[int(idx)]
            results.append(
                RetrievedDocument(
                    id=row["id"],
                    external_id=row["external_id"],
                    title=row["title"],
                    content=row["content"],
                    source=row["source"],
                    metadata=dict(row["metadata"]),
                    similarity=float(np.clip(sims[int(idx)], 0.0, 1.0)),
                    embedding=row["embedding"],
                )
            )
        return results

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[StoredDocument]:
        with self._lock:
            sliced = list(self._docs[offset : offset + limit])
        return [
            StoredDocument(
                id=row["id"],
                external_id=row["external_id"],
                title=row["title"],
                content=row["content"],
                source=row["source"],
                metadata=dict(row["metadata"]),
                created_at=row["created_at"],
            )
            for row in sliced
        ]

    def delete_document(self, doc_id: int) -> bool:
        with self._lock:
            for idx, row in enumerate(self._docs):
                if row["id"] == doc_id:
                    self._docs.pop(idx)
                    return True
            return False

    def save_answer_trace(self, request_id: str, metadata: dict, steps: list[dict]) -> None:
        payload = json.loads(json.dumps({**metadata, "steps": steps}))
        with self._lock:
            if request_id in self._answers:
                del self._answers[request_id]
            self._answers[request_id] = payload
            while len(self._answers) > self._max_answers:
                self._answers.pop(next(iter(self._answers)))

    def answer_trace(self, request_id: str) -> dict | None:
        with self._lock:
            return self._answers.get(request_id)

    def recent_answers(self) -> list[dict]:
        with self._lock:
            return list(islice(reversed(self._answers.values()), 20))

    def log_decision(self, entry: DecisionLogEntry) -> int:
        with self._lock:
            row_id = self._next_decision_id
            self._next_decision_id += 1
            self._decisions.append(
                {
                    "id": row_id,
                    "created_at": datetime.now(UTC).isoformat(),
                    "mode": entry.mode,
                    "query": entry.query,
                    "fact_a": entry.fact_a,
                    "fact_b": entry.fact_b,
                    "backend": entry.backend,
                    "calibration_mode": entry.calibration_mode,
                    "requested_calibration_mode": entry.requested_calibration_mode,
                    "raw_scores": entry.raw_scores,
                    "policy_scores": entry.policy_scores,
                    "action": entry.action,
                    "probabilities": entry.probabilities,
                    "model_id": entry.model_id,
                    "embed_ms": entry.embed_ms,
                    "retrieval_ms": entry.retrieval_ms,
                    "scoring_us": entry.scoring_us,
                    "inference_ms": entry.inference_ms,
                    "retrieved_doc_ids": entry.retrieved_doc_ids,
                }
            )
            return row_id

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            return list(islice(reversed(self._decisions), limit))

    def decision_summary(self) -> dict[str, Any]:
        counts = {"stop": 0, "retrieve": 0, "rerank": 0}
        by_backend: dict[str, list[float]] = {}
        inf_ms: list[float] = []
        ret_ms: list[float] = []
        with self._lock:
            rows = list(self._decisions)
        for row in rows:
            if row["action"] in counts:
                counts[row["action"]] += 1
            if row["scoring_us"] is not None:
                by_backend.setdefault(row["backend"], []).append(float(row["scoring_us"]))
            if row["inference_ms"] is not None:
                inf_ms.append(float(row["inference_ms"]))
            if row["retrieval_ms"] is not None:
                ret_ms.append(float(row["retrieval_ms"]))
        return {
            "total_decisions": len(rows),
            "action_counts": counts,
            "avg_inference_ms": round(float(np.mean(inf_ms)), 3) if inf_ms else None,
            "avg_retrieval_ms": round(float(np.mean(ret_ms)), 3) if ret_ms else None,
            "avg_scoring_us_by_backend": {
                k: round(float(np.mean(v)), 3) for k, v in by_backend.items()
            },
        }

    def save_experiment_run(self, run_key: str, kind: str, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._experiments[run_key] = {
                "run_key": run_key,
                "kind": kind,
                "created_at": datetime.now(UTC).isoformat(),
                "metrics": metrics,
            }

    def list_experiment_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._experiments.values())


class PostgresVectorStore:
    """PostgreSQL + pgvector store using psycopg v3 connection pooling."""

    store_kind = "pgvector"

    def __init__(self, dsn: str, dim: int, model_name: str) -> None:
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        self._dsn = dsn
        self.dim = dim
        self.model_name = model_name
        # Vector registration in the pool requires the extension to exist already.
        with psycopg.connect(dsn) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        def _configure(conn) -> None:
            register_vector(conn)
            conn.commit()

        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=8,
            configure=_configure,
            open=True,
        )

    def close(self) -> None:
        self._pool.close()

    def init_schema(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext('lrp-schema'))")
                cur.execute(files(__package__).joinpath("sql/answer_traces.sql").read_text())
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        external_id TEXT UNIQUE,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'manual',
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({self.dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS embedding_identity (
                        singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
                        model_name TEXT NOT NULL, dim INTEGER NOT NULL, preprocessing TEXT NOT NULL
                    )
                """)
                cur.execute("SELECT model_name, dim, preprocessing FROM embedding_identity")
                identity = cur.fetchone()
                expected = (self.model_name, self.dim, PREPROCESSING)
                cur.execute("""SELECT atttypmod FROM pg_attribute
                               WHERE attrelid='documents'::regclass AND attname='embedding'""")
                if cur.fetchone()[0] != self.dim:
                    raise ValueError("Embedding width mismatch; reindex in a new database")
                if identity is None:
                    cur.execute("SELECT EXISTS(SELECT FROM documents)")
                    if cur.fetchone()[0]:
                        raise ValueError("Unversioned document vectors; reindex in a new database")
                    cur.execute(
                        """INSERT INTO embedding_identity(model_name,dim,preprocessing)
                                   VALUES (%s,%s,%s)""",
                        expected,
                    )
                elif identity != expected:
                    raise ValueError("Embedding model mismatch; reindex in a new database")
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw
                    ON documents USING hnsw (embedding vector_cosine_ops)
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS decision_logs (
                        id SERIAL PRIMARY KEY,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        mode TEXT NOT NULL,
                        query TEXT,
                        fact_a TEXT,
                        fact_b TEXT,
                        backend TEXT NOT NULL,
                        calibration_mode TEXT NOT NULL,
                        raw_scores JSONB NOT NULL,
                        policy_scores JSONB NOT NULL,
                        action TEXT NOT NULL,
                        probabilities JSONB NOT NULL,
                        model_id TEXT NOT NULL,
                        embed_ms DOUBLE PRECISION,
                        retrieval_ms DOUBLE PRECISION,
                        scoring_us DOUBLE PRECISION,
                        inference_ms DOUBLE PRECISION,
                        retrieved_doc_ids JSONB
                    )
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE decision_logs ADD COLUMN IF NOT EXISTS requested_calibration_mode TEXT
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiment_runs (
                        id SERIAL PRIMARY KEY,
                        run_key TEXT UNIQUE NOT NULL,
                        kind TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        metrics JSONB NOT NULL
                    )
                    """
                )
            conn.commit()

    def save_answer_trace(self, request_id: str, metadata: dict, steps: list[dict]) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO answer_requests(request_id, metadata) VALUES (%s, %s)",
                (request_id, json.dumps(metadata)),
            )
            cur.executemany(
                "INSERT INTO answer_steps(request_id, step, metadata) VALUES (%s,%s,%s)",
                [(request_id, i, json.dumps(s)) for i, s in enumerate(steps, 1)],
            )

    def recent_answers(self) -> list[dict]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT metadata FROM answer_requests ORDER BY created_at DESC LIMIT 20")
            return [row[0] for row in cur.fetchall()]

    def answer_trace(self, request_id: str) -> dict | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT metadata FROM answer_requests WHERE request_id=%s", (request_id,))
            row = cur.fetchone()
            if not row:
                return None
            cur.execute(
                "SELECT metadata FROM answer_steps WHERE request_id=%s ORDER BY step", (request_id,)
            )
            return {**row[0], "steps": [s[0] for s in cur.fetchall()]}

    def count_documents(self) -> int:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents")
            return int(cur.fetchone()[0])

    def upsert_documents(self, docs: list[DocumentInput], embeddings: np.ndarray) -> list[int]:
        ids: list[int] = []
        embeddings = _vectors(embeddings, len(docs), self.dim)
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                for doc, emb in zip(docs, embeddings):
                    vec = np.asarray(emb, dtype=np.float32)
                    if doc.external_id is not None:
                        cur.execute(
                            """
                            INSERT INTO documents
                                (external_id, title, content, source, metadata, embedding)
                            VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                            ON CONFLICT (external_id) DO UPDATE SET
                                title = EXCLUDED.title,
                                content = EXCLUDED.content,
                                source = EXCLUDED.source,
                                metadata = EXCLUDED.metadata,
                                embedding = EXCLUDED.embedding
                            RETURNING id
                            """,
                            (
                                doc.external_id,
                                doc.title,
                                doc.content,
                                doc.source,
                                json.dumps(doc.metadata),
                                vec,
                            ),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO documents (title, content, source, metadata, embedding)
                            VALUES (%s, %s, %s, %s::jsonb, %s)
                            RETURNING id
                            """,
                            (doc.title, doc.content, doc.source, json.dumps(doc.metadata), vec),
                        )
                    ids.append(int(cur.fetchone()[0]))
            conn.commit()
        return ids

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]:
        q = _vectors(np.asarray(query_embedding)[None, :], 1, self.dim)[0]
        if top_k <= 0:
            return []
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    SELECT id, external_id, title, content, source, metadata,
                           1 - (embedding <=> %s) AS similarity, embedding
                    FROM documents
                    ORDER BY embedding <=> %s, id
                    LIMIT %s
                    """,
                (q, q, top_k),
            )
            rows = cur.fetchall()
        results: list[RetrievedDocument] = []
        for row in rows:
            results.append(
                RetrievedDocument(
                    id=int(row[0]),
                    external_id=row[1],
                    title=row[2],
                    content=row[3],
                    source=row[4],
                    metadata=row[5] or {},
                    similarity=float(np.clip(float(row[6]), 0.0, 1.0)),
                    embedding=np.asarray(
                        row[7].to_numpy() if hasattr(row[7], "to_numpy") else row[7],
                        dtype=np.float32,
                    ),
                )
            )
        return results

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[StoredDocument]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    SELECT id, external_id, title, content, source, metadata, created_at
                    FROM documents
                    ORDER BY id DESC
                    LIMIT %s OFFSET %s
                    """,
                (limit, offset),
            )
            rows = cur.fetchall()
        return [
            StoredDocument(
                id=int(r[0]),
                external_id=r[1],
                title=r[2],
                content=r[3],
                source=r[4],
                metadata=r[5] or {},
                created_at=r[6].isoformat(),
            )
            for r in rows
        ]

    def delete_document(self, doc_id: int) -> bool:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def log_decision(self, entry: DecisionLogEntry) -> int:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO decision_logs (
                        mode, query, fact_a, fact_b, backend, calibration_mode,
                        raw_scores, policy_scores, action, probabilities, model_id,
                        embed_ms, retrieval_ms, scoring_us, inference_ms, retrieved_doc_ids,
                        requested_calibration_mode
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s, %s::jsonb, %s,
                        %s, %s, %s, %s, %s::jsonb, %s
                    )
                    RETURNING id
                    """,
                    (
                        entry.mode,
                        entry.query,
                        entry.fact_a,
                        entry.fact_b,
                        entry.backend,
                        entry.calibration_mode,
                        json.dumps(entry.raw_scores),
                        json.dumps(entry.policy_scores),
                        entry.action,
                        json.dumps(entry.probabilities),
                        entry.model_id,
                        entry.embed_ms,
                        entry.retrieval_ms,
                        entry.scoring_us,
                        entry.inference_ms,
                        json.dumps(entry.retrieved_doc_ids)
                        if entry.retrieved_doc_ids is not None
                        else None,
                        entry.requested_calibration_mode,
                    ),
                )
                row_id = int(cur.fetchone()[0])
            conn.commit()
        return row_id

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    SELECT id, created_at, mode, query, fact_a, fact_b, backend,
                           calibration_mode, raw_scores, policy_scores, action,
                           probabilities, model_id, embed_ms, retrieval_ms,
                           scoring_us, inference_ms, retrieved_doc_ids, requested_calibration_mode
                    FROM decision_logs
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            {
                "id": int(r[0]),
                "created_at": r[1].isoformat(),
                "mode": r[2],
                "query": r[3],
                "fact_a": r[4],
                "fact_b": r[5],
                "backend": r[6],
                "calibration_mode": r[7],
                "raw_scores": r[8],
                "policy_scores": r[9],
                "action": r[10],
                "probabilities": r[11],
                "model_id": r[12],
                "embed_ms": r[13],
                "retrieval_ms": r[14],
                "scoring_us": r[15],
                "inference_ms": r[16],
                "retrieved_doc_ids": r[17],
                "requested_calibration_mode": r[18],
            }
            for r in rows
        ]

    def decision_summary(self) -> dict[str, Any]:
        counts = {"stop": 0, "retrieve": 0, "rerank": 0}
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT action, COUNT(*) FROM decision_logs GROUP BY action")
            for action, count in cur.fetchall():
                if action in counts:
                    counts[action] = int(count)
            cur.execute(
                """
                    SELECT COUNT(*), AVG(inference_ms), AVG(retrieval_ms)
                    FROM decision_logs
                    """
            )
            total, avg_inf, avg_ret = cur.fetchone()
            cur.execute(
                """
                    SELECT backend, AVG(scoring_us)
                    FROM decision_logs
                    WHERE scoring_us IS NOT NULL
                    GROUP BY backend
                    """
            )
            by_backend = {
                row[0]: round(float(row[1]), 3) for row in cur.fetchall() if row[1] is not None
            }
        return {
            "total_decisions": int(total or 0),
            "action_counts": counts,
            "avg_inference_ms": round(float(avg_inf), 3) if avg_inf is not None else None,
            "avg_retrieval_ms": round(float(avg_ret), 3) if avg_ret is not None else None,
            "avg_scoring_us_by_backend": by_backend,
        }

    def save_experiment_run(self, run_key: str, kind: str, metrics: dict[str, Any]) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO experiment_runs (run_key, kind, metrics)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (run_key) DO UPDATE SET
                        kind = EXCLUDED.kind,
                        metrics = EXCLUDED.metrics,
                        created_at = NOW()
                    """,
                    (run_key, kind, json.dumps(metrics)),
                )
            conn.commit()

    def list_experiment_runs(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    SELECT run_key, kind, created_at, metrics
                    FROM experiment_runs
                    ORDER BY created_at DESC
                    """
            )
            rows = cur.fetchall()
        return [
            {
                "run_key": r[0],
                "kind": r[1],
                "created_at": r[2].isoformat(),
                "metrics": r[3],
            }
            for r in rows
        ]


def create_store(dsn: str | None = None, dim: int = 384, *, model_name: str) -> VectorStore:
    """Create PostgresVectorStore when DATABASE_URL is configured, else InMemoryVectorStore."""
    url = dsn if dsn is not None else os.getenv("DATABASE_URL")
    if url:
        if not isinstance(dim, int) or not 1 <= dim <= 2000:
            raise ValueError("pgvector HNSW requires a vector width between 1 and 2000")
        store = PostgresVectorStore(url, dim, model_name)
        try:
            store.init_schema()
        except Exception:
            store.close()
            raise
        return store
    return InMemoryVectorStore(dim, model_name)
