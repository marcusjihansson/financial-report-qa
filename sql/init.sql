-- PostgreSQL + pgvector schema for learned-retrieval-policy
CREATE EXTENSION IF NOT EXISTS vector;

-- The application creates documents and its index using the actual encoder width.

CREATE TABLE IF NOT EXISTS decision_logs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    mode TEXT NOT NULL,
    query TEXT,
    fact_a TEXT,
    fact_b TEXT,
    backend TEXT NOT NULL,
    calibration_mode TEXT NOT NULL,
    requested_calibration_mode TEXT,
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
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id SERIAL PRIMARY KEY,
    run_key TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metrics JSONB NOT NULL
);
