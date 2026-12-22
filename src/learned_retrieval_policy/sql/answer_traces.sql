CREATE TABLE IF NOT EXISTS answer_requests (
    request_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS answer_requests_recent ON answer_requests(created_at DESC);
CREATE TABLE IF NOT EXISTS answer_steps (
    request_id UUID NOT NULL REFERENCES answer_requests ON DELETE CASCADE,
    step INTEGER NOT NULL CHECK (step BETWEEN 1 AND 3),
    metadata JSONB NOT NULL,
    PRIMARY KEY (request_id, step)
);
