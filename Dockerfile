# Optional C++17/Cython scoring and retrieval kernels; model assets stay outside the image.
FROM python:3.11-slim AS builder

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY benchmarks ./benchmarks
COPY native ./native
COPY scripts ./scripts

ARG WITH_FINANCE=0
RUN case "$WITH_FINANCE" in 0) extra="" ;; 1) extra="--extra finance --extra dspy" ;; *) exit 2 ;; esac && \
    uv sync --locked --extra train --extra app --extra retrieval --extra native $extra
ARG BUILD_NATIVE=1
RUN case "$BUILD_NATIVE" in 0) true ;; 1) .venv/bin/python scripts/build_native.py ;; *) exit 2 ;; esac

FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/benchmarks /app/benchmarks
COPY sql ./sql
COPY results/finance/instructions.json ./results/finance/instructions.json

ENV PATH="/app/.venv/bin:$PATH"
ENV POLICY_CHECKPOINT="/app/runs/example/policy.pt"
ENV EMBEDDING_BACKEND="fastembed"
ENV EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
ENV SEED_CORPUS_ON_START="1"

EXPOSE 8000

CMD ["sh", "-ec", "if [ ! -f \"$POLICY_CHECKPOINT\" ]; then learned-retrieval-policy train --output /app/runs/example --seed 42 --epochs 12; fi; exec uvicorn learned_retrieval_policy.api:create_app --factory --host 0.0.0.0 --port 8000"]
