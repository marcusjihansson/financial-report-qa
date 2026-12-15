"""Local inference service. One loaded checkpoint per worker."""

import os
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .training import decide, load_policy

Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Hit = tuple[Score, Score]
Action = Literal["stop", "retrieve", "rerank"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    documents: tuple[Hit, Hit, Hit] = Field(
        description="Three ranked documents, each with match scores for two facts.",
        examples=[[[0.1, 0.1], [0.9, 0.95], [0.2, 0.3]]],
    )


class Decision(BaseModel):
    model_id: str
    action: Action
    probabilities: dict[Action, Score]


def create_app() -> FastAPI:
    checkpoint = Path(os.getenv("POLICY_CHECKPOINT", "runs/example/policy.pt"))
    policy, temperature = load_policy(checkpoint)
    model_id = "synthetic-v1:" + sha256(checkpoint.read_bytes()).hexdigest()[:16]
    app = FastAPI(title="Retrieval policy · synthetic evidence", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ready", "model_id": model_id}

    @app.post("/v1/decide")
    def predict(evidence: Evidence) -> Decision:
        scores = [value for pair in evidence.documents for value in pair]
        return Decision(model_id=model_id, **decide(policy, temperature, scores))

    return app
