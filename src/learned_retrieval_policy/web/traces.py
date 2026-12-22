"""Load a single operator-selected replay at startup, never a client path."""

from pathlib import Path

from pydantic import BaseModel


class Step(BaseModel):
    round: int
    before: list[int]
    after: list[int]
    recommended: str | None
    executed: str | None
    calibration_mode: str
    duration_ms: float
    forced: str | None = None
    fallback: str | None = None


class Replay(BaseModel):
    id: str
    request_id: str
    status: str
    termination_reason: str
    forced_stop: str | None = None
    policy_id: str
    context: str
    embedding_model: str
    calibration_status: str
    duration_ms: float
    usage: dict
    citation_ids: list[int] | None = None
    steps: list[Step]


def load_replay(path):
    groups = {}
    with Path(path).open() as stream:
        for line in stream:
            row = Replay.model_validate_json(line)
            groups.setdefault(row.id, []).append(row.model_dump())
    return groups


def comparison(rows):
    """Only compare independent first decisions with identical ranked inputs."""
    groups = {}
    for row in rows:
        if not row["steps"]:
            continue
        step = row["steps"][0]
        if not step.get("recommended") or not step.get("before"):
            continue
        key = (
            row["id"],
            row.get("context"),
            row.get("embedding_model"),
            step.get("calibration_mode"),
            tuple(step["before"]),
        )
        groups.setdefault(key, {})[row["policy_id"]] = step["recommended"]
    return [actions for actions in groups.values() if len(actions) > 1]
