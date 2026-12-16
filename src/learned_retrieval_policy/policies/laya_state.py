"""Compatibility boundary for the archived five-choice rich-state renderer."""

import json
from hashlib import sha256

OPTIONS = ("retrieve", "traverse", "rerank", "stop", "escalate")
PROMPT_SHA256 = "a2a7f53c90456cc8cac02203ee3493231e3c4b45857ea494de0a1cd93d79b7d6"
LIVE = {
    "status": "incompatible",
    "mode": "archive_only",
    "missing": (
        "graph_distance",
        "episode_mentions",
        "intent_route",
        "regime",
        "graph_evidence_refs",
        "retain_boundary",
    ),
}


def question(instructions: str, criteria: dict[str, str]) -> dict:
    if set(criteria) != set(OPTIONS):
        raise ValueError("Expected five historical choices")
    ordered = {key: criteria[key] for key in OPTIONS}
    digest = sha256(json.dumps([instructions, ordered]).encode()).hexdigest()
    if digest != PROMPT_SHA256:
        raise ValueError("Incompatible Laya prompt")
    return {"next_action": {"type": "choice", "instructions": instructions, "criteria": ordered}}
