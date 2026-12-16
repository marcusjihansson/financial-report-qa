from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any, Literal, Protocol

from ..evaluation import ACTIONS

if TYPE_CHECKING:
    from ..store import RetrievedDocument

Action = Literal["stop", "retrieve", "rerank"]
Pair = tuple[float, float]
Scores = tuple[Pair, Pair, Pair]


@dataclass(frozen=True)
class DecisionContext:
    """Rows follow selected_ids in rank order; columns are facets A, B."""

    raw_scores: Scores
    policy_scores: Scores
    query: str | None = None
    facets: tuple[str, str] | None = None
    candidates: tuple[RetrievedDocument, ...] = ()
    selected_ids: tuple[int, ...] = ()
    calibration_mode: str = "raw"
    round_number: int = 1
    previous_actions: tuple[Action, ...] = ()
    remaining_budget: int = 0  # additional retrieval operations allowed

    def __post_init__(self):
        for matrix in (self.raw_scores, self.policy_scores):
            if len(matrix) != 3 or any(len(row) != 2 for row in matrix):
                raise ValueError("Expected three ranked pairs of facet scores")
            if any(not 0 <= score <= 1 for row in matrix for score in row):
                raise ValueError("Facet scores must be finite and in [0, 1]")
        if self.candidates or self.selected_ids:
            ids = tuple(doc.id for doc in self.candidates)
            if len(set(ids)) != len(ids) or len(ids) < 3 or self.selected_ids != ids[:3]:
                raise ValueError("Selected IDs must match the first three distinct candidates")
        if self.round_number < 1 or self.remaining_budget < 0:
            raise ValueError("Invalid decision round or budget")
        if any(action not in ACTIONS for action in self.previous_actions):
            raise ValueError("Unknown previous action")


@dataclass(frozen=True)
class PolicyDecision:
    model_id: str
    action: Action
    probabilities: dict[str, float] | None = None
    explanation: dict[str, Any] | None = None

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError("Unknown policy action")
        probs = self.probabilities
        if probs is not None:
            if set(probs) != set(ACTIONS) or any(
                not isfinite(p) or not 0 <= p <= 1 for p in probs.values()
            ):
                raise ValueError("Invalid action probabilities")
            if not isclose(sum(probs.values()), 1, abs_tol=1e-6):
                raise ValueError("Action probabilities must sum to one")


class DecisionPolicy(Protocol):
    model_id: str

    def decide(self, context: DecisionContext, *, explain: bool = False) -> PolicyDecision: ...
