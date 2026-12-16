from dataclasses import dataclass

from ..explain import explain_decision
from ..model import Policy
from ..training import decide
from .base import DecisionContext, PolicyDecision


@dataclass
class TransformerPolicy:
    model: Policy
    temperature: float
    model_id: str

    def decide(self, context: DecisionContext, *, explain: bool = False) -> PolicyDecision:
        if explain:
            result = explain_decision(
                self.model,
                self.temperature,
                [list(row) for row in context.policy_scores],
                raw_scores=[list(row) for row in context.raw_scores],
                calibration_mode=context.calibration_mode,
                is_real_retrieval=bool(context.candidates),
            )
        else:
            scores = [value for row in context.policy_scores for value in row]
            result = decide(self.model, self.temperature, scores)
        return PolicyDecision(self.model_id, **result)
