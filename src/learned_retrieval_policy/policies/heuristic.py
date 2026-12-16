from .base import DecisionContext, PolicyDecision


class AlwaysStop:
    model_id = "always-stop:v1"

    def decide(self, context: DecisionContext, *, explain: bool = False) -> PolicyDecision:
        detail = {"rationale": "This baseline always stops after the initial search."}
        return PolicyDecision(self.model_id, "stop", explanation=detail if explain else None)


class JointCoverage:
    """Both facets must meet the midpoint of the synthetic 0.2/0.8 score means."""

    model_id = "joint-coverage:v1"
    threshold = 0.5

    def decide(self, context: DecisionContext, *, explain: bool = False) -> PolicyDecision:
        minima = [min(pair) for pair in context.policy_scores]
        if minima[0] >= self.threshold:
            action = "stop"
        elif max(minima[1:]) >= self.threshold:
            action = "rerank"
        else:
            action = "retrieve"
        detail = None
        if explain:
            detail = {
                "rationale": (
                    f"Both facets must score at least {self.threshold}. Stop if rank 1 qualifies, "
                    "rerank if only a lower rank qualifies, otherwise retrieve."
                ),
                "threshold": self.threshold,
                "joint_scores": minima,
            }
        return PolicyDecision(self.model_id, action, explanation=detail)
