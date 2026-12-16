from dataclasses import dataclass
from typing import Literal

from ..evaluation import ACTIONS
from .base import DecisionContext, DecisionPolicy, PolicyDecision
from .heuristic import AlwaysStop, JointCoverage
from .laya_state import LIVE

DEFAULT_POLICY = "transformer"


@dataclass(frozen=True)
class Registration:
    policy_id: str
    label: str
    policy: DecisionPolicy | None
    status: Literal["active", "shadow", "unavailable"] = "active"
    capabilities: tuple[str, ...] = ("rationale",)
    checkpoint_sha256: str | None = None
    feature_schema: str = "ranked-3x2-v1"
    actions: tuple[str, ...] = ACTIONS
    calibration_modes: tuple[str, ...] = ("raw", "affine", "platt", "isotonic")


class PolicyRegistry:
    def __init__(self, *entries: Registration):
        self.entries = {e.policy_id: e for e in entries}
        if len(entries) != len(self.entries):
            raise ValueError("Duplicate policy ID")
        for entry in entries:
            if not entry.actions or not set(entry.actions).issubset(ACTIONS):
                raise ValueError("Invalid registered actions")
            if (entry.policy is None) != (entry.status == "unavailable"):
                raise ValueError("Only unavailable policies may omit the implementation")

    def active(self, policy_id: str) -> DecisionPolicy:
        entry = self.entries.get(policy_id)
        if entry is None:
            raise ValueError(f"Unknown policy: {policy_id}")
        if entry.status != "active" or entry.policy is None:
            raise ValueError(f"Policy {policy_id} is {entry.status}")
        return entry.policy

    def decide(
        self, policy_id: str, context: DecisionContext, *, explain: bool = False
    ) -> PolicyDecision:
        policy = self.active(policy_id)
        entry = self.entries[policy_id]
        if context.calibration_mode not in entry.calibration_modes:
            raise ValueError(f"Incompatible calibration mode for {policy_id}")
        result = policy.decide(context, explain=explain)
        if result.action not in entry.actions:
            raise ValueError("Decision outside registered action vocabulary")
        if result.model_id != policy.model_id:
            raise ValueError("Decision model ID differs from registered policy")
        return result

    def describe(self) -> list[dict]:
        return [
            {
                "policy_id": e.policy_id,
                "label": e.label,
                "model_id": e.policy.model_id if e.policy else None,
                "status": e.status,
                "capabilities": e.capabilities,
                "checkpoint_sha256": e.checkpoint_sha256,
                "feature_schema": e.feature_schema,
                "actions": e.actions,
                "calibration_modes": e.calibration_modes,
                **({"live_compatibility": LIVE} if e.policy_id == "laya" else {}),
            }
            for e in self.entries.values()
        ]


def build_registry(transformer: DecisionPolicy, digest: str) -> PolicyRegistry:
    return PolicyRegistry(
        Registration(
            DEFAULT_POLICY,
            "Transformer + LoRA",
            transformer,
            capabilities=("probabilities", "rationale", "attention", "occlusion", "counterfactual"),
            checkpoint_sha256=digest,
        ),
        Registration("heuristic", "Joint coverage ≥ 0.5", JointCoverage()),
        Registration("always-stop", "Always stop", AlwaysStop(), actions=("stop",)),
        Registration(
            "laya",
            "Laya",
            None,
            "unavailable",
            (),
            feature_schema="rich-state",
            calibration_modes=(),
        ),
        Registration(
            "dspy", "DSPy", None, "unavailable", (), feature_schema="text", calibration_modes=()
        ),
    )
