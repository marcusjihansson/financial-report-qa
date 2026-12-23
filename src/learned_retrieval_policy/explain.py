"""Decision explanation for the 3x2 Transformer retrieval policy.

Provides exact self-attention weights, 6-feature occlusion sensitivity,
minimal single-score counterfactual flip search, and calibration warnings.
"""

from __future__ import annotations

from typing import Any

import torch

from .dataset import validate_scores
from .evaluation import ACTIONS
from .model import Policy


@torch.inference_mode()
def explain_decision(
    policy: Policy,
    temperature: float,
    scores: list[list[float]] | list[float],
    *,
    raw_scores: list[list[float]] | None = None,
    calibration_mode: str = "raw",
    is_real_retrieval: bool = False,
) -> dict[str, Any]:
    """Compute policy decision together with attention, sensitivity, and counterfactuals."""
    flat = (
        [float(v) for row in scores for v in row]
        if scores and isinstance(scores[0], (list, tuple))
        else [float(v) for v in scores]
    )
    features = torch.tensor(flat, dtype=torch.float32).reshape(1, 3, 2)
    validate_scores(features)

    logits, attn_weights = policy.forward_with_attention(features)
    probs = (logits / temperature).softmax(dim=1)[0]
    action_idx = int(probs.argmax().item())
    action = ACTIONS[action_idx]
    base_prob = float(probs[action_idx].item())

    # Mean attention across the 4 heads: shape (3, 3)
    attn_mean = attn_weights[0].mean(dim=0)
    rank1_focus = [round(float(v), 4) for v in attn_mean[0].tolist()]

    # Exact 6-feature occlusion sensitivity (replace each score with neutral 0.5)
    perturbed = features.repeat(7, 1, 1)
    for idx in range(6):
        perturbed[idx + 1, idx // 2, idx % 2] = 0.5
    pert_probs = (policy(perturbed) / temperature).softmax(dim=1)
    sensitivities: list[dict[str, Any]] = []
    for idx in range(6):
        doc_i, fact_i = idx // 2, idx % 2
        delta = base_prob - float(pert_probs[idx + 1, action_idx].item())
        sensitivities.append(
            {
                "doc_rank": doc_i + 1,
                "fact": "A" if fact_i == 0 else "B",
                "score": round(float(features[0, doc_i, fact_i].item()), 4),
                "delta_prob": round(delta, 4),
            }
        )

    # Minimal single-feature counterfactual flip search on top driver
    top_driver = max(sensitivities, key=lambda item: abs(item["delta_prob"]))
    counterfactual = _find_counterfactual(
        policy,
        temperature,
        features,
        action_idx,
        top_driver["doc_rank"] - 1,
        0 if top_driver["fact"] == "A" else 1,
    )

    # Build factual rationale
    matrix = [[round(float(v), 3) for v in row] for row in features[0].tolist()]
    doc_mins = [min(row) for row in matrix]
    best_rank = int(max(range(3), key=lambda i: doc_mins[i])) + 1
    rationale = (
        f"Policy selected '{action}' ({base_prob:.1%} confidence). "
        f"Rank-1 decision token attended {[f'R{i + 1}:{w:.0%}' for i, w in enumerate(rank1_focus)]}. "
        f"Strongest joint-fact coverage is Rank {best_rank} (min-fact score {doc_mins[best_rank - 1]:.2f}); "
        f"most sensitive input is Rank {top_driver['doc_rank']} Fact {top_driver['fact']} "
        f"(score {top_driver['score']:.2f}, ΔP={top_driver['delta_prob']:+.3f})."
    )

    warning = None
    if is_real_retrieval and calibration_mode == "raw":
        warning = (
            "Raw cosine similarities are being passed directly to a synthetic-trained policy. "
            "Enable Platt, Isotonic, or Affine calibration to correct feature distribution shift."
        )

    return {
        "action": action,
        "probabilities": {name: float(probs[i].item()) for i, name in enumerate(ACTIONS)},
        "explanation": {
            "attention_matrix": [[round(float(v), 4) for v in row] for row in attn_mean.tolist()],
            "rank1_focus": rank1_focus,
            "sensitivities": sensitivities,
            "counterfactual": counterfactual,
            "rationale": rationale,
            "calibration_warning": warning,
            "raw_scores": raw_scores,
            "policy_scores": matrix,
        },
    }


@torch.inference_mode()
def _find_counterfactual(
    policy: Policy,
    temperature: float,
    features: torch.Tensor,
    action_idx: int,
    doc_i: int,
    fact_i: int,
) -> dict[str, Any] | None:
    """Sweep a single score in [0, 1] across 21 points to find the nearest action flip."""
    grid = torch.linspace(0.0, 1.0, 21)
    batch = features.repeat(len(grid), 1, 1)
    batch[:, doc_i, fact_i] = grid
    preds = (policy(batch) / temperature).argmax(dim=1)
    orig_val = float(features[0, doc_i, fact_i].item())

    flips = [
        (
            abs(float(grid[i].item()) - orig_val),
            float(grid[i].item()),
            ACTIONS[int(preds[i].item())],
        )
        for i in range(len(grid))
        if int(preds[i].item()) != action_idx
    ]
    if not flips:
        return None
    _, target_val, new_action = min(flips, key=lambda item: item[0])
    direction = "Lowering" if target_val < orig_val else "Raising"
    fact_label = "A" if fact_i == 0 else "B"
    return {
        "doc_rank": doc_i + 1,
        "fact": fact_label,
        "from_score": round(orig_val, 3),
        "to_score": round(target_val, 3),
        "new_action": new_action,
        "summary": (
            f"{direction} Rank {doc_i + 1} Fact {fact_label} "
            f"from {orig_val:.2f} to {target_val:.2f} flips decision to '{new_action}'."
        ),
    }
