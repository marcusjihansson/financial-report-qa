"""Synthetic ranked evidence. No historical states enter this experiment."""

import torch


def generate(n: int, seed: int, *, source: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return observed match scores and actions derived from latent document coverage."""
    rng = torch.Generator().manual_seed(seed)
    # Each query needs two facts. Better-ranked documents tend to contain more facts.
    rates = torch.tensor([0.5, 0.3, 0.2] if source else [0.78, 0.53, 0.36]).view(1, 3, 1)
    present = torch.rand(n, 3, 2, generator=rng) < rates
    noise = torch.randn(n, 3, 2, generator=rng) * 0.18
    scores = (0.2 + 0.6 * present.float() + noise).clamp(0, 1)
    # The source task permits partial evidence; the target requires both facts together.
    sufficient = present.any(dim=2) if source else present.all(dim=2)
    labels = torch.where(sufficient[:, 0], 0, torch.where(sufficient.any(dim=1), 2, 1))
    return scores, labels


def validate_scores(scores: torch.Tensor) -> None:
    if scores.ndim != 3 or scores.shape[1:] != (3, 2) or not len(scores):
        raise ValueError("Expected a batch of three ranked pairs of match scores")
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Each match score must be finite and between 0 and 1")
