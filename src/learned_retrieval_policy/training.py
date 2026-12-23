"""Reproducible CPU experiment for the synthetic three-action task."""

import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import generate, validate_scores
from .evaluation import ACTIONS, evaluate
from .model import Policy


def fit(model, data, epochs, seed, lr):
    features, labels = data
    validate_scores(features)
    counts = labels.bincount(minlength=3)
    if not counts.all():
        raise ValueError("Training requires all three actions")
    weights = (len(labels) / (3 * counts)).clamp(max=8)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    rng = torch.Generator().manual_seed(seed)
    history = []
    model.train()
    for _ in range(epochs):
        losses = []
        for batch in torch.randperm(len(labels), generator=rng).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(features[batch]), labels[batch], weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        history.append(sum(losses) / len(losses))
    model.eval()
    return {
        "trainable": sum(p.numel() for p in params),
        "lr": lr,
        "class_weights": weights.tolist(),
        "epoch_loss": history,
    }


def calibrate(logits, labels):
    """Choose one temperature on calibration data, including identity as a candidate."""
    temperatures = torch.arange(5, 51) / 10
    nll = torch.stack([F.cross_entropy(logits / t, labels) for t in temperatures])
    return float(temperatures[nll.argmin()])


def experiment(output: Path, seed: int, epochs: int) -> dict:
    if not 0 <= seed < 2**32 - 4 or epochs < 1:
        raise ValueError("Use a nonnegative seed below 4294967292 and at least one epoch")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    source = generate(2048, seed, source=True)
    train = generate(1024, seed + 1)
    calibration = generate(512, seed + 2)
    test = generate(1024, seed + 3)

    policy = Policy()
    history = {"source": fit(policy, source, epochs, seed, 0.003)}
    head_only = deepcopy(policy).requires_grad_(False)
    head_only.head.requires_grad_(True)
    policy.adapt()
    linear = nn.Sequential(nn.Flatten(), nn.Linear(6, 3))
    history["linear"] = fit(linear, train, epochs, seed, 0.05)
    history["head-only"] = fit(head_only, train, epochs, seed, 0.01)
    history["lora"] = fit(policy, train, epochs, seed, 0.01)
    policy.merge()

    with torch.inference_mode():
        temperature = calibrate(policy(calibration[0]), calibration[1])
        states, labels = test
        matrices = {}
        policy_logits = policy(states)
        for name, logits in (
            ("linear", linear(states)),
            ("head-only", head_only(states)),
            ("lora", policy_logits),
        ):
            cells = 3 * labels + logits.argmax(dim=1)
            matrices[name] = cells.bincount(minlength=9).view(3, 3).tolist()
        results = evaluate(matrices)
        for row in results.values():
            row["macro_recall"] = sum(row["recall"].values()) / len(ACTIONS)
        results["lora"].update(
            nll_before=F.cross_entropy(policy_logits, labels).item(),
            nll_after=F.cross_entropy(policy_logits / temperature, labels).item(),
        )

    report = {
        "dataset": "synthetic-v1",
        "seed": seed,
        "epochs": epochs,
        "torch": str(torch.__version__),
        "actions": ACTIONS,
        "class_counts": {
            name: y.bincount(minlength=3).tolist()
            for name, (_, y) in zip(
                ("source", "train", "calibration", "test"), (source, train, calibration, test)
            )
        },
        "training": history,
        "temperature": temperature,
        "matrices": matrices,
        "results": results,
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weights": policy.state_dict(), "temperature": temperature, "format": "synthetic-v1"},
        output / "policy.pt",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def load_policy(checkpoint: Path) -> tuple[Policy, float]:
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["format"] != "synthetic-v1":
        raise ValueError("Expected a synthetic-v1 policy")
    policy = Policy()
    policy.load_state_dict(saved["weights"])
    return policy.eval(), saved["temperature"]


@torch.inference_mode()
def decide(policy: Policy, temperature: float, scores: list[float]) -> dict:
    features = torch.tensor(scores, dtype=torch.float32).reshape(1, 3, 2)
    validate_scores(features)
    probabilities = (policy(features) / temperature).softmax(dim=1)[0]
    return {
        "action": ACTIONS[probabilities.argmax().item()],
        "probabilities": dict(zip(ACTIONS, probabilities.tolist())),
    }


def predict_scores(checkpoint: Path, scores: list[float]) -> dict:
    return decide(*load_policy(checkpoint), scores)
