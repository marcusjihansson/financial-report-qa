"""Local, first-decision training on the public Phase 8 regret vectors."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from ..dataset import generate
from ..evaluation import ACTIONS
from ..model import EvidenceModel
from ..training import calibrate, fit
from .report import bootstrap

SEEDS = (42, 43, 44, 45, 46)
MODELS = ("logistic", "boosted", "transformer", "lora")


def load_rows(directory):
    card = json.loads((directory / "report.json").read_text())
    seen = set()
    partitions = {}
    for split in ("train", "dev"):
        data = gzip.decompress((directory / f"labels-{split}.jsonl.gz").read_bytes())
        if sha256(data).hexdigest() != card[split]["labels_sha256"]:
            raise ValueError(f"{split} label digest mismatch")
        rows = [json.loads(line) for line in data.splitlines()]
        for row in rows:
            if row["split"] != split or row["id"] in seen:
                raise ValueError("Duplicate or misassigned question")
            seen.add(row["id"])
        partitions[split] = rows
    train = sorted(partitions["train"], key=lambda r: sha256(r["id"].encode()).digest())
    partitions["train"] = [r for i, r in enumerate(train) if i % 5]
    partitions["calibration"] = train[::5]
    return partitions, card


def vector(state):
    scores = np.asarray(state["platt"])
    similarities = np.asarray(state["similarity"])
    if scores.shape != (3, 2) or similarities.shape != (10,):
        raise ValueError("Expected three selected passages and a ten-hit pool")
    joint = scores.min(axis=1)
    complementary = scores.max(axis=0).min()
    mass = np.exp(10 * (similarities - similarities.max()))
    mass /= mass.sum()
    return np.r_[
        scores.ravel(),
        np.ravel(state["raw"]),
        similarities,
        state["redundancy"],
        state["round"],
        state["remaining"],
        -np.diff(similarities[:4]),
        joint,
        complementary,
        complementary - joint.max(),
        -(mass * np.log(mass)).sum(),
    ]


def gains(regrets):
    """Reward over the worst action. Equal utility gives equal target mass."""
    return regrets.max(axis=1, keepdims=True) - regrets


def train(kind, x, regret, seed):
    weights = gains(regret)
    weights /= weights.sum() / len(x)
    if kind in ("logistic", "boosted"):
        model = (
            LogisticRegression(C=0.1, max_iter=500, random_state=seed)
            if kind == "logistic"
            else GradientBoostingClassifier(
                n_estimators=50,
                max_depth=2,
                min_samples_leaf=15,
                learning_rate=0.05,
                max_features=0.8,
                random_state=seed,
            )
        )
        rows, actions = np.nonzero(weights)
        return model.fit(x[rows, 6:], actions, sample_weight=weights[rows, actions])

    torch.manual_seed(seed)
    model = EvidenceModel(x.shape[1] - 6)
    if kind == "lora":
        fit(model.encoder, generate(2048, seed, source=True), 12, seed, 0.003)
        model.encoder.adapt()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    inputs, targets = torch.Tensor(x), torch.Tensor(weights)
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = -(model(inputs).log_softmax(1) * targets).sum(1).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    if kind == "lora":
        model.encoder.merge()
    return model.eval()


@torch.inference_mode()
def logits(model, x):
    if isinstance(model, nn.Module):
        return model(torch.Tensor(x))
    return torch.Tensor(model.decision_function(x[:, 6:]))


def transform(scaler, features):
    # Keep the original three Platt pairs for the synthetic-pretrained encoder.
    return np.column_stack((features[:, :6], scaler.transform(features)))


def save_reload(path, model, scaler, temperature):
    """Round-trip only artifacts just created in this process (joblib uses pickle)."""
    artifact = {"model": model, "scaler": scaler, "temperature": temperature, "actions": ACTIONS}
    joblib.dump(artifact, path)
    return joblib.load(path)


def metrics(pred, regrets, labels):
    chosen = regrets[np.arange(len(pred)), pred]
    improvement = regrets[:, 0] - chosen
    return {
        "regret": float(chosen.mean()),
        "gain_vs_stop": float(improvement.mean()),
        "paired_ci": bootstrap(improvement, 10000, 0, 0.95),
        "accuracy": float((pred == labels).mean()),
        "actions": dict(Counter(ACTIONS[a] for a in pred)),
        "wins": int((improvement > 0).sum()),
        "losses": int((improvement < 0).sum()),
    }


def experiment(directory, output):
    partitions, card = load_rows(directory)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    features = {
        s: np.stack([vector(r["features"]) for r in rows]) for s, rows in partitions.items()
    }
    scaler = StandardScaler().fit(features["train"])
    x = {s: transform(scaler, f) for s, f in features.items()}
    regrets = {
        s: np.array([[r["regret"][a] for a in ACTIONS] for r in rows])
        for s, rows in partitions.items()
    }
    labels = {
        s: np.array([ACTIONS.index(r["action"]) for r in rows]) for s, rows in partitions.items()
    }
    dev = labels["dev"]
    report = {
        "dataset": card["version"],
        "lambda": card["lambda"],
        "label_hashes": {s: card[s]["labels_sha256"] for s in ("train", "dev")},
        "counts": {s: dict(Counter(r["action"] for r in rows)) for s, rows in partitions.items()},
        "versions": {
            "torch": str(torch.__version__),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "always-stop": metrics(np.zeros_like(dev), regrets["dev"], dev),
        "models": {},
    }
    with threadpool_limits(limits=1):
        for kind in MODELS:
            runs = []
            for seed in SEEDS:
                start = perf_counter()
                model = train(kind, x["train"], regrets["train"], seed)
                seconds = perf_counter() - start
                temperature = calibrate(
                    logits(model, x["calibration"]), torch.tensor(labels["calibration"])
                )
                raw = logits(model, x["dev"])
                path = output / f"{kind}-{seed}.joblib"
                saved = save_reload(path, model, scaler, temperature)
                restored = logits(saved["model"], transform(saved["scaler"], features["dev"]))
                torch.testing.assert_close(
                    restored / saved["temperature"], raw / temperature, rtol=0, atol=0
                )
                run = metrics(raw.argmax(1).numpy(), regrets["dev"], dev)
                for name, t in (("nll", 1), ("calibrated_nll", temperature)):
                    run[name] = nn.functional.cross_entropy(raw / t, torch.tensor(dev)).item()
                run.update(seed=seed, temperature=temperature, fit_seconds=seconds)
                path.with_suffix(".json").write_text(json.dumps(run, indent=2))
                runs.append(run)
            report["models"][kind] = {
                "runs": runs,
                **{
                    k: float(np.mean([r[k] for r in runs]))
                    for k in (
                        "regret",
                        "gain_vs_stop",
                        "nll",
                        "calibrated_nll",
                        "fit_seconds",
                    )
                },
            }
    best = min(MODELS, key=lambda k: report["models"][k]["regret"])
    report["best_learned"] = best
    report["beats_stop"] = report["models"][best]["gain_vs_stop"] > 0
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/phase8"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase9"))
    args = parser.parse_args()
    result = experiment(args.data, args.output)
    print("Always-stop:", result["always-stop"])
    for name, summary in result["models"].items():
        print(name, {k: v for k, v in summary.items() if k != "runs"})
