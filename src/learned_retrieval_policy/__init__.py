"""Replay historical results or train a separate CPU retrieval policy."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

from .evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("evaluate", help="replay historical counts")
    replay.add_argument("--json", action="store_true", help="emit machine-readable results")
    train = commands.add_parser("train", help="run the synthetic CPU experiment")
    train.add_argument("--output", type=Path, default=Path("runs/example"))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=12)
    predict = commands.add_parser("predict", help="score three ranked documents")
    predict.add_argument("--checkpoint", type=Path, default=Path("runs/example/policy.pt"))
    predict.add_argument("scores", type=float, nargs=6, help="two match scores per document")
    args = parser.parse_args()
    if args.command != "evaluate":
        try:
            from .training import experiment, predict_scores
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            parser.error("Training and inference require uv run --extra train learned-retrieval-policy ...")
        try:
            if args.command == "train":
                report = experiment(args.output, args.seed, args.epochs)
                print("Synthetic test results (not historical v6)")
                for name, result in report["results"].items():
                    print(f"{name:16} accuracy {result['accuracy']:.2%}   "
                          f"macro recall {result['macro_recall']:.2%}")
                print(f"Saved policy.pt and report.json in {args.output}")
            else:
                print(json.dumps(predict_scores(args.checkpoint, args.scores), indent=2))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    artifact = files(__package__).joinpath("historical-v6.json")
    results = evaluate(json.loads(artifact.read_text(encoding="utf-8")))
    if args.json:
        print(json.dumps(results, indent=2))
        return

    print("Policy       Correct   Accuracy   vs stop    Retrieve hits   Extra searches*")
    for name, row in results.items():
        hits = f"{row['retrieve_hits']}/{row['retrieve_support']}"
        print(
            f"{name:<12} {row['correct']:>3}/{row['total']}   {row['accuracy']:>7.2%}"
            f"   {row['gap_pp']:+5.2f} pp   {hits:>8}          {row['unneeded_searches']}"
        )
    print("* Predicted retrieve when the reference action was stop.")
