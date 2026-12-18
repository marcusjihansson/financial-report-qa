"""Replay historical results, train a CPU retrieval policy, or run score validation."""

import argparse
import json
import os
from importlib.resources import files
from pathlib import Path

from .evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("evaluate", help="replay historical counts")
    replay.add_argument("--json", action="store_true", help="emit machine-readable results")
    prepare = commands.add_parser(
        "prepare-hotpot", help="prepare pinned HotpotQA development subset"
    )
    prepare.add_argument("--version", choices=("v1", "v2"), default="v2")
    prepare.add_argument("--output", type=Path)
    compare = commands.add_parser("replay", help="compare bounded answer policies")
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--protocol", choices=("v1", "v2", "v3", "v4"), default="v2")
    compare.add_argument("--instructions", type=Path, help="optimized prompt set (JSON)")
    compare.add_argument("--context", choices=("top_k", "rank_one"), help="ablation override")
    compare.add_argument("--checkpoint", type=Path)
    compare.add_argument("--calibrator", type=Path)
    compare.add_argument("--hotpot", type=Path)
    compare.add_argument("--split", choices=("dev", "test"), default="dev")
    compare.add_argument("--embedder", choices=("hash", "fastembed"), default="hash")
    compare.add_argument("--cached", action="store_true")
    compare.add_argument("--cache-dir", type=Path, help="persist responses and corpus vectors")
    compare.add_argument("--max-usd", type=float, help="abort priming at this real spend")
    compare.add_argument("--workers", type=int, default=1)
    compare.add_argument("--draw", type=int, default=0, help="independent repeat index")
    compare.add_argument("--usd-per-million-tokens", type=float, default=0)

    paired = commands.add_parser("compare-instructions", help="pair baseline and optimized runs")
    paired.add_argument("--baseline", type=Path, nargs="+", required=True, help="one run per draw")
    paired.add_argument("--candidate", type=Path, nargs="+", required=True)
    paired.add_argument("--output", type=Path)

    optimize = commands.add_parser("optimize", help="GEPA instruction optimization (Phase 10)")
    optimize.add_argument("--prepare", action="store_true", help="precompute the top three")
    optimize.add_argument("--data", type=Path, default=Path("runs/phase10/data.json"))
    optimize.add_argument("--output", type=Path)
    optimize.add_argument("--ledger", type=Path, default=Path("runs/phase10/ledger.sqlite"))
    optimize.add_argument("--cap", type=float, default=1.0, help="USD for this ledger")
    optimize.add_argument("--max-metric-calls", type=int, default=2000)
    optimize.add_argument("--threads", type=int, default=8)
    optimize.add_argument("--val-size", type=int, default=150)
    optimize.add_argument("--train-size", type=int)

    finance = commands.add_parser("tatqa", help="open-corpus TAT-QA diagnostics (Phase 12a)")
    finance.add_argument("step", choices=("baseline", "specificity", "transfer"))
    finance.add_argument("--data", type=Path, default=Path("runs/tatqa"))
    finance.add_argument("--output", type=Path, default=Path("runs/phase12a/dev"))
    finance.add_argument("--ledger", type=Path, default=Path("runs/phase12a/ledger.sqlite"))
    finance.add_argument("--split", choices=("dev", "test"), default="dev", help="specificity only")
    finance.add_argument("--cap", type=float, default=3.0, help="USD for this ledger")
    finance.add_argument(
        "--instructions", type=Path, default=Path("results/phase10/instructions.json")
    )

    fin = commands.add_parser("finance", help="finance answer path over open-corpus TAT-QA")
    fin.add_argument("step", choices=("run", "prepare-gepa", "optimize"))
    fin.add_argument("--data", type=Path, default=Path("runs/tatqa"))
    fin.add_argument("--output", type=Path, required=True)
    fin.add_argument("--arms", nargs="+", default=["own", "base", "tuned"])
    fin.add_argument("--split", choices=("dev", "test"), default="dev")
    fin.add_argument("--size", type=int, default=100)
    fin.add_argument("--draws", type=int, default=1)
    fin.add_argument("--instructions", type=Path)
    fin.add_argument("--cache", action="store_true", help="DSPy response cache (dev only)")
    fin.add_argument("--ledger", type=Path, default=Path("runs/finance/ledger.sqlite"))
    fin.add_argument("--cap", type=float, default=6.0, help="USD for this ledger")
    fin.add_argument("--max-metric-calls", type=int, default=1500)

    train = commands.add_parser("train", help="run the synthetic CPU experiment")
    train.add_argument("--output", type=Path, default=Path("runs/example"))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=12)

    predict = commands.add_parser("predict", help="score three ranked documents")
    predict.add_argument("--checkpoint", type=Path, default=Path("runs/example/policy.pt"))
    predict.add_argument("scores", type=float, nargs=6, help="two match scores per document")

    val = commands.add_parser(
        "validate-scores", help="validate real retrieval scores against synthetic policy features"
    )
    val.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.getenv("POLICY_CHECKPOINT", "runs/example/policy.pt")),
    )
    val.add_argument("--output", type=Path)
    val.add_argument("--embedder", choices=("fastembed", "hash"))

    seed_cmd = commands.add_parser("seed-corpus", help="seed the two-fact benchmark corpus")
    seed_cmd.add_argument("--embedder", choices=("fastembed", "hash"))

    serve_cmd = commands.add_parser("serve", help="start the FastAPI web app and dashboard")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "prepare-hotpot":
        from .experiments.datasets import prepare_hotpot

        path = args.output or Path(f"runs/hotpot-{args.version}.json")
        if path.exists():
            parser.error("Choose a new subset path")
        prepare_hotpot(path, args.version)
        print(path)
        return

    if args.command == "replay":
        from .experiments.replay import replay as run_replay

        if args.output.exists():
            parser.error("Choose a new run directory")
        print(
            run_replay(
                args.output,
                args.checkpoint,
                args.hotpot,
                args.split,
                args.embedder,
                args.cached,
                args.usd_per_million_tokens,
                protocol=args.protocol,
                context=args.context,
                calibrator_path=args.calibrator,
                cache_dir=args.cache_dir,
                max_usd=args.max_usd,
                workers=max(1, args.workers),
                instructions_path=args.instructions,
                draw=args.draw,
            )
        )
        return

    if args.command == "compare-instructions":
        from .experiments.report import compare_runs

        print(compare_runs(args.baseline, args.candidate, args.output))
        return

    if args.command == "finance":
        from .finance import endtoend
        from .finance import optimize as finance_gepa

        if args.step == "prepare-gepa":
            print(finance_gepa.prepare(args.data, args.output))
        elif args.step == "optimize":
            report = finance_gepa.optimize(
                args.data, args.output, args.ledger, args.cap, args.max_metric_calls
            )
            print({k: report[k] for k in ("baseline_val_f1", "best_val_f1", "changed")})
        else:
            if args.split == "test" and args.cache:
                raise SystemExit("Test draws must be fresh: no --cache")
            report = endtoend.run(
                args.data,
                args.output,
                args.arms,
                args.split,
                args.size,
                args.draws,
                args.ledger,
                args.cap,
                args.instructions,
                args.cache,
            )
            print(
                json.dumps(
                    {
                        a: {k: v for k, v in d.items() if k != "reasons"}
                        for a, d in report["arms"].items()
                    },
                    indent=1,
                )
            )
        return

    if args.command == "tatqa":
        from .finance import baseline, transfer

        if args.step == "baseline":
            baseline.run(args.data, args.output)
            print((args.output / "baseline.md").read_text())
        elif args.step == "specificity":
            report = transfer.label_specificity(
                args.data, args.output, args.ledger, args.cap, args.split
            )
            print(f"identifying {report['identifying_share']:.1%}, failures {report['failures']}")
        else:
            report = transfer.transfer(
                args.data, args.output, args.instructions, args.ledger, args.cap
            )
            print(json.dumps({k: report[k] for k in ("arms", "f1_delta", "f1_delta_ci")}))
        return

    if args.command == "optimize":
        from .reasoning import optimize as phase10

        if args.prepare:
            print(phase10.prepare(Path("runs"), args.data))
            return
        if args.output is None or args.output.exists():
            parser.error("Choose a new --output directory")
        report = phase10.optimize(
            args.data,
            args.output,
            args.ledger,
            args.cap,
            args.max_metric_calls,
            args.threads,
            args.val_size,
            args.train_size,
        )
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in ("baseline_val_f1", "best_val_f1", "candidates", "changed", "spend")
                },
                indent=2,
            )
        )
        return

    if args.command == "evaluate":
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
        return

    if args.command == "serve":
        try:
            import uvicorn
        except ModuleNotFoundError:
            parser.error("Serving requires: uv run --extra train --extra app ...")
        uvicorn.run(
            "learned_retrieval_policy.api:create_app",
            host=args.host,
            port=args.port,
            factory=True,
        )
        return

    if args.command == "seed-corpus":
        from .embeddings import create_embedder
        from .retrieval import seed_benchmark_corpus
        from .store import create_store

        embedder = create_embedder(backend=args.embedder)
        store = create_store(dim=embedder.dim, model_name=embedder.model_name)
        try:
            count = seed_benchmark_corpus(store, embedder)
            print(f"Seeded {count} passages into {store.store_kind} ({embedder.model_name})")
        finally:
            store.close()
        return

    if args.command == "validate-scores":
        from filelock import FileLock

        from .embeddings import create_embedder
        from .validation import run_score_validation

        embedder = create_embedder(backend=args.embedder)
        path = (
            args.output / "calibrator.json"
            if args.output
            else Path(os.getenv("CALIBRATOR_PATH", "runs/calibration/calibrator.json"))
        )
        with FileLock(str(path) + ".lock", timeout=0):
            report = run_score_validation(args.checkpoint, embedder, calibrator_path=path)
        print(f"Fixed-passage validation ({report['embedding_model']}):")
        shift = report["distribution_shift"]
        print(
            f"  Fact ROC-AUC: {shift['fact_presence_roc_auc']:.3f}  "
            f"Real present: {shift['real_present_mean']:.3f}  "
            f"Real absent: {shift['real_absent_mean']:.3f}"
        )
        for name, row in report["results"].items():
            print(
                f"  {name:14} accuracy {row['accuracy']:.2%}   "
                f"macro recall {row['macro_recall']:.2%}"
            )
        live = report["live_retrieval"]
        print(
            f"Live search: {live['same_set']}/{live['queries']} exact top-3 sets; "
            f"mean overlap {live['mean_overlap_at_3']:.2%}"
        )
        print(f"Saved {path} and adjacent validation report")
        return

    try:
        from .training import experiment, predict_scores
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        parser.error(
            "Training and inference require uv run --extra train learned-retrieval-policy ..."
        )
    try:
        if args.command == "train":
            report = experiment(args.output, args.seed, args.epochs)
            print("Synthetic test results (not historical v6)")
            for name, result in report["results"].items():
                print(
                    f"{name:16} accuracy {result['accuracy']:.2%}   "
                    f"macro recall {result['macro_recall']:.2%}"
                )
            print(f"Saved policy.pt and report.json in {args.output}")
        else:
            print(json.dumps(predict_scores(args.checkpoint, args.scores), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
