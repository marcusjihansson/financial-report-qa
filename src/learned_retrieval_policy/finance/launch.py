"""Prepare and serve the full finance demo, without requiring training credentials."""

import argparse
import os
from pathlib import Path

from filelock import FileLock

from . import demo, search


def configure():
    mode = os.getenv("FINANCE_LIVE", "auto")
    key = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    if mode not in {"auto", "0", "1"}:
        raise ValueError("FINANCE_LIVE must be auto, 0 or 1")
    if mode == "1" and not key:
        raise ValueError("FINANCE_LIVE=1 requires OPENROUTER_API_KEY")
    if os.getenv("FINANCE_SAMPLE") == "1":
        raise ValueError("Unset FINANCE_SAMPLE for the trained demo")
    live = key and mode != "0"
    if live:
        demo.budget()
    os.environ["FINANCE_LIVE"] = "1" if live else "0"
    os.environ.setdefault("EMBEDDING_BACKEND", "hash")
    os.environ.setdefault("FINANCE_SEARCH_DIR", "runs/finance-demo/serve")
    os.environ.setdefault("POLICY_CHECKPOINT", "runs/example/policy.pt")
    return live


def initialize():
    from ..training import experiment

    root = Path(os.environ["FINANCE_SEARCH_DIR"])
    checkpoint = Path(os.environ["POLICY_CHECKPOINT"])
    Path("runs").mkdir(exist_ok=True)
    with FileLock("runs/finance-setup.lock"):
        if not root.exists():
            if os.getenv("FINANCE_MODEL_SHA256"):
                raise ValueError("Prepare the independent model snapshot first")
            search.prepare(root)
        if not checkpoint.is_file():
            if checkpoint.name != "policy.pt":
                raise FileNotFoundError(checkpoint)
            experiment(checkpoint.parent, seed=42, epochs=12)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    live = configure()
    initialize()
    print(
        "Live answers enabled on explicit submission."
        if live
        else "Local search and guided answers only.",
        flush=True,
    )
    uvicorn.run(
        "learned_retrieval_policy.api:create_app", factory=True, host=args.host, port=args.port
    )


if __name__ == "__main__":
    main()
