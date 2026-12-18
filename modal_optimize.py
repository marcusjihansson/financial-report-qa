"""Phase 10 GEPA run on a Modal CPU container (API-bound; runs on while the laptop sleeps).

    export OPENROUTER_API_KEY=...   # passed to this run only, never stored in the image
    learned-retrieval-policy optimize --prepare          # writes runs/phase10/data.json
    modal run --detach modal_optimize.py --cap 6

Outputs land in the `learned-retrieval-policy-runs` Volume under phase10/<run id> and are
copied to runs/phase10/<run id> when the local client is still attached.
"""

import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import modal

ROOT = Path(__file__).parent
DATA = {
    "hotpot": ROOT / "runs/phase10/data.json",
    "finance": ROOT / "runs/finance/gepa-data.json",
}
OUTPUTS = ("report.json", "candidates.json", "instructions.json", "instructions-answer.json")

app = modal.App("lrp-phase10-gepa")
volume = modal.Volume.from_name("learned-retrieval-policy-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync(str(ROOT), extras=["dspy"])
    .uv_pip_install("numpy==2.4.6")
    .env({"DSPY_CACHEDIR": "/tmp/dspy-cache"})
)
for task, path in DATA.items():
    if path.is_file():
        image = image.add_local_file(path, f"/data/{task}.json")
image = image.add_local_python_source("learned_retrieval_policy")
key = modal.Secret.from_dict({"OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY")})


@app.function(
    image=image, cpu=2, memory=4096, timeout=6 * 3600, volumes={"/runs": volume}, secrets=[key]
)
def run(run_id: str, cap: float, max_metric_calls: int, threads: int, task: str) -> dict:
    if task == "finance":
        from learned_retrieval_policy.finance.optimize import optimize
    else:
        from learned_retrieval_policy.reasoning.optimize import optimize

    output = Path("/runs") / ("finance" if task == "finance" else "phase10") / run_id
    ledger = Path("/tmp/ledger.sqlite")  # SQLite needs local locking, not a network volume
    try:
        optimize(Path(f"/data/{task}.json"), output, ledger, cap, max_metric_calls, threads)
    finally:
        output.mkdir(parents=True, exist_ok=True)
        if ledger.exists():
            shutil.copy(ledger, output / "ledger.sqlite")
        volume.commit()
    return {name: (output / name).read_text() for name in OUTPUTS if (output / name).exists()}


@app.local_entrypoint()
def main(cap: float = 6.0, max_metric_calls: int = 2000, threads: int = 8, task: str = "hotpot"):
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Export OPENROUTER_API_KEY first")
    if task not in DATA or not DATA[task].is_file():
        raise SystemExit(f"Prepare {DATA.get(task, task)} first")
    run_id = datetime.now(UTC).strftime("gepa-%Y%m%dT%H%M%SZ")
    folder = "finance" if task == "finance" else "phase10"
    print(f"Volume run: {folder}/{run_id}", flush=True)
    files = run.remote(run_id, cap, max_metric_calls, threads, task)
    local = ROOT / "runs" / folder / run_id
    local.mkdir(parents=True)
    for name, text in files.items():
        (local / name).write_text(text)
    print(f"Copied {sorted(files)} to {local}")
