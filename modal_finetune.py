"""Phase 12b on Modal L4 GPUs: the dev grid, then (after a committed selection) the test run.

    learned-retrieval-policy tatqa baseline                    # fetches the pinned TAT-QA files
    python -c "from pathlib import Path; from learned_retrieval_policy.finance import finetune; \
        finetune.mine(Path('runs/tatqa'), Path('runs/phase12b/triplets.jsonl'))"
    modal run modal_finetune.py --stage dev
    # record results/phase12b/selection.json and commit it, then:
    modal run modal_finetune.py --stage test --run-id <id>

Models stay in the `learned-retrieval-policy-runs` Volume under phase12b/<run id>; per-question
metrics are copied to runs/phase12b/<run id>.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import modal

ROOT = Path(__file__).parent
TRIPLETS = ROOT / "runs/phase12b/triplets.jsonl"
SELECTION = ROOT / "results/phase12b/selection.json"
TATQA = ("tatqa_dataset_train.json", "tatqa_dataset_dev.json", "tatqa_dataset_test_gold.json")
GPU = "L4"
USD_PER_GPU_SECOND = 0.000222  # Modal list price for L4 on 2026-12-18, excluding CPU and memory
GRID = [(lr, negatives) for lr in (2e-5, 5e-5) for negatives in (True, False)]
SEEDS = (0, 1, 2)

app = modal.App("lrp-phase12b-finetune")
volume = modal.Volume.from_name("learned-retrieval-policy-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0")
    .pip_install_from_requirements(str(ROOT / "requirements-finetune-gpu.txt"))
    .env({"HF_HOME": "/root/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(TRIPLETS, "/data/triplets.jsonl")
)
for name in TATQA:
    image = image.add_local_file(ROOT / "runs/tatqa" / name, f"/data/tatqa/{name}")
image = image.add_local_python_source("learned_retrieval_policy")


def config_name(learning_rate: float, negatives: bool, seed: int) -> str:
    return f"lr{learning_rate:g}-{'mined' if negatives else 'inbatch'}-s{seed}"


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=3600, volumes={"/runs": volume})
def fit(run_id: str, learning_rate: float, negatives: bool, seed: int) -> dict:
    from learned_retrieval_policy.finance import finetune

    start = perf_counter()
    output = Path("/runs/phase12b") / run_id / config_name(learning_rate, negatives, seed)
    report = finetune.train(
        Path("/data/triplets.jsonl"), output, learning_rate, seed, negatives=negatives
    )
    dev = finetune.evaluate(str(output / "model"), Path("/data/tatqa"), "dev")
    volume.commit()
    return {"train": report, "dev": dev, "gpu_seconds": perf_counter() - start}


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=3600, volumes={"/runs": volume})
def score(model: str, split: str, run_id: str | None = None) -> dict:
    """Evaluate the base model (by name) or a saved model (by config name) on one split."""
    from learned_retrieval_policy.finance import finetune

    start = perf_counter()
    if model == "base":
        result = finetune.evaluate(
            finetune.BASE, Path("/data/tatqa"), split, finetune.BASE_REVISION
        )
    else:
        path = Path("/runs/phase12b") / run_id / model / "model"
        result = finetune.evaluate(str(path), Path("/data/tatqa"), split)
    return {"model": model, "result": result, "gpu_seconds": perf_counter() - start}


@app.local_entrypoint()
def main(stage: str = "dev", run_id: str = ""):
    if stage == "reproduce":
        from learned_retrieval_policy.finance import artifacts

        run_id = datetime.now(UTC).strftime("reproduce-%Y%m%dT%H%M%SZ")
        local = ROOT / "runs/phase12b" / run_id
        local.mkdir(parents=True)
        remote = f"phase12b/{run_id}/{config_name(5e-5, True, 0)}"
        print(f"One L4 fit and dev evaluation: {remote}", flush=True)
        result = fit.remote(run_id, 5e-5, True, 0)
        (local / "train.json").write_text(json.dumps(result["train"], indent=2))
        (local / "dev.json").write_text(json.dumps(result["dev"]))
        for name in artifacts.PUBLIC["files"]:
            target = local / "model" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as stream:
                volume.read_file_into_fileobj(f"{remote}/model/{name}", stream)
        digest = artifacts.digest(local / "model" / artifacts.WEIGHTS)
        (local / "weights.sha256").write_text(digest + "\n")
        print(f"Independent run: {local}\nWeights SHA-256: {digest}")
    elif stage == "dev":
        run_id = datetime.now(UTC).strftime("ft-%Y%m%dT%H%M%SZ")
        local = ROOT / "runs/phase12b" / run_id
        local.mkdir(parents=True)
        print(f"Volume run: phase12b/{run_id}", flush=True)
        base = score.spawn("base", "dev")
        jobs = [(run_id, lr, neg, seed) for lr, neg in GRID for seed in SEEDS]
        seconds = 0.0
        for (_, lr, neg, seed), out in zip(jobs, fit.starmap(jobs), strict=True):
            name = config_name(lr, neg, seed)
            (local / f"{name}.json").write_text(json.dumps(out))
            seconds += out["gpu_seconds"]
            print(f"{name}: {out['train']['train_seconds']:.0f} s", flush=True)
        out = base.get()
        seconds += out["gpu_seconds"]
        (local / "base-dev.json").write_text(json.dumps(out))
        (local / "gpu.json").write_text(
            json.dumps({"gpu": GPU, "seconds": seconds, "usd": seconds * USD_PER_GPU_SECOND})
        )
        print(f"GPU {seconds / 60:.1f} min, about ${seconds * USD_PER_GPU_SECOND:.2f}")
    elif stage == "test":
        selection = json.loads(SELECTION.read_text())
        if selection["run_id"] != run_id:
            raise SystemExit("The committed selection names another run")
        local = ROOT / "runs/phase12b" / run_id / "test"
        local.mkdir(parents=True)
        models = ["base", *selection["models"]]
        seconds = 0.0
        for out in score.starmap([(m, "test", run_id) for m in models]):
            (local / f"{out['model']}.json").write_text(json.dumps(out))
            seconds += out["gpu_seconds"]
        (local / "gpu.json").write_text(
            json.dumps({"gpu": GPU, "seconds": seconds, "usd": seconds * USD_PER_GPU_SECOND})
        )
        print(f"Test scored for {models}; GPU about ${seconds * USD_PER_GPU_SECOND:.2f}")
    else:
        raise SystemExit("--stage reproduce, --stage dev or --stage test")
