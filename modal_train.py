"""Optional Modal runner for independent CPU training jobs."""

import json
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("learned-retrieval-policy")
volume = modal.Volume.from_name("learned-retrieval-policy-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.4.6")
    .pip_install("torch==2.15.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("learned_retrieval_policy")
)


@app.function(image=image, cpu=1, memory=2048, timeout=600, volumes={"/runs": volume})
def train(seed: int, epochs: int, run_id: str) -> tuple[dict, bytes]:
    from learned_retrieval_policy.training import experiment

    destination = Path("/runs") / run_id / str(seed)
    report = experiment(destination, seed, epochs)
    volume.commit()
    return report, (destination / "policy.pt").read_bytes()


@app.local_entrypoint()
def main(seeds: str = "42", epochs: int = 12):
    seed_list = [int(value) for value in seeds.split(",")]
    if len(set(seed_list)) != len(seed_list) or not 1 <= len(seed_list) <= 10:
        raise ValueError("Provide 1–10 distinct seeds")
    if epochs < 1 or any(not 0 <= seed < 2**32 - 4 for seed in seed_list):
        raise ValueError("Invalid seed or epoch count")
    run_id = uuid4().hex
    print(f"Volume run: {run_id}", flush=True)
    jobs = [(seed, epochs, run_id) for seed in seed_list]
    for report, weights in train.starmap(jobs):
        path = Path("runs/modal") / run_id / str(report["seed"])
        path.mkdir(parents=True)
        (path / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (path / "policy.pt").write_bytes(weights)
        print(f"{path}: LoRA accuracy {report['results']['lora']['accuracy']:.2%}")
