"""Pinned public encoder and explicit provenance for independent training runs."""

import json
import shutil
from hashlib import file_digest
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

PUBLIC = json.loads(files(__package__).joinpath("encoder.json").read_text())
PUBLIC["files"] = {entry["path"]: entry["sha256"] for entry in PUBLIC["files"]}
WEIGHTS = "model.safetensors"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if set(expected) != set(PUBLIC["files"]):
        raise ValueError("Unexpected finance encoder file list")
    for name in (WEIGHTS, *sorted(set(expected) - {WEIGHTS})):
        if digest(path / name) != expected[name]:
            raise ValueError(f"Unexpected finance encoder weights or configuration: {name}")


def download(target: Path):
    """Fetch only inference artifacts, anonymously. Publish the directory atomically."""
    if target.exists():
        verify(target, PUBLIC["files"])
        return
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "model"
        for name in [*PUBLIC["files"], "LICENSE", "README.md"]:
            source = hf_hub_download(PUBLIC["repo"], name, revision=PUBLIC["revision"], token=False)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, folder / name)
        verify(folder, PUBLIC["files"])
        folder.rename(target)


def independent(path: Path, expected_sha: str):
    """A trusted local Sentence Transformers export with the same encoder layout."""
    hashes = {name: digest(path / name) for name in PUBLIC["files"]}
    if hashes[WEIGHTS] != expected_sha:
        raise ValueError("Unexpected independent checkpoint digest")
    report = path.parent / "train.json"
    training = json.loads(report.read_text()) if report.exists() else {}
    return {
        "source": "independent",
        "files": hashes,
        "training": {
            k: training[k]
            for k in ("triplets_sha256", "seed", "learning_rate", "epochs", "negatives", "rows")
            if k in training
        },
    }
