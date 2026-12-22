"""Serve a read-only Phase 12b snapshot. Run as a module to prepare it offline."""

import argparse
import json
import shutil
from hashlib import file_digest
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import numpy as np

from ..search import index
from ..search.cascade import Cascade
from . import tatqa

SPEC = json.loads(
    files("learned_retrieval_policy.experiments").joinpath("protocol-native.json").read_text()
)
N7_VECTORS = "33dcc402374942080602bdd5570323db67cdf7731e26cc60f7271c66a953c1d7"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encoder(path: Path):
    if digest(path / "model.safetensors") != SPEC["weights_sha256"]:
        raise ValueError("Unexpected finance encoder weights")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
    model.max_seq_length = 512
    return model


def prepare(output: Path) -> None:
    """Export passages only. Reuse the N7 matrix or encode from the pinned weights."""
    if output.exists():
        raise FileExistsError(output)
    chunks, _ = tatqa.load(Path("runs/tatqa"))
    if tatqa.corpus_sha256(chunks) != SPEC["corpus_sha256"]:
        raise ValueError("Unexpected finance corpus")
    source = Path("runs/finance")
    cached = source / f"vectors-st-tuned-s0-{SPEC['corpus_sha256'][:12]}.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "snapshot"
        shutil.copytree(source / "tuned-s0", bundle / "model")
        model = encoder(bundle / "model")
        vectors = bundle / "vectors.npy"
        if cached.exists() and digest(cached) == N7_VECTORS:
            shutil.copyfile(cached, vectors)
        else:
            matrix = model.encode(
                [c["text"] for c in chunks], batch_size=64, normalize_embeddings=True
            )
            np.save(vectors, matrix)
        passages = [{"id": c["id"], "text": c["text"]} for c in chunks]
        manifest = {"vectors_sha256": digest(vectors), "passages": passages}
        (bundle / "corpus.json").write_text(json.dumps(manifest), encoding="utf-8")
        bundle.rename(output)


class FinanceSearch:
    """One encoder and immutable index per worker; only encoding needs serialization."""

    def __init__(self, model, passages, matrix, backend="auto"):
        if backend not in ("auto", "numpy", "vnni"):
            raise ValueError("FINANCE_SEARCH_BACKEND must be auto, numpy or vnni")
        if matrix.shape != (len(passages), 384) or matrix.dtype != np.float32:
            raise ValueError("Expected one FP32 × 384 vector per passage")
        supported = index._retrieval is not None and "vnni" in index._retrieval.backends()
        if backend == "vnni" and not supported:
            raise RuntimeError("Finance VNNI requires the retrieval extension and AVX-512 VNNI")
        self.model = model
        self.lock = Lock()
        self.passages = passages
        self.full = index.DenseIndex(matrix)
        native = backend != "numpy" and supported
        self.cascade = Cascade(self.full, "int8", 128) if native else None
        self.backend = "int8_128_25_vnni" if native else "numpy_fp32"

    @classmethod
    def load(cls, root: Path, backend="auto"):
        manifest = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
        passages = manifest["passages"]
        if (
            len(passages) != SPEC["deployment_size"]
            or tatqa.corpus_sha256(passages) != SPEC["corpus_sha256"]
        ):
            raise ValueError("Unexpected finance corpus")
        vectors = root / "vectors.npy"
        if digest(vectors) != manifest["vectors_sha256"]:
            raise ValueError("Unexpected finance matrix")
        return cls(encoder(root / "model"), passages, np.load(vectors, allow_pickle=False), backend)

    def search(self, question: str) -> dict:
        start = perf_counter()
        with self.lock:
            query = self.model.encode(question, normalize_embeddings=True)
        encoded = perf_counter()
        if self.cascade is None:
            ids = self.full.search(query, 5)
        else:
            ids = self.cascade.search(query, 5, candidates=25, backend="vnni")
        elapsed = perf_counter() - encoded
        scores = self.full.matrix[ids] @ query
        return {
            "backend": self.backend,
            "encoding_ms": (encoded - start) * 1000,
            "search_ms": elapsed * 1000,
            "passages": [
                {"id": self.passages[i]["id"], "text": self.passages[i]["text"], "score": float(s)}
                for i, s in zip(ids, scores, strict=True)
            ],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/native/serve"))
    prepare(parser.parse_args().output)
