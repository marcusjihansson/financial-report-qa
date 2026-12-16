"""Replay the actual controller for all policies on one immutable corpus."""

import json
import math
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..controller import AnswerRequest, AnswerRun
from ..embeddings import create_embedder
from ..policies.base import PolicyDecision
from ..policies.registry import PolicyRegistry, Registration, build_registry
from ..policies.transformer import TransformerPolicy
from ..reasoning.provider import Abstain, configured_provider, failure_reason
from ..reranking.cross_encoder import CrossEncoder
from ..retrieval import RetrievalPipeline
from ..store import DocumentInput, InMemoryVectorStore
from ..training import experiment, load_policy
from .datasets import PROTOCOL, FixtureProvider, fixture
from .metrics import measure
from .report import write_report


class FixedDepth:
    model_id = "fixed-depth-2:v1"

    def decide(self, context, *, explain=False):
        return PolicyDecision(self.model_id, "retrieve" if context.round_number == 1 else "stop")


class Cache:
    """Prime outside the timed pass. Reject misses instead of mixing run types."""

    def __init__(self, provider):
        self.provider = provider
        self.model = provider.model
        self.simulated = provider.simulated
        self.frozen = False
        self.values = {}
        self.failures = {}

    def predict(self, program, **inputs):
        key = json.dumps([program, inputs], sort_keys=True, default=lambda x: x.model_dump())
        if key in self.failures:
            raise Abstain(self.failures[key])
        if key not in self.values:
            if self.frozen:
                raise Abstain("cache_miss")
            try:
                self.values[key] = self.provider.predict(program, **inputs)
            except Abstain as exc:
                self.failures[key] = str(exc)
                raise
            except Exception as exc:
                self.failures[key] = failure_reason(exc)
                raise
        return self.values[key]


def replay(
    output: Path,
    checkpoint: Path | None,
    hotpot: Path | None,
    split: str,
    backend: str,
    cached: bool,
    rate: float,
):
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("A finite nonnegative token rate is required")
    if hotpot:
        content = hotpot.read_bytes()
        if sha256(content).hexdigest() != PROTOCOL["subset_sha256"]:
            raise ValueError("Use the pinned prepare-hotpot subset")
        dataset = json.loads(content)
        docs, cases = dataset["docs"], dataset["cases"]
        provider = configured_provider()
        if provider is None:
            raise ValueError("HotpotQA requires DSPY_MODEL")
    else:
        docs, cases = fixture()
        provider = FixtureProvider()
        split = "fixture"
    if cached:
        provider = Cache(provider)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        if not checkpoint:
            experiment(Path(tmp), 42, 12)
            checkpoint = Path(tmp) / "policy.pt"
        model, temp = load_policy(checkpoint)
        digest = sha256(checkpoint.read_bytes()).hexdigest()
    transformer = TransformerPolicy(model, temp, "synthetic-v1:" + digest[:16])
    registry = PolicyRegistry(
        *build_registry(transformer, digest).entries.values(),
        Registration("fixed-depth", "Two searches", FixedDepth(), capabilities=()),
    )
    embedder = create_embedder(backend)
    store = InMemoryVectorStore(embedder.dim, embedder.model_name)
    inputs = [DocumentInput(title, body, external_id=key) for key, (title, body) in docs.items()]
    store_vectors = embedder.embed_documents([f"{d.title}. {d.content}" for d in inputs])
    ids = store.upsert_documents(inputs, store_vectors)
    external = dict(zip(ids, docs, strict=True))
    pipeline = RetrievalPipeline(registry=registry, store=store, embedder=embedder, calibrator=None)
    manifest = {
        "protocol": PROTOCOL,
        "dataset": "hotpot-v1" if hotpot else "museum-v1",
        "split": split,
        "splits": {c["id"]: [c["split"], c["family"]] for c in cases},
        "support_ids": {
            c["id"]: [i for i, key in external.items() if key in c["support"]]
            for c in cases
            if c["split"] == split
        },
        "corpus_sha256": sha256(json.dumps(docs).encode()).hexdigest(),
        "cases_sha256": sha256(json.dumps(cases).encode()).hexdigest(),
        "embedding": embedder.model_name,
        "embedding_dim": embedder.dim,
        "corpus_embeddings_sha256": sha256(store_vectors.tobytes()).hexdigest(),
        "generator": provider.model,
        "simulated": provider.simulated,
        "cache": "primed" if cached else "uncached",
        "usd_per_million_tokens": rate,
        "cost_basis": "estimated uncached equivalent" if cached else "estimated token charges",
        "policies": registry.describe(),
        "temperature": temp,
        "calibration": "raw",
        "search": "dense",
        "reranker": "heuristic",
        "torch": version("torch"),
        "dspy": version("dspy") if hotpot else None,
        "fastembed": version("fastembed") if backend == "fastembed" else None,
        "code_sha256": {
            name: sha256(files("learned_retrieval_policy").joinpath(name).read_bytes()).hexdigest()
            for name in (
                "reasoning/signatures.py",
                "reasoning/planner.py",
                "reasoning/provider.py",
                "reasoning/generate.py",
                "reasoning/verify.py",
                "controller.py",
                "actions.py",
                "experiments/datasets.py",
                "experiments/replay.py",
                "experiments/metrics.py",
                "experiments/report.py",
                "policies/transformer.py",
                "model.py",
                "training.py",
                "evidence.py",
                "policies/heuristic.py",
                "embeddings.py",
            )
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    encoder = CrossEncoder()

    def run():
        for case in cases:
            if case["split"] != split:
                continue
            for policy in PROTOCOL["policies"]:
                req = AnswerRequest(
                    question=case["question"],
                    fact_a=case.get("fact_a"),
                    fact_b=case.get("fact_b"),
                    policy_id=policy,
                    budget=PROTOCOL["budget"],
                )
                result = AnswerRun(req, pipeline, provider, encoder).run()
                yield {
                    "id": case["id"],
                    "family": case["family"],
                    "citation_ids": [c["document_id"] for c in result["citations"]],
                    "metrics": measure(case, result, external),
                    **store.answer_trace(result["request_id"]),
                }

    if cached:
        for _ in run():
            pass
        provider.frozen = True
        priming = {
            "unique_successes": len(provider.values),
            "unique_failures": len(provider.failures),
            "known_tokens": sum(
                usage.get("total_tokens") or 0 for _, usage in provider.values.values()
            ),
        }
        (output / "priming.json").write_text(json.dumps(priming, indent=2))
    rows = []
    with (output / "traces.jsonl").open("w") as stream:
        for row in run():
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    return write_report(output, rows, manifest)
