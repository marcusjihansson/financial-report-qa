"""Replay the actual controller for all policies on one immutable corpus."""

import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from ..calibration import ScoreCalibratorBundle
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
from .datasets import SUBSETS, FixtureProvider, fixture
from .metrics import measure
from .report import write_report

PROTOCOL_FILES = {
    "v1": "protocol.json",
    "v2": "protocol-v2.json",
    "v3": "protocol-v3.json",
    "v4": "protocol-v4.json",
}


def load_protocol(name: str) -> dict:
    data = json.loads(files(__package__).joinpath(PROTOCOL_FILES[name]).read_text())
    return {"context": "rank_one", "context_size": 1, **data, "name": name}


def load_instructions(path: Path) -> tuple[tuple[str, str], ...]:
    """An optimized prompt set: replacement docstrings for named signatures only."""
    from ..reasoning.optimize import OPTIMIZABLE

    data = json.loads(path.read_text())["instructions"]
    if (
        not data
        or not set(data) <= set(OPTIMIZABLE)
        or not all(isinstance(v, str) and v.strip() for v in data.values())
    ):
        raise ValueError(f"Instructions may only replace {OPTIMIZABLE}")
    return tuple(sorted(data.items()))


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


class FixedDepth:
    model_id = "fixed-depth-2:v1"

    def decide(self, context, *, explain=False):
        return PolicyDecision(self.model_id, "retrieve" if context.round_number == 1 else "stop")


def _plain(value):
    return value.model_dump() if hasattr(value, "model_dump") else str(value)


class Cache:
    """Exact-input response cache, optionally on disk. Prime outside the scored pass.

    Successful responses persist with their original usage, cost and duration, so
    cached calls report uncached equivalents. Failures are memoized for this run only.
    """

    def __init__(
        self, provider, path: Path | None = None, max_usd: float | None = None, draw: int = 0
    ):
        self.provider = provider
        self.model = provider.model
        self.simulated = provider.simulated
        self.path = path
        self.max_usd = max_usd
        self.lock = Lock()
        # Draw k > 0 is an independent sample of the same calls: its own cache entries.
        self.draw = draw
        self.frozen = False
        self.values = {}
        self.failures = {}
        self.spent = 0.0
        self.real_calls = 0
        self.capped = False
        # Prompts live in the signature docstrings: any edit invalidates cached responses.
        # DSPy 3 also renders prompts differently, so its version joins the key; DSPy 2
        # keys are unchanged, keeping the frozen protocol-v2 caches reproducible.
        prompt = files("learned_retrieval_policy").joinpath("reasoning/signatures.py").read_bytes()
        renderer = _version("dspy") or ""
        if not renderer.startswith("2."):
            prompt += f"\ndspy=={renderer}".encode()
        # Optimized instructions replace signature docstrings, so they are part of the prompt.
        if overrides := getattr(provider, "instructions", ()):
            prompt += json.dumps(sorted(overrides)).encode()
        self.prompt_sha256 = sha256(prompt).hexdigest()
        if path is not None and path.is_file():
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                self.values[entry["key"]] = (entry["output"], entry["usage"])

    def key(self, program, inputs) -> str:
        return sha256(
            json.dumps(
                [self.model, self.prompt_sha256, program, inputs]
                + ([{"draw": self.draw}] if self.draw else []),
                sort_keys=True,
                default=_plain,
            ).encode()
        ).hexdigest()

    def predict(self, program, **inputs):
        key = self.key(program, inputs)
        with self.lock:
            hit = self.values.get(key)
            failure = self.failures.get(key)
        if failure:
            raise Abstain(failure)
        if hit:
            return hit[0], {**hit[1], "cached": True}
        if self.frozen:
            raise Abstain("cache_miss")
        with self.lock:
            if self.max_usd is not None and self.spent >= self.max_usd:
                self.capped = True
                raise Abstain("spend_cap")
        for attempt in range(3):
            started = perf_counter()
            try:
                output, usage = self.provider.predict(program, **inputs)
                break
            except Abstain as exc:
                with self.lock:
                    self.failures[key] = str(exc)
                raise
            except Exception as exc:
                reason = failure_reason(exc)
                if reason == "provider_error" and attempt < 2:
                    time.sleep(2 * (attempt + 1))  # transient rate limits or 5xx
                    continue
                with self.lock:
                    self.failures[key] = reason
                raise
        output = json.loads(json.dumps(output, default=_plain))
        usage = {**usage, "original_ms": round((perf_counter() - started) * 1000, 2)}
        with self.lock:
            self.real_calls += 1
            self.spent += usage.get("cost") or 0
            self.values[key] = (output, usage)
            if self.path is not None:
                with self.path.open("a") as stream:
                    stream.write(json.dumps({"key": key, "output": output, "usage": usage}) + "\n")
        return output, usage


def _corpus_vectors(embedder, texts, cache_dir):
    if cache_dir is None:
        return embedder.embed_documents(texts)
    key = sha256(json.dumps([embedder.model_name, texts]).encode()).hexdigest()[:24]
    path = cache_dir / f"vectors-{key}.npy"
    if path.is_file():
        return np.load(path)
    vectors = embedder.embed_documents(texts)
    np.save(path, vectors)
    return vectors


def replay(
    output: Path,
    checkpoint: Path | None,
    hotpot: Path | None,
    split: str,
    backend: str,
    cached: bool,
    rate: float,
    *,
    protocol: str = "v2",
    context: str | None = None,
    calibrator_path: Path | None = None,
    cache_dir: Path | None = None,
    max_usd: float | None = None,
    workers: int = 1,
    instructions_path: Path | None = None,
    draw: int = 0,
):
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("A finite nonnegative token rate is required")
    spec = load_protocol(protocol)
    context = context or spec["context"]
    if hotpot:
        content = hotpot.read_bytes()
        if sha256(content).hexdigest() != spec["subset_sha256"]:
            raise ValueError(f"Protocol {protocol} requires its pinned prepare-hotpot subset")
        dataset = json.loads(content)
        docs, cases = dataset["docs"], dataset["cases"]
        dataset_name = next(
            f"hotpot-{v}" for v, s in SUBSETS.items() if s["sha256"] == spec["subset_sha256"]
        )
        provider = configured_provider()
        if provider is None:
            raise ValueError("HotpotQA requires DSPY_MODEL")
        if instructions_path is not None:
            overrides = load_instructions(instructions_path)
            provider = replace(provider, instructions=overrides)
        if max_usd is None:
            max_usd = spec.get("spend_cap_usd")
    else:
        docs, cases = fixture()
        dataset_name = "museum-v1"
        provider = FixtureProvider()
        split = "fixture"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    cache = None
    if cached:
        path = (
            cache_dir / f"responses-{sha256(provider.model.encode()).hexdigest()[:16]}.jsonl"
            if cache_dir
            else None
        )
        cache = provider = Cache(provider, path, max_usd, draw)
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
    calibrator, calibration = None, "raw"
    if calibrator_path is not None:
        calibrator = ScoreCalibratorBundle.load(calibrator_path)
        if calibrator.embedding_model != embedder.model_name:
            raise ValueError("Calibrator was fitted for another embedding model")
        calibration = "platt:" + sha256(calibrator_path.read_bytes()).hexdigest()
    store = InMemoryVectorStore(embedder.dim, embedder.model_name)
    inputs = [DocumentInput(title, body, external_id=key) for key, (title, body) in docs.items()]
    store_vectors = _corpus_vectors(
        embedder, [f"{d.title}. {d.content}" for d in inputs], cache_dir
    )
    ids = store.upsert_documents(inputs, store_vectors)
    external = dict(zip(ids, docs, strict=True))
    pipeline = RetrievalPipeline(
        registry=registry,
        store=store,
        embedder=embedder,
        calibrator=calibrator,
        calibration_status="fitted" if calibrator else "unfitted",
    )
    selected = [c for c in cases if c["split"] == split]
    manifest = {
        "protocol": spec,
        "dataset": dataset_name,
        "split": split,
        "context": context,
        "splits": {c["id"]: [c["split"], c["family"]] for c in cases},
        "support_ids": {
            c["id"]: [i for i, key in external.items() if key in c["support"]] for c in selected
        },
        "corpus_sha256": sha256(json.dumps(docs).encode()).hexdigest(),
        "cases_sha256": sha256(json.dumps(cases).encode()).hexdigest(),
        "embedding": embedder.model_name,
        "embedding_dim": embedder.dim,
        "corpus_embeddings_sha256": sha256(np.asarray(store_vectors).tobytes()).hexdigest(),
        "generator": provider.model,
        "simulated": provider.simulated,
        "cache": "primed" if cached else "uncached",
        "usd_per_million_tokens": rate,
        "cost_basis": "reported provider cost where available, else tokens x rate; "
        + ("uncached equivalent" if cached else "charged"),
        "policies": registry.describe(),
        "checkpoint_sha256": digest,
        "temperature": temp,
        "calibration": calibration,
        "instructions": (
            {
                "path": instructions_path.name,
                "sha256": sha256(instructions_path.read_bytes()).hexdigest(),
                "programs": sorted(dict(overrides)),
            }
            if instructions_path
            else None
        ),
        "search": "dense",
        "reranker": "heuristic",
        "workers": workers,
        "draw": draw,
        "versions": {p: _version(p) for p in ("torch", "dspy", "litellm", "fastembed", "numpy")},
        "code_sha256": {
            name: sha256(files("learned_retrieval_policy").joinpath(name).read_bytes()).hexdigest()
            for name in (
                "reasoning/signatures.py",
                "reasoning/planner.py",
                "reasoning/provider.py",
                "reasoning/generate.py",
                "reasoning/verify.py",
                "reasoning/optimize.py",
                "controller.py",
                "actions.py",
                "experiments/datasets.py",
                "experiments/replay.py",
                "experiments/metrics.py",
                "experiments/report.py",
                "policies/heuristic.py",
                "policies/transformer.py",
                "model.py",
                "training.py",
                "evidence.py",
                "embeddings.py",
            )
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    encoder = CrossEncoder()

    def answer_case(case):
        rows = []
        for policy in spec["policies"]:
            req = AnswerRequest(
                question=case["question"],
                fact_a=case.get("fact_a"),
                fact_b=case.get("fact_b"),
                policy_id=policy,
                context=context,
                budget=spec["budget"],
            )
            result = AnswerRun(req, pipeline, provider, encoder).run()
            trace = store.answer_trace(result["request_id"])
            rows.append(
                {
                    "id": case["id"],
                    "family": case["family"],
                    "citation_ids": [c["document_id"] for c in result["citations"]],
                    "metrics": measure(case, result, external),
                    **trace,
                }
            )
        return rows

    def run():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [row for rows in pool.map(answer_case, selected) for row in rows]

    if cached:
        # A second pass fills entries that a request deadline interrupted.
        for _ in range(2):
            before = len(cache.values)
            run()
            if len(cache.values) == before:
                break
        if cache.capped:
            raise RuntimeError(f"Spend cap ${max_usd} reached while priming; results incomplete")
        cache.frozen = True
    rows = run()
    with (output / "traces.jsonl").open("w") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    calls = [c for r in rows for c in r["usage"]["calls"]]
    manifest["run_stats"] = {
        "actual_spend_usd": cache.spent if cache else None,
        "real_calls": cache.real_calls if cache else None,
        "cached_entries": len(cache.values) if cache else None,
        "served_by": dict(Counter(c.get("served_by") for c in calls)),
        "failures": dict(Counter(c["failure"] for c in calls if c.get("failure"))),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return write_report(output, rows, manifest)
