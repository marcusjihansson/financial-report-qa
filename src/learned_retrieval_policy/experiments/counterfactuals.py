"""Replay a shared pre-decision state with each first action, then stop."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..calibration import ScoreCalibratorBundle
from ..controller import AnswerRequest, AnswerRun
from ..embeddings import create_embedder
from ..policies.base import PolicyDecision
from ..policies.heuristic import JointCoverage
from ..policies.registry import PolicyRegistry, Registration
from ..reasoning.provider import configured_provider
from ..retrieval import RetrievalPipeline
from ..store import DocumentInput, InMemoryVectorStore
from .metrics import measure
from .replay import Cache, _corpus_vectors, load_protocol
from .spending import MeteredGemma
from .splits import partitions

ACTIONS = ("stop", "rerank", "retrieve")
VERSION = "hotpot-first-v1"


def features(context):
    """Only fields available before the first decision. No text, IDs or labels."""
    vectors = np.stack([d.embedding for d in context.candidates[:3]])
    return {
        "raw": context.raw_scores,
        "platt": context.policy_scores,
        "similarity": [float(d.similarity) for d in context.candidates],
        "redundancy": (vectors @ vectors.T)[np.triu_indices(3, 1)].tolist(),
        "round": context.round_number,
        "remaining": context.remaining_budget,
    }


class FirstAction:
    def __init__(self, action):
        self.action = action
        self.model_id = f"{VERSION}:{action}"
        self.initial = None

    def decide(self, context, *, explain=False):
        if context.round_number == 1:
            self.initial = context
            return PolicyDecision(self.model_id, self.action)
        return PolicyDecision(self.model_id, "stop")


def fork(case, resources, external, cache, budget):
    if case["split"] not in ("train", "dev"):
        raise ValueError("Held-out questions cannot be forked")
    row = {k: case[k] for k in ("id", "split", "family")}
    outcomes, missing, traces = {}, {}, {}
    for action in ACTIONS:
        policy = FirstAction(action)
        registry = PolicyRegistry(Registration(action, action, policy))
        pipeline = RetrievalPipeline(registry=registry, **resources)
        request = AnswerRequest(
            question=case["question"],
            policy_id=action,
            budget=budget,
            fact_a=case.get("fact_a"),
            fact_b=case.get("fact_b"),
        )
        result = AnswerRun(request, pipeline, cache, None).run()
        reason = result["termination_reason"]
        if reason == "spend_cap":
            raise RuntimeError("Phase 8 reservation limit reached")
        ctx = policy.initial
        if ctx is None:
            if action != "stop":
                raise RuntimeError("Shared prefix failed during replay")
            return {**row, "excluded": reason}
        state = features(ctx)
        first = result["steps"][0]
        if action == "stop":
            row.update(
                features=state, before=first["before"], heuristic=JointCoverage().decide(ctx).action
            )
            facets = ctx.facets
        elif state != row["features"] or first["before"] != row["before"] or ctx.facets != facets:
            raise RuntimeError("Counterfactual prefix drift")
        traces[action] = {
            "after": first["after"][:3],
            "forced": result["forced_stop"],
            "reason": reason,
            "calls": result["usage"]["calls"],
        }
        if first["executed"] != action or reason in {
            "provider_error",
            "provider_timeout",
            "timeout",
            "usage_unavailable",
            "cache_miss",
        }:
            outcomes[action] = None
            missing[action] = result["forced_stop"] or reason
        else:
            outcomes[action] = measure(case, result, external)
    return {**row, "outcomes": outcomes, "missing": missing, "traces": traces}


def collect(root, workers):
    spec = load_protocol("v2")
    splits = partitions(root / "train-0.parquet", root / "hotpot-v2.json")
    embedder = create_embedder("fastembed")
    path = root / "calibration-bge/calibrator.json"
    calibrator = ScoreCalibratorBundle.load(path)
    if calibrator.embedding_model != embedder.model_name:
        raise ValueError("Incompatible calibration")
    meter = MeteredGemma(configured_provider(), root / "phase8.sqlite")
    directory = root / VERSION
    directory.mkdir(exist_ok=True)
    vectors = root / "cache-v2"
    vectors.mkdir(exist_ok=True)
    cache = Cache(meter, directory / "responses.jsonl")
    manifest = {
        "version": VERSION,
        "model": meter.model,
        "prompt_sha256": cache.prompt_sha256,
        "calibration_sha256": sha256(path.read_bytes()).hexdigest(),
        "embedding": embedder.model_name,
        "budget": spec["budget"],
    }
    for split in ("dev", "train"):
        docs, cases = splits[split]
        store = InMemoryVectorStore(embedder.dim, embedder.model_name)
        inputs = [DocumentInput(n, b, external_id=k) for k, (n, b) in docs.items()]
        matrix = _corpus_vectors(embedder, [f"{d.title}. {d.content}" for d in inputs], vectors)
        external = dict(zip(store.upsert_documents(inputs, matrix), docs, strict=True))
        resources = {
            "store": store,
            "embedder": embedder,
            "calibrator": calibrator,
            "calibration_status": "fitted",
        }
        manifest[split] = {
            "cases_sha256": sha256(json.dumps(cases).encode()).hexdigest(),
            "vectors_sha256": sha256(matrix.tobytes()).hexdigest(),
            "questions": len(cases),
        }
        target = directory / f"{split}.jsonl"
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            target.with_suffix(".tmp").open("w") as stream,
        ):
            run = partial(
                fork, resources=resources, external=external, cache=cache, budget=spec["budget"]
            )
            for row in pool.map(run, cases):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        target.with_suffix(".tmp").replace(target)
        manifest["spend"] = meter.stats()
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(split, manifest["spend"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    collect(args.root, args.workers)
