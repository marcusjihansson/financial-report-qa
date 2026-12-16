"""Offline-only sidecar probe. Never accepts a live DecisionContext."""

import argparse
import json
import math
import re
from hashlib import file_digest, sha256
from ipaddress import ip_address
from pathlib import Path
from time import perf_counter

import httpx

from .laya_state import OPTIONS, question

LEGAL = ("retrieve", "rerank", "stop")


def mask(distribution: dict) -> dict[str, float]:
    if not isinstance(distribution, dict) or set(distribution) != set(OPTIONS):
        raise ValueError("Unexpected action vocabulary")
    if any(
        type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
        for p in distribution.values()
    ):
        raise ValueError("Invalid probability")
    mass = sum(distribution[k] for k in LEGAL)
    # Each of the five wire probabilities is rounded independently to four places.
    if not mass or not math.isclose(sum(distribution.values()), 1, abs_tol=0.00025):
        raise ValueError("Invalid probability mass")
    return {k: distribution[k] / mass for k in LEGAL}


class LayaShadow:
    def __init__(
        self,
        client: httpx.Client,
        instructions: str,
        criteria: dict,
        *,
        checkpoint_sha256: str,
        temperature: float,
        timeout: float = 2,
        checkpoint: Path | None = None,
    ):
        if not ip_address(client.base_url.host).is_loopback:
            raise ValueError("Loopback sidecar required")
        if not re.fullmatch("[0-9a-f]{64}", checkpoint_sha256) or not 0.1 <= temperature <= 10:
            raise ValueError("Expected checkpoint SHA-256 and fitted temperature")
        self.client = client
        self.questions = question(instructions, criteria)
        self.digest = checkpoint_sha256
        self.temperature = temperature
        self.timeout = timeout
        self.checkpoint = checkpoint

    def probe(self, state_rich: str, reference_action: str) -> dict:
        start = perf_counter()
        result = {"checkpoint_sha256": self.digest, "compatible": False, "disagreement": None}
        try:
            if not isinstance(state_rich, str) or not state_rich.strip() or len(state_rich) > 50000:
                raise ValueError("Missing or oversized archived state")
            if reference_action not in LEGAL:
                raise ValueError("Invalid reference action")
            health = (
                self.client.get("/health", timeout=self.timeout, follow_redirects=False)
                .raise_for_status()
                .json()
            )
            if (
                health["status"] != "ok"
                or health["fitted"] is not True
                or health["backend"] not in ("torch", "llama")
                or health["temperature"] != self.temperature
                or (health["backend"] == "llama" and health["gguf_sha256"] != self.digest)
                or (
                    health["backend"] == "torch"
                    and self.checkpoint is not None
                    and (Path(health["model"]) / "model.safetensors").resolve()
                    != self.checkpoint.resolve()
                )
            ):
                raise ValueError("Incompatible backend or calibration")
            model = health["model_id"]
            result.update(
                backend=health["backend"],
                temperature=self.temperature,
                model_id_hash=sha256(model.encode()).hexdigest(),
            )
            payload = {"model": model, "state": state_rich, "questions": self.questions}
            response = (
                self.client.post(
                    "/v1/systemone", json=payload, timeout=self.timeout, follow_redirects=False
                )
                .raise_for_status()
                .json()
            )
            answer = response["answers"]["next_action"]
            if response["model"] != model or answer["type"] != "choice":
                raise ValueError("Sidecar identity or answer mismatch")
            # Fitted temperature was already applied by the sidecar.
            probs = mask(answer["distribution"])
            action = max(probs, key=probs.get)
            result.update(
                compatible=True,
                probabilities=probs,
                action=action,
                disagreement=action != reference_action,
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
            result["failure"] = type(error).__name__
        result["latency_ms"] = round((perf_counter() - start) * 1000, 3)
        return result


def compare_archive(shadow: LayaShadow, rows: list[dict], archive_temperature: float):
    """Align the reference only, preserving the already-calibrated wire probabilities."""
    if not 0.1 <= archive_temperature <= 10 or not rows:
        raise ValueError("Expected nonempty archive with a known evaluator temperature")
    for index, row in enumerate(rows):
        probs = row["probs"]
        if (
            set(probs) != set(LEGAL)
            or any(not 0 <= p <= 1 for p in probs.values())
            or not math.isclose(sum(probs.values()), 1, abs_tol=1e-6)
        ):
            raise ValueError("Malformed archived distribution")
        result = shadow.probe(row["state_rich"], max(probs, key=probs.get))
        if result["compatible"]:
            projected = {
                k: p ** (archive_temperature / shadow.temperature) for k, p in probs.items()
            }
            mass = sum(projected.values())
            error = max(abs(result["probabilities"][k] - projected[k] / mass) for k in LEGAL)
            result.update(
                max_abs_error=error, parity=not result["disagreement"] and error <= 0.00025
            )
        yield {"index": index, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.archive.read_text())
    with args.checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    passed = True
    with httpx.Client(base_url=args.url, trust_env=False) as client:
        shadow = LayaShadow(
            client,
            data["instructions"],
            data["criteria"],
            checkpoint_sha256=digest,
            temperature=data["temperature"],
            timeout=5,
            checkpoint=args.checkpoint,
        )
        for result in compare_archive(shadow, data["rows"], data["archive_temperature"]):
            print(json.dumps(result), flush=True)
            passed &= result.get("parity", False)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
