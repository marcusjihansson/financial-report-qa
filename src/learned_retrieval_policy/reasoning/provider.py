import os
from dataclasses import dataclass, field, replace
from time import monotonic, perf_counter
from typing import Any, Protocol

from ..deadline import PoolSaturatedError, bounded_io


class Abstain(Exception):
    """A public reason code, never a provider error message."""


def failure_reason(exc: BaseException) -> str:
    """Public reason code. LiteLLM and adapter wrappers can nest the original error."""
    error = exc
    while error.__cause__ is not None:
        error = error.__cause__
    if isinstance(exc, PoolSaturatedError) or isinstance(error, PoolSaturatedError):
        return "provider_overloaded"
    names = {type(e).__name__.lower() for e in (exc, error)}
    if isinstance(error, TimeoutError) or any("timeout" in n for n in names):
        return "provider_timeout"
    if any("parse" in n for n in names):
        return "invalid_output"
    return "provider_error"


class Provider(Protocol):
    model: str
    simulated: bool

    def predict(self, program: str, **inputs: Any) -> tuple[dict, dict]: ...


@dataclass(frozen=True)
class DSPyProvider:
    model: str
    timeout: float = 30
    api_base: str | None = None
    simulated: bool = False
    max_tokens: int = 1024
    max_price: tuple[float, float] | None = None
    # Replacement signature instructions by program name (an optimized prompt set).
    instructions: tuple[tuple[str, str], ...] = ()
    # Live dspy.Predict objects by program name, so an optimizer can rewrite and trace them.
    predictors: dict | None = field(default=None, compare=False, repr=False)
    # DSPy's own response cache, keyed by the full rendered request (optimization only).
    cache: bool = False

    def predict(self, program: str, **inputs: Any) -> tuple[dict, dict]:
        try:
            import dspy

            from . import signatures
        except ImportError as exc:
            raise Abstain("dspy_unavailable") from exc

        options = {"api_base": self.api_base} if self.api_base else {}
        config = {}
        if self.model.startswith("openrouter/"):
            # Deterministic decoding where the serving provider honours a seed.
            options["seed"] = 0
            # Route only to providers that honour every requested parameter, including JSON
            # mode. Without this, some providers ignored JSON mode and broke parsing.
            # Sent per call: `provider` is also a dspy.LM constructor argument, where it would
            # be silently consumed, and `extra_body` forces DSPy 3.5 onto optional LiteLLM.
            routing = {"require_parameters": True}
            if self.max_price:
                routing["max_price"] = dict(
                    zip(("prompt", "completion"), self.max_price, strict=True)
                )
            config["provider"] = routing
        lm = signatures.TracedLM(
            self.model,
            cache=self.cache,
            num_retries=0,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            temperature=0.0,
            **options,
        )
        with dspy.context(
            lm=lm, adapter=signatures.SingleCallJSON(), disable_history=True, track_usage=True
        ):
            predictor = (self.predictors or {}).get(program)
            if predictor is None:
                signature = getattr(signatures, program)
                if text := dict(self.instructions).get(program):
                    signature = signature.with_instructions(text)
                predictor = dspy.Predict(signature)
            prediction = predictor(**inputs, config=config)
        usage = dict((prediction.get_lm_usage() or {}).get(self.model, {}))
        served = dict(lm.served or {})
        # DSPy does not re-count usage for its own cache hits; keep the original counts.
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage.setdefault(key, served.pop(key, None))
        usage.update(served)
        return prediction.toDict(), usage


def configured_provider() -> Provider | None:
    model = os.getenv("DSPY_MODEL", "").strip()
    if not model:
        return None
    base = os.getenv("OLLAMA_BASE_URL") if model.startswith("ollama") else None
    return DSPyProvider(model, float(os.getenv("DSPY_TIMEOUT_SECONDS", "30")), base)


@dataclass
class Session:
    """Per-request trace. Keep prompts, passages and provider secrets out of telemetry."""

    provider: Provider | None
    calls: list[dict] = field(default_factory=list)
    deadline: float | None = None
    remaining_calls: int | None = None
    remaining_tokens: int | None = None

    def call(self, program: str, **inputs: Any) -> dict:
        if self.provider is None:
            raise Abstain("provider_disabled")
        if self.remaining_calls == 0:
            raise Abstain("lm_call_budget")
        if self.remaining_tokens is not None and self.remaining_tokens <= 0:
            raise Abstain("token_budget")
        if self.remaining_calls is not None:
            self.remaining_calls -= 1
        started = perf_counter()
        record = {"program": program}
        try:
            provider = self.provider
            if self.deadline is None:
                output, usage = provider.predict(program, **inputs)
            else:
                if isinstance(provider, DSPyProvider):
                    provider = replace(
                        provider,
                        timeout=min(provider.timeout, max(0.01, self.deadline - monotonic())),
                        max_tokens=min(
                            provider.max_tokens, self.remaining_tokens or provider.max_tokens
                        ),
                    )
                output, usage = bounded_io(self.deadline, provider.predict, program, **inputs)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cost",
                "served_by",
                "original_ms",
            ):
                record[key] = usage.get(key)
            record["cached"] = bool(usage.get("cached"))
            if self.remaining_tokens is not None:
                count = usage.get("completion_tokens")
                if not isinstance(count, int) or count < 0:
                    raise Abstain("usage_unavailable")
                self.remaining_tokens -= count
                if self.remaining_tokens < 0:
                    raise Abstain("token_budget")
            return output
        except Abstain as exc:
            record["failure"] = str(exc)
            raise
        except Exception as exc:
            record["failure"] = failure_reason(exc)
            if self.deadline is not None and monotonic() >= self.deadline:
                record["failure"] = "timeout"
            raise Abstain(record["failure"]) from exc
        finally:
            record["duration_ms"] = round((perf_counter() - started) * 1000, 2)
            self.calls.append(record)

    def trace(self, failure: str | None = None) -> dict:
        return {
            "version": "two-facet-v2",
            "model": self.provider.model if self.provider else None,
            "simulated": bool(self.provider and self.provider.simulated),
            "calls": self.calls,
            "failure": failure,
        }
