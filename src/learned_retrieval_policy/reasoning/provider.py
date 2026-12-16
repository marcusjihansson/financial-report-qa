import os
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol


class Abstain(Exception):
    """A public reason code, never a provider error message."""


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

    def predict(self, program: str, **inputs: Any) -> tuple[dict, dict]:
        try:
            import dspy

            from . import signatures
        except ImportError as exc:
            raise Abstain("dspy_unavailable") from exc

        options = {"api_base": self.api_base} if self.api_base else {}
        lm = dspy.LM(
            self.model, cache=False, num_retries=0, timeout=self.timeout, max_tokens=1024, **options
        )
        with dspy.context(
            lm=lm, adapter=dspy.JSONAdapter(), disable_history=True, track_usage=True
        ):
            prediction = dspy.Predict(getattr(signatures, program))(**inputs)
        usage = prediction.get_lm_usage() or {}
        return prediction.toDict(), usage.get(self.model, {})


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

    def call(self, program: str, **inputs: Any) -> dict:
        if self.provider is None:
            raise Abstain("provider_disabled")
        started = perf_counter()
        record = {"program": program}
        try:
            output, usage = self.provider.predict(program, **inputs)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                record[key] = usage.get(key)
            return output
        except Abstain as exc:
            record["failure"] = str(exc)
            raise
        except Exception as exc:
            # LiteLLM and adapter wrappers can nest a transport timeout.
            error = exc
            while error.__cause__ is not None:
                error = error.__cause__
            timeout = isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower()
            record["failure"] = "provider_timeout" if timeout else "provider_error"
            raise Abstain(record["failure"]) from exc
        finally:
            record["duration_ms"] = round((perf_counter() - started) * 1000, 2)
            self.calls.append(record)

    def trace(self, failure: str | None = None) -> dict:
        return {
            "version": "two-facet-v1",
            "model": self.provider.model if self.provider else None,
            "simulated": bool(self.provider and self.provider.simulated),
            "calls": self.calls,
            "failure": failure,
        }
