import os
from dataclasses import dataclass, field, replace
from time import monotonic, perf_counter
from typing import Any, Protocol

from ..deadline import bounded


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
    max_tokens: int = 1024

    def predict(self, program: str, **inputs: Any) -> tuple[dict, dict]:
        try:
            import dspy

            from . import signatures
        except ImportError as exc:
            raise Abstain("dspy_unavailable") from exc

        options = {"api_base": self.api_base} if self.api_base else {}
        lm = dspy.LM(
            self.model,
            cache=False,
            num_retries=0,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            **options,
        )
        with dspy.context(
            lm=lm, adapter=signatures.SingleCallJSON(), disable_history=True, track_usage=True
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
                output, usage = bounded(self.deadline, provider.predict, program, **inputs)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                record[key] = usage.get(key)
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
            # LiteLLM and adapter wrappers can nest a transport timeout.
            error = exc
            while error.__cause__ is not None:
                error = error.__cause__
            timeout = isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower()
            record["failure"] = "provider_timeout" if timeout else "provider_error"
            if self.deadline is not None and monotonic() >= self.deadline:
                record["failure"] = "timeout"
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
