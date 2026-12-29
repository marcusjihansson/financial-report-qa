"""Durable per-attempt reservations, including retries and unfinished calls."""

import json
import math
import sqlite3
from contextlib import closing
from copy import copy
from dataclasses import replace

from ..reasoning.provider import Abstain, failure_reason


class Ledger:
    """SQLite spend ledger. Each attempt reserves an upper bound before dispatch; the
    reported cost replaces it afterwards, unpriced attempts keep the reservation."""

    def __init__(self, path, cap, *, busy_timeout_ms: int = 5000):
        if not 0 < cap <= 12:
            raise ValueError("Per-phase cap must be in (0, 12] USD")
        self.path, self.cap = path, cap
        self._busy_timeout_ms = busy_timeout_ms
        with closing(self._connect()) as db:
            if str(self.path) != ":memory:":
                db.execute("PRAGMA journal_mode = WAL")
            db.execute("CREATE TABLE IF NOT EXISTS attempts (program, charge REAL, usage, failure)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=self._busy_timeout_ms / 1000)
        db.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")
        return db

    def reserve(self, program, amount):
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                spent = db.execute("SELECT coalesce(sum(charge),0) FROM attempts").fetchone()[0]
                if spent + amount > self.cap:
                    raise Abstain("spend_cap")
                return db.execute(
                    "INSERT INTO attempts VALUES (?, ?, NULL, 'pending')", (program, amount)
                ).lastrowid
        except sqlite3.OperationalError as exc:
            raise Abstain("ledger_busy") from exc

    def settle(self, attempt, charge, usage, failure):
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE attempts SET charge=?, usage=?, failure=? WHERE rowid=?",
                (charge, json.dumps(usage, default=str), failure, attempt),
            )

    def total(self):
        with closing(self._connect()) as db:
            return db.execute("SELECT coalesce(sum(charge),0) FROM attempts").fetchone()[0]

    def stats(self):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT program, charge, usage FROM attempts").fetchall()
        costs = [json.loads(u or "{}").get("cost") for _, _, u in rows]
        return {
            "attempts": len(rows),
            "reported_usd": sum(c or 0 for c in costs),
            "unpriced": costs.count(None),
            "including_reservations_usd": sum(c for _, c, _ in rows),
            "by_program_usd": {
                p: sum(c for q, c, _ in rows if q == p) for p in sorted({r[0] for r in rows})
            },
        }


def _charge(reserved, usage):
    cost = usage.get("cost")
    return cost if cost is not None and math.isfinite(cost) and cost >= 0 else reserved


class MeteredGemma:
    model = "openrouter/google/gemma-4-31b-it"
    simulated = False
    price = (0.20, 0.40)  # OpenRouter max_price per million input/output tokens
    # Phase 8: 262144 input tokens at $0.20/M plus 1024 output at $0.40/M, rounded up.
    reserve = 0.054

    def __init__(self, provider, path, cap=12, *, sized=False):
        if provider.model != self.model or provider.max_tokens > 1024:
            raise ValueError("Invalid metered model")
        self.provider = replace(provider, max_price=self.price)
        self.ledger = Ledger(path, cap)
        self.sized = sized

    def bind(self, provider):
        """Same ledger and price ceiling, another provider configuration."""
        bound = copy(self)
        bound.provider = replace(provider, max_price=self.price)
        return bound

    def reservation(self, program, inputs):
        if not self.sized:
            return self.reserve
        # Tokens never exceed UTF-8 bytes, so bytes bound the billed input. The margin
        # covers DSPy's field descriptions and formatting; output is bounded by max_tokens.
        predictor = (self.provider.predictors or {}).get(program)
        instructions = predictor.signature.instructions if predictor is not None else ""
        size = len(json.dumps(inputs, default=str).encode()) + len(instructions.encode()) + 16000
        return (size * self.price[0] + self.provider.max_tokens * self.price[1]) / 1e6

    def predict(self, program, **inputs):
        reserved = self.reservation(program, inputs)
        attempt = self.ledger.reserve(program, reserved)
        usage, charge, failure = {}, reserved, None
        try:
            output, usage = self.provider.predict(program, **inputs)
            charge = _charge(reserved, usage)
            return output, usage
        except Exception as exc:
            failure = failure_reason(exc)
            raise
        finally:
            self.ledger.settle(attempt, charge, usage, failure)

    def stats(self):
        return self.ledger.stats()


def metered_lm(base, ledger, price, program="reflection"):
    """Wrap a TracedLM class so every call is reserved and settled in `ledger`."""

    class Metered(base):
        def __call__(self, prompt=None, **options):
            size = len(str(prompt).encode()) + 16000
            reserved = (size * price[0] + self.kwargs.get("max_tokens", 0) * price[1]) / 1e6
            attempt = ledger.reserve(program, reserved)
            charge, failure, usage = reserved, None, {}
            try:
                output = super().__call__(prompt, **options)
                usage = dict(self.served or {})
                charge = _charge(reserved, usage)
                return output
            except Exception as exc:
                failure = failure_reason(exc)
                raise
            finally:
                ledger.settle(attempt, charge, usage, failure)

    return Metered
