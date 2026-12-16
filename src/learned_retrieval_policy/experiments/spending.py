"""Durable per-attempt reservations, including retries and unfinished calls."""

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import replace

from ..reasoning.provider import Abstain, failure_reason


class MeteredGemma:
    model = "openrouter/google/gemma-4-31b-it"
    simulated = False
    # 262144 input tokens at $0.20/M plus 1024 output at $0.40/M, rounded up.
    reserve = 0.054

    def __init__(self, provider, path, cap=12):
        if provider.model != self.model or provider.max_tokens > 1024 or not 0 < cap <= 12:
            raise ValueError("Invalid Phase 8 model or budget")
        self.provider = replace(provider, max_price=(0.20, 0.40))
        self.path = path
        self.cap = cap
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS attempts (program, charge REAL, usage, failure)")

    def predict(self, program, **inputs):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            spent = db.execute("SELECT coalesce(sum(charge),0) FROM attempts").fetchone()[0]
            if spent + self.reserve > self.cap:
                raise Abstain("spend_cap")
            attempt = db.execute(
                "INSERT INTO attempts VALUES (?, ?, NULL, 'pending')", (program, self.reserve)
            ).lastrowid
        usage, charge, failure = {}, self.reserve, None
        try:
            output, usage = self.provider.predict(program, **inputs)
            cost = usage.get("cost")
            if cost is not None and math.isfinite(cost) and cost >= 0:
                charge = cost
            return output, usage
        except Exception as exc:
            failure = failure_reason(exc)
            raise
        finally:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute(
                    "UPDATE attempts SET charge=?, usage=?, failure=? WHERE rowid=?",
                    (charge, json.dumps(usage), failure, attempt),
                )

    def stats(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT charge, usage FROM attempts").fetchall()
        costs = [json.loads(u or "{}").get("cost") for _, u in rows]
        return {
            "attempts": len(rows),
            "reported_usd": sum(c or 0 for c in costs),
            "unpriced": costs.count(None),
            "including_reservations_usd": sum(c for c, _ in rows),
        }
