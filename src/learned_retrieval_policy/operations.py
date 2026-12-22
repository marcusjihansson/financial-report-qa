"""Per-worker admission limits and text-free HTTP events."""

import json
import logging
import os
from collections import defaultdict, deque
from math import ceil
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException, Request

logger = logging.getLogger("uvicorn.error")


class Limits:
    def __init__(self):
        self.rpm = int(os.getenv("EXPENSIVE_RPM", "30"))
        if self.rpm < 1:
            raise ValueError("EXPENSIVE_RPM must be positive")
        self.windows = defaultdict(deque)
        self.lock = Lock()

    def check(self, request: Request):
        route = request.scope["route"].path
        cap = (
            min(self.rpm, 3)
            if route in {"/v1/validation/run", "/v1/benchmarks/scoring"}
            else self.rpm
        )
        with self.lock:
            now = monotonic()
            window = self.windows[route]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= cap:
                raise HTTPException(
                    429,
                    "Rate limit reached",
                    headers={"Retry-After": str(ceil(60 - (now - window[0])))},
                )
            window.append(now)


async def record_request(request: Request, call_next):
    started = monotonic()
    request.state.request_id = str(uuid4())
    status = 500
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        status = response.status_code
        return response
    finally:
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request.state.request_id,
                    "method": request.method,
                    "route": getattr(request.scope.get("route"), "path", "unmatched"),
                    "status": status,
                    "duration_ms": round((monotonic() - started) * 1000, 2),
                }
            )
        )
