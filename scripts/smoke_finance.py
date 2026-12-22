"""Exercise the real finance snapshot through ASGI without printing any passages."""

import argparse
import asyncio
import json
import math

import httpx

from learned_retrieval_policy.api import create_app


async def smoke(expected):
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        health = (await client.get("/health")).raise_for_status().json()
        if health["finance_search_backend"] != expected:
            raise RuntimeError(f"Expected {expected}, got {health['finance_search_backend']}")
        request = {"question": "Which operating expenses were incurred during the fiscal year?"}
        response = await client.post("/v1/finance/search", json=request)
        result = response.raise_for_status().json()
        hits = result["passages"]
        scores = [p["score"] for p in hits]
        if (
            result["backend"] != expected
            or len(hits) != 5
            or len({p["id"] for p in hits}) != 5
            or not all(p["text"] for p in hits)
            or not all(math.isfinite(s) for s in scores)
            or scores != sorted(scores, reverse=True)
        ):
            raise RuntimeError("Unexpected finance response")
        print(json.dumps({"backend": expected, "hits": len(hits), "status": response.status_code}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", choices=["numpy_fp32", "int8_128_25_vnni"])
    asyncio.run(smoke(parser.parse_args().expected))
