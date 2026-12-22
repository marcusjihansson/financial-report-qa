"""Check the three reviewed examples. Only --live sends requests to OpenRouter."""

import argparse
import asyncio
import os

import httpx

from learned_retrieval_policy.api import create_app
from learned_retrieval_policy.finance.demo import EXAMPLES, TABLE
from learned_retrieval_policy.finance.transfer import to_number


async def check(live):
    os.environ["FINANCE_LIVE"] = "1" if live else "0"
    mode = "live" if live else "guided"
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        failed = []
        for label, question in EXAMPLES.items():
            response = await client.post(
                "/v1/finance/answer", json={"question": question, "mode": mode}
            )
            result = response.raise_for_status().json()
            if label == "Missing year":
                correct = result["status"] == "abstained" and result["reason"] in {
                    "missing_year",
                    "missing_support",
                    "unsupported_claim",
                    "uncovered_requirement",
                }
            else:
                # Independently reviewed expectations in thousands of dollars.
                calculate = label == "Calculate"
                expected = 3298177 - 2214253 if calculate else 164827
                evidence = result.get("evidence", [])
                correct = (
                    result["status"] == "answered"
                    and to_number(result["answer"]) == expected
                    and {entry["chunk"] for entry in evidence} == {TABLE}
                    and (not calculate or result["value"] == expected)
                )
            print(
                mode, label, result["status"], result.get("reason"), "PASS" if correct else "FAIL"
            )
            if not correct:
                failed.append(label)
            if result["status"] == "error":
                break
        if failed:
            raise SystemExit(f"Review failed cases: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    asyncio.run(check(parser.parse_args().live))
