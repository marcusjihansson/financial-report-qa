"""HTTP client for scoring ranked evidence without a local model."""

import argparse
import json

import httpx


def request_answer(client: httpx.Client, question: str, **options) -> dict:
    timeout = options.get("budget", {}).get("timeout_seconds", 45)
    response = client.post(
        "/v1/answer", json={"question": question, **options}, timeout=timeout + 5
    )
    response.raise_for_status()
    return response.json()


def request_decision(client: httpx.Client, documents: list[list[float]]) -> dict:
    response = client.post("/v1/decide", json={"documents": documents}, timeout=10)
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("scores", type=float, nargs=6)
    args = parser.parse_args()
    documents = [args.scores[i : i + 2] for i in range(0, 6, 2)]
    try:
        with httpx.Client(base_url=args.url) as client:
            print(json.dumps(request_decision(client, documents), indent=2))
    except (httpx.HTTPError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
