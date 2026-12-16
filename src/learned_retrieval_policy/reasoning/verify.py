import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .provider import Abstain, Session


class Claim(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    text: str = Field(min_length=1, max_length=1000)
    passage: int
    quote: str = Field(min_length=1)


def _space(text: str) -> str:
    return " ".join(text.split())


def check_citations(raw: object, documents: list[dict]) -> list[Claim]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise Abstain("missing_support")
    try:
        claims = [Claim.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise Abstain("invalid_claim") from exc
    for claim in claims:
        # Only the renderer may add numbered references to the public answer.
        if re.search(r"\[\s*\d", claim.text):
            raise Abstain("embedded_citation")
        if not 1 <= claim.passage <= len(documents):
            raise Abstain("unknown_citation")
        if not claim.text.strip() or not claim.quote.strip():
            raise Abstain("missing_support")
        # Exact substring after collapsing whitespace only; case and wording must match.
        if _space(claim.quote) not in _space(documents[claim.passage - 1]["content"]):
            raise Abstain("quote_mismatch")
    return claims


def check_answer(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise Abstain("missing_answer")
    answer = raw.strip()
    if len(answer) > 200 or re.search(r"\[\s*\d", answer):
        raise Abstain("invalid_answer")
    return answer


def verify(
    session: Session, question: str, requirements: list[str], claims: list[Claim], answer: str
) -> None:
    verdict = session.call(
        "VerifyEvidence",
        question=question,
        requirements=requirements,
        claims=claims,
        answer=answer,
    )
    if verdict.get("supported_a") is not True or verdict.get("supported_b") is not True:
        raise Abstain("unsupported_claim")
    if verdict.get("answer_follows") is not True:
        raise Abstain("unsupported_answer")
