import re

from .provider import Abstain, Session


def plan(
    session: Session, question: str, fact_a: str | None = None, fact_b: str | None = None
) -> tuple[str, str]:
    overrides = {
        k: v.strip() for k, v in (("fact_a", fact_a), ("fact_b", fact_b)) if v and v.strip()
    }
    if len(overrides) < 2:
        output = session.call("DecomposeQuery", question=question, overrides=overrides)
        if output.get("fits") is not True:
            raise Abstain("not_two_facets")
        overrides = {**output, **overrides}
    a, b = overrides.get("fact_a"), overrides.get("fact_b")
    if not all(isinstance(s, str) and 0 < len(s.strip()) <= 500 for s in (a, b)):
        raise Abstain("invalid_requirements")
    keys = [re.findall(r"\w+", s.casefold()) for s in (a, b)]
    if not all(keys) or keys[0] == keys[1]:
        raise Abstain("not_two_facets")
    return a.strip(), b.strip()


def reformulate(
    session: Session,
    question: str,
    missing_requirement: str,
    previous_queries: list[str] | None = None,
) -> str:
    result = session.call(
        "ReformulateQuery",
        question=question,
        missing_requirement=missing_requirement,
        previous_queries=list(previous_queries or [question]),
    )
    query = result.get("query")
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 1000:
        raise Abstain("invalid_reformulation")
    return query.strip()
