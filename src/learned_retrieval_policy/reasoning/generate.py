from .provider import Abstain, Session
from .verify import check_citations, verify


def generate(
    session: Session,
    question: str,
    facets: tuple[str, str],
    documents: list[dict],
    *,
    verify_support: bool = True,
) -> dict:
    """Use only the supplied final context. No uncited free-form answer is accepted."""
    if not documents:
        raise Abstain("missing_support")
    passages = [f"[{i}] {doc['content']}" for i, doc in enumerate(documents, 1)]
    output = session.call(
        "GroundedAnswer", question=question, requirements=list(facets), passages=passages
    )
    claims = check_citations(output.get("claims"), documents)
    if verify_support:
        verify(session, question, list(facets), claims)
    return {
        "status": "answered" if verify_support else "unverified",
        "answer": " ".join(f"{c.text.strip()} [{c.passage}]" for c in claims),
        "citations": [
            {**c.model_dump(), "document_id": documents[c.passage - 1]["id"]} for c in claims
        ],
    }
