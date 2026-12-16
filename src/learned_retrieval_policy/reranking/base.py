from typing import Protocol

from ..store import RetrievedDocument


class Reranker(Protocol):
    model_id: str

    def rank(self, query: str, docs: list[RetrievedDocument]) -> list[RetrievedDocument]: ...
