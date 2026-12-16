import numpy as np

from ..store import RetrievedDocument


def joint_coverage(docs: list[RetrievedDocument], facets: np.ndarray) -> list[RetrievedDocument]:
    """Promote the highest weaker-facet cosine; preserve prior order on ties."""
    if not docs:
        return []
    scores = np.clip(np.stack([d.embedding for d in docs]) @ facets.T, 0, 1)
    return [docs[i] for i in np.argsort(-scores.min(axis=1), kind="stable")]
