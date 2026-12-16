import re
from collections import Counter
from math import log1p

from ..store import RetrievedDocument


def bm25(query: str, docs: list[RetrievedDocument], limit: int) -> list[RetrievedDocument]:
    """Exact BM25 over the demo corpus snapshot, k1=1.2, b=0.75."""

    def tokens(text):
        return re.findall(r"\w+", text.casefold())

    terms = set(tokens(query))
    counts = [Counter(tokens(f"{d.title} {d.content}")) for d in docs]
    avg = sum(c.total() for c in counts) / max(len(docs), 1)
    if not avg:
        return []
    df = Counter(t for c in counts for t in c if t in terms)
    idf = {t: log1p((len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    ranked = []
    for doc, c in zip(docs, counts, strict=True):
        norm = 1.2 * (0.25 + 0.75 * c.total() / avg)
        score = sum(w * c[t] * 2.2 / (c[t] + norm) for t, w in idf.items())
        if score:
            ranked.append((score, doc))
    ranked.sort(key=lambda pair: (-pair[0], pair[1].id))
    return [doc for _, doc in ranked[:limit]]
