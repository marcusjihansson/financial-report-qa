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


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25Index:
    """BM25 (k1=1.2, b=0.75, same scoring as `bm25`) over a fixed corpus via postings lists.

    Scores only documents that share a term with the query, so a query costs the length of its
    postings lists rather than a pass over the corpus. Ties break by corpus order.
    """

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.size = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for index, text in enumerate(texts):
            counts = Counter(tokens(text))
            lengths.append(counts.total())
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((index, count))
        average = sum(lengths) / max(self.size, 1)
        self.norm = [k1 * (1 - b + b * n / average) if average else k1 for n in lengths]

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in set(tokens(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = log1p((self.size - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, count in postings:
                scores[index] = scores.get(index, 0.0) + idf * count * (self.k1 + 1) / (
                    count + self.norm[index]
                )
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
