from ..store import RetrievedDocument


def fuse(sources: dict[str, list[RetrievedDocument]], limit: int = 10):
    """RRF with one vote per source and chunk, and stable ID tie breaking."""
    docs = {}
    ranks = {}
    total = 0
    for name, hits in sources.items():
        for doc in hits:
            total += 1
            docs.setdefault(doc.id, doc)
        for rank, key in enumerate(dict.fromkeys(d.id for d in hits), 1):
            ranks.setdefault(key, {})[name] = rank
    scores = {key: sum(1 / (60 + r) for r in row.values()) for key, row in ranks.items()}
    order = sorted(docs, key=lambda key: (-scores[key], key))
    return [docs[key] for key in order[:limit]], {
        "ranks": [{"id": key, **ranks[key]} for key in order],
        "duplicates": total - len(docs),
        "truncated": max(0, len(docs) - limit),
    }
