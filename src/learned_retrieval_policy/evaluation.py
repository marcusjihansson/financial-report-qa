"""Matrices use actual rows and predicted columns, both in ACTIONS order."""

ACTIONS = ("stop", "retrieve", "rerank")


def _support(matrix: list[list[int]]) -> list[int]:
    if len(matrix) != len(ACTIONS) or any(len(row) != len(ACTIONS) for row in matrix):
        raise ValueError("Expected a 3×3 action matrix")
    if any(type(n) is not int or n < 0 for row in matrix for n in row):
        raise ValueError("Counts must be non-negative integers")
    return [sum(row) for row in matrix]


def evaluate(runs: dict[str, list[list[int]]]) -> dict[str, dict]:
    if not runs or "always-stop" in runs:
        raise ValueError("Provide model runs only; always-stop is computed automatically")
    support = _support(next(iter(runs.values())))
    total = sum(support)
    if not total:
        raise ValueError("Empty evaluation population")
    baseline = [[count, 0, 0] for count in support]
    results = {}
    for name, matrix in {"always-stop": baseline, **runs}.items():
        if _support(matrix) != support:
            raise ValueError(f"{name}: class support differs between runs")
        correct = sum(row[i] for i, row in enumerate(matrix))
        results[name] = {
            "correct": correct,
            "total": total,
            "accuracy": correct / total,
            "gap_pp": 100 * (correct - support[0]) / total,
            "retrieve_hits": matrix[1][1],
            "retrieve_support": support[1],
            "unneeded_searches": matrix[0][1],
            "recall": {
                action: matrix[i][i] / support[i] if support[i] else None
                for i, action in enumerate(ACTIONS)
            },
        }
    return results
