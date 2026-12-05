"""Pool two authorized rankings and evaluate graded relevance at a fixed cutoff."""
from __future__ import annotations

import math
from typing import Any
from urllib.parse import quote

from .comparison import _ranks


def _dcg(grades: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))


def _metrics(order: list[str], grades: dict[str, int], cutoff: int) -> dict:
    head = order[:cutoff]
    values = [grades.get(chunk, 0) for chunk in head]
    relevant = sum(grade > 0 for grade in values)
    total_relevant = sum(grade > 0 for grade in grades.values())
    ideal = _dcg(sorted(grades.values(), reverse=True)[:cutoff])
    return {
        "returned": len(head),
        "judged_at_k": sum(chunk in grades for chunk in head) / cutoff,
        "precision_at_k": relevant / cutoff,
        "pooled_recall_at_k": relevant / total_relevant if total_relevant else None,
        "reciprocal_rank_at_k": next((1 / rank for rank, grade in enumerate(values, 1) if grade > 0), 0),
        "ndcg_at_k": _dcg(values) / ideal if ideal else None,
    }


def review(left: dict, right: dict, request: dict[str, Any]) -> dict:
    """Return a blind pool or compute metrics over explicit reviewer grades."""
    snapshot, query = left.get("snapshot_id"), left.get("query_sha256")
    if not snapshot or snapshot != right.get("snapshot_id"):
        raise PermissionError("review requires a single authorized snapshot")
    if not query or query != right.get("query_sha256"):
        raise ValueError("review requires two results for the exact same question")
    cutoff = request.get("cutoff", 10)
    if type(cutoff) is not int or not 1 <= cutoff <= 25:
        raise ValueError("evaluation cutoff must be between 1 and 25")
    baseline, candidate = list(_ranks(left))[:25], list(_ranks(right))[:25]
    pool = {hit["id"]: hit for result in (left, right) for hit in result["hits"][:25]}
    response = {"schema": "newera-relevance-review-v1", "snapshot_id": snapshot, "query_sha256": query,
                "cutoff": cutoff, "pool_size": len(pool)}
    if "grades" not in request:
        return {**response, "pool": [{"chunk_id": key, "source": hit["citation"]["record_id"],
                                     "excerpt": hit["content"][:800],
                                     "excerpt_truncated": len(hit["content"]) > 800}
                                    for key, hit in sorted(pool.items())]}
    grades = request["grades"]
    if (not isinstance(grades, dict) or not grades or not grades.keys() <= pool.keys()
            or any(type(grade) is not int or not 0 <= grade <= 2 for grade in grades.values())):
        raise ValueError("submit one or more grades from 0 to 2 for chunks in this review pool")
    positive = sum(grade > 0 for grade in grades.values())
    return {**response, "labeled": len(grades), "positive": positive,
            "complete_pool": len(grades) == len(pool),
            "baseline": _metrics(baseline, grades, cutoff), "candidate": _metrics(candidate, grades, cutoff),
            "grades": grades,
            "trec": {"qrels": "".join(f"review 0 {quote(key, safe=':-_')} {grade}\n" for key, grade in sorted(grades.items())),
                     "baseline": _trec_run(baseline, "baseline"),
                     "candidate": _trec_run(candidate, "candidate")}}


def _trec_run(order: list[str], name: str) -> str:
    return "".join(f"review Q0 {quote(key, safe=':-_')} {rank} {len(order) + 1 - rank} {name}\n"
                   for rank, key in enumerate(order, 1))
