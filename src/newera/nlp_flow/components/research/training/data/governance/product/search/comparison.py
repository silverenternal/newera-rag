"""Compare rankings without copying the authorized excerpts into the report."""

from __future__ import annotations

from typing import Any


def _ranks(result: dict[str, Any]) -> dict[str, dict]:
    hits = result.get("hits")
    if not isinstance(hits, list) or len(hits) > 100:
        raise ValueError("invalid published hit inventory")
    ranks = {}
    for position, hit in enumerate(hits, 1):
        if not isinstance(hit, dict):
            raise ValueError("invalid published hit")
        key = hit.get("id")
        if not isinstance(key, str) or key in ranks:
            raise ValueError("invalid published chunk identity")
        ranks[key] = {"rank": position, "record_id": hit["record_stable_id"],
                      "source": hit["citation"]["record_id"],
                      "branches": sorted(hit.get("branch_ranks") or {})}
    return ranks


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict:
    snapshot = baseline.get("snapshot_id")
    if not isinstance(snapshot, str) or not snapshot or candidate.get("snapshot_id") != snapshot:
        raise PermissionError("compare publications from one authorized snapshot")
    left, right = _ranks(baseline), _ranks(candidate)
    shared = left.keys() & right.keys()
    union = left.keys() | right.keys()
    baseline_config = baseline.get("effective_config") or {}
    candidate_config = candidate.get("effective_config") or {}
    return {
        "schema": "newera-retrieval-comparison-v1",
        "snapshot_id": snapshot,
        "same_query": bool(baseline.get("query_sha256")) and baseline["query_sha256"] == candidate.get("query_sha256"),
        "baseline_count": len(left), "candidate_count": len(right), "shared_count": len(shared),
        "shared_record_count": len({row["record_id"] for row in left.values()} &
                                   {row["record_id"] for row in right.values()}),
        "jaccard": len(shared) / len(union) if union else None,
        "changed_settings": sorted(key for key in baseline_config.keys() | candidate_config.keys()
                                   if baseline_config.get(key) != candidate_config.get(key)),
        "changes": [{"chunk_id": key, "source": (right.get(key) or left[key])["source"],
                     "baseline": left.get(key), "candidate": right.get(key)}
                    for key in dict.fromkeys([*right, *left])],
    }
