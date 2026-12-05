"""Preserve complementary lexical records at the governed reranking boundary."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ...search.fusion import RetrievalPolicy, fuse_record_candidates


def reserve_lexical_candidates(
    baseline: list[dict[str, Any]], lexical: list[dict[str, Any]], nonlexical_ids: set[str],
    *, reserve: int, protected_prefix: int,
) -> list[dict[str, Any]]:
    """Admit leading lexical-only records by replacing the weakest dense-only tail."""
    if type(reserve) is not int or reserve < 0 or type(protected_prefix) is not int or protected_prefix < 0:
        raise ValueError("candidate reserve and protected prefix must be nonnegative integer counts")
    current = {row["record_stable_id"] for row in baseline}
    lexical_ids = {row["record_stable_id"] for row in lexical}
    lexical_only = lexical_ids - nonlexical_ids
    deficit = max(0, reserve - len(current & lexical_only))
    additions = [row for row in lexical if row["record_stable_id"] in lexical_only - current][:deficit]
    replacements = [
        row["record_stable_id"] for row in reversed(baseline[protected_prefix:])
        if set(row["branch_ranks"]) == {"dense"}
    ][:len(additions)]
    replaced = set(replacements)
    return [row for row in baseline if row["record_stable_id"] not in replaced] + additions[:len(replaced)]


def diversify_reranking_pool(
    baseline: list[dict[str, Any]], branches: Mapping[str, Sequence[Mapping[str, Any]]],
    *, policy: RetrievalPolicy, reserve: int,
) -> list[dict[str, Any]]:
    """Apply the reserve to the same authorized branches and candidate limit."""
    lexical = fuse_record_candidates(
        {"lexical": branches["lexical"]}, policy=policy, candidate_limit=policy.candidate_budget,
    )
    nonlexical_ids = {hit["record_stable_id"] for name, hits in branches.items() if name != "lexical" for hit in hits}
    return reserve_lexical_candidates(
        baseline, lexical, nonlexical_ids, reserve=reserve, protected_prefix=policy.result_limit,
    )
