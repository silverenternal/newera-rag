"""Extend a reranking pool from the authorized branch results already fetched."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from ....search.fusion import RetrievalPolicy, fuse_record_candidates


def expand_reranking_pool(
    baseline: list[dict[str, Any]], branches: Mapping[str, Sequence[Mapping[str, Any]]],
    *, policy: RetrievalPolicy, extra_candidates: int, preferred_branch: str | None = None,
) -> list[dict[str, Any]]:
    """Append lower-ranked distinct records while preserving the original candidate prefix."""
    if type(extra_candidates) is not int or not 0 <= extra_candidates <= 100 - policy.candidate_budget:
        raise ValueError("candidate expansion must keep the total reranking budget at most 100")
    if not extra_candidates or len(baseline) < policy.candidate_budget:
        return baseline
    expanded_policy = replace(policy, candidate_budget=policy.candidate_budget + extra_candidates)
    ranked = fuse_record_candidates(
        branches, policy=expanded_policy, candidate_limit=expanded_policy.candidate_budget,
        preferred_branch=preferred_branch,
    )
    effective_policy, policy_digest = policy.to_dict(), policy.sha256
    ranked = [{**item, "retrieval_policy": effective_policy, "retrieval_policy_sha256": policy_digest}
              for item in ranked]
    if ranked[:len(baseline)] != baseline:
        raise RuntimeError("candidate expansion must preserve the exact original records and evidence")
    return ranked
