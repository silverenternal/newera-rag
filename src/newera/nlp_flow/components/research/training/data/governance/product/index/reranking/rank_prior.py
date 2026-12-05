"""Combine an authorized retrieval rank with its neural reranking signal."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .cross_encoder import LocalCrossEncoderReranker

RRF_PRIOR_K = 60
RRF_PRIOR_WEIGHT = 0.2


def blend_retrieval_rank_prior(
    retrieval_order: Sequence[str], neural_order: Sequence[str],
) -> list[tuple[str, float]]:
    """Blend two permutations of the same candidates with a fixed RRF prior."""
    base_ranks = {record_id: rank for rank, record_id in enumerate(retrieval_order, 1)}
    neural_ranks = {record_id: rank for rank, record_id in enumerate(neural_order, 1)}
    if (len(base_ranks) != len(retrieval_order) or len(neural_ranks) != len(neural_order)
            or base_ranks.keys() != neural_ranks.keys()):
        raise ValueError("rank-prior blending requires two unique permutations of the same candidate set")
    scores = [
        (record_id, (1.0 - RRF_PRIOR_WEIGHT) / (RRF_PRIOR_K + rank)
         + RRF_PRIOR_WEIGHT / (RRF_PRIOR_K + base_ranks[record_id]))
        for record_id, rank in neural_ranks.items()
    ]
    return sorted(scores, key=lambda item: (-item[1], item[0]))


class RrfPriorReranker:
    """Add a retrieval prior to a pinned local MiniLM ranking using one model pass."""

    def __init__(self, reranker: LocalCrossEncoderReranker) -> None:
        self._reranker = reranker

    @property
    def receipt_binding(self) -> dict[str, str]:
        model = self._reranker.receipt_binding
        return {
            **model,
            "score_semantics": (
                f"weighted_reciprocal_rank_k{RRF_PRIOR_K}_retrieval_{RRF_PRIOR_WEIGHT:g}_over_{model['score_semantics']}"
            ),
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        neural = self._reranker.score_query_candidates(query, candidates, query_language=query_language)
        by_id = {row["record_stable_id"]: row for row in neural}
        ranked = blend_retrieval_rank_prior(
            [row["record_stable_id"] for row in candidates], [row["record_stable_id"] for row in neural],
        )
        semantics = self.receipt_binding["score_semantics"]
        return [
            {**by_id[record_id], "reranker_score": score, "reranker_rank": rank,
             "reranker_score_semantics": semantics}
            for rank, (record_id, score) in enumerate(ranked, 1)
        ]
