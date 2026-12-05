"""Preserve within-query cross-encoder score gaps during consensus reranking."""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Mapping, Sequence

from .consensus import ConsensusCrossEncoderReranker


def _relative_logits(scores: Sequence[tuple[str, float]]) -> dict[str, float]:
    logits = dict(scores)
    if (len(logits) != len(scores)
            or any(type(logit) not in {int, float} or not math.isfinite(logit) for logit in logits.values())):
        raise ValueError("score-aware consensus requires unique candidates with finite logits")
    if not logits:
        return {}
    center = median(logits.values())
    spread = max(logits.values()) - center
    if spread <= 1e-6:
        return dict.fromkeys(logits, 0.0)
    return {key: min(1.0, max(0.0, (logit - center) / spread)) for key, logit in logits.items()}


def blend_cross_encoder_scores(
    retrieval_order: Sequence[str], minilm: Sequence[tuple[str, float]], mixedbread: Sequence[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Give half of each neural contribution to its median-to-best score margin."""
    orders = (retrieval_order, [key for key, _ in minilm], [key for key, _ in mixedbread])
    ranks = [{key: rank for rank, key in enumerate(order, 1)} for order in orders]
    if (any(len(mapping) != len(order) for mapping, order in zip(ranks, orders, strict=True))
            or any(mapping.keys() != ranks[0].keys() for mapping in ranks[1:])):
        raise ValueError("score-aware consensus requires unique permutations of the same candidate set")
    relative = (_relative_logits(minilm), _relative_logits(mixedbread))
    size = len(retrieval_order)
    if size < 2:
        return [(key, 1.0) for key in retrieval_order]
    floor = 1 / (60 + size)
    width = 1 / 61 - floor
    return sorted(
        [(key, 0.2 * math.fsum([
            *((1 / (60 + mapping[key]) - floor) / width for mapping in ranks),
            relative[0][key], relative[1][key],
        ])) for key in retrieval_order],
        key=lambda item: (-item[1], item[0]),
    )


class ScoreConsensusCrossEncoderReranker(ConsensusCrossEncoderReranker):
    """Rank the same admitted records with both score margin and rank signals."""

    @property
    def receipt_binding(self) -> dict[str, str]:
        return {
            **super().receipt_binding,
            "score_semantics": "k60_normalized_ranks20_each_minilm_mxbai_relative_logit20_each_v1_higher_is_better",
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language != "en":
            raise PermissionError("the registered score-aware consensus supports English queries only")
        minilm = self._minilm.score_query_candidates(query, candidates, query_language=query_language)
        mixedbread = self._mixedbread.score_query_candidates(query, candidates, query_language=query_language)
        ranked = blend_cross_encoder_scores(
            [row["record_stable_id"] for row in candidates],
            [(row["record_stable_id"], row["reranker_score"]) for row in minilm],
            [(row["record_stable_id"], row["reranker_score"]) for row in mixedbread],
        )
        by_id = {row["record_stable_id"]: row for row in candidates}
        binding = {"reranker_" + key: value for key, value in self.receipt_binding.items()}
        return [
            {**by_id[key], **binding, "reranker_score": score, "reranker_rank": rank}
            for rank, (key, score) in enumerate(ranked, 1)
        ]
