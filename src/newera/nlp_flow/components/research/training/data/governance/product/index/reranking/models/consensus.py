"""Rank a fixed authorized pool using complementary cross-encoder signals."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from ..cross_encoder import LocalCrossEncoderReranker
from .mixedbread import MixedbreadCrossEncoderReranker


def blend_cross_encoder_ranks(
    retrieval_order: Sequence[str], minilm_order: Sequence[str], mixedbread_order: Sequence[str],
) -> list[tuple[str, float]]:
    """Retain the retrieval prior and weigh both neural ranks equally."""
    orders = (retrieval_order, minilm_order, mixedbread_order)
    ranks = [{key: rank for rank, key in enumerate(order, 1)} for order in orders]
    if (any(len(mapping) != len(order) for mapping, order in zip(ranks, orders, strict=True))
            or any(mapping.keys() != ranks[0].keys() for mapping in ranks[1:])):
        raise ValueError("cross-encoder consensus requires unique permutations of the same candidate set")
    weights = (0.2, 0.4, 0.4)
    scores = [
        (key, math.fsum(weight / (60 + mapping[key]) for weight, mapping in zip(weights, ranks, strict=True)))
        for key in retrieval_order
    ]
    return sorted(scores, key=lambda item: (-item[1], item[0]))


class ConsensusCrossEncoderReranker:
    """Run both local rankers on the same evidence and emit one bound ranking."""

    def __init__(
        self, minilm: LocalCrossEncoderReranker, mixedbread: MixedbreadCrossEncoderReranker,
    ) -> None:
        self._minilm = minilm
        self._mixedbread = mixedbread

    @property
    def receipt_binding(self) -> dict[str, str]:
        minilm = self._minilm.receipt_binding
        mixedbread = self._mixedbread.receipt_binding
        payload = json.dumps([minilm, mixedbread], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return {
            "model_id": minilm["model_id"] + "+" + mixedbread["model_id"],
            "revision": minilm["revision"] + "+" + mixedbread["revision"],
            "model_tree_sha256": hashlib.sha256(payload).hexdigest(),
            "score_semantics": "rrf_k60_retrieval20_minilm40_mxbai40_v1_higher_is_better",
            "supported_query_languages": "en",
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language != "en":
            raise PermissionError("the registered consensus reranker supports English queries only")
        minilm = self._minilm.score_query_candidates(query, candidates, query_language=query_language)
        mixedbread = self._mixedbread.score_query_candidates(query, candidates, query_language=query_language)
        ranked = blend_cross_encoder_ranks(
            [row["record_stable_id"] for row in candidates],
            [row["record_stable_id"] for row in minilm], [row["record_stable_id"] for row in mixedbread],
        )
        by_id = {row["record_stable_id"]: row for row in candidates}
        binding = {"reranker_" + key: value for key, value in self.receipt_binding.items()}
        return [
            {**by_id[key], **binding, "reranker_score": score, "reranker_rank": rank}
            for rank, (key, score) in enumerate(ranked, 1)
        ]
