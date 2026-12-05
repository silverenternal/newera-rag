"""Rescore the leading consensus candidates using longer evidence pairs."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from ..consensus import ConsensusCrossEncoderReranker
from .modernbert import ModernBertCrossEncoderReranker

CASCADE_CANDIDATES = 24


def blend_long_context_ranks(baseline: Sequence[str], rescored: Sequence[str]) -> list[tuple[str, float]]:
    """Use longer-evidence ranks only inside the protected leading group."""
    prefix = baseline[:CASCADE_CANDIDATES]
    rescored_ranks = {key: rank for rank, key in enumerate(rescored, 1)}
    if (len(set(baseline)) != len(baseline) or len(rescored_ranks) != len(rescored)
            or rescored_ranks.keys() != set(prefix)):
        raise ValueError("long-evidence scorer must return the exact leading candidate set")
    leading = sorted(
        [(key, 0.35 / (60 + rank) + 0.65 / (60 + rescored_ranks[key]))
         for rank, key in enumerate(prefix, 1)],
        key=lambda item: (-item[1], item[0]),
    )
    return leading + [(key, 1 / (60 + rank)) for rank, key in enumerate(baseline[CASCADE_CANDIDATES:], 25)]


class LongContextCascadeReranker:
    """Rerank a bounded prefix of the admitted set without changing its evidence."""

    def __init__(
        self, consensus: ConsensusCrossEncoderReranker, long_context: ModernBertCrossEncoderReranker,
    ) -> None:
        self._consensus = consensus
        self._long_context = long_context

    @property
    def receipt_binding(self) -> dict[str, str]:
        consensus = self._consensus.receipt_binding
        long_context = self._long_context.receipt_binding
        payload = json.dumps([consensus, long_context], sort_keys=True, separators=(",", ":")).encode()
        return {
            "model_id": consensus["model_id"] + "+" + long_context["model_id"],
            "revision": consensus["revision"] + "+" + long_context["revision"],
            "model_tree_sha256": hashlib.sha256(payload).hexdigest(),
            "score_semantics": "rrf_k60_consensus35_modernbert65_top24_v1_higher_is_better",
            "supported_query_languages": "en",
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        baseline = self._consensus.score_query_candidates(query, candidates, query_language=query_language)
        by_id = {row["record_stable_id"]: row for row in candidates}
        baseline_ids = [row["record_stable_id"] for row in baseline]
        if len(baseline_ids) != len(by_id) or set(baseline_ids) != by_id.keys():
            raise PermissionError("consensus differs from the admitted candidate set")
        rescored = self._long_context.score_query_candidates(
            query, [by_id[key] for key in baseline_ids[:CASCADE_CANDIDATES]], query_language=query_language,
        )
        ranked = blend_long_context_ranks(baseline_ids, [row["record_stable_id"] for row in rescored])
        fields = {"reranker_" + key: value for key, value in self.receipt_binding.items()}
        return [
            {**by_id[key], **fields, "reranker_score": score, "reranker_rank": rank}
            for rank, (key, score) in enumerate(ranked, 1)
        ]
