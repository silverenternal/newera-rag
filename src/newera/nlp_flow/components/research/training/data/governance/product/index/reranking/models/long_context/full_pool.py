"""Apply the pinned ModernBERT scorer beyond the cascade shortlist."""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from .modernbert import ModernBertCrossEncoderReranker


class FullPoolModernBertReranker:
    """Score up to 100 admitted records in bounded length-ordered groups."""

    def __init__(self, modernbert: ModernBertCrossEncoderReranker, *, max_candidates: int = 100) -> None:
        if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
            raise ValueError("full-pool ModernBERT candidate limit must be an integer in [1,100]")
        self._modernbert = modernbert
        self.max_candidates = max_candidates

    @property
    def receipt_binding(self) -> dict[str, str]:
        return {
            **self._modernbert.receipt_binding,
            "score_semantics": "raw_gte_modernbert_bf16_1024_full_pool_logit_v1_higher_is_better",
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language != "en":
            raise PermissionError("the registered full-pool ModernBERT reranker supports English queries only")
        started = time.monotonic()
        pairs = self._modernbert._pairs(query, candidates, self.max_candidates)
        positions = sorted(range(len(pairs)), key=lambda index: len(pairs[index][1]))
        bound = {row["record_stable_id"]: row for row in candidates}
        scores: dict[str, float] = {}
        group_size = self._modernbert.max_candidates
        timeout = self._modernbert.timeout_seconds
        for offset in range(0, len(positions), group_size):
            if time.monotonic() - started > timeout:
                raise TimeoutError("full-pool ModernBERT exceeded its query latency budget")
            group = [candidates[index] for index in positions[offset:offset + group_size]]
            rows = self._modernbert.score_query_candidates(query, group, query_language=query_language)
            observed = {row["record_stable_id"]: row["reranker_score"] for row in rows}
            if len(rows) != len(group) or observed.keys() != {row["record_stable_id"] for row in group}:
                raise PermissionError("ModernBERT must return the original evidence group")
            scores.update(observed)
        if time.monotonic() - started > timeout:
            raise TimeoutError("full-pool ModernBERT exceeded its query latency budget")
        binding = {"reranker_" + key: value for key, value in self.receipt_binding.items()}
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            {**bound[key], **binding, "reranker_score": score, "reranker_rank": rank}
            for rank, (key, score) in enumerate(ranked, 1)
        ]
