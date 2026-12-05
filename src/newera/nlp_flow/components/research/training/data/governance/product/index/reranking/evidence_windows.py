"""Retain late evidence when a governed MiniLM query/evidence pair exceeds context."""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from .cross_encoder import LocalCrossEncoderReranker


class EvidenceWindowReranker(LocalCrossEncoderReranker):
    """Keep the baseline score and score overlapping views of overflow evidence.

    The same MiniLM scores every view on ROCm. A record takes its best score and
    keeps the original authorized evidence and record identity. Single-window
    candidates retain exactly the baseline path.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.max_sequence_length < 128 or not self.tokenizer.is_fast:
            raise ValueError("evidence windows require a fast tokenizer and at least 128 sequence tokens")
        self.score_semantics = "max_ms_marco_logit_over_prefix_and_overlapping_evidence_windows_v1"

    def _overflow_views(self, pairs: list[tuple[str, str]]) -> list[tuple[int, str]]:
        """Map bounded overlapping token windows back to spans of admitted text."""
        query_ids = self.tokenizer(pairs[0][0], add_special_tokens=False)["input_ids"]
        payload = self.max_sequence_length - self.tokenizer.num_special_tokens_to_add(pair=True)
        room = payload - min(len(query_ids), payload // 2)
        texts = [text for _, text in pairs]
        offsets = self.tokenizer(
            texts, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]
        views = []
        for index, (text, spans) in enumerate(zip(texts, offsets, strict=True)):
            if len(spans) + len(query_ids) <= payload or len(spans) <= room:
                continue
            step = room - min(64, room // 4)
            # The baseline already sees the first window when only evidence is truncated.
            start = step if len(query_ids) <= payload // 2 else 0
            while start < len(spans):
                stop = min(start + room, len(spans))
                left, right = spans[start][0], spans[stop - 1][1]
                if left < right and text[left:right].strip():
                    views.append((index, text[left:right]))
                if stop == len(spans):
                    break
                start += step
        return views

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        started = time.monotonic()
        baseline = super().score_query_candidates(query, candidates, query_language=query_language)
        if not baseline:
            return []
        by_id = {row["record_stable_id"]: row for row in baseline}
        views = self._overflow_views(self._pairs(query, candidates, self.max_candidates))
        for offset in range(0, len(views), self.max_candidates):
            if time.monotonic() - started > self.timeout_seconds:
                raise TimeoutError("evidence window reranking exceeded its registered query latency budget")
            block = views[offset:offset + self.max_candidates]
            inputs = [
                {"record_stable_id": str(local), "evidence_hits": [{"content": text}]}
                for local, (_, text) in enumerate(block)
            ]
            for scored in super().score_query_candidates(query, inputs, query_language=query_language):
                owner, _ = block[int(scored["record_stable_id"])]
                row = by_id[candidates[owner]["record_stable_id"]]
                row["reranker_score"] = max(row["reranker_score"], scored["reranker_score"])
        if time.monotonic() - started > self.timeout_seconds:
            raise TimeoutError("evidence window reranking exceeded its registered query latency budget")
        ordered = sorted(baseline, key=lambda row: (-row["reranker_score"], row["record_stable_id"]))
        return [{**row, "reranker_rank": rank} for rank, row in enumerate(ordered, 1)]
