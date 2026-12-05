"""Apply LateOn to the product's authorized record candidates."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .lateon import MODEL_REVISION, MODEL_TREE_SHA256, LateOnEncoder, rank_token_evidence


class LateOnRecordReranker:
    """Return the MaxSim order over up to three admitted evidence chunks per record."""

    def __init__(self, encoder: LateOnEncoder):
        self._encoder = encoder

    @property
    def receipt_binding(self) -> dict[str, str]:
        return {
            "model_id": "lightonai/LateOn", "revision": MODEL_REVISION,
            "model_tree_sha256": MODEL_TREE_SHA256, "supported_query_languages": "en",
            "score_semantics": "lateon_exact_maxsim_negative_ordinal_top3_chunks_v1_higher_is_better",
        }

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language != "en":
            raise PermissionError("the registered LateOn reranker supports English queries only")
        if not candidates:
            return []
        identities = [row.get("record_stable_id") for row in candidates]
        if (len(candidates) > 100 or any(not isinstance(key, str) or not key for key in identities)
                or len(set(identities)) != len(candidates)):
            raise ValueError("LateOn requires up to 100 distinct admitted records")
        texts, owners = [], []
        for index, candidate in enumerate(candidates):
            evidence = candidate.get("evidence_hits")
            if not isinstance(evidence, list) or not evidence:
                raise PermissionError("LateOn requires source-bound evidence for every record")
            for hit in evidence[:3]:
                if not isinstance(hit, Mapping) or hit.get("record_stable_id") != candidate.get("record_stable_id"):
                    raise PermissionError("LateOn evidence belongs to another record")
                content = hit.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise PermissionError("LateOn requires nonempty admitted evidence text")
                texts.append(content)
                owners.append(index)
        (query_vector,), _ = self._encoder.encode([query], kind="query")
        chunks, _ = self._encoder.encode(texts, kind="document")
        ranking, _, _ = rank_token_evidence(
            query_vector, [chunk.detach().cpu().numpy() for chunk in chunks], owners, len(candidates),
        )
        binding = {"reranker_" + key: value for key, value in self.receipt_binding.items()}
        return [
            {**candidates[index], **binding, "reranker_rank": rank, "reranker_score": -float(rank)}
            for rank, index in enumerate(ranking, 1)
        ]
