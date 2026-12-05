"""Natural-language retrieval baselines for the synthetic RAG7 v3 event corpus."""
from __future__ import annotations

import math
import heapq
import re
from collections import Counter
from typing import Any, Sequence


IDENTIFIER_PATTERN = re.compile(r"urn:newera:rag7:(?:event|v3:record):[0-9a-f]{64}")
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]", re.IGNORECASE)
PASSAGE_FIELDS = (
    "event_id", "event_type", "subject_id", "trace_id", "recorded_at_utc",
    "valid_from_utc", "valid_until_utc", "payload_sha256",
)


def event_passage(event: dict[str, Any]) -> str:
    """Serialize only the registered, content-free event fields for retrieval."""
    if not isinstance(event, dict) or any(not isinstance(event.get(key), str) for key in (
        "event_id", "event_type", "subject_id", "trace_id", "recorded_at_utc", "payload_sha256",
    )):
        raise ValueError("event evidence lacks required identity and time fields")
    fields = []
    for key in PASSAGE_FIELDS:
        value = event.get(key)
        if value is not None:
            fields.append(f"{key.replace('_', ' ')}: {value}")
    return ". ".join(fields)


def evidence_passage(evidence_type: str, fields: dict[str, Any]) -> str:
    """Serialize typed evidence without arbitrary payload or source text."""
    if not isinstance(evidence_type, str) or not evidence_type or not isinstance(fields, dict):
        raise ValueError("evidence passage requires a type and field mapping")
    if any(not isinstance(key, str) or not key for key in fields):
        raise ValueError("evidence field names must be nonempty strings")
    rendered = []
    for key in sorted(fields):
        value = fields[key]
        if value is None:
            continue
        if not isinstance(value, (str, int, float, bool, list)):
            raise ValueError("evidence values must be simple structured fields")
        rendered.append(f"{key.replace('_', ' ')}: {value}")
    return ". ".join([f"evidence type: {evidence_type}", *rendered])


def extract_query_identifier(question: str) -> str:
    """Extract one explicitly named event or record ID; ambiguity fails closed."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty text")
    found = set(IDENTIFIER_PATTERN.findall(question.casefold()))
    if len(found) != 1:
        raise ValueError("retrieval question must identify exactly one event or record")
    return next(iter(found))


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


class BM25Index:
    """Small deterministic BM25 index with stable tie-breaking by evidence ID."""

    def __init__(self, documents: Sequence[tuple[str, str]], *, k1: float = 1.5, b: float = 0.75):
        if not documents or len({identity for identity, _ in documents}) != len(documents):
            raise ValueError("BM25 documents require unique IDs and nonempty corpus")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 parameters are outside their valid ranges")
        self.identities = tuple(identity for identity, _ in documents)
        self.tokens = tuple(Counter(tokenize(text)) for _, text in documents)
        self.lengths = tuple(sum(counts.values()) for counts in self.tokens)
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.k1 = k1
        self.b = b
        self.document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, counts in enumerate(self.tokens):
            self.document_frequency.update(counts.keys())
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((index, frequency))

    def rank(self, query: str, *, limit: int = 10) -> list[tuple[str, float]]:
        if limit < 1:
            raise ValueError("retrieval limit must be positive")
        query_terms = Counter(tokenize(query))
        count = len(self.identities)
        scores: dict[int, float] = {}
        for term, query_frequency in query_terms.items():
            postings = self.postings.get(term, ())
            if not postings:
                continue
            doc_frequency = self.document_frequency[term]
            inverse = math.log1p((count - doc_frequency + 0.5) / (doc_frequency + 0.5))
            for index, frequency in postings:
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * self.lengths[index] / self.average_length
                )
                scores[index] = scores.get(index, 0.0) + (
                    inverse * frequency * (self.k1 + 1.0) / denominator * query_frequency
                )
        ranked = heapq.nsmallest(
            limit,
            ((self.identities[index], score) for index, score in scores.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        if len(ranked) < limit:
            included = {identity for identity, _ in ranked}
            zeros = (identity for identity in self.identities if identity not in scores and identity not in included)
            ranked.extend((identity, 0.0) for identity in heapq.nsmallest(limit - len(ranked), zeros))
        return ranked


def exact_identifier_rank(question: str, evidence_ids_by_identifier: dict[str, set[str]]) -> list[str]:
    """Keyword baseline: retrieve evidence containing the one explicit stable ID."""
    try:
        identifier = extract_query_identifier(question)
    except ValueError:
        return []
    return sorted(evidence_ids_by_identifier.get(identifier, set()))


def retrieval_metrics(ranked_ids: Sequence[str], target_id: str, *, cutoffs: Sequence[int]) -> dict[str, Any]:
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("retrieval output contains duplicate evidence IDs")
    rank = next((index for index, identity in enumerate(ranked_ids, 1) if identity == target_id), None)
    result: dict[str, Any] = {
        "target_rank": rank,
        "reciprocal_rank": 0.0 if rank is None else 1.0 / rank,
    }
    result.update({f"hit_at_{cutoff}": rank is not None and rank <= cutoff for cutoff in cutoffs})
    return result


def multi_evidence_metrics(
    ranked_ids: Sequence[str], target_ids: set[str], *, cutoffs: Sequence[int],
) -> dict[str, Any]:
    if not target_ids or len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("retrieval metric requires targets and unique ranked IDs")
    positions = {identity: index for index, identity in enumerate(ranked_ids, 1)}
    ranks = sorted(positions[item] for item in target_ids if item in positions)
    result: dict[str, Any] = {
        "target_count": len(target_ids),
        "retrieved_target_count_at_10": sum(rank <= 10 for rank in ranks),
        "target_recall_at_10": sum(rank <= 10 for rank in ranks) / len(target_ids),
        "first_relevant_rank": ranks[0] if ranks else None,
        "reciprocal_rank_at_10": 1.0 / ranks[0] if ranks and ranks[0] <= 10 else 0.0,
    }
    for cutoff in cutoffs:
        hits = sum(rank <= cutoff for rank in ranks)
        result[f"target_recall_at_{cutoff}"] = hits / len(target_ids)
        result[f"complete_evidence_at_{cutoff}"] = hits == len(target_ids)
    return result
