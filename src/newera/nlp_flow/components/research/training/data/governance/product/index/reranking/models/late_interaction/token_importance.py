"""Corpus-frequency calibration for exact late interaction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import log1p
from statistics import fmean


def query_token_weights(
    token_ids: Sequence[int], document_frequency: Mapping[int, int], record_count: int,
    *, structural_tokens: set[int], power: float,
) -> list[float]:
    """Weight informative query tokens while preserving markers and bounding influence."""
    if record_count <= 0 or not 0 < power <= 1 or not token_ids:
        raise ValueError("token importance requires a positive corpus, query and bounded exponent")
    values = {}
    for token_id in set(token_ids) - structural_tokens:
        frequency = document_frequency.get(token_id, 0)
        if not 0 <= frequency <= record_count:
            raise ValueError("token document frequency exceeds its authorized corpus")
        values[token_id] = log1p((record_count - frequency + 0.5) / (frequency + 0.5))
    average = fmean(values[token] for token in token_ids if token in values) if values else 1.0
    return [
        min(2.0, max(0.5, (values[token] / average) ** power)) if token in values else 1.0
        for token in token_ids
    ]
