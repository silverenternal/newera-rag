"""Conserve the high ranks while recovering independently supported evidence."""

from __future__ import annotations

from collections.abc import Sequence
import re

_LITERAL_QUESTION = re.compile(
    r"\b(?:what (?:year|date|age|percentage|interest rate)"
    r"|(?:which|in what) year|when (?:was|were|did)"
    r"|how (?:much|many)|what (?:is|was) the (?:maximum|minimum|rate|amount|limit|threshold|fee))\b",
    re.IGNORECASE,
)


def expects_literal_answer(query: str) -> bool:
    """Recognize explicit requests for a value or date from the question text."""
    return _LITERAL_QUESTION.search(query) is not None


def rescue_last_result(
    baseline: Sequence[str], first_view: Sequence[str], second_view: Sequence[str],
) -> tuple[str, ...]:
    """Offer the tenth slot to the strongest new candidate shared by both views."""
    if any(len(view) != 10 or len(set(view)) != 10 for view in (baseline, first_view, second_view)):
        raise ValueError("rescue requires three complete and deduplicated top-ten lists")
    first_ranks = {record: position for position, record in enumerate(first_view, 1)}
    second_ranks = {record: position for position, record in enumerate(second_view, 1)}
    candidates = (first_ranks.keys() & second_ranks.keys()) - set(baseline)
    if not candidates:
        return tuple(baseline)
    selected = min(candidates, key=lambda key: (first_ranks[key] + second_ranks[key],
                                                 max(first_ranks[key], second_ranks[key]), key))
    return (*baseline[:9], selected)
