"""Independent-oracle metrics for failure-driven training-data retrieval."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import re
from typing import Any


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def score_task_support_rankings(
    cases: list[dict[str, Any]],
    rankings: list[dict[str, Any]],
    *,
    cutoffs: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Score rankings against per-case oracle judgments, keeping unknowns explicit.

    Each case declares the complete support-positive set and the candidates that
    an independent oracle judged. A retrieved candidate outside that judged set
    is unknown, not a negative. Recall is micro-averaged over all gold positives;
    wrong-skill rate is the fraction of oracle-judged top-k candidates that are
    negative. The report includes the denominators and judged coverage.
    """
    if not isinstance(cases, list) or not cases:
        raise ValueError("support evaluation requires nonempty oracle cases")
    if (not isinstance(cutoffs, tuple) or not cutoffs
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in cutoffs)
            or len(cutoffs) != len(set(cutoffs))):
        raise ValueError("cutoffs must be unique positive integers")
    case_by_id: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("oracle cases must be objects")
        case_id = case.get("case_id")
        judged = case.get("oracle_judged_candidate_ids")
        supported = case.get("oracle_supported_candidate_ids")
        if (not isinstance(case_id, str) or not case_id.strip() or case_id in case_by_id
                or not isinstance(judged, list) or not isinstance(supported, list)
                or any(not isinstance(item, str) or not item for item in judged + supported)
                or len(judged) != len(set(judged)) or len(supported) != len(set(supported))
                or not set(supported) <= set(judged)):
            raise ValueError("oracle case identities or support judgments are malformed")
        case_by_id[case_id] = {
            "judged": set(judged),
            "supported": set(supported),
        }
    if not isinstance(rankings, list) or len(rankings) != len(case_by_id):
        raise ValueError("one ranking is required for every oracle case")
    ranked_by_id: dict[str, list[str]] = {}
    for ranking in rankings:
        if not isinstance(ranking, dict):
            raise ValueError("rankings must be objects")
        case_id = ranking.get("case_id")
        candidates = ranking.get("candidate_ids")
        if (not isinstance(case_id, str) or case_id not in case_by_id or case_id in ranked_by_id
                or not isinstance(candidates, list)
                or any(not isinstance(item, str) or not item for item in candidates)
                or len(candidates) != len(set(candidates))):
            raise ValueError("ranking identities or candidate order are malformed")
        ranked_by_id[case_id] = candidates
    if set(ranked_by_id) != set(case_by_id):
        raise ValueError("ranking set does not match the oracle case set")

    positive_total = sum(len(case["supported"]) for case in case_by_id.values())
    metrics: dict[str, Any] = {}
    for cutoff in cutoffs:
        retrieved_supported = wrong_skill = judged_selected = selected = unknown_selected = 0
        cases_with_retrieved_support = 0
        for case_id, case in case_by_id.items():
            top = ranked_by_id[case_id][:cutoff]
            selected += len(top)
            judged_top = set(top) & case["judged"]
            support_top = set(top) & case["supported"]
            judged_selected += len(judged_top)
            retrieved_supported += len(support_top)
            wrong_skill += len(judged_top - case["supported"])
            unknown_selected += len(top) - len(judged_top)
            cases_with_retrieved_support += int(bool(support_top))
        metrics[str(cutoff)] = {
            "support_recall": retrieved_supported / positive_total if positive_total else None,
            "support_recall_numerator": retrieved_supported,
            "support_recall_denominator": positive_total,
            "wrong_skill_rate": wrong_skill / judged_selected if judged_selected else None,
            "wrong_skill_numerator": wrong_skill,
            "wrong_skill_denominator": judged_selected,
            "oracle_judged_topk_coverage": judged_selected / selected if selected else None,
            "oracle_judged_candidate_count": judged_selected,
            "selected_candidate_count": selected,
            "unknown_selected_candidate_count": unknown_selected,
            "case_support_coverage": cases_with_retrieved_support / len(case_by_id),
            "cases_with_retrieved_support": cases_with_retrieved_support,
            "case_count": len(case_by_id),
        }
    return {
        "schema_version": "newera-training-task-support-ranking-eval-v1",
        "metric_semantics": {
            "support_recall": "micro recall over the complete per-case independent-oracle positive candidate sets",
            "wrong_skill_rate": "oracle-negative / oracle-judged candidates in top-k",
            "unjudged_candidates": "unknown; excluded from wrong-skill denominator and reported separately",
        },
        "case_count": len(case_by_id),
        "positive_candidate_count": positive_total,
        "metrics_at_k": metrics,
        "source_text_included": False,
        "test_or_final_split_accessed": False,
    }


def _named(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def score_teaching_evidence_bundles(
    cases: list[dict[str, Any]],
    rankings: list[dict[str, Any]],
    *,
    result_limit: int,
) -> dict[str, Any]:
    """Count complete role bundles from independently frozen source-span judgments.

    Rankings must come from a live authorized read. A positive must match
    the bound record identity, full record digest, start/end and exact span
    text. Reviewed negative records are optional. Other hits remain unknown.
    """
    if type(result_limit) is not int or not 1 <= result_limit <= 32:
        raise ValueError("teaching evidence requires a fixed positive result limit up to 32")
    if not isinstance(cases, list) or not cases or not isinstance(rankings, list) or len(rankings) != len(cases):
        raise ValueError("teaching evidence requires one ranking per registered case")
    by_id = {}
    for ranking in rankings:
        if (not isinstance(ranking, dict) or not _named(ranking.get("case_id"))
                or ranking["case_id"] in by_id or not isinstance(ranking.get("hits"), list)
                or len(ranking["hits"]) > result_limit or type(ranking.get("declared_complete")) is not bool):
            raise ValueError("invalid teaching evidence ranking or declared completeness")
        by_id[ranking["case_id"]] = ranking

    outcomes = []
    families: dict[str, Counter] = {}
    known_cases: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("teaching evidence cases must be objects")
        case_id, family = case.get("case_id"), case.get("family")
        roles, answerable = case.get("required_roles"), case.get("answerable")
        negatives = case.get("judged_negative_record_ids", [])
        if (not _named(case_id) or case_id in known_cases or case_id not in by_id or not _named(family)
                or type(answerable) is not bool or not isinstance(roles, dict) or not roles
                or not isinstance(negatives, list) or any(not _named(record) for record in negatives)
                or len(set(negatives)) != len(negatives)):
            raise ValueError("teaching evidence case identity, roles or negative judgments are malformed")
        known_cases.add(case_id)
        positive_records = set()
        for role, spans in roles.items():
            if not _named(role) or not isinstance(spans, list) or (answerable and not spans):
                raise ValueError("each answerable role requires at least one independent source witness")
            for span in spans:
                if (not isinstance(span, dict) or not _named(span.get("record_id"))
                        or not _valid_digest(span.get("record_sha256")) or not _valid_digest(span.get("span_sha256"))
                        or type(span.get("start_char")) is not int or type(span.get("end_char")) is not int
                        or not 0 <= span["start_char"] < span["end_char"]):
                    raise ValueError("teaching evidence judgments must bind exact source spans and digests")
                positive_records.add(span["record_id"])
        if (not answerable and all(roles.values())) or positive_records.intersection(negatives):
            raise ValueError("case answerability or negative judgments conflict with registered support")

        ranking = by_id[case_id]
        hits = ranking["hits"]
        support: dict[str, str] = {}
        positive_hits: set[str] = set()
        hit_ids: set[str] = set()
        wrong = 0
        for hit in hits:
            if (not isinstance(hit, dict) or not _named(hit.get("id")) or hit["id"] in hit_ids
                    or not _named(hit.get("record_id")) or not _valid_digest(hit.get("record_sha256"))
                    or not isinstance(hit.get("content"), str) or type(hit.get("start_char")) is not int
                    or type(hit.get("end_char")) is not int or not 0 <= hit["start_char"] < hit["end_char"]
                    or len(hit["content"]) != hit["end_char"] - hit["start_char"]):
                raise ValueError("teaching evidence hits must bind ordered chunk identities and source spans")
            hit_id = hit["id"]
            hit_ids.add(hit_id)
            wrong += hit["record_id"] in negatives
            for role, spans in roles.items():
                for span in spans:
                    if (span["record_id"] != hit["record_id"] or span["record_sha256"] != hit["record_sha256"]
                            or not hit["start_char"] <= span["start_char"] < span["end_char"] <= hit["end_char"]):
                        continue
                    lo = span["start_char"] - hit["start_char"]
                    hi = span["end_char"] - hit["start_char"]
                    if sha256(hit["content"][lo:hi].encode()).hexdigest() == span["span_sha256"]:
                        support.setdefault(role, hit_id)
                        positive_hits.add(hit_id)
        complete = answerable and len(support) == len(roles)
        counts = families.setdefault(family, Counter())
        counts.update({"cases": 1, "answerable": int(answerable), "complete": int(complete)})
        outcomes.append({
            "case_id": case_id, "family": family, "answerable": answerable, "complete": complete,
            "declared_complete": ranking["declared_complete"], "support": support, "hit_count": len(hits),
            "supportive_hits": len(positive_hits), "wrong_skill_hits": wrong,
            "unknown_hits": len(hits) - len(positive_hits) - wrong,
        })
    answerable_count = sum(row["answerable"] for row in outcomes)
    complete_count = sum(row["complete"] for row in outcomes)
    impossible_count = len(outcomes) - answerable_count
    abstained = sum(not row["answerable"] and not row["declared_complete"] for row in outcomes)
    false_complete = sum(not row["complete"] and row["declared_complete"] for row in outcomes)
    declared_count = sum(row["declared_complete"] for row in outcomes)
    role_total = sum(len(case["required_roles"]) for case in cases if case["answerable"])
    role_hits = sum(len(row["support"]) for row in outcomes if row["answerable"])
    wrong_total = sum(row["wrong_skill_hits"] for row in outcomes)
    judged_count = wrong_total + sum(row["supportive_hits"] for row in outcomes)
    returned = sum(row["hit_count"] for row in outcomes)
    return {
        "schema_version": "newera-training-teaching-evidence-bundle-evaluation-v1",
        "result_limit": result_limit, "case_count": len(outcomes), "families": dict(families),
        "complete_teaching_bundle_rate": complete_count / answerable_count if answerable_count else None,
        "complete_teaching_bundle_counts": [complete_count, answerable_count],
        "reviewed_role_recall": role_hits / role_total if role_total else None,
        "reviewed_role_counts": [role_hits, role_total],
        "wrong_skill_rate": wrong_total / judged_count if judged_count else None,
        "wrong_skill_counts": [wrong_total, judged_count],
        "unknown_hit_counts": [returned - judged_count, returned],
        "impossible_abstention_counts": [abstained, impossible_count],
        "declared_complete_error_counts": [false_complete, declared_count],
        "cases": outcomes,
    }


__all__ = ["score_task_support_rankings", "score_teaching_evidence_bundles"]
