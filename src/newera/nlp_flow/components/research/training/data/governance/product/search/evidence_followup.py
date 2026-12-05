"""Bounded, deterministic follow-up retrieval after evidence gaps.

This module compiles and executes at most two additional searches against the
same snapshot and already-authorized record scope. It never grants access,
expands a scope, or turns missing evidence into a positive claim.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from typing import Any


SCHEMA_VERSION = "newera-rag7-bounded-evidence-followup-v1"
_FAILURES = {"low_candidate_coverage", "missing_evidence_record", "version_conflict", "unjudged_claim"}
_IDENTIFIER = re.compile(
    r"(?<![\w])(?:[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*|[./][A-Za-z_][A-Za-z0-9_]*)+|"
    r"[A-Z][A-Za-z0-9]*|[A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+|"
    r"[A-Z][A-Z0-9_-]{1,}|\d+(?:\.\d+)+)(?![\w])"
)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}|\d+(?:\.\d+)+")
_STOP = {"the", "and", "for", "with", "from", "that", "this", "what", "which", "how", "into", "using"}
_IDENTIFIER_STOP = {
    "a", "an", "are", "can", "could", "does", "do", "explain", "find", "how", "is", "show",
    "the", "version", "what", "when", "where", "which", "why", "will", "would",
}
_MAX_MISSING_TERM_CHARS = 256
_MAX_MISSING_TERMS_CHARS = 2048
_MAX_ACTION_QUERY_CHARS = 4096


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _query_views(query: str, failures: set[str], missing_terms: list[str]) -> list[dict[str, str]]:
    views: list[dict[str, str]] = []
    identifiers = list(dict.fromkeys(
        token for token in (_IDENTIFIER.findall(query) + missing_terms)
        if token.casefold() not in _IDENTIFIER_STOP
    ))
    terms = [token for token in _TOKEN.findall(query) if token.casefold() not in _STOP]
    if failures & {"missing_evidence_record", "version_conflict"} and identifiers:
        views.append({"view": "identifier_focused", "query": " ".join(identifiers)})
    if failures & {"low_candidate_coverage", "missing_evidence_record"} and terms:
        focused = " ".join(dict.fromkeys(terms))
        if focused and all(focused != item["query"] for item in views):
            views.append({"view": "key_terms", "query": focused})
    return views


def compile_bounded_evidence_followup(
    *,
    query: str,
    failure_signals: list[str],
    governance_snapshot_id: str,
    authorized_record_ids: list[str],
    split: str = "train",
    evaluation_split: str = "development",
    missing_terms: list[str] | None = None,
    max_additional_searches: int = 2,
    candidate_budget: int = 20,
) -> dict[str, Any]:
    """Compile no more than two deterministic searches inside a frozen scope."""
    if not isinstance(query, str) or not query.strip() or len(query) > 4096:
        raise ValueError("follow-up requires a nonempty query of at most 4096 characters")
    if not isinstance(governance_snapshot_id, str) or not governance_snapshot_id:
        raise ValueError("follow-up requires a governance snapshot binding")
    if split != "train" or evaluation_split not in {"development", "validation"}:
        raise PermissionError("follow-up retrieval is limited to train records and open development/validation feedback")
    if (not isinstance(authorized_record_ids, list) or not authorized_record_ids
            or len(authorized_record_ids) > 100_000
            or any(not isinstance(item, str) or not item for item in authorized_record_ids)
            or len(set(authorized_record_ids)) != len(authorized_record_ids)):
        raise ValueError("follow-up requires a unique, nonempty authorized record scope")
    if (not isinstance(failure_signals, list) or not failure_signals
            or any(not isinstance(item, str) or item not in _FAILURES for item in failure_signals)):
        raise ValueError("unsupported or empty follow-up failure signals")
    if isinstance(max_additional_searches, bool) or max_additional_searches not in (1, 2):
        raise ValueError("additional searches are hard-limited to one or two")
    if isinstance(candidate_budget, bool) or not isinstance(candidate_budget, int) or not 1 <= candidate_budget <= 100:
        raise ValueError("candidate budget must be between 1 and 100")
    terms = [] if missing_terms is None else missing_terms
    if (not isinstance(terms, list) or len(terms) > 32
            or any(not isinstance(item, str) or not item.strip() or len(item) > _MAX_MISSING_TERM_CHARS
                   for item in terms)
            or sum(len(item) for item in terms if isinstance(item, str)) > _MAX_MISSING_TERMS_CHARS):
        raise ValueError("missing evidence terms must be at most 32 strings, 256 characters each and 2048 total")

    failures = set(failure_signals)
    views = _query_views(query, failures, terms)
    actions = []
    for view in views[:max_additional_searches]:
        action_query = view["query"][:_MAX_ACTION_QUERY_CHARS].strip()
        if not action_query:
            continue
        actions.append({
            "action_id": f"search-{len(actions) + 1}",
            "action": "additional_search",
            "query_view": view["view"],
            "query": action_query,
            "record_ids": sorted(authorized_record_ids),
            "candidate_budget": candidate_budget,
        })
    if "version_conflict" in failures:
        actions.append({"action": "request_version_authority_evidence", "status": "proposal_only"})
    if "unjudged_claim" in failures:
        actions.append({"action": "request_quality_measurement", "status": "proposal_only"})
    if not actions:
        actions.append({"action": "abstain", "reason": "no_supported_query_view_for_failure"})
    body = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "bounded_evidence_followup",
        "status": "compiled",
        "governance_snapshot_id": governance_snapshot_id,
        "split": split,
        "evaluation_split": evaluation_split,
        "authorized_record_ids": sorted(authorized_record_ids),
        "authorized_scope_sha256": _sha(sorted(authorized_record_ids)),
        "initial_query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "failure_signals": sorted(failures),
        "max_additional_searches": max_additional_searches,
        "candidate_budget": candidate_budget,
        "actions": actions,
        "authorization_expanded": False,
        "source_request_sent": False,
        "quality_measurement_performed": False,
    }
    return {**body, "plan_sha256": _sha(body)}


def verify_bounded_evidence_followup(plan: Mapping[str, Any]) -> bool:
    """Verify plan integrity and that its execution envelope remains bounded."""
    if not isinstance(plan, Mapping):
        return False
    body = dict(plan)
    digest = body.pop("plan_sha256", None)
    if not isinstance(digest, str) or _sha(body) != digest:
        return False
    actions = body.get("actions")
    searches = [row for row in actions if isinstance(row, Mapping) and row.get("action") == "additional_search"] \
        if isinstance(actions, list) else []
    scope = body.get("authorized_record_ids")
    return (
        body.get("schema_version") == SCHEMA_VERSION
        and body.get("plan_type") == "bounded_evidence_followup"
        and body.get("status") == "compiled"
        and isinstance(scope, list)
        and body.get("authorized_scope_sha256") == _sha(scope)
        and body.get("split") == "train"
        and body.get("evaluation_split") in {"development", "validation"}
        and len(searches) <= body.get("max_additional_searches", 0) <= 2
        and all(
            set(row) == {"action_id", "action", "query_view", "query", "record_ids", "candidate_budget"}
            and row.get("action") == "additional_search"
            and row.get("query_view") in {"identifier_focused", "key_terms"}
            and isinstance(row.get("query"), str) and bool(row["query"].strip())
            and len(row["query"]) <= _MAX_ACTION_QUERY_CHARS
            and row.get("record_ids") == scope
            and isinstance(row.get("candidate_budget"), int)
            and not isinstance(row.get("candidate_budget"), bool)
            and 1 <= row["candidate_budget"] <= body.get("candidate_budget", 0) <= 100
            for row in searches
        )
        and body.get("authorization_expanded") is False
        and body.get("source_request_sent") is False
        and body.get("quality_measurement_performed") is False
    )


def execute_bounded_evidence_followup(
    plan: Mapping[str, Any],
    search: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> dict[str, Any]:
    """Execute planned searches and reject responses escaping the bound snapshot/scope.

    The supplied adapter must independently enforce current rights at each
    retrieval and echo the exact snapshot/scope it actually searched.
    """
    if not verify_bounded_evidence_followup(plan):
        raise ValueError("invalid bounded follow-up plan")
    if not callable(search):
        raise TypeError("search adapter must be callable")
    events = []
    for action in plan["actions"]:
        if action.get("action") != "additional_search":
            continue
        result = search(action)
        if not isinstance(result, Mapping):
            raise TypeError("search adapter must return a mapping")
        if (result.get("governance_snapshot_id") != plan["governance_snapshot_id"]
                or result.get("authorized_scope_sha256") != plan["authorized_scope_sha256"]):
            raise PermissionError("follow-up result escaped the frozen snapshot or authorized record scope")
        candidate_ids = result.get("candidate_record_ids")
        if (not isinstance(candidate_ids, list) or any(item not in plan["authorized_record_ids"] for item in candidate_ids)
                or len(candidate_ids) != len(set(candidate_ids))
                or len(candidate_ids) > action["candidate_budget"]):
            raise PermissionError("follow-up result contains records outside the authorized scope")
        status = result.get("evidence_status")
        if not isinstance(status, list) or any(item not in _FAILURES for item in status):
            raise ValueError("follow-up result must report typed unresolved evidence status")
        retrieval_receipt = result.get("retrieval_receipt")
        if (not isinstance(retrieval_receipt, Mapping)
                or retrieval_receipt.get("schema") != "newera-bounded-evidence-search-receipt-v1"
                or retrieval_receipt.get("governance_snapshot_id") != plan["governance_snapshot_id"]
                or retrieval_receipt.get("authorized_scope_sha256") != plan["authorized_scope_sha256"]
                or not isinstance(retrieval_receipt.get("retrieval_policy_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", retrieval_receipt["retrieval_policy_sha256"]) is None
                or type(retrieval_receipt.get("candidate_count")) is not int
                or retrieval_receipt["candidate_count"] != len(candidate_ids)
                or retrieval_receipt.get("candidate_record_ids_sha256") != _sha(sorted(candidate_ids))):
            raise PermissionError("follow-up result is missing its snapshot/scope/policy-bound retrieval receipt")
        events.append({
            "action_id": action["action_id"],
            "query_view": action["query_view"],
            "candidate_record_ids": sorted(candidate_ids),
            "remaining_failure_signals": sorted(set(status)),
            "retrieval_receipt": dict(retrieval_receipt),
        })
        if not status:
            break
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_sha256": plan["plan_sha256"],
        "status": "evidence_candidates_found" if events and not events[-1]["remaining_failure_signals"] else "unresolved_or_abstained",
        "searches_executed": len(events),
        "events": events,
        "authorization_expanded": False,
        "claims_upgraded": False,
        "source_request_sent": False,
        "quality_measurement_performed": False,
    }


__all__ = [
    "compile_bounded_evidence_followup",
    "execute_bounded_evidence_followup",
    "verify_bounded_evidence_followup",
]
