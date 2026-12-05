"""Compile small, content-minimized temporal training courses by exact search.

This is a deterministic control-plane prototype. It consumes metadata snapshots
and emits a proposal; it does not authorize records, retrieve payloads, train,
or certify the truth of a supplied temporal/conflict relation.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RELATION_KINDS = {"contrast_pair", "cannot_co_train", "must_precede", "conflict"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _blocked(reason: str, input_sha256: str, *, action: str = "reconcile_or_recompile") -> dict[str, Any]:
    body = {
        "schema_version": "newera-rag7-temporal-course-response-v1",
        "status": "blocked",
        "action": action,
        "reason": reason,
        "input_sha256": input_sha256,
        "ordered_record_ids": [],
        "ordered_record_id_sha256": [],
        "selected_count": 0,
        "token_cost": 0,
        "selected_source_family_count": 0,
        "authorization_revalidated": False,
        "retrieval_performed": False,
        "training_performed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}


def _validate_inputs(
    request: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]], *, current_generation: int,
    current_event_sequence: int,
) -> tuple[str | None, str]:
    input_value = {"request": request, "candidates": candidates, "relations": relations}
    try:
        input_sha256 = _digest(input_value)
    except (TypeError, ValueError):
        return "noncanonical_input", hashlib.sha256(b"invalid-temporal-course-input").hexdigest()
    if not isinstance(request, Mapping) or request.get("schema_version") != "newera-rag7-temporal-course-request-v1":
        return "unsupported_request_schema", input_sha256
    required_request = {
        "request_id", "mode", "valid_time", "snapshot_generation", "event_sequence",
        "target_capability_ids", "protected_minima", "max_tokens", "min_source_families", "max_examples",
    }
    if set(request) != required_request | {"schema_version"}:
        return "request_fields_invalid", input_sha256
    if (not isinstance(request["request_id"], str) or not request["request_id"]
            or request["mode"] not in {"current_only", "historical_and_current"}
            or not isinstance(request["valid_time"], int) or isinstance(request["valid_time"], bool)
            or not isinstance(request["snapshot_generation"], int) or isinstance(request["snapshot_generation"], bool)
            or not isinstance(request["event_sequence"], int) or isinstance(request["event_sequence"], bool)
            or not isinstance(request["max_tokens"], int) or isinstance(request["max_tokens"], bool)
            or request["max_tokens"] < 1
            or not isinstance(request["min_source_families"], int) or isinstance(request["min_source_families"], bool)
            or request["min_source_families"] < 1
            or not isinstance(request["max_examples"], int) or isinstance(request["max_examples"], bool)
            or request["max_examples"] < 1
            or not isinstance(request["target_capability_ids"], list)
            or not request["target_capability_ids"]
            or any(not isinstance(item, str) or not item for item in request["target_capability_ids"])
            or len(request["target_capability_ids"]) != len(set(request["target_capability_ids"]))
            or not isinstance(request["protected_minima"], dict)
            or any(not isinstance(key, str) or not key or not isinstance(value, int)
                   or isinstance(value, bool) or value < 0
                   for key, value in request["protected_minima"].items())):
        return "request_values_invalid", input_sha256
    if (not isinstance(current_generation, int) or isinstance(current_generation, bool)
            or not isinstance(current_event_sequence, int) or isinstance(current_event_sequence, bool)
            or current_generation != request["snapshot_generation"]
            or current_event_sequence != request["event_sequence"]):
        return "stale_or_inconsistent_snapshot", input_sha256
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return "candidate_set_invalid", input_sha256
    if len(candidates) > 18:
        return "candidate_set_exceeds_exact_search_bound", input_sha256
    candidate_ids: set[str] = set()
    for row in candidates:
        if not isinstance(row, Mapping):
            return "candidate_row_invalid", input_sha256
        fields = {
            "candidate_id", "record_sha256", "source_family", "token_cost", "capability_ids",
            "authorization_state", "temporal_role", "valid_from", "valid_to", "snapshot_generation", "priority",
        }
        if set(row) != fields:
            return "candidate_fields_invalid", input_sha256
        candidate_id = row["candidate_id"]
        if (not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids
                or not _valid_sha(row["record_sha256"])
                or not isinstance(row["source_family"], str) or not row["source_family"]
                or not isinstance(row["token_cost"], int) or isinstance(row["token_cost"], bool)
                or row["token_cost"] < 1
                or not isinstance(row["capability_ids"], list)
                or any(not isinstance(item, str) or not item for item in row["capability_ids"])
                or len(row["capability_ids"]) != len(set(row["capability_ids"]))
                or row["authorization_state"] not in {"eligible", "denied", "unknown"}
                or row["temporal_role"] not in {"current", "historical", "disputed"}
                or not isinstance(row["valid_from"], int) or isinstance(row["valid_from"], bool)
                or (row["valid_to"] is not None
                    and (not isinstance(row["valid_to"], int) or isinstance(row["valid_to"], bool)))
                or not isinstance(row["snapshot_generation"], int) or isinstance(row["snapshot_generation"], bool)
                or row["snapshot_generation"] != request["snapshot_generation"]
                or not isinstance(row["priority"], int) or isinstance(row["priority"], bool)):
            return "candidate_values_invalid", input_sha256
        if row["valid_to"] is not None and row["valid_to"] <= row["valid_from"]:
            return "candidate_validity_interval_invalid", input_sha256
        candidate_ids.add(candidate_id)
    if not isinstance(relations, Sequence) or isinstance(relations, (str, bytes)):
        return "relations_invalid", input_sha256
    seen_relations: set[tuple[str, str, str]] = set()
    for edge in relations:
        fields = {"left", "right", "kind", "event_sequence", "verified", "evidence_sha256"}
        if not isinstance(edge, Mapping) or set(edge) != fields:
            return "relation_fields_invalid", input_sha256
        left, right, kind = edge["left"], edge["right"], edge["kind"]
        if (left not in candidate_ids or right not in candidate_ids or left == right
                or kind not in _RELATION_KINDS
                or not isinstance(edge["event_sequence"], int) or isinstance(edge["event_sequence"], bool)
                or edge["event_sequence"] > current_event_sequence
                or not isinstance(edge["verified"], bool) or not _valid_sha(edge["evidence_sha256"])):
            return "relation_values_invalid", input_sha256
        relation_key = (str(left), str(right), str(kind))
        if relation_key in seen_relations:
            return "duplicate_relation", input_sha256
        seen_relations.add(relation_key)
    return None, input_sha256


def _temporally_eligible(row: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
    valid_time = request["valid_time"]
    if row["temporal_role"] == "disputed":
        return False
    if request["mode"] == "current_only":
        return (row["temporal_role"] == "current" and row["valid_from"] <= valid_time
                and (row["valid_to"] is None or valid_time < row["valid_to"]))
    is_current = (row["temporal_role"] == "current" and row["valid_from"] <= valid_time
                  and (row["valid_to"] is None or valid_time < row["valid_to"]))
    is_historical = (row["temporal_role"] == "historical" and row["valid_to"] is not None
                     and row["valid_to"] <= valid_time)
    return is_current or is_historical


def _topological_order(
    selected_ids: set[str], relations: Sequence[Mapping[str, Any]],
) -> list[str] | None:
    successors: dict[str, set[str]] = {item: set() for item in selected_ids}
    indegree = dict.fromkeys(selected_ids, 0)
    for edge in relations:
        if edge["kind"] not in {"must_precede", "contrast_pair"}:
            continue
        if edge["kind"] == "contrast_pair" and not edge.get("_enforce_contrast_pair", False):
            continue
        left, right = edge["left"], edge["right"]
        if left in selected_ids and right in selected_ids and right not in successors[left]:
            successors[left].add(right)
            indegree[right] += 1
    ready = sorted(item for item, degree in indegree.items() if degree == 0)
    ordered: list[str] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for following in sorted(successors[current]):
            indegree[following] -= 1
            if indegree[following] == 0:
                ready.append(following)
                ready.sort()
    return ordered if len(ordered) == len(selected_ids) else None


def compile_temporal_course(
    *, request: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]], current_generation: int,
    current_event_sequence: int,
) -> dict[str, Any]:
    """Compile a deterministic exact metadata-only training-course proposal."""
    invalid_reason, input_sha256 = _validate_inputs(
        request, candidates, relations, current_generation=current_generation,
        current_event_sequence=current_event_sequence,
    )
    if invalid_reason:
        return _blocked(invalid_reason, input_sha256)
    if any(not edge["verified"] for edge in relations):
        return _blocked("unverified_or_unresolved_conflict_relation", input_sha256,
                        action="request_evidence")
    indexed = {row["candidate_id"]: dict(row) for row in candidates}
    unknown = {key for key, row in indexed.items() if row["authorization_state"] == "unknown"}
    eligible = [row for row in candidates if row["authorization_state"] == "eligible"
                and _temporally_eligible(row, request)]
    if not eligible:
        return _evidence_request(input_sha256, "no_currently_eligible_candidate",
                                 request["target_capability_ids"], unknown)
    if len(eligible) > 18:
        return _blocked("eligible_candidate_set_exceeds_exact_search_bound", input_sha256)

    target_ids = set(request["target_capability_ids"])
    protected_minima = request["protected_minima"]
    best_key: tuple[Any, ...] | None = None
    best_selection: tuple[dict[str, Any], ...] | None = None
    for size in range(1, min(request["max_examples"], len(eligible)) + 1):
        for selection in itertools.combinations(eligible, size):
            selected_ids = {row["candidate_id"] for row in selection}
            if sum(row["token_cost"] for row in selection) > request["max_tokens"]:
                continue
            source_families = {row["source_family"] for row in selection}
            if len(source_families) < request["min_source_families"]:
                continue
            covered = {skill for row in selection for skill in row["capability_ids"]}
            if not target_ids.issubset(covered):
                continue
            counts = {skill: sum(skill in row["capability_ids"] for row in selection)
                      for skill in protected_minima}
            if any(counts[skill] < minimum for skill, minimum in protected_minima.items()):
                continue
            paired_conflicts = {
                frozenset((edge["left"], edge["right"])) for edge in relations
                if edge["kind"] == "contrast_pair"
            }
            disallowed_pair = any(
                edge["kind"] == "cannot_co_train" and {edge["left"], edge["right"]}.issubset(selected_ids)
                or edge["kind"] == "conflict" and {edge["left"], edge["right"]}.issubset(selected_ids)
                and not (request["mode"] == "historical_and_current"
                         and frozenset((edge["left"], edge["right"])) in paired_conflicts)
                for edge in relations
            )
            if disallowed_pair:
                continue
            if (request["mode"] == "historical_and_current"
                    and any(edge["kind"] == "contrast_pair"
                            and bool({edge["left"], edge["right"]} & selected_ids)
                            and not {edge["left"], edge["right"]}.issubset(selected_ids)
                            for edge in relations)):
                continue
            order_relations = [dict(edge, _enforce_contrast_pair=True)
                               if edge["kind"] == "contrast_pair"
                               and request["mode"] == "historical_and_current" else edge
                               for edge in relations]
            order = _topological_order(selected_ids, order_relations)
            if order is None:
                continue
            ordered_selection = tuple(indexed[item] for item in order)
            total_priority = sum(row["priority"] for row in selection)
            objective = (
                len(covered & target_ids), sum(counts.values()), len(source_families), total_priority,
                -sum(row["token_cost"] for row in selection), -len(selection),
            )
            tie_break = tuple(row["candidate_id"] for row in ordered_selection)
            key = objective
            # Stable lexical tie-break is applied explicitly after the numeric objective.
            if best_key is None or key > best_key or (key == best_key and tie_break < tuple(
                    row["candidate_id"] for row in best_selection or ())):
                best_key = key
                best_selection = ordered_selection
    if best_selection is None:
        covered_known = {skill for row in eligible for skill in row["capability_ids"]}
        missing_capabilities = sorted(target_ids - covered_known)
        unknown_needed = sorted(
            candidate_id for candidate_id in unknown
            if target_ids.intersection(indexed[candidate_id]["capability_ids"])
        )
        if unknown_needed:
            return _evidence_request(input_sha256, "authorization_evidence_required", missing_capabilities,
                                    set(unknown_needed))
        obstruction = _obstruction(candidates, relations, request)
        blocked = _blocked("no_feasible_temporal_course", input_sha256, action="return_obstruction")
        body = {key: value for key, value in blocked.items() if key != "response_sha256"}
        body["obstruction"] = obstruction
        return {**body, "response_sha256": _digest(body)}
    if request["mode"] == "historical_and_current":
        selected_ids = {row["candidate_id"] for row in best_selection}
        if any(edge["kind"] == "contrast_pair"
               and bool({edge["left"], edge["right"]} & selected_ids)
               and not {edge["left"], edge["right"]}.issubset(selected_ids) for edge in relations):
            return _blocked("temporal_contrast_pair_incomplete", input_sha256)
    body = {
        "schema_version": "newera-rag7-temporal-course-response-v1",
        "status": "proposal_ready",
        "action": "execute_under_fresh_rag5_fence",
        "reason": "exact_feasible_temporal_course_found",
        "input_sha256": input_sha256,
        "request_id": request["request_id"],
        "ordered_record_ids": [row["candidate_id"] for row in best_selection],
        "ordered_record_id_sha256": [hashlib.sha256(row["candidate_id"].encode()).hexdigest()
                                      for row in best_selection],
        "selected_count": len(best_selection),
        "token_cost": sum(row["token_cost"] for row in best_selection),
        "selected_source_family_count": len({row["source_family"] for row in best_selection}),
        "schedule": [
            {"step": index + 1, "record_id": row["candidate_id"], "record_sha256": row["record_sha256"],
             "source_family": row["source_family"], "capability_ids": row["capability_ids"],
             "token_cost": row["token_cost"]}
            for index, row in enumerate(best_selection)
        ],
        "authorization_revalidated": False,
        "retrieval_performed": False,
        "training_performed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}


def _evidence_request(
    input_sha256: str, reason: str, missing_capability_ids: Sequence[str], unknown_ids: set[str],
) -> dict[str, Any]:
    body = {
        "schema_version": "newera-rag7-temporal-course-response-v1",
        "status": "request_evidence",
        "action": "compile_minimal_authorization_or_temporal_evidence_request",
        "reason": reason,
        "input_sha256": input_sha256,
        "missing_capability_ids": sorted(missing_capability_ids),
        "unresolved_candidate_id_sha256": sorted(hashlib.sha256(item.encode()).hexdigest() for item in unknown_ids),
        "ordered_record_ids": [],
        "ordered_record_id_sha256": [],
        "selected_count": 0,
        "token_cost": 0,
        "selected_source_family_count": 0,
        "authorization_revalidated": False,
        "retrieval_performed": False,
        "training_performed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}


def _obstruction(
    candidates: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]], request: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_ids = {row["candidate_id"] for row in candidates}
    edges = [edge for edge in relations if edge["kind"] == "cannot_co_train"
             and {edge["left"], edge["right"]}.issubset(candidate_ids)]
    return {
        "schema_version": "newera-rag7-temporal-course-obstruction-v1",
        "candidate_count": len(candidates),
        "required_capability_id_sha256": sorted(
            hashlib.sha256(item.encode()).hexdigest() for item in request["target_capability_ids"]
        ),
        "cannot_co_train_edge_sha256": sorted(edge["evidence_sha256"] for edge in edges),
        "reason": "exact_enumeration_found_no_selection_satisfying_target_protected_source_and_budget_constraints",
    }
