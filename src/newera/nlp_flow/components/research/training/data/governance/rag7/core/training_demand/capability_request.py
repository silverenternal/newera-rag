"""Compile capability-level change requests against hash-bound evaluation state.

The compiler creates a content-free, non-authorizing request contract. It keeps
positive training demand separate from preservation, suppression, and repair
analysis so those requests cannot accidentally enter the candidate retriever.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
from typing import Any

from .compiler import _require_identifier, verify_training_need_plan


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MODES = frozenset({"strengthen", "preserve", "reduce", "repair"})
_OPERATIONS = {
    "strengthen": ("retrieve_train_only_candidates", "compile_governed_batch_proposal"),
    "preserve": ("record_capability_retention_floor", "evaluate_after_action"),
    "reduce": ("trace_capability_to_training_lineage", "compute_impact_closure",
               "evaluate_target_and_retention"),
    "repair": ("trace_event_to_consumed_training_state", "simulate_policy_approved_remedies",
               "evaluate_target_and_retention"),
}


def _finite_metric_value(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite metric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite metric value")
    return result


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _validate_rows(
    rows: Any,
    *,
    field: str,
    required_fields: set[str],
    threshold_field: str | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or len(rows) > 64:
        raise ValueError(f"{field} must be a list containing at most 64 rows")
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != required_fields:
            raise ValueError(f"each {field} row must use the fixed capability/metric schema")
        capability_id = _require_identifier(row["capability_id"], "capability_id")
        metric_id = _require_identifier(row["metric_id"], "metric_id")
        key = (capability_id, metric_id)
        if key in seen:
            raise ValueError(f"{field} contains a duplicate capability/metric pair")
        seen.add(key)
        normalized: dict[str, Any] = {"capability_id": capability_id, "metric_id": metric_id}
        if threshold_field is not None:
            normalized[threshold_field] = _finite_metric_value(row[threshold_field], threshold_field)
        output.append(normalized)
    if not output:
        raise ValueError(f"{field} must contain at least one capability/metric pair")
    return sorted(output, key=lambda row: (row["capability_id"], row["metric_id"]))


def compile_capability_request(
    training_need_plan: dict[str, Any],
    *,
    request_id: str,
    request_mode: str,
    targets: list[dict[str, Any]],
    protected_capabilities: list[dict[str, Any]] | None = None,
    requester_id: str,
    request_evidence_ref: str,
) -> dict[str, Any]:
    """Bind an improvement/preservation/reduction/repair request to one evaluation.

    This operation does not verify that the requester is authorized, interpret
    natural-language concepts, prove sample-level semantic support, retrieve
    corpus text, or mutate a model. ``reduce`` and ``repair`` requests are
    analysis-only and are never emitted as positive sample-retrieval demands.
    """
    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    _require_identifier(request_id, "request_id")
    _require_identifier(requester_id, "requester_id")
    _require_identifier(request_evidence_ref, "request_evidence_ref")
    if request_mode not in _MODES:
        raise ValueError("request_mode must be strengthen, preserve, reduce, or repair")

    if request_mode == "reduce":
        parsed_targets = _validate_rows(
            targets, field="targets",
            required_fields={"capability_id", "metric_id", "maximum_score"},
            threshold_field="maximum_score",
        )
    else:
        parsed_targets = _validate_rows(
            targets, field="targets", required_fields={"capability_id", "metric_id"},
        )
    protected = _validate_rows(
        protected_capabilities, field="protected_capabilities",
        required_fields={"capability_id", "metric_id", "minimum_score"},
        threshold_field="minimum_score",
    ) if protected_capabilities else []

    states = {
        (row["capability_id"], row["metric_id"]): row
        for row in training_need_plan.get("capability_state", [])
        if isinstance(row, dict)
    }
    demands = {
        (row["capability_id"], row["metric_id"]): row
        for row in training_need_plan.get("demands", [])
        if isinstance(row, dict)
    }
    target_keys = [(row["capability_id"], row["metric_id"]) for row in parsed_targets]
    protected_keys = [(row["capability_id"], row["metric_id"]) for row in protected]
    if set(target_keys) & set(protected_keys):
        raise ValueError("a capability/metric cannot be both a target and protected in one request")
    if any(key not in states for key in (*target_keys, *protected_keys)):
        raise PermissionError("all target and protected metrics must exist in the bound evaluation")

    request_targets: list[dict[str, Any]] = []
    for target in parsed_targets:
        key = (target["capability_id"], target["metric_id"])
        state = states[key]
        row = {
            "capability_id": key[0],
            "metric_id": key[1],
            "direction": state.get("direction", "higher_is_better"),
            "unit": state.get("unit", "score"),
            "aggregation": state.get("aggregation", "legacy_score"),
            "denominator_name": state.get("denominator_name", "sample_count"),
            "independent_unit": state.get("independent_unit", "record"),
            "denominator_count": state.get("denominator_count", state["sample_count"]),
            "record_count": state.get("record_count", state["sample_count"]),
            "query_count": state.get("query_count", 0),
            "source_family_count": state.get("source_family_count", 0),
            "observed_score": state["observed_score"],
            "observed_value": state.get("observed_value", state["observed_score"]),
            "sample_count": state["sample_count"],
            "evaluation_evidence_state": state["evidence_state"],
        }
        if request_mode == "strengthen":
            row["registered_target_score"] = state["registered_target_score"]
            row["target_value"] = state.get("target_value", state["registered_target_score"])
            demand = demands.get(key)
            row["demand_state"] = (
                "retrieval_demand_available" if demand is not None else "no_registered_shortfall"
            )
            if demand is not None:
                row["demand"] = {
                    "priority": demand["priority"],
                    "allocated_token_budget": demand["allocated_token_budget"],
                    "query_text": demand["query_text"],
                }
        elif request_mode == "preserve":
            row["preservation_bound"] = {
                "operator": "<=" if row["direction"] == "lower_is_better" else ">=",
                "value": state["registered_target_score"],
                "unit": row["unit"],
            }
            if row["direction"] == "higher_is_better":
                row["minimum_score"] = state["registered_target_score"]
            meets_bound = (
                state["observed_score"] <= state["registered_target_score"]
                if row["direction"] == "lower_is_better"
                else state["observed_score"] >= state["registered_target_score"]
            )
            row["retention_state"] = "registered_target_met" if meets_bound else "registered_target_missed"
            row["current_floor_state"] = (
                "currently_at_or_above_floor" if meets_bound else "currently_below_floor"
            ) if row["direction"] == "higher_is_better" else row["retention_state"]
        elif request_mode == "reduce":
            maximum = target["maximum_score"]
            row["maximum_score"] = maximum
            row["current_ceiling_state"] = (
                "currently_at_or_below_ceiling"
                if state["observed_score"] <= maximum else "currently_above_ceiling"
            )
        request_targets.append(row)

    retention: list[dict[str, Any]] = []
    for item in protected:
        key = (item["capability_id"], item["metric_id"])
        state = states[key]
        direction = state.get("direction", "higher_is_better")
        meets_bound = (
            state["observed_score"] <= item["minimum_score"]
            if direction == "lower_is_better"
            else state["observed_score"] >= item["minimum_score"]
        )
        retention.append({
            "capability_id": key[0],
            "metric_id": key[1],
            "minimum_score": item["minimum_score"],
            "bound_operator": "<=" if direction == "lower_is_better" else ">=",
            "bound_unit": state.get("unit", "score"),
            "direction": direction,
            "observed_score": state["observed_score"],
            "sample_count": state["sample_count"],
            "evidence_state": state["evidence_state"],
            "floor_state": (
                "currently_at_or_above_floor"
                if meets_bound else "currently_below_floor"
            ) if state["evidence_state"] == "eligible" else "unverified_insufficient_evidence",
            "retention_state": (
                "registered_bound_met" if meets_bound else "registered_bound_missed"
            ) if state["evidence_state"] == "eligible" else "unverified_insufficient_evidence",
        })

    all_evidence_eligible = all(
        states[key]["evidence_state"] == "eligible" for key in (*target_keys, *protected_keys)
    )
    if not all_evidence_eligible:
        status = "needs_more_evaluation"
    elif request_mode == "strengthen":
        status = (
            "ready_for_candidate_retrieval"
            if any(key in demands for key in target_keys) else "no_registered_shortfall"
        )
    elif request_mode == "preserve":
        status = "retention_contract_bound"
    elif request_mode == "reduce":
        status = "impact_analysis_ready"
    else:
        status = "repair_analysis_ready"

    retrieval_allowed = (
        request_mode == "strengthen" and status == "ready_for_candidate_retrieval"
    )
    body: dict[str, Any] = {
        "schema_version": 1,
        "plan_type": "capability_change_request",
        "request_id": request_id,
        "request_mode": request_mode,
        "requester_id": requester_id,
        "request_evidence_ref": request_evidence_ref,
        "request_evidence_state": "reference_bound_not_verified",
        "source_training_need_plan_sha256": training_need_plan["plan_sha256"],
        "training_goal_id": training_need_plan["training_goal_id"],
        "evaluation_binding": training_need_plan["evaluation_binding"],
        "targets": request_targets,
        "protected_capabilities": retention,
        "status": status,
        "proposed_operations": list(_OPERATIONS[request_mode]),
        "training_candidate_retrieval_allowed": retrieval_allowed,
        "authorization_state": "not_verified",
        "model_mutation_allowed": False,
        "execution": "recommendation_only",
        "required_downstream_controls": [
            "resolve_capability_to_registered_machine_evaluation",
            "distinguish_consumption_facts_from_semantic_or_causal_estimates",
            "recheck_current_governance_and_row_authorization_at_use_boundary",
            "verify_protected_capability_floors_after_any_action",
            "require_rag5_receipt_and_independent_impact_oracle_before_execution_claim",
        ],
    }
    plan = {**body, "request_sha256": hashlib.sha256(_canonical(body)).hexdigest()}
    if not verify_capability_request(plan):
        raise RuntimeError("compiled capability request failed its integrity check")
    return plan


def verify_capability_request(plan: dict[str, Any]) -> bool:
    """Check request integrity and the separation of analysis from execution."""
    if not isinstance(plan, dict):
        return False
    claimed = plan.get("request_sha256")
    if not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None:
        return False
    body = deepcopy(plan)
    body.pop("request_sha256", None)
    try:
        if hashlib.sha256(_canonical(body)).hexdigest() != claimed:
            return False
    except (TypeError, ValueError):
        return False
    mode = plan.get("request_mode")
    if mode not in _MODES:
        return False
    expected_retrieval = mode == "strengthen" and plan.get("status") == "ready_for_candidate_retrieval"
    return (
        plan.get("training_candidate_retrieval_allowed") is expected_retrieval
        and plan.get("authorization_state") == "not_verified"
        and plan.get("model_mutation_allowed") is False
        and plan.get("execution") == "recommendation_only"
        and isinstance(plan.get("source_training_need_plan_sha256"), str)
        and _SHA256.fullmatch(plan["source_training_need_plan_sha256"]) is not None
    )
