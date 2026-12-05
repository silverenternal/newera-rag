"""Compose graph impact and GPU source-shock evidence into a read-only capsule."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .source_shock_verifier import verify_source_shock_recourse_constraints


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _impact_binding(impact_view: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(impact_view, dict)
            or impact_view.get("view") != "counterfactual"
            or impact_view.get("execution") != "suggestion_only"):
        raise ValueError("recourse capsule requires a read-only counterfactual impact view")
    changed_ids = impact_view.get("changed_ids")
    affected_ids = impact_view.get("affected_ids")
    minimum = impact_view.get("minimum_recovery")
    if (not isinstance(changed_ids, list) or not changed_ids
            or any(not isinstance(item, str) or not item for item in changed_ids)
            or changed_ids != sorted(set(changed_ids))
            or not isinstance(affected_ids, list)
            or any(not isinstance(item, str) or not item for item in affected_ids)
            or affected_ids != sorted(set(affected_ids))
            or not isinstance(minimum, dict)
            or minimum.get("separator_verified") is not True
            or isinstance(minimum.get("cut_cardinality"), bool)
            or not isinstance(minimum.get("cut_cardinality"), int)
            or minimum["cut_cardinality"] < 0
            or isinstance(minimum.get("max_flow_value"), bool)
            or not isinstance(minimum.get("max_flow_value"), int)
            or minimum.get("max_flow_value") != minimum.get("cut_cardinality")
            or isinstance(minimum.get("objective_cost"), bool)
            or not isinstance(minimum.get("objective_cost"), int)
            or minimum["objective_cost"] < 0):
        raise ValueError("impact view lacks canonical identities or a verified minimum-cut certificate")
    if not isinstance(impact_view.get("boundary"), str) or not impact_view["boundary"]:
        raise ValueError("impact view requires a lifecycle boundary")
    repair_cut = minimum.get("repair_cut")
    if (not isinstance(repair_cut, list)
            or any(not isinstance(item, str) or not item for item in repair_cut)
            or repair_cut != sorted(set(repair_cut))):
        raise ValueError("impact view repair cut must contain sorted unique target IDs")
    return {
        "impact_view_sha256": _digest(impact_view),
        "boundary": impact_view.get("boundary"),
        "changed_ids": changed_ids,
        "affected_ids": affected_ids,
        "repair_cut": repair_cut,
        "cut_cardinality": minimum["cut_cardinality"],
        "max_flow_value": minimum["max_flow_value"],
        "recovery_objective_cost": minimum["objective_cost"],
        "cost_policy_sha256": minimum.get("cost_policy_sha256"),
    }


def _scenario_binding(plan: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    matches = [row for row in plan.get("scenarios", []) if row.get("scenario_id") == scenario_id]
    if len(matches) != 1:
        raise PermissionError("recourse capsule requires one source-shock scenario")
    scenario = matches[0]
    if scenario.get("status") != "proposal_only":
        raise PermissionError("an infeasible source-shock scenario cannot produce a recourse capsule")
    return {
        "scenario_id": scenario_id,
        "removed_source_families": scenario["removed_source_families"],
        "selected_record_ids": scenario["selected_record_ids"],
        "selected_source_families": scenario["selected_source_families"],
        "scenario_probability": scenario["probability"],
        "scenario_utility_proxy": scenario["risk_adjusted_joint_utility_proxy"],
        "source_shock_plan_sha256": plan["plan_sha256"],
    }


def _action_dag() -> list[dict[str, Any]]:
    return [
        {
            "action_id": "quarantine_affected_artifacts",
            "depends_on": [],
            "effect": "invalidate_or_quarantine_the_verified_repair_cut",
            "execution_state": "requires_authoritative_recovery_executor",
        },
        {
            "action_id": "rebuild_current_governed_train_pool",
            "depends_on": ["quarantine_affected_artifacts"],
            "effect": "recheck_current_source_grants_quality_split_and_content_hashes",
            "execution_state": "requires_live_catalog_revalidation",
        },
        {
            "action_id": "validate_recourse_candidate_coverage",
            "depends_on": ["rebuild_current_governed_train_pool"],
            "effect": "replay_pool_receipt_capability_coverage_and_source_shock_constraints",
            "execution_state": "proposal_evidence_only",
        },
        {
            "action_id": "register_exact_rag5_plan",
            "depends_on": ["validate_recourse_candidate_coverage"],
            "effect": "register_the_exact_verified_batch_and_dependency_vector",
            "execution_state": "requires_rag5_plan_registration",
        },
        {
            "action_id": "recheck_rights_at_reservation_read_and_optimizer_commit",
            "depends_on": ["register_exact_rag5_plan"],
            "effect": "apply_authoritative_use_fences_at_each_mutation_boundary",
            "execution_state": "mandatory_rag5_fences",
        },
        {
            "action_id": "train_and_record_receipts",
            "depends_on": ["recheck_rights_at_reservation_read_and_optimizer_commit"],
            "effect": "emit_batch_update_checkpoint_and_recovery_receipts",
            "execution_state": "not_authorized_by_capsule",
        },
        {
            "action_id": "evaluate_target_and_protected_capabilities",
            "depends_on": ["train_and_record_receipts"],
            "effect": "measure_only_on_registered_development_or_validation_suites",
            "execution_state": "requires_post_training_evaluation",
        },
        {
            "action_id": "accept_or_rollback",
            "depends_on": ["evaluate_target_and_protected_capabilities"],
            "effect": "accept_only_if_registered_targets_and_protected_floors_pass",
            "failure_action": "rollback_to_last_verified_checkpoint_and_recompile",
            "execution_state": "requires_independent_outcome_review",
        },
    ]


def _cost_evidence(impact_view: dict[str, Any], source_shock_plan: dict[str, Any]) -> dict[str, Any]:
    minimum = impact_view["minimum_recovery"]
    return {
        "recovery_objective_cost": {
            "value": minimum["objective_cost"],
            "cost_components": minimum.get("cost_components", {}),
            "cost_policy_sha256": minimum.get("cost_policy_sha256"),
            "state": "policy_weighted_graph_objective_not_end_to_end_measured_cost",
        },
        "source_shock_gpu_forward": {
            "count": source_shock_plan["scenario_gpu_forward_count"],
            "milliseconds_across_all_registered_scenarios": source_shock_plan["scenario_gpu_forward_ms"],
            "state": "measured_gpu_inference_not_training_cost",
        },
        "training_gpu_milliseconds": {"lower": None, "upper": None, "state": "not_run"},
        "post_training_evaluation_gpu_milliseconds": {"lower": None, "upper": None, "state": "not_run"},
        "causal_outcome": "unknown_until_receipted_training_and_bound_dev_validation_evaluation",
    }


def compile_recourse_capsule(
    impact_view: dict[str, Any],
    source_shock_plan: dict[str, Any],
    *,
    scenario_id: str,
    invalidated_source_families: list[str],
    validated_pool_receipt: dict[str, Any],
    expected_scoring_binding: dict[str, Any],
    capability_coverage_receipt: dict[str, Any] | None = None,
    validated_capability_request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Join graph impact and source-shock evidence into a non-executable action capsule."""
    impact = _impact_binding(impact_view)
    if (not isinstance(invalidated_source_families, list)
            or any(not isinstance(item, str) or not item for item in invalidated_source_families)
            or invalidated_source_families != sorted(set(invalidated_source_families))):
        raise ValueError("invalidated source families must be sorted unique identities")
    if not verify_source_shock_recourse_constraints(
        source_shock_plan,
        validated_pool_receipt=validated_pool_receipt,
        expected_scoring_binding=expected_scoring_binding,
        capability_coverage_receipt=capability_coverage_receipt,
        validated_capability_request=validated_capability_request,
    ):
        raise PermissionError("source-shock plan failed independent pool/coverage constraint replay")
    scenario = _scenario_binding(source_shock_plan, scenario_id)
    if scenario["removed_source_families"] != invalidated_source_families:
        raise PermissionError("impact invalidation set differs from the selected source-shock scenario")
    if not all(math.isfinite(float(scenario[key])) for key in ("scenario_probability", "scenario_utility_proxy")):
        raise ValueError("source-shock scenario contains non-finite probability or utility")

    body = {
        "schema_version": 1,
        "capsule_type": "governed_training_recourse",
        "status": "proposal_only",
        "impact_binding": impact,
        "source_shock_binding": scenario,
        "receipt_bindings": {
            "validated_pool_receipt_sha256": _digest(validated_pool_receipt),
            "scoring_binding_sha256": _digest(expected_scoring_binding),
            "capability_coverage_receipt_sha256": (
                _digest(capability_coverage_receipt) if capability_coverage_receipt is not None else None
            ),
            "capability_request_sha256": (
                validated_capability_request.get("request_sha256")
                if validated_capability_request is not None else None
            ),
        },
        "action_dag": _action_dag(),
        "cost_evidence": _cost_evidence(impact_view, source_shock_plan),
        "preconditions": [
            "reverify_the_impact_graph_and_minimum_cut_against_current_authoritative_state",
            "confirm_the_source_family_mapping_for_the_invalidation_event",
            "revalidate_current_row_rights_and_data_quality_before_batch_use",
            "register_the_exact_batch_with_RAG5_and_recheck_all_use_fences",
        ],
        "residual_risks": [
            "source_family_to_event_mapping_is_supplied_by_the_caller",
            "controller_utility_is_not_calibrated_or_causal",
            "capability_coverage_labels_do_not_guarantee_post_training_skill_retention",
            "training_and_evaluation_costs_are_unknown_until_executed",
        ],
        "authorization_state": "must_recheck_current_governance_before_use",
        "model_mutation_allowed": False,
        "execution": "content_free_recourse_capsule_only",
    }
    return {**body, "capsule_sha256": _digest(body)}


def verify_recourse_capsule(
    capsule: dict[str, Any],
    impact_view: dict[str, Any],
    source_shock_plan: dict[str, Any],
    *,
    scenario_id: str,
    invalidated_source_families: list[str],
    validated_pool_receipt: dict[str, Any],
    expected_scoring_binding: dict[str, Any],
    capability_coverage_receipt: dict[str, Any] | None = None,
    validated_capability_request: dict[str, Any] | None = None,
) -> bool:
    """Independently replay capsule bindings, source constraints, and action-DAG structure."""
    try:
        if not isinstance(capsule, dict) or set(capsule) != {
            "schema_version", "capsule_type", "status", "impact_binding", "source_shock_binding",
            "receipt_bindings", "action_dag", "cost_evidence", "preconditions", "residual_risks",
            "authorization_state", "model_mutation_allowed", "execution", "capsule_sha256",
        }:
            return False
        claimed = capsule["capsule_sha256"]
        body = dict(capsule)
        body.pop("capsule_sha256")
        if _digest(body) != claimed:
            return False
        if (capsule["schema_version"] != 1
                or capsule["capsule_type"] != "governed_training_recourse"
                or capsule["status"] != "proposal_only"
                or capsule["authorization_state"] != "must_recheck_current_governance_before_use"
                or capsule["model_mutation_allowed"] is not False
                or capsule["execution"] != "content_free_recourse_capsule_only"):
            return False
        if not verify_source_shock_recourse_constraints(
            source_shock_plan,
            validated_pool_receipt=validated_pool_receipt,
            expected_scoring_binding=expected_scoring_binding,
            capability_coverage_receipt=capability_coverage_receipt,
            validated_capability_request=validated_capability_request,
        ):
            return False
        impact = _impact_binding(impact_view)
        scenario = _scenario_binding(source_shock_plan, scenario_id)
        if (scenario["removed_source_families"] != invalidated_source_families
                or capsule["impact_binding"] != impact
                or capsule["source_shock_binding"] != scenario):
            return False
        expected_receipts = {
            "validated_pool_receipt_sha256": _digest(validated_pool_receipt),
            "scoring_binding_sha256": _digest(expected_scoring_binding),
            "capability_coverage_receipt_sha256": (
                _digest(capability_coverage_receipt) if capability_coverage_receipt is not None else None
            ),
            "capability_request_sha256": (
                validated_capability_request.get("request_sha256")
                if validated_capability_request is not None else None
            ),
        }
        if capsule["receipt_bindings"] != expected_receipts:
            return False
        actions = capsule["action_dag"]
        if actions != _action_dag():
            return False
        known_actions: set[str] = set()
        for action in actions:
            dependencies = action.get("depends_on")
            if (not isinstance(dependencies, list)
                    or any(dependency not in known_actions for dependency in dependencies)
                    or action.get("action_id") in known_actions):
                return False
            known_actions.add(action["action_id"])
        if (capsule["cost_evidence"] != _cost_evidence(impact_view, source_shock_plan)
                or not isinstance(capsule["preconditions"], list)
                or not isinstance(capsule["residual_risks"], list)):
            return False
        return True
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
