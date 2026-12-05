"""Mission-level routing across governed evidence, experiments, training, and recovery.

This module is a deterministic reference controller. It proposes a single action from a
fixed catalog and emits a content-addressed decision record. It does not grant access,
execute training, write KGraph, or constitute a signature or authorization certificate.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

MISSION_SCHEMA_VERSION = "newera-rag7-governed-model-mission-state-v1"
CERTIFICATE_SCHEMA_VERSION = "newera-rag7-mission-action-certificate-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

ACTION_CATALOG = frozenset({
    "abstain",
    "interrupt_and_revalidate",
    "recover_from_verified_parent",
    "request_authoritative_evidence",
    "design_identifiable_experiment",
    "retrieve_authorized_data",
    "compile_governed_course",
    "execute_next_batch",
    "evaluate_checkpoint",
    "propose_capability_graph_update",
    "complete_mission",
})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _is_int(value: Any, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _valid_state(state: Any) -> tuple[bool, list[str]]:
    if not isinstance(state, dict):
        return False, ["state_must_be_object"]
    required = {
        "schema_version", "mission_id", "revision", "bindings", "objective", "governance",
        "evidence", "experiment", "retrieval", "course", "training", "evaluation", "budget", "constraints",
    }
    missing = sorted(required - state.keys())
    errors = ["missing:" + key for key in missing]
    if state.get("schema_version") != MISSION_SCHEMA_VERSION:
        errors.append("unsupported_schema_version")
    if not isinstance(state.get("mission_id"), str) or not state.get("mission_id"):
        errors.append("invalid_mission_id")
    if not _is_int(state.get("revision"), minimum=0):
        errors.append("invalid_revision")
    for key in required - {"schema_version", "mission_id", "revision"}:
        if key in state and not isinstance(state[key], dict):
            errors.append("invalid_object:" + key)
    for key in ("bindings", "objective", "governance", "evidence", "experiment", "retrieval",
                "course", "training", "evaluation", "budget", "constraints"):
        if key in state and not isinstance(state[key], dict):
            errors.append("invalid_object:" + key)
    if errors:
        return False, errors

    bindings = state["bindings"]
    for key in ("graph_version", "snapshot_id", "evaluation_event_id", "source_fingerprint"):
        if not isinstance(bindings.get(key), str) or not bindings[key]:
            errors.append("invalid_binding:" + key)
    checkpoint_sha = bindings.get("checkpoint_sha256")
    if checkpoint_sha is not None and (not isinstance(checkpoint_sha, str) or not _SHA256.fullmatch(checkpoint_sha)):
        errors.append("invalid_binding:checkpoint_sha256")
    governance = state["governance"]
    for key in ("store_generation", "observed_generation", "event_cursor", "latest_event_cursor"):
        if not _is_int(governance.get(key), minimum=0):
            errors.append("invalid_governance_counter:" + key)
    if not isinstance(governance.get("pending_event_ids"), list):
        errors.append("invalid_pending_event_ids")
    if errors:
        return False, errors
    return True, []


def _decision(state: dict[str, Any]) -> tuple[str, str, list[str], list[str]]:
    """Return action, reason, required facts, and unresolved obligations in fixed priority order."""
    constraints = state["constraints"]
    governance = state["governance"]
    course = state["course"]
    training = state["training"]
    evaluation = state["evaluation"]
    objective = state["objective"]
    evidence = state["evidence"]
    experiment = state["experiment"]
    retrieval = state["retrieval"]

    if constraints.get("final_or_test_accessed") is True:
        return "abstain", "sealed_split_was_accessed", [], ["discard_mission_state_and_audit_access"]
    if constraints.get("split") != "train":
        return "abstain", "mission_is_not_train_only", [], ["rebuild_train_only_mission"]
    if constraints.get("route_authorization") != "verified_granted":
        return "request_authoritative_evidence", "route_authorization_not_machine_verified", [], [
            "authoritative_route_use_grant",
        ]

    event_changed = (
        governance["observed_generation"] != governance["store_generation"]
        or governance["latest_event_cursor"] != governance["event_cursor"]
        or bool(governance["pending_event_ids"])
    )
    if event_changed or course.get("status") == "stale":
        return "interrupt_and_revalidate", "governance_state_invalidates_planned_actions", [
            "authoritative_event_cursor", "current_store_generation", "affected_object_closure",
        ], ["recompile_or_abstain_before_next_batch"]

    if training.get("commit_state") == "uncertain":
        if training.get("verified_parent_checkpoint") is True:
            return "recover_from_verified_parent", "uncertain_commit_requires_ledger_bound_recovery", [
                "current_parent_checkpoint_object", "receipt_prefix", "recovery_plan_binding",
            ], []
        return "abstain", "uncertain_commit_has_no_verified_parent", [], [
            "reconcile_checkpoint_and_receipt_state", "do_not_replay_or_train",
        ]

    outcomes_current = evaluation.get("status") == "current"
    outcome_bound = (
        evaluation.get("independence_status") == "independently_verified"
        and isinstance(state["bindings"].get("checkpoint_sha256"), str)
        and _SHA256.fullmatch(state["bindings"]["checkpoint_sha256"]) is not None
        and evaluation.get("checkpoint_sha256") == state["bindings"]["checkpoint_sha256"]
    )
    if outcomes_current and objective.get("target_met") is True \
            and objective.get("protected_floors_met") is True:
        if not outcome_bound:
            return "request_authoritative_evidence", "outcomes_are_not_independently_bound_to_checkpoint", [], [
                "independent_checkpoint_bound_evaluation",
            ]
        if objective.get("graph_proposal_eligible") is True:
            if not isinstance(objective.get("graph_proposal_evidence_sha256"), str) or not _SHA256.fullmatch(
                objective["graph_proposal_evidence_sha256"],
            ):
                return "request_authoritative_evidence", "graph_proposal_lacks_independent_evidence_binding", [], [
                    "independent_graph_edge_evidence_digest",
                ]
            return "propose_capability_graph_update", "confirmatory_objective_met_proposal_only", [
                "independent_effect_verification", "protected_capability_bounds", "versioned_graph_parent",
            ], ["proposal_requires_separate_graph_review"]
        return "complete_mission", "target_and_protected_bounds_met", [
            "current_checkpoint_evaluation", "protected_capability_bounds",
        ], []

    if training.get("gate_decision") in {"stop", "request_evidence"}:
        return "request_authoritative_evidence", "outcome_gate_did_not_authorize_continuation", [
            "checkpoint_bound_gate_result", "gate_obligations",
        ], ["do_not_consume_next_batch"]

    if training.get("commit_state") == "committed" and evaluation.get("status") in {"missing", "stale"}:
        if not _SHA256.fullmatch(str(state["bindings"].get("checkpoint_sha256", ""))):
            return "abstain", "committed_checkpoint_identity_is_missing", [], ["resolve_checkpoint_identity"]
        return "evaluate_checkpoint", "committed_checkpoint_needs_bound_outcome_measurement", [
            "checkpoint_saved_receipt", "independent_development_suite", "evaluation_event_binding",
        ], []

    if evidence.get("status") != "verified":
        return "request_authoritative_evidence", "required_source_or_objective_evidence_is_unresolved", [], [
            "resolve_evidence_obligations_without_inference",
        ]

    if experiment.get("status") in {"needed", "underpowered", "unidentified"}:
        if experiment.get("power_status") != "adequate" or experiment.get("identifiability") != "identified":
            return "request_authoritative_evidence", "experiment_is_unidentified_or_underpowered", [], [
                "missing_outcome_variance_or_assignment_evidence", "do_not_start_confirmatory_training",
            ]
        return "design_identifiable_experiment", "evidence_supports_preregistered_design", [
            "estimand", "assignment_probabilities", "source_and_model_family_holdouts", "gpu_budget",
        ], []

    if retrieval.get("status") != "complete":
        return "retrieve_authorized_data", "authorized_candidate_pool_has_not_been_reconciled", [
            "verified_route_use_grant", "train_split", "current_snapshot",
        ], []
    candidate_count = retrieval.get("authorized_candidate_count")
    if not _is_int(candidate_count, minimum=0):
        return "abstain", "candidate_count_is_not_a_verified_integer", [], ["rebuild_retrieval_report"]
    if candidate_count == 0:
        return "request_authoritative_evidence", "no_current_authorized_candidate_is_available", [], [
            "request_eligible_training_source",
        ]
    pool_digest = retrieval.get("pool_sha256")
    if not isinstance(pool_digest, str) or not _SHA256.fullmatch(pool_digest):
        return "abstain", "authorized_pool_digest_is_missing_or_invalid", [], ["rebuild_retrieval_report"]

    if course.get("status") in {None, "none"}:
        if not _is_int(state["budget"].get("gpu_seconds_remaining"), minimum=0):
            return "abstain", "gpu_budget_is_not_a_verified_integer", [], ["reconcile_registered_budget"]
        if state["budget"]["gpu_seconds_remaining"] == 0:
            return "request_authoritative_evidence", "no_gpu_budget_remains", [], ["request_compute_budget"]
        return "compile_governed_course", "authorized_pool_is_ready_for_constrained_course_compilation", [
            "target_and_protected_objectives", "current_snapshot", "verified_pool_digest", "gpu_budget",
        ], []
    if course.get("status") == "current":
        if course.get("store_generation") != governance["store_generation"]:
            return "interrupt_and_revalidate", "course_generation_does_not_match_authority", [
                "current_store_generation", "plan_dependency_vector",
            ], ["recompile_or_abstain_before_next_batch"]
        if training.get("gate_decision") != "continue":
            return "request_authoritative_evidence", "no_bound_gate_decision_authorizes_next_batch", [], [
                "checkpoint_bound_continue_decision", "do_not_consume_next_batch",
            ]
        batch_id = course.get("next_batch_id")
        if not isinstance(batch_id, str) or not batch_id:
            return "abstain", "current_course_has_no_exact_next_batch", [], ["repair_course_contract"]
        if state["budget"].get("gpu_seconds_remaining", 0) <= 0:
            return "request_authoritative_evidence", "no_gpu_budget_remains", [], ["request_compute_budget"]
        return "execute_next_batch", "all_mission_and_live_governance_preconditions_are_current", [
            "live_authorizer", "fresh_rag5_reservation", "governed_loader_source_hash", "optimizer_fence",
            "checkpoint_saved_receipt",
        ], []

    if training.get("checkpoint_status") == "saved" and evaluation.get("status") in {"missing", "stale"}:
        return "evaluate_checkpoint", "saved_checkpoint_has_not_been_evaluated", [
            "checkpoint_saved_receipt", "independent_development_suite", "evaluation_event_binding",
        ], []
    return "abstain", "no_registered_transition_matches_the_current_state", [], [
        "add_a_versioned_action_contract_or_request_evidence",
    ]


def compile_mission_action(state: dict[str, Any]) -> dict[str, Any]:
    """Compile one safe next action; invalid or underspecified state fails closed."""
    valid, errors = _valid_state(state)
    if valid:
        action, reason, required_facts, unresolved = _decision(state)
    else:
        action, reason, required_facts, unresolved = (
            "abstain", "mission_state_contract_invalid", [], errors,
        )
    if action not in ACTION_CATALOG:
        raise RuntimeError("mission controller emitted an action outside the fixed catalog")
    body = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "mission_id": state.get("mission_id") if isinstance(state, dict) else None,
        "state_revision": state.get("revision") if isinstance(state, dict) else None,
        "state_sha256": _sha256(state),
        "action": action,
        "reason": reason,
        "required_facts": required_facts,
        "unresolved_obligations": unresolved,
        "action_catalog_sha256": _sha256(sorted(ACTION_CATALOG)),
        "authorization_effect": "none",
        "side_effects_executed": False,
        "signature": None,
    }
    return {**body, "certificate_sha256": _sha256(body)}


def verify_action_certificate(state: dict[str, Any], certificate: dict[str, Any]) -> bool:
    """Check certificate integrity and state binding; this does not attest the facts."""
    if not isinstance(certificate, dict):
        return False
    supplied = certificate.get("certificate_sha256")
    body = {key: value for key, value in certificate.items() if key != "certificate_sha256"}
    if not isinstance(supplied, str) or not _SHA256.fullmatch(supplied):
        return False
    return (
        supplied == _sha256(body)
        and certificate.get("schema_version") == CERTIFICATE_SCHEMA_VERSION
        and certificate.get("state_sha256") == _sha256(state)
        and certificate.get("action") in ACTION_CATALOG
        and certificate.get("authorization_effect") == "none"
        and certificate.get("side_effects_executed") is False
    )
