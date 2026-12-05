"""Compile evidence-bounded responses to synthetic training incidents.

Lineage and attribution nominate where to investigate. Only an independently
replayed controlled intervention can enable a destructive repair proposal.
This module produces proposals and never changes authorization or model state.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping

from ...core.training_demand.capability_request import verify_capability_request
from ...recovery.impact import DependencyGraph
from ...recovery.recovery_cut import minimum_recovery_cut


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CASE_FIELDS = {
    "incident_id", "evaluation", "lineage", "attribution", "intervention", "graph",
    "changed_source_ids", "preceding_checkpoints",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def classify_evidence(case: Mapping[str, Any]) -> str:
    """Return the strongest supported evidence grade without inferring causality from reachability."""
    lineage = case["lineage"]
    attribution = case["attribution"]
    intervention = case["intervention"]
    lineage_supported = (
        lineage.get("status") == "receipt_verified"
        and bool(lineage.get("source_family"))
        and _valid_sha(lineage.get("receipt_bundle_sha256"))
        and bool(lineage.get("consumed_record_ids"))
    )
    if not lineage_supported:
        return "non_identifiable"

    intervention_confirmed = (
        intervention.get("status") == "independent_replay_passed"
        and intervention.get("randomized") is True
        and intervention.get("paired_control") is True
        and intervention.get("source_excluded_branch") is True
        and intervention.get("independent_replay") is True
        and intervention.get("source_family") == lineage.get("source_family")
        and _valid_sha(intervention.get("control_checkpoint_sha256"))
        and _valid_sha(intervention.get("intervention_checkpoint_sha256"))
        and _valid_sha(intervention.get("receipt_bundle_sha256"))
    )
    if intervention_confirmed:
        return "intervention_confirmed"

    candidate = attribution.get("candidate_source_family")
    score = attribution.get("influence_score")
    comparator = attribution.get("next_best_score")
    if (
        attribution.get("status") == "ranked_candidate"
        and candidate == lineage.get("source_family")
        and isinstance(score, (int, float)) and not isinstance(score, bool)
        and isinstance(comparator, (int, float)) and not isinstance(comparator, bool)
        and 0.0 <= float(score) <= 1.0
        and 0.0 <= float(comparator) <= 1.0
        and float(score) > float(comparator)
    ):
        return "attribution_supported"
    return "lineage_supported"


def _recovery_summary(case: Mapping[str, Any]) -> dict[str, Any] | None:
    if not case["lineage"].get("consumed_record_ids"):
        return None
    graph_data = case["graph"]
    graph = DependencyGraph(
        tuple(tuple(edge) for edge in graph_data["edges"]),
        tuple(tuple(row) for row in graph_data["node_kinds"]),
    )
    cut = minimum_recovery_cut(
        graph,
        case["changed_source_ids"],
        boundary="checkpoint_saved",
        preceding_checkpoints=case["preceding_checkpoints"],
    )
    return cut.to_dict()


def compile_incident_response(
    case: Mapping[str, Any], capability_request: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile a proposal-only decision with an explicit evidence threshold."""
    if set(case) != _CASE_FIELDS:
        raise ValueError("incident case does not match the frozen schema")
    if not isinstance(case["incident_id"], str) or not case["incident_id"]:
        raise ValueError("incident ID must be nonempty")
    evaluation = case["evaluation"]
    if (
        evaluation.get("split") not in {"development", "validation"}
        or evaluation.get("status") != "reproduced_regression"
        or not _valid_sha(evaluation.get("suite_sha256"))
        or not _valid_sha(evaluation.get("checkpoint_sha256"))
    ):
        raise PermissionError("incident requires a reproduced regression bound to an open evaluation split")
    if (
        not isinstance(capability_request, Mapping)
        or not verify_capability_request(dict(capability_request))
        or capability_request.get("request_mode") != "repair"
        or capability_request.get("model_mutation_allowed") is not False
        or capability_request.get("execution") != "recommendation_only"
    ):
        raise PermissionError("incident response requires an integrity-valid analysis-only repair request")
    evidence_grade = classify_evidence(case)
    recovery = _recovery_summary(case)
    if evidence_grade == "intervention_confirmed":
        action = "propose_receipt_bounded_source_exclusion_and_checkpoint_repair"
        execution_state = "proposal_only"
        reason = "controlled source-exclusion replay and independent receipt replay agree"
    elif evidence_grade in {"attribution_supported", "lineage_supported"}:
        action = "propose_internal_randomized_source_probe"
        execution_state = "probe_required_before_destructive_action"
        reason = "lineage or influence ranking nominates a probe but does not establish causal effect"
    else:
        action = "abstain_and_request_evaluation_coverage"
        execution_state = "abstained"
        reason = "no receipt-backed source lineage supports an identifiable intervention"

    body = {
        "schema_version": "newera-rag7-incident-repair-proposal-v1",
        "plan_type": "training_incident_response_proposal",
        "incident_id": case["incident_id"],
        "incident_sha256": _digest(case),
        "capability_request_sha256": capability_request["request_sha256"],
        "evaluation_binding": dict(evaluation),
        "evidence_grade": evidence_grade,
        "response_action": action,
        "execution_state": execution_state,
        "reason": reason,
        "recovery_cut": recovery,
        "hard_constraints": {
            "authorization_rechecked_at_execution": True,
            "train_split_only": True,
            "final_or_test_accessed": False,
            "protected_capability_floor_required": True,
            "rag5_assignment_and_gpu_fence_required": True,
            "independent_replay_required": True,
        },
        "execution": {
            "source_payload_read": False,
            "authorization_granted": False,
            "quarantine_applied": False,
            "training_performed": False,
            "checkpoint_changed": False,
            "evaluation_split": evaluation["split"],
        },
    }
    return {**body, "plan_sha256": _digest(body)}
