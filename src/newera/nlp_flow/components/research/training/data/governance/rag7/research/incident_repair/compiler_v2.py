"""Receipt-bound incident proposal compiler with explicit no-regression routing."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping

from ...core.training_demand.capability_request import verify_capability_request
from .compiler import _CASE_FIELDS, _recovery_summary, classify_evidence


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def compile_incident_response_v2(
    case: Mapping[str, Any], capability_request: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile an evaluation-bound, proposal-only response for synthetic or open dev evidence."""
    if set(case) != _CASE_FIELDS:
        raise ValueError("incident case does not match the frozen schema")
    if not isinstance(case["incident_id"], str) or not case["incident_id"]:
        raise ValueError("incident ID must be nonempty")
    evaluation = case["evaluation"]
    if (
        evaluation.get("split") not in {"development", "validation", "synthetic_dev"}
        or evaluation.get("status") not in {"reproduced_regression", "no_reproduced_regression"}
        or not _valid_sha(evaluation.get("suite_sha256"))
        or not _valid_sha(evaluation.get("checkpoint_sha256"))
    ):
        raise PermissionError("incident requires a thresholded outcome bound to an open evaluation split")
    if (
        not isinstance(capability_request, Mapping)
        or not verify_capability_request(dict(capability_request))
        or capability_request.get("request_mode") != "repair"
        or capability_request.get("model_mutation_allowed") is not False
        or capability_request.get("execution") != "recommendation_only"
    ):
        raise PermissionError("incident response requires an integrity-valid analysis-only repair request")
    request_evaluation = capability_request.get("evaluation_binding", {})
    if (
        request_evaluation.get("evaluation_id") != evaluation.get("evaluation_id")
        or request_evaluation.get("evaluation_split") != evaluation.get("split")
        or request_evaluation.get("suite_sha256") != evaluation.get("suite_sha256")
        or request_evaluation.get("checkpoint_sha256") != evaluation.get("checkpoint_sha256")
    ):
        raise ValueError("repair request and incident must bind the same evaluation, suite, split, and checkpoint")

    evidence_grade = classify_evidence(case)
    recovery = _recovery_summary(case)
    if evaluation["status"] == "no_reproduced_regression":
        action = "continue_monitoring_without_repair"
        execution_state = "monitor_only"
        reason = "the registered outcome threshold was not exceeded; lineage alone is not an incident"
    elif evidence_grade == "intervention_confirmed":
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
        "schema_version": "newera-rag7-incident-repair-proposal-v2",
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
