"""Run-bound adapter for the paired finite-horizon continuation gate."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from .outcome_gate_v2 import compile_course_continuation_gate_v2


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def compile_course_continuation_gate_v3(
    *,
    arm_id: str,
    look_index: int,
    planned_looks: int,
    bindings: Mapping[str, Any],
    baseline_correctness: Mapping[str, list[bool]],
    updated_correctness: Mapping[str, list[bool]],
    target_floors: Mapping[str, float],
    protected_floors: Mapping[str, float],
    protected_noninferiority_margins: Mapping[str, float],
    familywise_alpha: float,
    number_of_arms: int,
    minimum_examples_per_group: int,
) -> dict[str, Any]:
    """Compile a receipt/state-bound decision for an actively running course.

    The v2 statistical core remains frozen. This adapter replaces its
    post-hoc-upstream bindings with the current run protocol and logical RAG5
    state digest, then rehashes the complete v3 response.
    """
    required = {
        "run_id", "plan_id", "batch_id", "checkpoint_sha256", "checkpoint_saved_receipt_id",
        "checkpoint_saved_receipt_sha256", "governance_snapshot_sha256", "validation_suite_sha256",
        "protocol_sha256", "rag5_state_sha256", "baseline_model_sha256", "updated_model_sha256",
        "evaluation_cohort_id", "evaluation_cohort_sha256",
    }
    digest_fields = required - {
        "run_id", "plan_id", "batch_id", "checkpoint_saved_receipt_id", "evaluation_cohort_id",
    }
    if (not isinstance(bindings, Mapping) or set(bindings) != required
            or any(not isinstance(bindings[key], str) or not bindings[key]
                   for key in required - digest_fields)
            or any(not isinstance(bindings[key], str) or re.fullmatch(r"[0-9a-f]{64}", bindings[key]) is None
                   for key in digest_fields)):
        raise ValueError("v3 gate requires exact run, receipt, checkpoint, protocol and RAG5-state bindings")
    evidence_digest = _digest({
        "baseline_correctness": dict(baseline_correctness),
        "updated_correctness": dict(updated_correctness),
        "evaluation_cohort_id": bindings["evaluation_cohort_id"],
    })
    if evidence_digest != bindings["evaluation_cohort_sha256"]:
        raise PermissionError("v3 paired outcome digest differs from its receipt-bound evaluation")

    core_bindings = {
        "run_id": bindings["run_id"],
        "plan_id": bindings["plan_id"],
        "batch_id": bindings["batch_id"],
        "checkpoint_sha256": bindings["checkpoint_sha256"],
        "checkpoint_saved_receipt_id": bindings["checkpoint_saved_receipt_id"],
        "checkpoint_saved_receipt_sha256": bindings["checkpoint_saved_receipt_sha256"],
        "governance_snapshot_sha256": bindings["governance_snapshot_sha256"],
        "validation_suite_sha256": bindings["validation_suite_sha256"],
        "upstream_report_sha256": bindings["protocol_sha256"],
        "upstream_database_sha256": bindings["rag5_state_sha256"],
        "baseline_model_sha256": bindings["baseline_model_sha256"],
        "updated_model_sha256": bindings["updated_model_sha256"],
        "evaluation_cohort_id": bindings["evaluation_cohort_id"],
        "evaluation_cohort_sha256": bindings["evaluation_cohort_sha256"],
    }
    decision = compile_course_continuation_gate_v2(
        arm_id=arm_id,
        look_index=look_index,
        planned_looks=planned_looks,
        bindings=core_bindings,
        baseline_correctness=baseline_correctness,
        updated_correctness=updated_correctness,
        target_floors=target_floors,
        protected_floors=protected_floors,
        protected_noninferiority_margins=protected_noninferiority_margins,
        familywise_alpha=familywise_alpha,
        number_of_arms=number_of_arms,
        minimum_examples_per_group=minimum_examples_per_group,
    )
    body = {key: value for key, value in decision.items() if key != "response_sha256"}
    body["schema_version"] = "newera-rag7-course-continuation-response-v3"
    body["bindings"] = dict(bindings)
    return {**body, "response_sha256": _digest(body)}
