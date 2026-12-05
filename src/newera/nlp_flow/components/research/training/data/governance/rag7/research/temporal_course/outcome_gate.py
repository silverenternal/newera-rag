"""Fail-closed continuation gate for outcome-checked training courses.

This prototype consumes frozen development metrics after an already committed
batch. It can propose whether the next batch may be attempted; it cannot roll
back an optimizer update, authorize data, retrieve payloads, or mutate a model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def compile_course_continuation_gate(
    *,
    course_id: str,
    committed_step: int,
    bindings: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Any]],
    target_floors: Mapping[str, float],
    protected_floors: Mapping[str, float],
    minimum_examples_per_group: int,
) -> dict[str, Any]:
    """Return a content-bound continue/stop/evidence response for the next batch."""
    if (not isinstance(course_id, str) or not course_id
            or not isinstance(committed_step, int) or isinstance(committed_step, bool) or committed_step < 1
            or not isinstance(metrics, Mapping) or not isinstance(target_floors, Mapping)
            or not isinstance(protected_floors, Mapping)
            or not isinstance(bindings, Mapping)
            or not isinstance(minimum_examples_per_group, int)
            or isinstance(minimum_examples_per_group, bool) or minimum_examples_per_group < 1):
        raise ValueError("continuation gate identity, metrics, floors and sample minimum are required")
    required_bindings = {
        "run_id", "plan_id", "batch_id", "checkpoint_sha256", "checkpoint_saved_receipt_id",
        "checkpoint_saved_receipt_sha256", "snapshot_generation", "last_event_rowid",
        "governance_snapshot_sha256", "validation_suite_sha256", "baseline_model_sha256",
        "baseline_metrics_sha256",
    }
    digest_fields = {"checkpoint_sha256", "checkpoint_saved_receipt_sha256",
                     "governance_snapshot_sha256", "validation_suite_sha256",
                     "baseline_model_sha256", "baseline_metrics_sha256"}
    if (set(bindings) != required_bindings
            or any(not isinstance(bindings[name], str) or not bindings[name]
                   for name in {"run_id", "plan_id", "batch_id", "checkpoint_saved_receipt_id"})
            or any(not isinstance(bindings[name], str)
                   or re.fullmatch(r"[0-9a-f]{64}", bindings[name]) is None for name in digest_fields)
            or any(not isinstance(bindings[name], int) or isinstance(bindings[name], bool)
                   or bindings[name] < 0 for name in {"snapshot_generation", "last_event_rowid"})):
        raise ValueError("continuation gate requires exact run, RAG5 receipt, checkpoint, snapshot and suite bindings")
    floors = {**dict(target_floors), **dict(protected_floors)}
    if (not floors or set(target_floors).intersection(protected_floors)
            or any(not isinstance(group, str) or not group for group in floors)
            or any(not isinstance(floor, (int, float)) or isinstance(floor, bool)
                   or not math.isfinite(floor) or not 0 <= floor <= 1 for floor in floors.values())):
        raise ValueError("target and protected floors must be disjoint finite accuracy bounds")

    missing = sorted(set(floors) - set(metrics))
    insufficient = []
    violations = []
    observations = {}
    for group in sorted(set(floors) & set(metrics)):
        row = metrics[group]
        if not isinstance(row, Mapping):
            raise ValueError("group metrics must be mappings")
        correct, total, accuracy = row.get("correct"), row.get("total"), row.get("accuracy")
        if (not isinstance(correct, int) or isinstance(correct, bool)
                or not isinstance(total, int) or isinstance(total, bool)
                or total < 1 or not 0 <= correct <= total
                or not isinstance(accuracy, (int, float)) or isinstance(accuracy, bool)
                or not math.isfinite(accuracy) or abs(accuracy - correct / total) > 1e-7):
            raise ValueError("group metrics must contain consistent correct, total and accuracy")
        observations[group] = {"correct": correct, "total": total, "accuracy": float(accuracy),
                               "floor": float(floors[group])}
        if total < minimum_examples_per_group:
            insufficient.append(group)
        elif accuracy < floors[group]:
            violations.append(group)

    if missing or insufficient:
        status, action, reason = "request_evidence", "collect_more_validation_evidence", "insufficient_group_evidence"
    elif violations:
        status, action, reason = "blocked", "stop_before_next_batch", "capability_floor_not_met"
    else:
        status, action, reason = "continue", "execute_next_batch_under_fresh_rag5_fence", "point_floors_met"
    body = {
        "schema_version": "newera-rag7-course-continuation-response-v1",
        "course_id": course_id,
        "committed_step": committed_step,
        "bindings": dict(bindings),
        "status": status,
        "action": action,
        "reason": reason,
        "observations": observations,
        "missing_groups": missing,
        "insufficient_groups": insufficient,
        "violating_groups": violations,
        "minimum_examples_per_group": minimum_examples_per_group,
        "authorization_revalidated": False,
        "retrieval_performed": False,
        "training_performed": False,
        "rollback_performed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}
