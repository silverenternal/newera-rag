"""Finite-horizon, paired-outcome continuation gate for governed courses.

The gate uses fresh, pre-registered development cohorts at each planned look.
It allocates one familywise error budget over every one-sided bound in the
arm/look/group grid, then applies Maurer-Pontil empirical-Bernstein bounds to
bounded paired correctness differences. It is proposal-only: it cannot undo a
committed optimizer step or authorize a batch.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def empirical_bernstein_interval(
    values: Sequence[float], *, lower: float, upper: float, alpha: float,
) -> dict[str, float | int]:
    """Return a one-sided-union empirical-Bernstein interval for a bounded mean.

    Each tail has error probability at most ``alpha`` under independent,
    identically distributed observations in [lower, upper]. The caller must
    allocate alpha across all arms, groups, and pre-registered looks.
    """
    if (not isinstance(values, Sequence) or isinstance(values, (str, bytes))
            or len(values) < 2 or not isinstance(lower, (int, float))
            or isinstance(lower, bool) or not isinstance(upper, (int, float))
            or isinstance(upper, bool) or not math.isfinite(lower) or not math.isfinite(upper)
            or lower >= upper or not isinstance(alpha, (int, float)) or isinstance(alpha, bool)
            or not math.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("bounded empirical-Bernstein inputs are invalid")
    samples = []
    for value in values:
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < lower or value > upper):
            raise ValueError("every observation must be finite and inside the registered range")
        samples.append(float(value))
    count = len(samples)
    mean = math.fsum(samples) / count
    variance = math.fsum((value - mean) ** 2 for value in samples) / (count - 1)
    log_term = math.log(2.0 / alpha)
    radius = math.sqrt(2.0 * variance * log_term / count)
    radius += 7.0 * (upper - lower) * log_term / (3.0 * (count - 1))
    return {
        "count": count,
        "mean": mean,
        "sample_variance": variance,
        "radius": radius,
        "lower_bound": max(float(lower), mean - radius),
        "upper_bound": min(float(upper), mean + radius),
        "alpha_per_tail": float(alpha),
    }


def _correctness(values: Any, *, minimum_count: int) -> list[float]:
    if (not isinstance(values, list) or len(values) < minimum_count
            or any(not isinstance(value, bool) for value in values)):
        raise ValueError("paired correctness rows must be exact boolean vectors of the registered size")
    return [float(value) for value in values]


def compile_course_continuation_gate_v2(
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
    """Compile a statistically bounded, receipt-bound continuation proposal."""
    if (not isinstance(arm_id, str) or not arm_id
            or not isinstance(look_index, int) or isinstance(look_index, bool)
            or not isinstance(planned_looks, int) or isinstance(planned_looks, bool)
            or not 1 <= look_index <= planned_looks
            or not isinstance(number_of_arms, int) or isinstance(number_of_arms, bool) or number_of_arms < 1
            or not isinstance(minimum_examples_per_group, int) or isinstance(minimum_examples_per_group, bool)
            or minimum_examples_per_group < 2
            or not isinstance(familywise_alpha, (int, float)) or isinstance(familywise_alpha, bool)
            or not math.isfinite(familywise_alpha) or not 0 < familywise_alpha < 1):
        raise ValueError("course gate identity, horizon, sample size, alpha, or arm count is invalid")
    if (not isinstance(target_floors, Mapping) or not isinstance(protected_floors, Mapping)
            or not isinstance(protected_noninferiority_margins, Mapping)
            or not isinstance(baseline_correctness, Mapping) or not isinstance(updated_correctness, Mapping)
            or not isinstance(bindings, Mapping)):
        raise ValueError("course gate groups and bindings must be mappings")
    target_ids, protected_ids = set(target_floors), set(protected_floors)
    if (not target_ids or not protected_ids or target_ids.intersection(protected_ids)
            or protected_ids != set(protected_noninferiority_margins)
            or set(baseline_correctness) != target_ids | protected_ids
            or set(updated_correctness) != target_ids | protected_ids):
        raise ValueError("target/protected groups, margins, and outcome vectors must match exactly")
    all_floors = {**dict(target_floors), **dict(protected_floors)}
    if any(not isinstance(key, str) or not key for key in all_floors):
        raise ValueError("capability group IDs must be non-empty strings")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool)
           or not math.isfinite(value) or not 0 <= value <= 1 for value in all_floors.values()):
        raise ValueError("absolute capability floors must be finite values in [0, 1]")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool)
           or not math.isfinite(value) or not 0 <= value <= 1
           for value in protected_noninferiority_margins.values()):
        raise ValueError("protected non-inferiority margins must be finite values in [0, 1]")

    required_bindings = {
        "run_id", "plan_id", "batch_id", "checkpoint_sha256", "checkpoint_saved_receipt_id",
        "checkpoint_saved_receipt_sha256", "governance_snapshot_sha256", "validation_suite_sha256",
        "upstream_report_sha256", "upstream_database_sha256", "baseline_model_sha256",
        "updated_model_sha256", "evaluation_cohort_id", "evaluation_cohort_sha256",
    }
    digest_fields = required_bindings - {
        "run_id", "plan_id", "batch_id", "checkpoint_saved_receipt_id", "evaluation_cohort_id",
    }
    if (set(bindings) != required_bindings
            or any(not isinstance(bindings[key], str) or not bindings[key]
                   for key in required_bindings - digest_fields)
            or any(not isinstance(bindings[key], str) or re.fullmatch(r"[0-9a-f]{64}", bindings[key]) is None
                   for key in digest_fields)):
        raise ValueError("gate requires exact receipt, checkpoint, snapshot, suite and model bindings")

    # One-sided tails cover target LCBs, protected baseline/post LCBs, and both
    # tails of each paired non-inferiority contrast for every arm and look.
    tail_count = number_of_arms * planned_looks * (len(target_ids) + 4 * len(protected_ids))
    alpha_per_tail = familywise_alpha / tail_count
    expected_evidence_digest = digest({
        "baseline_correctness": dict(baseline_correctness),
        "updated_correctness": dict(updated_correctness),
        "evaluation_cohort_id": bindings["evaluation_cohort_id"],
    })
    if bindings["evaluation_cohort_sha256"] != expected_evidence_digest:
        raise PermissionError("paired outcome evidence digest differs from the gate binding")

    observations: dict[str, Any] = {}
    insufficient: list[str] = []
    for group_id in sorted(target_ids | protected_ids):
        baseline = _correctness(baseline_correctness[group_id], minimum_count=minimum_examples_per_group)
        updated = _correctness(updated_correctness[group_id], minimum_count=minimum_examples_per_group)
        if len(baseline) != len(updated):
            raise ValueError("baseline and updated correctness must be paired item-for-item")
        row: dict[str, Any] = {
            "baseline_accuracy": math.fsum(baseline) / len(baseline),
            "updated_accuracy": math.fsum(updated) / len(updated),
            "count": len(baseline),
        }
        if group_id in target_ids:
            row["updated_accuracy_bound"] = empirical_bernstein_interval(
                updated, lower=0.0, upper=1.0, alpha=alpha_per_tail,
            )
            row["target_floor"] = float(target_floors[group_id])
        else:
            delta = [after - before for before, after in zip(baseline, updated, strict=True)]
            row["baseline_accuracy_bound"] = empirical_bernstein_interval(
                baseline, lower=0.0, upper=1.0, alpha=alpha_per_tail,
            )
            row["updated_accuracy_bound"] = empirical_bernstein_interval(
                updated, lower=0.0, upper=1.0, alpha=alpha_per_tail,
            )
            row["paired_delta_bound"] = empirical_bernstein_interval(
                delta, lower=-1.0, upper=1.0, alpha=alpha_per_tail,
            )
            row["protected_floor"] = float(protected_floors[group_id])
            row["noninferiority_margin"] = float(protected_noninferiority_margins[group_id])
        observations[group_id] = row

    if any(item["count"] < minimum_examples_per_group for item in observations.values()):
        insufficient = sorted(group for group, item in observations.items()
                              if item["count"] < minimum_examples_per_group)

    definite_protection_failures = []
    uncertain_protection = []
    regressions = []
    uncertain_noninferiority = []
    for group_id in sorted(protected_ids):
        row = observations[group_id]
        floor = float(protected_floors[group_id])
        margin = float(protected_noninferiority_margins[group_id])
        base_bound, post_bound, delta_bound = (
            row["baseline_accuracy_bound"], row["updated_accuracy_bound"], row["paired_delta_bound"],
        )
        if base_bound["upper_bound"] < floor:
            definite_protection_failures.append(f"{group_id}:baseline_floor")
        elif base_bound["lower_bound"] < floor:
            uncertain_protection.append(f"{group_id}:baseline_floor")
        if post_bound["upper_bound"] < floor:
            definite_protection_failures.append(f"{group_id}:updated_floor")
        elif post_bound["lower_bound"] < floor:
            uncertain_protection.append(f"{group_id}:updated_floor")
        if delta_bound["upper_bound"] < -margin:
            regressions.append(group_id)
        elif delta_bound["lower_bound"] < -margin:
            uncertain_noninferiority.append(group_id)

    target_unmet = [group_id for group_id in sorted(target_ids)
                    if observations[group_id]["updated_accuracy_bound"]["lower_bound"]
                    < float(target_floors[group_id])]
    if insufficient:
        status, action, reason = "request_evidence", "collect_more_validation_evidence", "insufficient_group_evidence"
    elif definite_protection_failures or regressions:
        status, action, reason = "blocked", "stop_before_next_batch", "protected_floor_or_noninferiority_failed"
    elif uncertain_protection or uncertain_noninferiority:
        status, action, reason = "request_evidence", "collect_more_validation_evidence", "protected_noninferiority_uncertain"
    elif target_unmet and look_index == planned_looks:
        status, action, reason = "request_evidence", "quarantine_and_recompile", "final_target_floor_not_certified"
    elif look_index < planned_looks:
        status, action, reason = "continue", "execute_next_batch_under_fresh_rag5_fence", (
            "protected_outcomes_certified_target_course_incomplete" if target_unmet else "bounds_clear_for_next_look"
        )
    else:
        status, action, reason = "continue", "course_objective_met", "target_and_protected_bounds_clear"

    body = {
        "schema_version": "newera-rag7-course-continuation-response-v2",
        "arm_id": arm_id,
        "look_index": look_index,
        "planned_looks": planned_looks,
        "bindings": dict(bindings),
        "status": status,
        "action": action,
        "reason": reason,
        "familywise_alpha": float(familywise_alpha),
        "number_of_arms": number_of_arms,
        "simultaneous_one_sided_tail_count": tail_count,
        "alpha_per_tail": alpha_per_tail,
        "minimum_examples_per_group": minimum_examples_per_group,
        "observations": observations,
        "target_unmet_groups": target_unmet,
        "protected_floor_failures": definite_protection_failures,
        "uncertain_protected_bounds": uncertain_protection,
        "noninferiority_regressions": regressions,
        "uncertain_noninferiority_groups": uncertain_noninferiority,
        "insufficient_groups": insufficient,
        "authorization_revalidated": False,
        "retrieval_performed": False,
        "training_performed": False,
        "rollback_performed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": digest(body)}
