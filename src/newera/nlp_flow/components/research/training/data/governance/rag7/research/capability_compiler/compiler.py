"""Compile an open capability failure into a content-free task-generation plan."""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Mapping


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _task(task_id: str, skill_id: str, relation: str, delta: float, *, split: str, origin: str,
          anchor: float) -> dict[str, Any]:
    target = int(delta >= 0.0) if relation == "greater_than_or_equal" else int(delta > 0.0)
    threshold = round(float(anchor), 6)
    value = round(threshold + float(delta), 6)
    prompt = (
        f"For relation {relation}, determine whether x meets threshold t; "
        f"x={value:.6f}, t={threshold:.6f}. Return 1 for true and 0 for false."
    )
    body = {
        "task_id": task_id,
        "task_family": "python_comparison_semantics_v1",
        "skill_id": skill_id,
        "relation": relation,
        "delta": round(float(delta), 8),
        "x": value,
        "threshold": threshold,
        "prompt": prompt,
        "target": target,
        "split": split,
        "origin": origin,
        "parent_record_id": None,
        "license_inheritance": "content_free_first_party_grammar",
    }
    return {**body, "task_sha256": _digest(body)}


def _generic_cases(seed: int, skill_id: str, relation: str, count: int) -> list[dict[str, Any]]:
    rng = random.Random(seed ^ int(hashlib.sha256(skill_id.encode()).hexdigest()[:8], 16))
    rows = []
    pair_magnitude = 1.0
    for index in range(count):
        if index % 2 == 0:
            pair_magnitude = round(0.25 + rng.random() * 3.75, 8)
        magnitude = pair_magnitude
        delta = -magnitude if index % 2 == 0 else magnitude
        anchor = round(1.0 + (seed % 997) / 997.0 + index / 10000.0, 6)
        rows.append(_task(f"generic:{seed}:{skill_id}:{index:04d}", skill_id, relation, delta,
                          split="train", origin="fixed_generic_pool", anchor=anchor))
    return rows


def _targeted_cases(seed: int, skill_id: str, relation: str, count: int,
                    boundary_count: int) -> list[dict[str, Any]]:
    if boundary_count >= count or boundary_count % 2:
        raise ValueError("boundary examples must be even and smaller than the task budget")
    rng = random.Random(seed ^ int(hashlib.sha256((skill_id + ":targeted").encode()).hexdigest()[:8], 16))
    rows = []
    for index in range(boundary_count):
        anchor = round(1.0 + (seed % 997) / 997.0 + index / 10000.0, 6)
        rows.append(_task(f"boundary:{seed}:{skill_id}:{index:04d}", skill_id, relation, 0.0,
                          split="train", origin="failure_targeted_synthesis", anchor=anchor))
    remaining = count - boundary_count
    pair_magnitude = 1.0
    for index in range(remaining):
        if index % 2 == 0:
            pair_magnitude = round(0.25 + rng.random() * 3.75, 8)
        magnitude = pair_magnitude
        delta = -magnitude if index % 2 == 0 else magnitude
        anchor = round(1.0 + (seed % 997) / 997.0 + (index + boundary_count) / 10000.0, 6)
        rows.append(_task(f"targeted-generic:{seed}:{skill_id}:{index:04d}", skill_id, relation, delta,
                          split="train", origin="matched_generic_pool", anchor=anchor))
    return rows


def compile_capability_gap(evaluation: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Return equal-budget static and failure-targeted, content-free task pools.

    This is a proposal compiler: it cannot authorize or launch training. Its
    first pilot is a structured code-semantics probe, not natural-language code
    generation or a claim about general coding ability.
    """
    if evaluation.get("split") not in {"development", "validation", "synthetic_dev"}:
        raise PermissionError("capability-driven task generation cannot read final/test splits")
    if evaluation.get("status") != "open_evaluation_complete":
        raise ValueError("a completed, hash-bound open evaluation is required")
    if not isinstance(evaluation.get("suite_sha256"), str) or len(evaluation["suite_sha256"]) != 64:
        raise ValueError("evaluation must bind a suite digest")
    if not isinstance(evaluation.get("checkpoint_sha256"), str) or len(evaluation["checkpoint_sha256"]) != 64:
        raise ValueError("evaluation must bind a checkpoint digest")
    if protocol.get("research_scope") != "isolated_synthetic_only":
        raise PermissionError("this compiler only supports its isolated synthetic research scope")
    if protocol.get("production_training_enabled") is not False:
        raise PermissionError("compiler proposals cannot enable production training")

    target_skill = protocol["capability_contract"]["target_skill"]
    protected_skill = protocol["capability_contract"]["protected_skill"]
    metrics = evaluation.get("skill_metrics", {})
    target_metric = metrics.get(target_skill, {})
    protected_metric = metrics.get(protected_skill, {})
    threshold = float(protocol["capability_contract"]["target_failure_threshold"])
    failure_metric = protocol["capability_contract"].get("target_failure_metric", "accuracy")
    protected_floor = float(protocol["capability_contract"]["protected_accuracy_floor"])
    protected_floor_metric = protocol["capability_contract"].get("protected_floor_metric", "accuracy")
    if failure_metric not in target_metric:
        raise ValueError("the registered target failure metric is missing from the evaluation")
    if protected_floor_metric not in protected_metric:
        raise ValueError("the registered protected-capability metric is missing from the evaluation")
    protected_floor_value = float(protected_metric[protected_floor_metric])
    protected_shortfall = protected_floor_value < protected_floor
    target_gap = float(target_metric[failure_metric]) < threshold
    if protected_shortfall:
        route = "protected_capability_gap_requires_retarget"
    elif not target_gap:
        route = "monitor_or_retrieve_more"
    elif protocol["candidate_pool"]["eligible_existing_rows"] > 0:
        route = "authorized_retrieval_first"
    else:
        route = "synthetic_task_proposal"

    if route == "synthetic_task_proposal":
        seed = int(protocol["task_generation"]["seed"])
        count = int(protocol["task_generation"]["examples_per_skill_per_arm"])
        boundary_count = int(protocol["task_generation"]["targeted_boundary_examples_per_skill"])
        specs = {
            target_skill: protocol["capability_contract"]["target_relation"],
            protected_skill: protocol["capability_contract"]["protected_relation"],
        }
        arms: dict[str, dict[str, list[dict[str, Any]]]] = {
            "static_equal_budget": {},
            "failure_targeted": {},
        }
        for skill_id, relation in specs.items():
            arms["static_equal_budget"][skill_id] = _generic_cases(seed, skill_id, relation, count)
            arms["failure_targeted"][skill_id] = _targeted_cases(
                seed, skill_id, relation, count, boundary_count,
            )
    elif route in {"monitor_or_retrieve_more", "authorized_retrieval_first",
                   "protected_capability_gap_requires_retarget"}:
        arms = {}

    if route == "protected_capability_gap_requires_retarget":
        route_reason = "protected_capability_below_floor_outside_current_training_target"
        next_action = "compile_a_new_hash_bound_request_for_the_shortfall_skill"
        retarget_skill = protected_skill
    elif route == "monitor_or_retrieve_more":
        route_reason = "registered_target_capability_meets_failure_threshold"
        next_action = "monitor_or_retrieve_more_open_evaluation_evidence"
        retarget_skill = None
    elif route == "authorized_retrieval_first":
        route_reason = "eligible_authorized_pool_exists"
        next_action = "retrieve_from_the_exact_authorized_pool_before_synthesis"
        retarget_skill = target_skill
    else:
        route_reason = "target_capability_gap_and_protected_floor_satisfied"
        next_action = "propose_equal_budget_static_and_failure_targeted_pools"
        retarget_skill = target_skill

    body = {
        "schema_version": "newera-rag7-capability-task-proposal-v1",
        "route": route,
        "recommendation": route,
        "source_scope": "content_free_first_party_grammar",
        "evaluation_binding": {
            "evaluation_id": evaluation["evaluation_id"],
            "split": evaluation["split"],
            "suite_sha256": evaluation["suite_sha256"],
            "checkpoint_sha256": evaluation["checkpoint_sha256"],
        },
        "target_skill": target_skill,
        "protected_skill": protected_skill,
        "target_failure_metric": failure_metric,
        "target_failure_value": target_metric.get(failure_metric),
        "target_skill_accuracy": target_metric.get("accuracy"),
        "protected_skill_accuracy": protected_metric.get("accuracy"),
        "protected_floor_metric": protected_floor_metric,
        "protected_floor_value": protected_floor_value,
        "protected_floor": protected_floor,
        "route_reason": route_reason,
        "next_action": next_action,
        "retarget_skill": retarget_skill,
        "task_family": "python_comparison_semantics_v1",
        "task_count_per_arm": sum(len(rows) for rows in arms.get("static_equal_budget", {}).values()),
        "candidate_pools": arms,
        "hard_constraints": {
            "production_training_enabled": False,
            "authorization_rechecked_at_execution": True,
            "parent_source_license_inheritance_required": True,
            "final_or_test_accessed": False,
            "gpu_only_training_if_executed": True,
        },
    }
    return {**body, "proposal_sha256": _digest(body)}


def verify_proposal_digest(proposal: Mapping[str, Any]) -> bool:
    body = dict(proposal)
    digest = body.pop("proposal_sha256", None)
    return isinstance(digest, str) and digest == _digest(body)
