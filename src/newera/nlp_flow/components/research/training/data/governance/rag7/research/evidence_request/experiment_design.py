"""RAG7-33 capability-request to identifiable randomized design compiler."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from statistics import NormalDist
from typing import Any, Mapping

from ...core.training_demand.capability_request import verify_capability_request


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _metric_key(capability_id: str, metric_id: str) -> str:
    return capability_id + "::" + metric_id


def _check_digest(value: Mapping[str, Any], digest_key: str, name: str) -> None:
    body = dict(value)
    claimed = body.pop(digest_key, None)
    if not isinstance(claimed, str) or _digest(body) != claimed:
        raise PermissionError(f"{name} digest does not match its content")


def _design_rank(cells: list[tuple[str, str]]) -> tuple[int, int]:
    families = sorted({family for _, family in cells})
    roles = sorted({role for role, _ in cells})
    if len(roles) != 2 or "control" not in roles or "treatment" not in roles or not families:
        return 0, max(1, len(families) + 1)
    columns = 1 + max(0, len(families) - 1) + 1
    rows = []
    for role, family in sorted(set(cells)):
        rows.append([
            1.0,
            *[1.0 if family == item else 0.0 for item in families[1:]],
            1.0 if role == "treatment" else 0.0,
        ])
    matrix = [row[:] for row in rows]
    rank = 0
    for column in range(columns):
        pivot = next((row for row in range(rank, len(matrix)) if abs(matrix[row][column]) > 1e-12), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        divisor = matrix[rank][column]
        matrix[rank] = [item / divisor for item in matrix[rank]]
        for row in range(len(matrix)):
            if row != rank and abs(matrix[row][column]) > 1e-12:
                scale = matrix[row][column]
                matrix[row] = [left - scale * right for left, right in zip(matrix[row], matrix[rank], strict=True)]
        rank += 1
        if rank == len(matrix):
            break
    return rank, columns


def _required_replicates(
    request: Mapping[str, Any], power_spec: Mapping[str, Any],
) -> dict[str, Any]:
    targets = request.get("targets", [])
    protected = request.get("protected_capabilities", [])
    metric_count = len(targets) + len(protected)
    if metric_count < 1:
        raise ValueError("power planning requires at least one requested metric")
    alpha = float(power_spec["familywise_alpha"])
    power = float(power_spec["target_power"])
    if not (0.0 < alpha < 1.0 and 0.5 < power < 1.0):
        raise ValueError("power spec alpha/power is outside the supported range")
    per_metric_alpha = alpha / metric_count
    z_alpha = NormalDist().inv_cdf(1.0 - per_metric_alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    required = []
    for row in targets:
        key = _metric_key(row["capability_id"], row["metric_id"])
        spec = power_spec["target_metrics"].get(key)
        if not isinstance(spec, dict):
            raise ValueError(f"missing target MDE/variance contract for {key}")
        effect = float(spec["minimum_detectable_effect"])
        variance = float(spec["variance_upper_bound"])
        if effect <= 0.0 or variance <= 0.0:
            raise ValueError("target power assumptions must be positive")
        count = math.ceil(2.0 * (z_alpha + z_power) ** 2 * variance / (effect ** 2))
        required.append({"metric_key": key, "role": "target", "per_arm_per_family": count,
                         "minimum_detectable_effect": effect, "variance_upper_bound": variance})
    for row in protected:
        key = _metric_key(row["capability_id"], row["metric_id"])
        spec = power_spec["protected_metric_precision"].get(key)
        if not isinstance(spec, dict):
            raise ValueError(f"missing protected-floor precision contract for {key}")
        half_width = float(spec["maximum_confidence_interval_half_width"])
        variance = float(spec["variance_upper_bound"])
        if half_width <= 0.0 or variance <= 0.0:
            raise ValueError("protected precision assumptions must be positive")
        count = math.ceil((z_alpha * math.sqrt(variance) / half_width) ** 2)
        required.append({"metric_key": key, "role": "protected", "per_arm_per_family": count,
                         "maximum_confidence_interval_half_width": half_width,
                         "variance_upper_bound": variance})
    return {
        "familywise_alpha": alpha,
        "per_metric_alpha_bonferroni": per_metric_alpha,
        "target_power": power,
        "z_alpha_two_sided": z_alpha,
        "z_power": z_power,
        "metric_requirements": required,
        "replicates_per_arm_per_family": max(row["per_arm_per_family"] for row in required),
        "approximation": "normal_two_arm_difference_and_normal_ci_width",
    }


def _dependency_blockers(
    request: Mapping[str, Any], graph: Mapping[str, Any],
) -> list[dict[str, str]]:
    requested = {
        (row["capability_id"], row["metric_id"])
        for field in ("targets", "protected_capabilities") for row in request.get(field, [])
    }
    nodes = {
        row["capability_id"]: row for row in graph.get("capabilities", [])
        if isinstance(row, dict) and isinstance(row.get("capability_id"), str)
    }
    blockers = []
    for capability_id, _ in sorted(requested):
        node = nodes.get(capability_id)
        if node is None:
            blockers.append({"capability_id": capability_id, "prerequisite_id": "*",
                             "reason": "capability_graph_node_missing"})
            continue
        for prerequisite in node.get("prerequisites", []):
            if prerequisite.get("evidence_state") != "satisfied":
                blockers.append({
                    "capability_id": capability_id,
                    "prerequisite_id": prerequisite["prerequisite_id"],
                    "reason": "prerequisite_evidence_missing_or_unverified",
                })
    return blockers


def _eligible_arm(arm: Mapping[str, Any], metric_keys: set[str], protocol: Mapping[str, Any]) -> list[str]:
    blockers = []
    if arm.get("randomizable") is not True:
        blockers.append("arm_not_randomizable")
    if arm.get("authorization_current") is not True:
        blockers.append("exact_authorization_not_current")
    if arm.get("training_split") != "train":
        blockers.append("arm_not_train_split")
    if protocol.get("scope") == "synthetic_only" and arm.get("authorization_scope") != "synthetic_fixture":
        blockers.append("authorization_scope_not_synthetic_fixture")
    implementation_sha = arm.get("implementation_sha256")
    if (not isinstance(implementation_sha, str) or len(implementation_sha) != 64
            or any(character not in "0123456789abcdef" for character in implementation_sha)):
        blockers.append("action_implementation_digest_missing")
    if set(arm.get("evaluation_metric_keys", [])) != metric_keys:
        blockers.append("arm_does_not_evaluate_all_requested_metrics")
    if arm.get("evidence_state") != "verified_synthetic_action_contract":
        blockers.append("action_contract_unverified")
    return blockers


def _candidate_designs(
    arms: list[Mapping[str, Any]],
    *,
    minimum_families: int,
    replicates: int,
    budget_gpu_seconds: float,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], float | None]:
    by_role = {
        role: [arm for arm in arms if arm.get("role") == role]
        for role in ("control", "treatment")
    }
    feasible = []
    minimum_cost: float | None = None
    blockers: dict[str, list[str]] = {}
    for arm in arms:
        arm_id = arm["arm_id"]
        reasons = arm.get("_blockers", [])
        if reasons:
            blockers[arm_id] = list(reasons)
    for control in by_role["control"]:
        if control.get("_blockers"):
            continue
        control_cells = {row["source_family_id"]: row for row in control["source_family_cells"]}
        for treatment in by_role["treatment"]:
            if treatment.get("_blockers"):
                continue
            treatment_cells = {row["source_family_id"]: row for row in treatment["source_family_cells"]}
            common = sorted(control_cells.keys() & treatment_cells.keys())
            for size in range(minimum_families, len(common) + 1):
                for families in itertools.combinations(common, size):
                    cells = []
                    feasible_capacity = True
                    cost = 0.0
                    for family in families:
                        left = control_cells[family]
                        right = treatment_cells[family]
                        if (left.get("quality_state") != "pass" or right.get("quality_state") != "pass"
                                or left.get("authorization_current") is not True
                                or right.get("authorization_current") is not True):
                            feasible_capacity = False
                            break
                        if min(int(left["eligible_units"]), int(right["eligible_units"])) < replicates:
                            feasible_capacity = False
                            break
                        cost += replicates * (
                            float(left["estimated_gpu_seconds_per_unit"])
                            + float(right["estimated_gpu_seconds_per_unit"])
                        )
                        cells.extend([("control", family), ("treatment", family)])
                    rank, columns = _design_rank(cells)
                    if not feasible_capacity or rank != columns:
                        continue
                    minimum_cost = cost if minimum_cost is None else min(minimum_cost, cost)
                    if cost > budget_gpu_seconds + 1e-12:
                        continue
                    feasible.append({
                        "control_arm_id": control["arm_id"],
                        "treatment_arm_id": treatment["arm_id"],
                        "source_family_ids": list(families),
                        "replicates_per_arm_per_family": replicates,
                        "assignment_cells": [
                            {
                                "action_id": arm["arm_id"],
                                "action_role": arm["role"],
                                "source_family_id": family,
                                "assignment_probability": 0.5,
                                "planned_units": replicates,
                                "eligible_units": int(next(
                                    row["eligible_units"] for row in arm["source_family_cells"]
                                    if row["source_family_id"] == family
                                )),
                            }
                            for family in families for arm in (control, treatment)
                        ],
                        "design_matrix_rank": rank,
                        "design_matrix_columns": columns,
                        "gpu_seconds_estimate": cost,
                        "total_randomized_units": replicates * len(families) * 2,
                    })
    feasible.sort(key=lambda row: (
        row["gpu_seconds_estimate"], -len(row["source_family_ids"]),
        row["control_arm_id"], row["treatment_arm_id"], row["source_family_ids"],
    ))
    return feasible, blockers, minimum_cost


def compile_identifiable_experiment_design(
    capability_request: dict[str, Any],
    dependency_graph: Mapping[str, Any],
    identifiability_diagnostic: Mapping[str, Any],
    candidate_arms: list[Mapping[str, Any]],
    power_spec: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile a minimal randomized design; this never assigns or trains units."""
    if not verify_capability_request(capability_request):
        raise PermissionError("capability request integrity verification failed")
    if capability_request.get("request_mode") != "strengthen":
        raise PermissionError("experiment compiler requires an improvement request")
    if protocol.get("scope") != "synthetic_only" or protocol.get("production_execution_enabled") is not False:
        raise PermissionError("this design slice is restricted to synthetic development proposals")
    _check_digest(dependency_graph, "graph_sha256", "capability dependency graph")
    _check_digest(identifiability_diagnostic, "diagnostic_sha256", "identifiability diagnostic")
    if identifiability_diagnostic.get("capability_request_sha256") != capability_request["request_sha256"]:
        raise PermissionError("identifiability diagnostic is detached from the capability request")
    if identifiability_diagnostic.get("state") not in {"non_identifiable", "underpowered", "identified"}:
        raise ValueError("identifiability diagnostic has an unsupported state")
    historical_cells_value = identifiability_diagnostic.get("design_cells")
    if not isinstance(historical_cells_value, list):
        raise ValueError("identifiability diagnostic must bind its realized action-family cells")
    historical_cells = [
        (row["action_role"], row["source_family_id"]) for row in historical_cells_value
    ]
    historical_rank, historical_columns = _design_rank(historical_cells)
    if (identifiability_diagnostic.get("state") == "identified"
            and (identifiability_diagnostic.get("randomized") is not True
                 or historical_rank != historical_columns)):
        raise PermissionError("identified diagnostic lacks randomized, full-rank realized support")

    metric_keys = {
        _metric_key(row["capability_id"], row["metric_id"])
        for field in ("targets", "protected_capabilities") for row in capability_request[field]
    }
    graph_blockers = _dependency_blockers(capability_request, dependency_graph)
    if graph_blockers:
        body = {
            "schema_version": 1,
            "plan_type": "capability_request_to_identifiable_experiment",
            "route": "request_prerequisite_evidence",
            "capability_request_sha256": capability_request["request_sha256"],
            "dependency_graph_sha256": dependency_graph["graph_sha256"],
            "identifiability_diagnostic_sha256": identifiability_diagnostic["diagnostic_sha256"],
            "historical_design_matrix_rank": historical_rank,
            "historical_design_matrix_columns": historical_columns,
            "prerequisite_blockers": graph_blockers,
            "design": None,
            "assignment_performed": False,
            "training_performed": False,
            "model_mutation_allowed": False,
            "final_or_test_accessed": False,
        }
        return {**body, "plan_sha256": _digest(body)}

    if (identifiability_diagnostic.get("state") == "identified"
            and identifiability_diagnostic.get("randomized") is True):
        body = {
            "schema_version": 1,
            "plan_type": "capability_request_to_identifiable_experiment",
            "route": "reuse_open_identifiable_evidence",
            "capability_request_sha256": capability_request["request_sha256"],
            "dependency_graph_sha256": dependency_graph["graph_sha256"],
            "identifiability_diagnostic_sha256": identifiability_diagnostic["diagnostic_sha256"],
            "historical_design_matrix_rank": historical_rank,
            "historical_design_matrix_columns": historical_columns,
            "prerequisite_blockers": [],
            "design": None,
            "assignment_performed": False,
            "training_performed": False,
            "model_mutation_allowed": False,
            "final_or_test_accessed": False,
        }
        return {**body, "plan_sha256": _digest(body)}

    if len(candidate_arms) > int(protocol["max_candidate_arms_exact"]):
        raise ValueError("candidate action set exceeds the exact pair-search limit")
    arm_ids = [arm.get("arm_id") for arm in candidate_arms]
    if len(arm_ids) != len(set(arm_ids)) or any(not isinstance(item, str) or not item for item in arm_ids):
        raise ValueError("candidate arm IDs must be unique nonempty strings")
    normalized_arms = []
    for arm in candidate_arms:
        if arm.get("role") not in {"control", "treatment"}:
            raise ValueError("candidate arm role must be control or treatment")
        family_cells = arm.get("source_family_cells")
        if not isinstance(family_cells, list) or not family_cells:
            raise ValueError("candidate arm requires source-family capacity rows")
        family_ids = []
        for row in family_cells:
            if (not isinstance(row, dict) or not isinstance(row.get("source_family_id"), str)
                    or not row["source_family_id"]
                    or isinstance(row.get("eligible_units"), bool)
                    or not isinstance(row.get("eligible_units"), int) or row["eligible_units"] < 0
                    or isinstance(row.get("estimated_gpu_seconds_per_unit"), bool)
                    or not isinstance(row.get("estimated_gpu_seconds_per_unit"), (int, float))
                    or not math.isfinite(float(row["estimated_gpu_seconds_per_unit"]))
                    or row["estimated_gpu_seconds_per_unit"] <= 0):
                raise ValueError("source-family capacity row is malformed")
            family_ids.append(row["source_family_id"])
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("source-family IDs must be unique within each arm")
        normalized = dict(arm)
        normalized["_blockers"] = _eligible_arm(arm, metric_keys, protocol)
        normalized_arms.append(normalized)

    power = _required_replicates(capability_request, power_spec)
    designs, blocked, minimum_gpu_seconds_required = _candidate_designs(
        normalized_arms,
        minimum_families=int(protocol["minimum_source_families"]),
        replicates=int(power["replicates_per_arm_per_family"]),
        budget_gpu_seconds=float(protocol["gpu_seconds_budget"]),
    )
    if designs:
        route = "ready_for_preregistered_randomized_experiment"
        selected = designs[0]
    else:
        any_eligible_pair = any(
            left.get("role") == "control" and not left.get("_blockers")
            and right.get("role") == "treatment" and not right.get("_blockers")
            for left in normalized_arms for right in normalized_arms
        )
        if not any_eligible_pair:
            route = "request_authorized_candidate_arms"
        elif (minimum_gpu_seconds_required is not None
                and minimum_gpu_seconds_required > float(protocol["gpu_seconds_budget"])):
            route = "request_gpu_budget"
        elif power["replicates_per_arm_per_family"] > int(protocol["maximum_units_per_cell"]):
            route = "request_more_evaluation_or_larger_budget"
        else:
            route = "request_candidate_capacity"
        selected = None

    body = {
        "schema_version": 1,
        "plan_type": "capability_request_to_identifiable_experiment",
        "route": route,
        "capability_request_sha256": capability_request["request_sha256"],
        "dependency_graph_sha256": dependency_graph["graph_sha256"],
        "identifiability_diagnostic_sha256": identifiability_diagnostic["diagnostic_sha256"],
        "historical_design_matrix_rank": historical_rank,
        "historical_design_matrix_columns": historical_columns,
        "candidate_arms_sha256": _digest([dict(row) for row in candidate_arms]),
        "power_spec_sha256": _digest(dict(power_spec)),
        "prerequisite_blockers": [],
        "power_contract": power,
        "feasible_design_count": len(designs),
        "feasible_designs": designs,
        "blocked_arms": blocked,
        "design": selected,
        "minimum_gpu_seconds_required": minimum_gpu_seconds_required,
        "gpu_budget_seconds": float(protocol["gpu_seconds_budget"]),
        "required_device": "cuda:0",
        "assignment_performed": False,
        "training_performed": False,
        "model_mutation_allowed": False,
        "final_or_test_accessed": False,
        "inference_contract": "analyze outcomes under the frozen randomized assignment probabilities and adaptive design history",
        "limitations": [
            "Power and confidence precision use a normal approximation and synthetic variance bounds.",
            "A compiled design proposal is not a RAG5 randomized assignment, live authorization, or GPU update.",
            "Synthetic dependency graphs and action-family pools do not establish live KGraph state or real source eligibility.",
        ],
    }
    return {**body, "plan_sha256": _digest(body)}


__all__ = ["compile_identifiable_experiment_design"]
