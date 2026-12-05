"""Independent constraint replay for content-free source-shock recourse plans."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from .capability_coverage import (
    coverage_rows,
    normalize_candidate_support,
    normalize_floors,
    request_protected_pairs,
    support_receipt_digest,
)
from ..core.training_demand.capability_request import verify_capability_request


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_POOL_BINDING_FIELDS = {
    "governance_snapshot_id", "store_generation", "route_fingerprint_sha256", "split",
    "candidate_ids_sha256", "candidate_records_sha256",
}
_SCORING_BINDING_FIELDS = {
    "controller_model_sha256", "controller_config_sha256", "score_artifact_sha256",
    "candidate_ids_sha256", "candidate_records_sha256", "governance_snapshot_id",
    "store_generation", "device", "rocm_hip_version", "gpu_name", "forward_examples",
    "forward_tokens",
}
_PLAN_FIELDS = {
    "schema_version", "plan_type", "status", "pool_binding", "scoring_binding",
    "candidate_capability_support_sha256", "capability_request_sha256",
    "protected_capability_floors",
    "token_budget", "minimum_source_families", "risk_aversion", "scenarios",
    "scenario_gpu_forward_count", "scenario_gpu_forward_ms",
    "expected_risk_adjusted_utility_proxy", "worst_case_risk_adjusted_utility_proxy",
    "execution", "authorization_state", "model_mutation_allowed", "source_payload_read_by_selector",
    "required_downstream_controls", "plan_sha256",
}
_SCENARIO_FIELDS = {
    "scenario_id", "removed_source_families", "probability", "status",
    "selected_record_ids", "selected_source_families", "token_cost",
    "risk_adjusted_joint_utility_proxy", "excluded_candidate_count", "selected_capability_coverage",
    "gpu_forward_performed",
}
_CAPABILITY_COVERAGE_RECEIPT_FIELDS = {"candidate_support", "support_sha256"}
_REQUIRED_DOWNSTREAM_CONTROLS = [
    "rebuild_the_current_eligible_pool_after_each_source_shock",
    "recheck_route_row_license_quality_split_and_content_hashes",
    "rerun_RAG5_snapshot_and_optimizer_fences_before_any_read_or_update",
    "evaluate_target_and_protected_capabilities_after_training",
]


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _whole_positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def verify_source_shock_recourse_constraints(
    plan: dict[str, Any],
    *,
    validated_pool_receipt: dict[str, Any],
    expected_scoring_binding: dict[str, Any],
    capability_coverage_receipt: dict[str, Any] | None = None,
    validated_capability_request: dict[str, Any] | None = None,
) -> bool:
    """Replay plan constraints against independently supplied governed-pool evidence.

    The caller must obtain and validate the pool receipt and scoring binding from
    authoritative producers. This verifier checks their exact binding and
    replays candidate membership, source removal, token, diversity, feasibility,
    and aggregate-proxy constraints. It does not query the live store, validate
    a grant signature, or establish utility calibration or causal benefit.
    """
    try:
        if not isinstance(plan, dict) or set(plan) != _PLAN_FIELDS:
            return False
        if not isinstance(validated_pool_receipt, dict) or set(validated_pool_receipt) != {
            "pool_binding", "records",
        }:
            return False
        if not isinstance(expected_scoring_binding, dict):
            return False
        if not isinstance(plan["pool_binding"], dict) or not isinstance(plan["scoring_binding"], dict):
            return False
        if set(plan["pool_binding"]) != _POOL_BINDING_FIELDS:
            return False
        if set(plan["scoring_binding"]) != _SCORING_BINDING_FIELDS:
            return False
        if plan["pool_binding"] != validated_pool_receipt["pool_binding"]:
            return False
        if plan["scoring_binding"] != expected_scoring_binding:
            return False

        digest = plan.get("plan_sha256")
        if not _is_sha256(digest):
            return False
        body = dict(plan)
        body.pop("plan_sha256")
        if _digest(body) != digest:
            return False
        if (plan["schema_version"] != 2
                or plan["plan_type"] != "source_shock_training_recourse_proposal"
                or plan["execution"] != "scenario_recompile_proposal_only"
                or plan["authorization_state"] != "must_recheck_current_governance_before_use"
                or plan["model_mutation_allowed"] is not False
                or plan["source_payload_read_by_selector"] is not False):
            return False

        pool_binding = plan["pool_binding"]
        records = validated_pool_receipt["records"]
        if (not isinstance(records, list) or not records
                or not isinstance(pool_binding["governance_snapshot_id"], str)
                or not pool_binding["governance_snapshot_id"]
                or isinstance(pool_binding["store_generation"], bool)
                or not isinstance(pool_binding["store_generation"], int)
                or pool_binding["store_generation"] < 0
                or pool_binding["split"] != "train"
                or not _is_sha256(pool_binding["route_fingerprint_sha256"])
                or not _is_sha256(pool_binding["candidate_ids_sha256"])
                or not _is_sha256(pool_binding["candidate_records_sha256"])):
            return False

        expected_record_fields = {
            "record_id", "source_family", "token_cost", "content_sha256", "split",
            "eligible", "revoked", "training_use",
        }
        by_id: dict[str, dict[str, Any]] = {}
        for record in records:
            if not isinstance(record, dict) or set(record) != expected_record_fields:
                return False
            record_id = record["record_id"]
            if (not isinstance(record_id, str) or not record_id or record_id in by_id
                    or not isinstance(record["source_family"], str) or not record["source_family"]
                    or not _whole_positive_integer(record["token_cost"])
                    or not _is_sha256(record["content_sha256"])
                    or record["split"] != "train" or record["eligible"] is not True
                    or record["revoked"] is not False or record["training_use"] is not True):
                return False
            by_id[record_id] = record

        sorted_ids = sorted(by_id)
        if _digest(sorted_ids) != pool_binding["candidate_ids_sha256"]:
            return False
        record_bindings = [
            {
                "record_id": record_id,
                "source_family": by_id[record_id]["source_family"],
                "token_cost": by_id[record_id]["token_cost"],
                "content_sha256": by_id[record_id]["content_sha256"],
            }
            for record_id in sorted_ids
        ]
        if _digest(record_bindings) != pool_binding["candidate_records_sha256"]:
            return False

        floors = normalize_floors(plan["protected_capability_floors"])
        if floors != plan["protected_capability_floors"]:
            return False
        request_sha256 = plan["capability_request_sha256"]
        if request_sha256 is None:
            if validated_capability_request is not None or floors:
                return False
        else:
            if (not isinstance(validated_capability_request, dict)
                    or not verify_capability_request(validated_capability_request)
                    or validated_capability_request.get("request_sha256") != request_sha256
                    or request_protected_pairs(validated_capability_request) != {
                        (row["capability_id"], row["metric_id"]) for row in floors
                    }):
                return False
        if floors:
            if (not isinstance(capability_coverage_receipt, dict)
                    or set(capability_coverage_receipt) != _CAPABILITY_COVERAGE_RECEIPT_FIELDS
                    or not isinstance(capability_coverage_receipt["candidate_support"], list)):
                return False
            receipt_rows = capability_coverage_receipt["candidate_support"]
            if (not all(isinstance(row, dict) and set(row) == {"record_id", "capabilities"}
                        for row in receipt_rows)
                    or [row["record_id"] for row in receipt_rows] != sorted_ids):
                return False
            support_input = {row["record_id"]: row["capabilities"] for row in receipt_rows}
            support_rows = normalize_candidate_support(sorted_ids, floors, support_input)
            support_digest = support_receipt_digest(support_rows)
            if (support_rows != receipt_rows
                    or not _is_sha256(capability_coverage_receipt["support_sha256"])
                    or capability_coverage_receipt["support_sha256"] != support_digest
                    or plan["candidate_capability_support_sha256"] != support_digest):
                return False
        elif (capability_coverage_receipt is not None
              or plan["candidate_capability_support_sha256"] is not None):
            return False

        scoring = plan["scoring_binding"]
        for key in ("controller_model_sha256", "controller_config_sha256", "score_artifact_sha256",
                    "candidate_ids_sha256", "candidate_records_sha256"):
            if not _is_sha256(scoring[key]):
                return False
        if (scoring["candidate_ids_sha256"] != pool_binding["candidate_ids_sha256"]
                or scoring["candidate_records_sha256"] != pool_binding["candidate_records_sha256"]
                or scoring["governance_snapshot_id"] != pool_binding["governance_snapshot_id"]
                or isinstance(scoring["store_generation"], bool)
                or not isinstance(scoring["store_generation"], int)
                or scoring["store_generation"] != pool_binding["store_generation"]
                or scoring["device"] != "cuda:0"
                or not isinstance(scoring["rocm_hip_version"], str) or not scoring["rocm_hip_version"]
                or not isinstance(scoring["gpu_name"], str) or not scoring["gpu_name"]
                or not _whole_positive_integer(scoring["forward_examples"])
                or scoring["forward_examples"] != len(records)
                or not _whole_positive_integer(scoring["forward_tokens"])):
            return False

        token_budget = plan["token_budget"]
        diversity_floor = plan["minimum_source_families"]
        risk_aversion = plan["risk_aversion"]
        if (not _whole_positive_integer(token_budget)
                or not _whole_positive_integer(diversity_floor)
                or isinstance(risk_aversion, bool)
                or not isinstance(risk_aversion, (int, float))
                or not math.isfinite(float(risk_aversion)) or risk_aversion < 0):
            return False
        scenarios = plan["scenarios"]
        if not isinstance(scenarios, list) or not scenarios or len(scenarios) > 128:
            return False
        if plan["required_downstream_controls"] != _REQUIRED_DOWNSTREAM_CONTROLS:
            return False

        probabilities: list[float] = []
        feasible_proxies: list[tuple[float, float]] = []
        feasible_count = 0
        gpu_forward_count = 0
        seen_scenarios: set[str] = set()
        known_families = {record["source_family"] for record in by_id.values()}
        for scenario in scenarios:
            if not isinstance(scenario, dict) or set(scenario) != _SCENARIO_FIELDS:
                return False
            scenario_id = scenario["scenario_id"]
            removed = scenario["removed_source_families"]
            probability = scenario["probability"]
            if (not isinstance(scenario_id, str) or not scenario_id or scenario_id in seen_scenarios
                    or not isinstance(removed, list)
                    or any(not isinstance(item, str) or not item for item in removed)
                    or len(removed) != len(set(removed)) or not set(removed) <= known_families
                    or isinstance(probability, bool) or not isinstance(probability, (int, float))
                    or not math.isfinite(float(probability)) or not 0 <= probability <= 1):
                return False
            seen_scenarios.add(scenario_id)
            probabilities.append(float(probability))
            survivors = {
                record_id: record for record_id, record in by_id.items()
                if record["source_family"] not in set(removed)
            }
            family_minimum_cost: dict[str, int] = {}
            for record in survivors.values():
                family = record["source_family"]
                family_minimum_cost[family] = min(
                    family_minimum_cost.get(family, record["token_cost"]), record["token_cost"],
                )
            minimum_cost = sum(sorted(family_minimum_cost.values())[:diversity_floor])
            selected_ids = scenario["selected_record_ids"]
            selected_families = scenario["selected_source_families"]
            if (not isinstance(selected_ids, list) or not isinstance(selected_families, list)
                    or not _whole_nonnegative_integer(scenario["excluded_candidate_count"])
                    or scenario["excluded_candidate_count"] != len(by_id) - len(survivors)):
                return False
            if not isinstance(scenario["gpu_forward_performed"], bool):
                return False
            gpu_forward_count += int(scenario["gpu_forward_performed"])
            expected_coverage = coverage_rows(selected_ids, floors, support_rows if floors else None)
            if scenario["selected_capability_coverage"] != expected_coverage:
                return False
            status = scenario["status"]
            if status == "infeasible_source_diversity":
                if len(family_minimum_cost) >= diversity_floor:
                    return False
            elif status == "infeasible_token_or_source_diversity":
                if len(family_minimum_cost) < diversity_floor or minimum_cost <= token_budget:
                    return False
            elif status == "protected_capability_floor_unmet":
                if (not floors or len(family_minimum_cost) < diversity_floor
                        or minimum_cost > token_budget):
                    return False
            elif status == "proposal_only":
                if len(family_minimum_cost) < diversity_floor or minimum_cost > token_budget:
                    return False
                if (not selected_ids or any(not isinstance(item, str) for item in selected_ids)
                        or len(selected_ids) != len(set(selected_ids))
                        or not set(selected_ids) <= set(survivors)):
                    return False
                expected_families = sorted({survivors[item]["source_family"] for item in selected_ids})
                selected_cost = sum(survivors[item]["token_cost"] for item in selected_ids)
                if (selected_families != expected_families
                        or len(expected_families) < diversity_floor
                        or not _whole_nonnegative_integer(scenario["token_cost"])
                        or scenario["token_cost"] != selected_cost
                        or selected_cost > token_budget):
                    return False
                if any(
                    row["selected_records"] < row["minimum_records"]
                    for row in expected_coverage
                ):
                    return False
                proxy = scenario["risk_adjusted_joint_utility_proxy"]
                if (isinstance(proxy, bool) or not isinstance(proxy, (int, float))
                        or not math.isfinite(float(proxy))):
                    return False
                feasible_proxies.append((float(probability), float(proxy)))
                feasible_count += 1
            else:
                return False
            if status != "proposal_only":
                if (selected_ids or selected_families or scenario["token_cost"] != 0
                        or scenario["risk_adjusted_joint_utility_proxy"] is not None):
                    return False
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-9):
            return False

        expected_count = plan["scenario_gpu_forward_count"]
        forward_ms = plan["scenario_gpu_forward_ms"]
        if (not isinstance(expected_count, int) or isinstance(expected_count, bool)
                or expected_count != gpu_forward_count
                or isinstance(forward_ms, bool) or not isinstance(forward_ms, (int, float))
                or not math.isfinite(float(forward_ms))
                or (gpu_forward_count == 0 and forward_ms != 0)
                or (gpu_forward_count > 0 and forward_ms <= 0)):
            return False

        all_feasible = feasible_count == len(scenarios)
        if all_feasible:
            expected_proxy = sum(probability * proxy for probability, proxy in feasible_proxies)
            worst_proxy = min(proxy for _probability, proxy in feasible_proxies)
            return (
                plan["status"] == "robust_scenario_proposal"
                and _finite_equal(plan["expected_risk_adjusted_utility_proxy"], expected_proxy)
                and _finite_equal(plan["worst_case_risk_adjusted_utility_proxy"], worst_proxy)
            )
        return (
            plan["status"] == "infeasible_scenario_present"
            and plan["expected_risk_adjusted_utility_proxy"] is None
            and plan["worst_case_risk_adjusted_utility_proxy"] is None
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def enumerate_exact_source_shock_oracle(
    *,
    candidate_records: list[dict[str, Any]],
    utility_mean: list[float],
    utility_variance: list[float],
    pairwise_utility: list[list[float]],
    token_budget: int,
    minimum_source_families: int,
    removed_source_families: list[str] | None = None,
    protected_capability_floors: list[dict[str, Any]] | None = None,
    candidate_capability_support: dict[str, list[dict[str, str]]] | None = None,
    risk_aversion: float = 0.0,
    max_candidates: int = 18,
) -> dict[str, Any]:
    """Exhaustively solve one small source-shock set-selection instance.

    This CPU routine is a combinatorial verifier for small candidate pools; it
    performs no neural inference. Neural scores must be produced on the
    registered ROCm device and bound to the supplied pool before comparison.
    """
    if (not isinstance(max_candidates, int) or isinstance(max_candidates, bool)
            or max_candidates < 1 or max_candidates > 18
            or not isinstance(candidate_records, list) or not candidate_records
            or len(candidate_records) > max_candidates):
        raise ValueError("exact source-shock oracle requires 1..18 candidate records")
    count = len(candidate_records)
    if (len(utility_mean) != count or len(utility_variance) != count
            or len(pairwise_utility) != count
            or any(not isinstance(row, list) or len(row) != count for row in pairwise_utility)):
        raise ValueError("oracle score arrays must align with the candidate pool")
    if (not _whole_positive_integer(token_budget)
            or not _whole_positive_integer(minimum_source_families)
            or isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (int, float))
            or not math.isfinite(float(risk_aversion)) or risk_aversion < 0):
        raise ValueError("oracle budget, diversity floor, or risk aversion is invalid")
    if (removed_source_families is not None
            and (not isinstance(removed_source_families, list)
                 or any(not isinstance(item, str) or not item for item in removed_source_families)
                 or len(removed_source_families) != len(set(removed_source_families)))):
        raise ValueError("removed source-family IDs must be nonempty strings")
    removed = set(removed_source_families or [])
    floors = normalize_floors(
        [] if protected_capability_floors is None else protected_capability_floors,
    )

    ids: list[str] = []
    families: list[str] = []
    costs: list[int] = []
    means: list[float] = []
    variances: list[float] = []
    pairwise: list[list[float]] = []
    for index, record in enumerate(candidate_records):
        if (not isinstance(record, dict)
                or not isinstance(record.get("record_id"), str) or not record["record_id"]
                or not isinstance(record.get("source_family"), str) or not record["source_family"]
                or not _whole_positive_integer(record.get("token_cost"))):
            raise ValueError("oracle candidate records require IDs, source families, and whole-token costs")
        mean = utility_mean[index]
        variance = utility_variance[index]
        if (isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(float(mean))
                or isinstance(variance, bool) or not isinstance(variance, (int, float))
                or not math.isfinite(float(variance)) or variance < 0):
            raise ValueError("oracle utility scores must be finite with nonnegative variances")
        row: list[float] = []
        for value in pairwise_utility[index]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("oracle pairwise utilities must be finite numbers")
            row.append(float(value))
        ids.append(record["record_id"])
        families.append(record["source_family"])
        costs.append(record["token_cost"])
        means.append(float(mean))
        variances.append(float(variance))
        pairwise.append(row)
    if len(ids) != len(set(ids)):
        raise ValueError("oracle candidate IDs must be unique")
    support_rows = normalize_candidate_support(ids, floors, candidate_capability_support)
    support_by_id = {
        row["record_id"]: {(item["capability_id"], item["metric_id"]) for item in row["capabilities"]}
        for row in support_rows or []
    }
    if not removed <= set(families):
        raise ValueError("oracle shock names an unknown source family")
    for left in range(count):
        for right in range(count):
            if not math.isclose(pairwise[left][right], pairwise[right][left], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("oracle pairwise utility matrix must be symmetric")

    surviving = [index for index, family in enumerate(families) if family not in removed]
    family_bits = {
        family: 1 << index for index, family in enumerate(sorted({families[i] for i in surviving}))
    }
    survivor_count = len(surviving)
    subset_count = 1 << survivor_count
    subset_cost = [0] * subset_count
    subset_score = [0.0] * subset_count
    subset_families = [0] * subset_count
    item_utility = {
        index: means[index] - float(risk_aversion) * math.sqrt(variances[index])
        for index in surviving
    }
    for mask in range(1, subset_count):
        low_bit = mask & -mask
        local_index = low_bit.bit_length() - 1
        record_index = surviving[local_index]
        previous = mask ^ low_bit
        interaction = 0.0
        remaining = previous
        while remaining:
            previous_bit = remaining & -remaining
            previous_local_index = previous_bit.bit_length() - 1
            previous_record_index = surviving[previous_local_index]
            interaction += pairwise[record_index][previous_record_index]
            remaining ^= previous_bit
        subset_cost[mask] = subset_cost[previous] + costs[record_index]
        subset_score[mask] = subset_score[previous] + item_utility[record_index] + interaction
        subset_families[mask] = subset_families[previous] | family_bits[families[record_index]]

    best_ids: tuple[str, ...] | None = None
    best_score = -math.inf
    best_cost = 0
    for mask in range(1, subset_count):
        cost = subset_cost[mask]
        if cost > token_budget or subset_families[mask].bit_count() < minimum_source_families:
            continue
        selected_ids = _selection_ids(mask, surviving, ids)
        if any(
            sum((floor["capability_id"], floor["metric_id"]) in support_by_id[record_id]
                for record_id in selected_ids) < floor["minimum_records"]
            for floor in floors
        ):
            continue
        score = subset_score[mask]
        is_better = score > best_score and not math.isclose(
            score, best_score, rel_tol=1e-12, abs_tol=1e-12,
        )
        tied = math.isclose(score, best_score, rel_tol=1e-12, abs_tol=1e-12)
        if is_better or (tied and (best_ids is None or _selection_ids(mask, surviving, ids) < best_ids)):
            best_score = score
            best_ids = _selection_ids(mask, surviving, ids)
            best_cost = cost
    if best_ids is None:
        return {
            "status": "infeasible",
            "selected_record_ids": [],
            "token_cost": 0,
            "risk_adjusted_joint_utility_proxy": None,
            "selected_capability_coverage": coverage_rows([], floors, support_rows),
            "enumerated_subset_count": subset_count - 1,
            "candidate_count": survivor_count,
        }
    return {
        "status": "exact_optimum",
        "selected_record_ids": list(best_ids),
        "token_cost": best_cost,
        "risk_adjusted_joint_utility_proxy": best_score,
        "selected_capability_coverage": coverage_rows(list(best_ids), floors, support_rows),
        "enumerated_subset_count": subset_count - 1,
        "candidate_count": survivor_count,
    }


def _selection_ids(mask: int, surviving: list[int], ids: list[str]) -> tuple[str, ...]:
    return tuple(sorted(
        ids[surviving[index]] for index in range(len(surviving)) if mask & (1 << index)
    ))


def _whole_nonnegative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _finite_equal(actual: Any, expected: float) -> bool:
    return (
        not isinstance(actual, bool)
        and isinstance(actual, (int, float))
        and math.isfinite(float(actual))
        and math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
    )
