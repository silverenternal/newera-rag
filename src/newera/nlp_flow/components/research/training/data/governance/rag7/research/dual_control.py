"""GPU ensemble scores and exact small-pool actions for governed dual-control study.

The diagnostic objective is cross-checkpoint disagreement, not calibrated
information gain. This module compiles content-free proposals only; it does not
authorize, execute, train, or update a checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence

import torch

from ...runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ..core.training_demand.capability_request import verify_capability_request
from .capability_coverage import (
    normalize_candidate_support,
    normalize_floors,
    request_protected_pairs,
    support_receipt_digest,
)
from .source_shock_verifier import enumerate_exact_source_shock_oracle


SCHEMA_VERSION = "newera-rag7-dual-control-recommendation-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_POOL_FIELDS = {
    "governance_snapshot_id", "store_generation", "route_fingerprint_sha256",
    "split", "candidate_ids_sha256", "candidate_records_sha256",
}
_SCORE_FIELDS = {
    "controller_model_sha256", "controller_config_sha256", "score_artifact_sha256",
    "candidate_ids_sha256", "candidate_records_sha256", "governance_snapshot_id",
    "store_generation", "device", "rocm_hip_version", "gpu_name",
    "forward_examples", "forward_tokens",
}
_STATE_FIELDS = {
    "evaluation_event_sha256", "lineage_overlay_sha256", "evaluation_suite_sha256",
    "evaluation_config_sha256", "evaluation_split",
}
_RECORD_FIELDS = {"record_id", "source_family", "token_cost", "content_sha256"}
_ACTIONS = ("exploit", "diagnostic", "dual_control")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _finite_number(value: Any, *, low: float | None = None) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and (low is None or float(value) >= low)
    )


def aggregate_ensemble_predictions(
    *,
    member_mean: torch.Tensor,
    member_aleatoric_variance: torch.Tensor,
    member_pairwise_utility: torch.Tensor,
    models: Sequence[torch.nn.Module] | None = None,
) -> dict[str, torch.Tensor]:
    """Aggregate member predictions on ROCm cuda:0 without a neural CPU path."""
    device = require_rocm_cuda0(torch, "cuda:0")
    tensors = (member_mean, member_aleatoric_variance, member_pairwise_utility)
    if any(tensor.device != device for tensor in tensors):
        raise RuntimeError("dual-control ensemble scores must remain on ROCm cuda:0")
    if (member_mean.ndim != 2 or member_mean.shape[0] < 2 or member_mean.shape[1] < 1
            or member_aleatoric_variance.shape != member_mean.shape
            or member_pairwise_utility.shape != (
                member_mean.shape[0], member_mean.shape[1], member_mean.shape[1],
            )):
        raise ValueError("ensemble member score dimensions must align and contain at least two members")
    if any(not tensor.is_floating_point() for tensor in tensors):
        raise ValueError("ensemble predictions must be real floating-point tensors")
    if any(not bool(torch.isfinite(tensor).all().item()) for tensor in tensors):
        raise ValueError("ensemble predictions must be finite")
    if bool((member_aleatoric_variance < 0).any().item()):
        raise ValueError("member aleatoric variance must be nonnegative")
    if models is not None:
        if len(models) != member_mean.shape[0]:
            raise ValueError("controller ensemble and score member counts differ")
        for index, model in enumerate(models):
            require_model_on_rocm_cuda0(torch, model, name=f"dual-control ensemble member {index}")
            if model.training:
                raise ValueError("dual-control ensemble members must be in evaluation mode")

    pairwise = 0.5 * (member_pairwise_utility + member_pairwise_utility.transpose(1, 2))
    member_count = member_mean.shape[0]
    epistemic_variance = member_mean.var(dim=0, unbiased=False)
    pairwise_variance = pairwise.var(dim=0, unbiased=False)
    diagonal = torch.eye(member_mean.shape[1], dtype=torch.bool, device=device)
    pairwise_variance = pairwise_variance.masked_fill(diagonal, 0.0)
    return {
        "mean": member_mean.mean(dim=0),
        "epistemic_variance": epistemic_variance.clamp_min(0.0),
        "aleatoric_variance": member_aleatoric_variance.mean(dim=0).clamp_min(0.0),
        "pairwise_mean": pairwise.mean(dim=0),
        "pairwise_epistemic_variance": pairwise_variance.clamp_min(0.0),
        "member_count": torch.tensor(member_count, dtype=torch.int64, device=device),
    }


def _validate_bindings(
    *,
    records: list[Mapping[str, Any]],
    pool_binding: Mapping[str, Any],
    scoring_binding: Mapping[str, Any],
    state_binding: Mapping[str, Any],
    member_count: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(records, list) or not records or len(records) > 18:
        raise ValueError("dual-control exact action oracle accepts 1..18 candidate records")
    normalized: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping) or set(record) != _RECORD_FIELDS:
            raise ValueError("dual-control records require ID, family, token cost, and content digest")
        row = dict(record)
        if (not isinstance(row["record_id"], str) or not row["record_id"]
                or not isinstance(row["source_family"], str) or not row["source_family"]
                or isinstance(row["token_cost"], bool) or not isinstance(row["token_cost"], int)
                or row["token_cost"] <= 0 or not _sha(row["content_sha256"])):
            raise ValueError("dual-control candidate record identity is invalid")
        normalized.append(row)
    ids = [row["record_id"] for row in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("dual-control candidate IDs must be unique")

    if not isinstance(pool_binding, Mapping) or set(pool_binding) != _POOL_FIELDS:
        raise ValueError("dual-control pool binding has an invalid schema")
    ordered = sorted(normalized, key=lambda row: row["record_id"])
    expected_ids = _digest([row["record_id"] for row in ordered])
    expected_records = _digest([
        {key: row[key] for key in ("record_id", "source_family", "token_cost", "content_sha256")}
        for row in ordered
    ])
    if (pool_binding.get("split") != "train"
            or not isinstance(pool_binding.get("governance_snapshot_id"), str)
            or not pool_binding["governance_snapshot_id"]
            or isinstance(pool_binding.get("store_generation"), bool)
            or not isinstance(pool_binding.get("store_generation"), int)
            or pool_binding["store_generation"] < 0
            or not _sha(pool_binding.get("route_fingerprint_sha256"))
            or pool_binding.get("candidate_ids_sha256") != expected_ids
            or pool_binding.get("candidate_records_sha256") != expected_records):
        raise PermissionError("dual-control candidates do not bind a train-only governed pool")
    if not isinstance(scoring_binding, Mapping) or set(scoring_binding) != _SCORE_FIELDS:
        raise ValueError("dual-control ensemble scoring binding has an invalid schema")
    for key in ("controller_model_sha256", "controller_config_sha256", "score_artifact_sha256"):
        if not _sha(scoring_binding.get(key)):
            raise ValueError(f"dual-control score binding requires {key}")
    if (scoring_binding.get("candidate_ids_sha256") != expected_ids
            or scoring_binding.get("candidate_records_sha256") != expected_records
            or scoring_binding.get("governance_snapshot_id") != pool_binding["governance_snapshot_id"]
            or scoring_binding.get("store_generation") != pool_binding["store_generation"]
            or scoring_binding.get("device") != "cuda:0"
            or not isinstance(scoring_binding.get("rocm_hip_version"), str)
            or not scoring_binding["rocm_hip_version"]
            or not isinstance(scoring_binding.get("gpu_name"), str)
            or not scoring_binding["gpu_name"]
            or scoring_binding.get("forward_examples") != len(normalized)
            or isinstance(scoring_binding.get("forward_examples"), bool)
            or not isinstance(scoring_binding.get("forward_tokens"), int)
            or isinstance(scoring_binding.get("forward_tokens"), bool)
            or scoring_binding["forward_tokens"] < 1):
        raise PermissionError("dual-control score binding differs from its train pool or ROCm route")
    if (not isinstance(state_binding, Mapping) or set(state_binding) != _STATE_FIELDS
            or state_binding.get("evaluation_split") not in {"development", "validation"}
            or any(not _sha(state_binding.get(key)) for key in _STATE_FIELDS - {"evaluation_split"})):
        raise PermissionError("dual-control state must bind a non-final evaluation and lineage overlay")
    if not isinstance(member_count, int) or isinstance(member_count, bool) or member_count < 2:
        raise ValueError("dual-control requires at least two registered controller members")
    return normalized, ids


def compile_dual_control_recommendation(
    *,
    ensemble_scores: Mapping[str, torch.Tensor],
    candidate_records: list[Mapping[str, Any]],
    pool_binding: Mapping[str, Any],
    scoring_binding: Mapping[str, Any],
    state_binding: Mapping[str, Any],
    token_budget: int,
    minimum_source_families: int,
    information_value_weight: float,
    risk_aversion: float,
    scenarios: list[Mapping[str, Any]],
    capability_request: Mapping[str, Any] | None = None,
    protected_capability_floors: list[Mapping[str, Any]] | None = None,
    candidate_capability_support: Mapping[str, list[Mapping[str, str]]] | None = None,
) -> dict[str, Any]:
    """Compile exploit/diagnose/mixed exact-set alternatives for each source shock.

    ``diagnostic`` maximizes ensemble disagreement as an information-value proxy.
    It is not an expected posterior risk reduction and must not be described as
    calibrated information gain without a separate feedback experiment.
    """
    device = require_rocm_cuda0(torch, "cuda:0")
    keys = {
        "mean", "epistemic_variance", "aleatoric_variance", "pairwise_mean",
        "pairwise_epistemic_variance", "member_count",
    }
    if not isinstance(ensemble_scores, Mapping) or set(ensemble_scores) != keys:
        raise ValueError("dual-control ensemble score fields do not match the frozen schema")
    scores = dict(ensemble_scores)
    for key, value in scores.items():
        if not isinstance(value, torch.Tensor) or value.device != device:
            raise RuntimeError("dual-control score tensors must remain on ROCm cuda:0")
    for key in keys - {"member_count"}:
        if not scores[key].is_floating_point():
            raise ValueError("dual-control utility and uncertainty scores must be real floating-point tensors")
    count = len(candidate_records)
    if (scores["mean"].shape != (count,)
            or scores["epistemic_variance"].shape != (count,)
            or scores["aleatoric_variance"].shape != (count,)
            or scores["pairwise_mean"].shape != (count, count)
            or scores["pairwise_epistemic_variance"].shape != (count, count)
            or scores["member_count"].ndim != 0):
        raise ValueError("dual-control ensemble scores must align with candidate records")
    if (not isinstance(token_budget, int) or isinstance(token_budget, bool) or token_budget < 1
            or not isinstance(minimum_source_families, int) or isinstance(minimum_source_families, bool)
            or minimum_source_families < 1
            or not _finite_number(information_value_weight, low=0)
            or not _finite_number(risk_aversion, low=0)):
        raise ValueError("dual-control utility, information, and budget controls are invalid")
    if any(not bool(torch.isfinite(scores[key]).all().item()) for key in keys - {"member_count"}):
        raise ValueError("dual-control ensemble predictions must be finite")
    if any(bool((scores[key] < 0).any().item()) for key in (
        "epistemic_variance", "aleatoric_variance", "pairwise_epistemic_variance",
    )):
        raise ValueError("dual-control variance estimates must be nonnegative")
    records, ids = _validate_bindings(
        records=candidate_records,
        pool_binding=pool_binding,
        scoring_binding=scoring_binding,
        state_binding=state_binding,
        member_count=int(scores["member_count"].item()),
    )
    if (scoring_binding["rocm_hip_version"] != str(torch.version.hip)
            or scoring_binding["gpu_name"] != torch.cuda.get_device_name(device)):
        raise PermissionError("dual-control score receipt is for a different live ROCm device")
    floors = normalize_floors([] if protected_capability_floors is None else protected_capability_floors)
    if capability_request is None:
        if floors:
            raise PermissionError("dual-control protected floors require a verified capability request")
        request_sha = None
    else:
        if not verify_capability_request(capability_request):
            raise PermissionError("dual-control capability request failed integrity validation")
        expected = request_protected_pairs(capability_request)
        actual = {(floor["capability_id"], floor["metric_id"]) for floor in floors}
        if expected != actual:
            raise PermissionError("dual-control protected floors must exactly match the request")
        request_sha = capability_request["request_sha256"]
    support = normalize_candidate_support(ids, floors, candidate_capability_support)
    support_by_id = {
        row["record_id"]: {(item["capability_id"], item["metric_id"]) for item in row["capabilities"]}
        for row in support or []
    }
    support_sha = support_receipt_digest(support)

    if not isinstance(scenarios, list) or not scenarios or len(scenarios) > 128:
        raise ValueError("dual-control planning requires 1..128 registered scenarios")
    known_families = {row["source_family"] for row in records}
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for scenario in scenarios:
        if not isinstance(scenario, Mapping) or set(scenario) != {
            "scenario_id", "removed_source_families", "probability",
        }:
            raise ValueError("dual-control scenario schema is invalid")
        name = scenario["scenario_id"]
        removed = scenario["removed_source_families"]
        probability = scenario["probability"]
        if (not isinstance(name, str) or not name or name in seen
                or not isinstance(removed, list)
                or any(not isinstance(item, str) or not item for item in removed)
                or len(removed) != len(set(removed)) or not set(removed) <= known_families
                or not _finite_number(probability, low=0) or probability > 1):
            raise ValueError("dual-control scenario identity or probability is invalid")
        parsed.append({
            "scenario_id": name,
            "removed_source_families": sorted(removed),
            "probability": float(probability),
        })
        seen.add(name)
    if not math.isclose(sum(item["probability"] for item in parsed), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("dual-control scenario probabilities must sum to one")

    means = scores["mean"].detach().to(device="cpu").tolist()
    epi_var = scores["epistemic_variance"].detach().to(device="cpu").tolist()
    ale_var = scores["aleatoric_variance"].detach().to(device="cpu").tolist()
    pair_mean = scores["pairwise_mean"].detach().to(device="cpu").tolist()
    pair_var = scores["pairwise_epistemic_variance"].detach().to(device="cpu").tolist()
    results: list[dict[str, Any]] = []
    for scenario in parsed:
        removed = set(scenario["removed_source_families"])
        kept = [index for index, row in enumerate(records) if row["source_family"] not in removed]
        kept_records = [records[index] for index in kept]
        kept_ids = [ids[index] for index in kept]
        support_subset = {
            record_id: [
                {"capability_id": cap, "metric_id": metric}
                for cap, metric in sorted(support_by_id.get(record_id, set()))
            ]
            for record_id in kept_ids
        }
        action_results = []
        for action in _ACTIONS:
            if not kept_records:
                oracle = {
                    "status": "infeasible", "selected_record_ids": [], "token_cost": 0,
                    "risk_adjusted_joint_utility_proxy": None, "enumerated_subset_count": 0,
                    "candidate_count": 0,
                }
            else:
                local_means = [means[index] for index in kept]
                local_epi = [epi_var[index] for index in kept]
                local_ale = [ale_var[index] for index in kept]
                local_pair_mean = [[pair_mean[i][j] for j in kept] for i in kept]
                local_pair_sd = [[math.sqrt(pair_var[i][j]) for j in kept] for i in kept]
                if action == "exploit":
                    objective_mean = local_means
                    objective_variance = [local_epi[i] + local_ale[i] for i in range(len(kept))]
                    objective_pairwise = local_pair_mean
                    action_risk = float(risk_aversion)
                elif action == "diagnostic":
                    objective_mean = [math.sqrt(value) for value in local_epi]
                    objective_variance = [0.0] * len(kept)
                    objective_pairwise = local_pair_sd
                    action_risk = 0.0
                else:
                    objective_mean = [
                        local_means[index] + float(information_value_weight) * math.sqrt(local_epi[index])
                        for index in range(len(kept))
                    ]
                    objective_variance = [local_epi[i] + local_ale[i] for i in range(len(kept))]
                    objective_pairwise = [
                        [
                            local_pair_mean[i][j] + float(information_value_weight) * local_pair_sd[i][j]
                            for j in range(len(kept))
                        ]
                        for i in range(len(kept))
                    ]
                    action_risk = float(risk_aversion)
                oracle = enumerate_exact_source_shock_oracle(
                    candidate_records=[
                        {"record_id": row["record_id"], "source_family": row["source_family"], "token_cost": row["token_cost"]}
                        for row in kept_records
                    ],
                    utility_mean=objective_mean,
                    utility_variance=objective_variance,
                    pairwise_utility=objective_pairwise,
                    token_budget=token_budget,
                    minimum_source_families=minimum_source_families,
                    removed_source_families=None,
                    protected_capability_floors=floors,
                    candidate_capability_support=support_subset if floors else None,
                    risk_aversion=action_risk,
                )
            action_results.append({
                "action": action,
                "objective_semantics": {
                    "exploit": "ensemble_mean_minus_risk_on_epistemic_plus_aleatoric_variance",
                    "diagnostic": "cross_checkpoint_disagreement_proxy_not_calibrated_information_gain",
                    "dual_control": "ensemble_mean_plus_fixed_disagreement_bonus_minus_risk",
                }[action],
                "status": oracle["status"],
                "selected_record_ids": oracle["selected_record_ids"],
                "token_cost": oracle["token_cost"],
                "objective_value": oracle["risk_adjusted_joint_utility_proxy"],
                "exact_oracle": oracle,
            })
        results.append({
            **scenario,
            "status": "alternatives_compiled",
            "excluded_candidate_count": len(records) - len(kept),
            "actions": action_results,
        })

    body = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "governed_dual_control_training_action_recommendation",
        "status": "proposal_only",
        "pool_binding": dict(pool_binding),
        "scoring_binding": dict(scoring_binding),
        "state_binding": dict(state_binding),
        "candidate_capability_support_sha256": support_sha,
        "capability_request_sha256": request_sha,
        "protected_capability_floors": floors,
        "token_budget": token_budget,
        "minimum_source_families": minimum_source_families,
        "information_value_weight": float(information_value_weight),
        "risk_aversion": float(risk_aversion),
        "ensemble_member_count": int(scores["member_count"].item()),
        "ensemble_disagreement_is_calibrated_information_gain": False,
        "scenarios": results,
        "execution": "content_free_action_recommendation_only",
        "authorization_state": "must_recheck_current_governance_before_use",
        "model_mutation_allowed": False,
        "source_payload_read_by_selector": False,
    }
    return {**body, "plan_sha256": _digest(body)}


def verify_dual_control_recommendation(plan: Mapping[str, Any]) -> bool:
    """Verify the content-free plan digest and immutable execution boundary."""
    if not isinstance(plan, Mapping):
        return False
    digest = plan.get("plan_sha256")
    if not _sha(digest):
        return False
    body = dict(plan)
    body.pop("plan_sha256")
    if _digest(body) != digest:
        return False
    return (
        body.get("schema_version") == SCHEMA_VERSION
        and body.get("plan_type") == "governed_dual_control_training_action_recommendation"
        and body.get("status") == "proposal_only"
        and body.get("execution") == "content_free_action_recommendation_only"
        and body.get("authorization_state") == "must_recheck_current_governance_before_use"
        and body.get("model_mutation_allowed") is False
        and body.get("source_payload_read_by_selector") is False
        and body.get("ensemble_disagreement_is_calibrated_information_gain") is False
    )


__all__ = [
    "aggregate_ensemble_predictions", "compile_dual_control_recommendation",
    "verify_dual_control_recommendation",
]
