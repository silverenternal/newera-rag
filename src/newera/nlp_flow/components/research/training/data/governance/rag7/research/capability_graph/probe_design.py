"""Compile governance-feasible, falsification-first causal probe designs on ROCm."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ....runtime.gpu import require_rocm_cuda0


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ARM_FIELDS = {
    "arm_id", "authorization_status", "split", "record_pool_sha256", "snapshot_id",
    "store_generation", "token_cost", "gpu_seconds_per_unit", "protected_lcb",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalize_arms(arms: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(arms, Sequence) or isinstance(arms, (str, bytes)) or not 2 <= len(arms) <= 8:
        raise ValueError("probe design requires between two and eight registered intervention arms")
    normalized = []
    for arm in arms:
        if not isinstance(arm, Mapping) or set(arm) != _ARM_FIELDS:
            raise ValueError("intervention arm fields do not match the frozen evidence contract")
        row = dict(arm)
        if (not isinstance(row["arm_id"], str) or not row["arm_id"].strip()
                or row["authorization_status"] not in {"pass", "deny", "unknown"}
                or row["split"] not in {"train", "development", "validation", "final", "test"}
                or not _valid_sha(row["record_pool_sha256"])
                or not isinstance(row["snapshot_id"], str) or not row["snapshot_id"].strip()):
            raise ValueError("intervention arm identity, split, or source binding is invalid")
        if (isinstance(row["store_generation"], bool)
                or not isinstance(row["store_generation"], int) or row["store_generation"] < 0):
            raise ValueError("store_generation must be a nonnegative integer")
        _positive_int(row["token_cost"], "token_cost")
        for name in ("gpu_seconds_per_unit", "protected_lcb"):
            value = row[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or value < 0
                    or (name == "gpu_seconds_per_unit" and value <= 0)):
                raise ValueError(f"intervention arm {name} must be finite and nonnegative")
        if row["protected_lcb"] > 1:
            raise ValueError("protected capability lower bounds must not exceed one")
        normalized.append(row)
    ids = [row["arm_id"] for row in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("intervention arm IDs must be unique")
    return sorted(normalized, key=lambda row: row["arm_id"])


def _normalize_designs(
    designs: Sequence[Mapping[str, Any]], arm_ids: set[str], *, max_units: int,
) -> list[dict[str, Any]]:
    if not isinstance(designs, Sequence) or isinstance(designs, (str, bytes)) or not designs:
        raise ValueError("at least one candidate probe design is required")
    normalized = []
    for design in designs:
        if not isinstance(design, Mapping) or set(design) != {"design_id", "design_class", "allocation"}:
            raise ValueError("probe design requires exactly design_id, design_class, and allocation")
        design_id, design_class, allocation = (
            design["design_id"], design["design_class"], design["allocation"],
        )
        if (not isinstance(design_id, str) or not design_id.strip()
                or not isinstance(design_class, str) or not design_class.strip()
                or not isinstance(allocation, Mapping) or not allocation):
            raise ValueError("probe design identity or allocation is malformed")
        if not set(allocation).issubset(arm_ids):
            raise ValueError("probe design refers to an unregistered intervention arm")
        counts = {str(key): _positive_int(value, "allocation") for key, value in allocation.items()}
        if sum(counts.values()) > max_units:
            raise ValueError("exact joint-outcome enumeration exceeds the frozen unit limit")
        normalized.append({"design_id": design_id, "design_class": design_class, "allocation": counts})
    if len({row["design_id"] for row in normalized}) != len(normalized):
        raise ValueError("probe design IDs must be unique")
    return sorted(normalized, key=lambda row: row["design_id"])


def _design_likelihood(
    target_probability: torch.Tensor,
    protected_probability: torch.Tensor,
    arm_indices: list[int],
) -> torch.Tensor:
    device = target_probability.device
    outcome_count = 4 ** len(arm_indices)
    outcome_ids = torch.arange(outcome_count, dtype=torch.int64, device=device)
    bit_positions = torch.arange(len(arm_indices), dtype=torch.int64, device=device)
    outcome_codes = torch.div(
        outcome_ids[:, None], 4 ** bit_positions[None, :], rounding_mode="floor",
    ).remainder(4)
    target_outcomes = (outcome_codes & 1).to(target_probability.dtype)
    protected_outcomes = ((outcome_codes >> 1) & 1).to(protected_probability.dtype)
    selected_target = target_probability[:, arm_indices]
    selected_protected = protected_probability[:, arm_indices]
    log_likelihood = (
        target_outcomes[None, :, :] * selected_target[:, None, :].log()
        + (1.0 - target_outcomes[None, :, :]) * torch.log1p(-selected_target[:, None, :])
        + protected_outcomes[None, :, :] * selected_protected[:, None, :].log()
        + (1.0 - protected_outcomes[None, :, :]) * torch.log1p(-selected_protected[:, None, :])
    ).sum(dim=-1)
    return log_likelihood.exp()


def compile_intervention_probe_design(
    *,
    hypothesis_ids: Sequence[str],
    prior: torch.Tensor,
    target_outcome_probability: torch.Tensor,
    protected_outcome_probability: torch.Tensor,
    arms: Sequence[Mapping[str, Any]],
    designs: Sequence[Mapping[str, Any]],
    protected_floor: float,
    token_budget: int,
    gpu_seconds_budget: float,
    minimum_pairwise_separation: float,
    minimum_expected_information_gain: float,
    minimum_hypothesis_prior_mass: float = 0.0,
    maximum_units_per_design: int = 8,
) -> dict[str, Any]:
    """Select a small probe design or return a typed evidence demand.

    Target outcome likelihoods and priors must be GPU tensors on ROCm ``cuda:0``.
    Source eligibility, train-only split, protected floors, token cost, and GPU
    budget are hard constraints. The method is a finite synthetic-design
    compiler; its posterior information values are not claims of calibration.
    """
    device = require_rocm_cuda0(torch, "cuda:0")
    tensors = (prior, target_outcome_probability, protected_outcome_probability)
    if any(not isinstance(tensor, torch.Tensor) or tensor.device != device for tensor in tensors):
        raise RuntimeError("probe posterior and outcome likelihoods must remain on ROCm cuda:0")
    if (prior.ndim != 1 or target_outcome_probability.ndim != 2
            or protected_outcome_probability.ndim != 2
            or target_outcome_probability.shape != protected_outcome_probability.shape
            or target_outcome_probability.shape[0] != prior.numel()):
        raise ValueError("probe hypothesis prior and arm outcome dimensions do not align")
    if any(not tensor.is_floating_point() for tensor in tensors):
        raise ValueError("probe posterior inputs must use floating-point tensors")
    if len(hypothesis_ids) != prior.numel() or len(set(hypothesis_ids)) != len(hypothesis_ids):
        raise ValueError("registered hypothesis IDs must uniquely match the posterior rows")
    if any(not isinstance(item, str) or not item.strip() for item in hypothesis_ids):
        raise ValueError("registered hypothesis IDs must be nonempty strings")
    normalized_arms = _normalize_arms(arms)
    if target_outcome_probability.shape[1] != len(normalized_arms):
        raise ValueError("outcome matrices must have one column per normalized arm")
    if (not bool(torch.isfinite(prior).all().item())
            or bool((prior <= 0).any().item())
            or not bool(torch.isfinite(target_outcome_probability).all().item())
            or not bool(torch.isfinite(protected_outcome_probability).all().item())
            or bool((target_outcome_probability <= 0).any().item())
            or bool((target_outcome_probability >= 1).any().item())
            or bool((protected_outcome_probability <= 0).any().item())
            or bool((protected_outcome_probability >= 1).any().item())):
        raise ValueError("priors and Bernoulli likelihoods must be finite and strictly interior")
    if (not torch.isclose(prior.sum(), torch.ones((), dtype=prior.dtype, device=device), atol=1e-7, rtol=0)
            or prior.numel() < 2):
        raise ValueError("hypothesis prior must be normalized and contain at least two worlds")
    controls = {
        "protected_floor": protected_floor,
        "gpu_seconds_budget": gpu_seconds_budget,
        "minimum_pairwise_separation": minimum_pairwise_separation,
        "minimum_expected_information_gain": minimum_expected_information_gain,
        "minimum_hypothesis_prior_mass": minimum_hypothesis_prior_mass,
    }
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in controls.values()):
        raise ValueError("probe thresholds must be finite numbers")
    if (not 0 <= protected_floor <= 1 or gpu_seconds_budget <= 0 or token_budget < 1
            or minimum_pairwise_separation < 0 or minimum_expected_information_gain < 0
            or not 0 <= minimum_hypothesis_prior_mass < 1):
        raise ValueError("probe feasibility controls are out of range")
    _positive_int(token_budget, "token_budget")
    _positive_int(maximum_units_per_design, "maximum_units_per_design")
    if maximum_units_per_design > 8:
        raise ValueError("exact joint-outcome enumeration is capped at eight randomized units")
    normalized_designs = _normalize_designs(
        designs, {row["arm_id"] for row in normalized_arms},
        max_units=maximum_units_per_design,
    )
    arm_index = {row["arm_id"]: index for index, row in enumerate(normalized_arms)}
    prior_vector = prior.to(dtype=torch.float64)
    likelihoods = target_outcome_probability.to(dtype=torch.float64)
    hypothesis_mask = prior_vector >= minimum_hypothesis_prior_mass
    if int(hypothesis_mask.sum().item()) < 2:
        raise ValueError("minimum prior mass leaves fewer than two live hypotheses")
    live_priors = prior_vector[hypothesis_mask]
    live_priors = live_priors / live_priors.sum()
    scored: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for design in normalized_designs:
        selected_arms = [normalized_arms[arm_index[arm_id]] for arm_id in design["allocation"]]
        reason = None
        if any(row["authorization_status"] != "pass" for row in selected_arms):
            reason = "source_authorization_not_pass"
        elif any(row["split"] != "train" for row in selected_arms):
            reason = "non_train_source_arm"
        elif any(row["protected_lcb"] < protected_floor for row in selected_arms):
            reason = "protected_capability_lower_bound_below_floor"
        elif sum(
            design["allocation"][row["arm_id"]] * row["token_cost"] for row in selected_arms
        ) > token_budget:
            reason = "token_budget_exceeded"
        else:
            estimated_gpu_seconds = sum(
                design["allocation"][row["arm_id"]] * float(row["gpu_seconds_per_unit"])
                for row in selected_arms
            )
            if estimated_gpu_seconds > gpu_seconds_budget:
                reason = "gpu_budget_exceeded"
        if reason is not None:
            rejected.append({"design_id": design["design_id"], "reason": reason})
            continue

        arm_indices = [
            arm_index[arm_id]
            for arm_id in sorted(design["allocation"])
            for _ in range(design["allocation"][arm_id])
        ]
        protected_likelihoods = protected_outcome_probability.to(dtype=torch.float64)
        likelihood = _design_likelihood(likelihoods, protected_likelihoods, arm_indices)
        live_likelihood = likelihood[hypothesis_mask]
        outcome_probability = live_priors @ live_likelihood
        posterior = live_priors[:, None] * live_likelihood / outcome_probability[None, :]
        expected_posterior_entropy = -(
            outcome_probability * (posterior * posterior.clamp_min(1e-300).log()).sum(dim=0)
        ).sum()
        prior_entropy = -(live_priors * live_priors.log()).sum()
        information_gain = (prior_entropy - expected_posterior_entropy).clamp_min(0.0)
        pair_distances = []
        live_indices = torch.nonzero(hypothesis_mask, as_tuple=False).flatten()
        world_likelihoods = likelihood[live_indices]
        for left in range(world_likelihoods.shape[0]):
            for right in range(left + 1, world_likelihoods.shape[0]):
                coefficient = torch.sqrt(world_likelihoods[left] * world_likelihoods[right]).sum()
                pair_distances.append((
                    (1.0 - coefficient).clamp_min(0.0),
                    int(live_indices[left].item()),
                    int(live_indices[right].item()),
                ))
        worst_case_separation = torch.stack([row[0] for row in pair_distances]).min()
        worst_value = float(worst_case_separation.item())
        least_separable_pairs = [
            {"hypothesis_a": hypothesis_ids[left], "hypothesis_b": hypothesis_ids[right],
             "bhattacharyya_distance": float(distance.item())}
            for distance, left, right in pair_distances
            if abs(float(distance.item()) - worst_value) <= 1e-12
        ]
        estimated_gpu_seconds = sum(
            design["allocation"][row["arm_id"]] * float(row["gpu_seconds_per_unit"])
            for row in selected_arms
        )
        token_cost = sum(
            design["allocation"][row["arm_id"]] * row["token_cost"] for row in selected_arms
        )
        scored.append({
            "design_id": design["design_id"],
            "design_class": design["design_class"],
            "allocation": design["allocation"],
            "assignment_propensity_by_arm": {
                arm_id: count / sum(design["allocation"].values())
                for arm_id, count in sorted(design["allocation"].items())
            },
            "total_units": sum(design["allocation"].values()),
            "token_cost": token_cost,
            "estimated_gpu_seconds": estimated_gpu_seconds,
            "expected_information_gain_nats": float(information_gain.item()),
            "minimum_pairwise_bhattacharyya_distance": worst_value,
            "least_separable_hypothesis_pairs": least_separable_pairs,
        })

    sufficient = [row for row in scored if (
        row["expected_information_gain_nats"] >= minimum_expected_information_gain
        and row["minimum_pairwise_bhattacharyya_distance"] >= minimum_pairwise_separation
    )]
    selected = sorted(
        sufficient,
        key=lambda row: (
            -row["minimum_pairwise_bhattacharyya_distance"],
            -row["expected_information_gain_nats"] / max(row["estimated_gpu_seconds"], 1e-12),
            row["estimated_gpu_seconds"],
            row["design_id"],
        ),
    )
    if selected:
        status = "proposal_ready"
        selection = selected[0]
        demand = None
    else:
        status = "request_more_evidence"
        selection = None
        unresolved_pairs = {
            (row["hypothesis_a"], row["hypothesis_b"])
            for design in scored
            if design["minimum_pairwise_bhattacharyya_distance"] < minimum_pairwise_separation
            for row in design["least_separable_hypothesis_pairs"]
        }
        reason_codes = {row["reason"] for row in rejected}
        reason_codes.add("no_safe_design_meets_discrimination_threshold")
        demand = {
            "reason_codes": sorted(reason_codes),
            "unresolved_hypothesis_pairs": [
                {"hypothesis_a": left, "hypothesis_b": right}
                for left, right in sorted(unresolved_pairs)
            ],
            "minimum_pairwise_separation": minimum_pairwise_separation,
            "minimum_expected_information_gain_nats": minimum_expected_information_gain,
            "required_action": "provide_a_new_authorized_safe_arm_or_calibrated_outcome_evidence",
        }

    source_manifest = [
        {key: row[key] for key in sorted(_ARM_FIELDS)} for row in normalized_arms
    ]
    evidence_digest = _digest({
        "hypothesis_ids": list(hypothesis_ids),
        "prior": [float(value) for value in prior_vector.tolist()],
        "target_outcome_probability": likelihoods.tolist(),
        "protected_outcome_probability": protected_likelihoods.tolist(),
        "source_manifest": source_manifest,
        "designs": normalized_designs,
        "controls": {key: float(value) for key, value in controls.items()},
        "token_budget": token_budget,
        "maximum_units_per_design": maximum_units_per_design,
    })
    return {
        "schema_version": "newera-rag7-governed-intervention-probe-v1",
        "status": status,
        "device": "cuda:0",
        "hypothesis_ids": list(hypothesis_ids),
        "evidence_digest": evidence_digest,
        "selected_design": selection,
        "feasible_designs_ranked": selected,
        "scored_designs": sorted(scored, key=lambda row: row["design_id"]),
        "rejected_designs": rejected,
        "evidence_demand": demand,
        "authorization_changed": False,
        "training_started": False,
        "kgraph_written": False,
        "final_or_test_accessed": False,
    }
