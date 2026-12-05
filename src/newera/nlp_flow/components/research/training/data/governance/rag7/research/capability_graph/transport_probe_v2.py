"""Select capability probes with joint cross-environment mechanism evidence."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ....runtime.gpu import require_rocm_cuda0
from .probe_design_v2 import compile_intervention_probe_design_v2
from .transport_probe import classify_environmental_edge


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _joint_likelihood(
    *,
    target: torch.Tensor,
    protected: torch.Tensor,
    arm_indices: list[int],
    maximum_joint_outcome_states: int,
) -> torch.Tensor:
    """Enumerate joint likelihoods over registered environments on the GPU."""
    environment_count, hypothesis_count, _arm_count = target.shape
    units_per_environment = len(arm_indices)
    state_count = 4 ** (environment_count * units_per_environment)
    if state_count > maximum_joint_outcome_states:
        raise ValueError("joint environment outcome space exceeds the frozen exact-enumeration cap")
    device = target.device
    outcome_ids = torch.arange(state_count, dtype=torch.int64, device=device)
    positions = torch.arange(
        environment_count * units_per_environment, dtype=torch.int64, device=device,
    )
    outcome_codes = torch.div(
        outcome_ids[:, None], 4 ** positions[None, :], rounding_mode="floor",
    ).remainder(4)
    joint_log_likelihood = torch.zeros(
        (hypothesis_count, state_count), dtype=torch.float64, device=device,
    )
    for environment_index in range(environment_count):
        start = environment_index * units_per_environment
        block = outcome_codes[:, start:start + units_per_environment]
        target_bits = (block & 1).to(torch.float64)
        protected_bits = ((block >> 1) & 1).to(torch.float64)
        target_probability = target[environment_index, :, arm_indices].to(torch.float64)
        protected_probability = protected[environment_index, :, arm_indices].to(torch.float64)
        joint_log_likelihood += (
            target_bits[None, :, :] * target_probability[:, None, :].log()
            + (1.0 - target_bits[None, :, :])
            * torch.log1p(-target_probability[:, None, :])
            + protected_bits[None, :, :] * protected_probability[:, None, :].log()
            + (1.0 - protected_bits[None, :, :])
            * torch.log1p(-protected_probability[:, None, :])
        ).sum(dim=-1)
    return joint_log_likelihood.exp()


def _joint_information_and_separation(
    likelihood: torch.Tensor,
    prior: torch.Tensor,
    hypothesis_ids: Sequence[str],
) -> tuple[float, float, list[dict[str, Any]]]:
    live_prior = prior.to(dtype=torch.float64)
    outcome_probability = live_prior @ likelihood
    posterior = live_prior[:, None] * likelihood / outcome_probability[None, :]
    expected_entropy = -(
        outcome_probability * (posterior * posterior.clamp_min(1e-300).log()).sum(dim=0)
    ).sum()
    prior_entropy = -(live_prior * live_prior.log()).sum()
    information_gain = float((prior_entropy - expected_entropy).clamp_min(0.0).item())
    if information_gain < 1e-12:
        information_gain = 0.0
    pair_distances = []
    for left in range(len(hypothesis_ids)):
        for right in range(left + 1, len(hypothesis_ids)):
            coefficient = torch.sqrt(likelihood[left] * likelihood[right]).sum()
            distance = max(0.0, 1.0 - float(coefficient.item()))
            if distance < 1e-12:
                distance = 0.0
            pair_distances.append((distance, left, right))
    minimum = min(row[0] for row in pair_distances)
    least_separable = [
        {"hypothesis_a": hypothesis_ids[left], "hypothesis_b": hypothesis_ids[right],
         "bhattacharyya_distance": distance}
        for distance, left, right in pair_distances if abs(distance - minimum) <= 1e-12
    ]
    return information_gain, minimum, least_separable


def compile_environment_robust_probe(
    *,
    environment_ids: Sequence[str],
    hypothesis_ids: Sequence[str],
    prior: torch.Tensor,
    target_outcome_probability: torch.Tensor,
    protected_outcome_probability: torch.Tensor,
    protected_lcb_by_environment: torch.Tensor,
    arms: Sequence[Mapping[str, Any]],
    designs: Sequence[Mapping[str, Any]],
    protected_floor: float,
    token_budget: int,
    gpu_seconds_budget: float,
    minimum_joint_pairwise_separation: float,
    minimum_joint_information_gain: float,
    minimum_hypothesis_prior_mass: float = 0.0,
    maximum_units_per_design: int = 8,
    maximum_joint_outcome_states: int = 65_536,
) -> dict[str, Any]:
    """Choose a design using joint mechanism evidence across registered environments.

    Candidate mechanism likelihoods are combined across environments, allowing
    environment-specific mechanisms to be identified from the strata where they
    differ. Protected lower bounds are still checked in every environment, and
    post-training effect decisions remain stratified. This compiler only ranks
    designs; it does not assign units, authorize a source, train, or update KGraph.
    """
    device = require_rocm_cuda0(torch, "cuda:0")
    tensors = (prior, target_outcome_probability, protected_outcome_probability,
               protected_lcb_by_environment)
    if any(not isinstance(tensor, torch.Tensor) or tensor.device != device for tensor in tensors):
        raise RuntimeError("environment probe tensors must remain on ROCm cuda:0")
    if (not isinstance(environment_ids, Sequence) or isinstance(environment_ids, (str, bytes))
            or not 2 <= len(environment_ids) <= 8
            or any(not isinstance(item, str) or not item.strip() for item in environment_ids)
            or len(set(environment_ids)) != len(environment_ids)):
        raise ValueError("environment IDs must be two to eight unique nonempty labels")
    if (not isinstance(hypothesis_ids, Sequence) or len(hypothesis_ids) < 2
            or len(set(hypothesis_ids)) != len(hypothesis_ids)
            or any(not isinstance(item, str) or not item.strip() for item in hypothesis_ids)):
        raise ValueError("hypothesis IDs must uniquely identify at least two mechanisms")
    if len(arms) < 2 or len(arms) > 8:
        raise ValueError("environment probe requires between two and eight registered arms")
    arm_ids = [row.get("arm_id") for row in arms]
    if arm_ids != sorted(arm_ids) or len(set(arm_ids)) != len(arm_ids):
        raise ValueError("arm order must be unique and canonical for every environment matrix")
    expected_shape = (len(environment_ids), len(hypothesis_ids), len(arms))
    if (target_outcome_probability.shape != expected_shape
            or protected_outcome_probability.shape != expected_shape
            or protected_lcb_by_environment.shape != (len(environment_ids), len(arms))):
        raise ValueError("environment, hypothesis, and arm dimensions do not align")
    if any(not tensor.is_floating_point() for tensor in tensors):
        raise ValueError("environment probe tensors must be floating point")
    if (not bool(torch.isfinite(target_outcome_probability).all().item())
            or not bool(torch.isfinite(protected_outcome_probability).all().item())
            or not bool(torch.isfinite(protected_lcb_by_environment).all().item())
            or bool((target_outcome_probability <= 0).any().item())
            or bool((target_outcome_probability >= 1).any().item())
            or bool((protected_outcome_probability <= 0).any().item())
            or bool((protected_outcome_probability >= 1).any().item())
            or bool((protected_lcb_by_environment < 0).any().item())
            or bool((protected_lcb_by_environment > 1).any().item())):
        raise ValueError("environment likelihoods or protected lower bounds are out of range")
    thresholds = (protected_floor, gpu_seconds_budget,
                  minimum_joint_pairwise_separation,
                  minimum_joint_information_gain,
                  minimum_hypothesis_prior_mass)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in thresholds):
        raise ValueError("environment probe thresholds must be finite numbers")
    if (not 0 <= protected_floor <= 1 or gpu_seconds_budget <= 0
            or minimum_joint_pairwise_separation < 0
            or minimum_joint_information_gain < 0
            or not 0 <= minimum_hypothesis_prior_mass < 1):
        raise ValueError("environment probe thresholds are out of range")
    if (isinstance(maximum_joint_outcome_states, bool)
            or not isinstance(maximum_joint_outcome_states, int)
            or maximum_joint_outcome_states < 1):
        raise ValueError("maximum_joint_outcome_states must be a positive integer")

    conservative_arms = []
    minimum_lcb = protected_lcb_by_environment.min(dim=0).values
    for index, arm in enumerate(arms):
        conservative_arms.append({**dict(arm), "protected_lcb": float(minimum_lcb[index].item())})

    per_environment: dict[str, dict[str, Any]] = {}
    for index, environment_id in enumerate(environment_ids):
        per_environment[environment_id] = compile_intervention_probe_design_v2(
            hypothesis_ids=hypothesis_ids,
            prior=prior,
            target_outcome_probability=target_outcome_probability[index],
            protected_outcome_probability=protected_outcome_probability[index],
            arms=conservative_arms,
            designs=designs,
            protected_floor=protected_floor,
            token_budget=token_budget,
            gpu_seconds_budget=gpu_seconds_budget,
            minimum_pairwise_separation=0.0,
            minimum_expected_information_gain=0.0,
            minimum_hypothesis_prior_mass=minimum_hypothesis_prior_mass,
            maximum_units_per_design=maximum_units_per_design,
        )

    by_environment = {
        environment_id: {
            row["design_id"]: row
            for row in result["scored_designs"]
        }
        for environment_id, result in per_environment.items()
    }
    common_design_ids = set.intersection(*(set(rows) for rows in by_environment.values()))
    robust_scores = []
    design_by_id = {row["design_id"]: row for row in designs}
    rejected_for_joint_cap: list[dict[str, str]] = []
    for design_id in sorted(common_design_ids):
        rows = {environment_id: by_environment[environment_id][design_id]
                for environment_id in environment_ids}
        representative = rows[environment_ids[0]]
        design = design_by_id[design_id]
        arm_indices = [
            arm_ids.index(arm_id)
            for arm_id in sorted(design["allocation"])
            for _ in range(design["allocation"][arm_id])
        ]
        try:
            joint_likelihood = _joint_likelihood(
                target=target_outcome_probability,
                protected=protected_outcome_probability,
                arm_indices=arm_indices,
                maximum_joint_outcome_states=maximum_joint_outcome_states,
            )
        except ValueError:
            rejected_for_joint_cap.append({
                "design_id": design_id,
                "reason": "joint_environment_outcome_space_exceeds_exact_enumeration_cap",
            })
            continue
        joint_information, joint_separation, joint_pairs = _joint_information_and_separation(
            joint_likelihood, prior, hypothesis_ids,
        )
        robust_scores.append({
            "design_id": design_id,
            "design_class": representative["design_class"],
            "allocation": representative["allocation"],
            "assignment_propensity_by_arm": representative["assignment_propensity_by_arm"],
            "total_units": representative["total_units"],
            "token_cost": representative["token_cost"],
            "estimated_gpu_seconds": representative["estimated_gpu_seconds"],
            "minimum_environment_information_gain_nats": min(
                rows[environment_id]["expected_information_gain_nats"]
                for environment_id in environment_ids
            ),
            "minimum_environment_pairwise_separation": min(
                rows[environment_id]["minimum_pairwise_bhattacharyya_distance"]
                for environment_id in environment_ids
            ),
            "joint_expected_information_gain_nats": joint_information,
            "joint_minimum_pairwise_bhattacharyya_distance": joint_separation,
            "joint_least_separable_hypothesis_pairs": joint_pairs,
            "environment_scores": {
                environment_id: {
                    "expected_information_gain_nats": rows[environment_id][
                        "expected_information_gain_nats"],
                    "minimum_pairwise_bhattacharyya_distance": rows[environment_id][
                        "minimum_pairwise_bhattacharyya_distance"],
                    "least_separable_hypothesis_pairs": rows[environment_id][
                        "least_separable_hypothesis_pairs"],
                }
                for environment_id in environment_ids
            },
        })

    sufficient = [row for row in robust_scores if (
        row["joint_expected_information_gain_nats"] >= minimum_joint_information_gain
        and row["joint_minimum_pairwise_bhattacharyya_distance"]
        >= minimum_joint_pairwise_separation
    )]
    selected = sorted(sufficient, key=lambda row: (
        -row["joint_minimum_pairwise_bhattacharyya_distance"],
        -row["joint_expected_information_gain_nats"]
        / max(row["estimated_gpu_seconds"], 1e-12),
        row["estimated_gpu_seconds"],
        row["design_id"],
    ))
    rejected = {
        environment_id: result["rejected_designs"]
        for environment_id, result in per_environment.items()
    }
    status = "proposal_ready" if selected else "request_more_evidence"
    evidence_demand = None
    if not selected:
        best = min(robust_scores, key=lambda row: (
            -row["joint_minimum_pairwise_bhattacharyya_distance"],
            -row["joint_expected_information_gain_nats"]
            / max(row["estimated_gpu_seconds"], 1e-12),
            row["estimated_gpu_seconds"],
            row["design_id"],
        )) if robust_scores else None
        evidence_demand = {
            "best_feasible_design_id": best["design_id"] if best else None,
            "joint_minimum_pairwise_separation": (
                best["joint_minimum_pairwise_bhattacharyya_distance"] if best else None
            ),
            "joint_expected_information_gain_nats": (
                best["joint_expected_information_gain_nats"] if best else None
            ),
            "unresolved_hypothesis_pairs": (
                best["joint_least_separable_hypothesis_pairs"] if best else []
            ),
            "joint_outcome_cap_rejections": rejected_for_joint_cap,
            "required_action": (
                "provide_authorized_environment_coverage_or_calibrated_outcome_evidence"
            ),
        }

    source_manifest = [dict(row) for row in conservative_arms]
    evidence_digest = _digest({
        "environment_ids": list(environment_ids),
        "hypothesis_ids": list(hypothesis_ids),
        "prior": prior.to(dtype=torch.float64).tolist(),
        "target_outcome_probability": target_outcome_probability.to(dtype=torch.float64).tolist(),
        "protected_outcome_probability": protected_outcome_probability.to(dtype=torch.float64).tolist(),
        "protected_lcb_by_environment": protected_lcb_by_environment.to(dtype=torch.float64).tolist(),
        "source_manifest": source_manifest,
        "designs": list(designs),
        "protected_floor": float(protected_floor),
        "token_budget": token_budget,
        "gpu_seconds_budget": float(gpu_seconds_budget),
        "minimum_joint_pairwise_separation": float(minimum_joint_pairwise_separation),
        "minimum_joint_information_gain": float(minimum_joint_information_gain),
        "maximum_joint_outcome_states": maximum_joint_outcome_states,
    })
    return {
        "schema_version": "newera-rag7-environment-robust-probe-v2",
        "status": status,
        "device": "cuda:0",
        "environment_ids": list(environment_ids),
        "hypothesis_ids": list(hypothesis_ids),
        "evidence_digest": evidence_digest,
        "selected_design": selected[0] if selected else None,
        "robust_designs_ranked": selected,
        "robust_design_scores": sorted(robust_scores, key=lambda row: row["design_id"]),
        "joint_outcome_cap_rejections": rejected_for_joint_cap,
        "rejected_designs_by_environment": rejected,
        "per_environment": {
            environment_id: {
                "evidence_digest": result["evidence_digest"],
                "scored_designs": result["scored_designs"],
            }
            for environment_id, result in per_environment.items()
        },
        "evidence_demand": evidence_demand,
        "authorization_changed": False,
        "assignment_performed": False,
        "training_started": False,
        "kgraph_written": False,
        "final_or_test_accessed": False,
    }


__all__ = ["classify_environmental_edge", "compile_environment_robust_probe"]
