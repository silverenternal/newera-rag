"""Select capability probes robust to registered environment heterogeneity."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ....runtime.gpu import require_rocm_cuda0
from .probe_design_v2 import compile_intervention_probe_design_v2


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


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
    minimum_worst_environment_separation: float,
    minimum_worst_environment_information_gain: float,
    minimum_hypothesis_prior_mass: float = 0.0,
    maximum_units_per_design: int = 8,
) -> dict[str, Any]:
    """Choose one design that separates mechanisms in every registered environment.

    The first tensor dimension indexes environments. Selection uses the minimum
    information gain and minimum pairwise separation across environments. The
    protected lower-bound tensor is also checked per environment; no pooled
    effect or floor can compensate for a failing stratum. This compiler only
    ranks designs. It does not assign units, authorize a source, train, or update
    KGraph.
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
                  minimum_worst_environment_separation,
                  minimum_worst_environment_information_gain,
                  minimum_hypothesis_prior_mass)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) for value in thresholds):
        raise ValueError("environment probe thresholds must be finite numbers")
    if (not 0 <= protected_floor <= 1 or gpu_seconds_budget <= 0
            or minimum_worst_environment_separation < 0
            or minimum_worst_environment_information_gain < 0
            or not 0 <= minimum_hypothesis_prior_mass < 1):
        raise ValueError("environment probe thresholds are out of range")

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
    for design_id in sorted(common_design_ids):
        rows = {environment_id: by_environment[environment_id][design_id]
                for environment_id in environment_ids}
        representative = rows[environment_ids[0]]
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
        row["minimum_environment_information_gain_nats"]
        >= minimum_worst_environment_information_gain
        and row["minimum_environment_pairwise_separation"]
        >= minimum_worst_environment_separation
    )]
    selected = sorted(sufficient, key=lambda row: (
        -row["minimum_environment_pairwise_separation"],
        -row["minimum_environment_information_gain_nats"]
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
            -row["minimum_environment_pairwise_separation"],
            -row["minimum_environment_information_gain_nats"]
            / max(row["estimated_gpu_seconds"], 1e-12),
            row["estimated_gpu_seconds"],
            row["design_id"],
        )) if robust_scores else None
        failing = [] if best is None else [
            environment_id for environment_id in environment_ids
            if (best["environment_scores"][environment_id][
                    "minimum_pairwise_bhattacharyya_distance"]
                < minimum_worst_environment_separation
                or best["environment_scores"][environment_id][
                    "expected_information_gain_nats"]
                < minimum_worst_environment_information_gain)
        ]
        evidence_demand = {
            "best_feasible_design_id": best["design_id"] if best else None,
            "failing_environment_ids": failing,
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
        "minimum_worst_environment_separation": float(minimum_worst_environment_separation),
        "minimum_worst_environment_information_gain": float(minimum_worst_environment_information_gain),
    })
    return {
        "schema_version": "newera-rag7-environment-robust-probe-v1",
        "status": status,
        "device": "cuda:0",
        "environment_ids": list(environment_ids),
        "hypothesis_ids": list(hypothesis_ids),
        "evidence_digest": evidence_digest,
        "selected_design": selected[0] if selected else None,
        "robust_designs_ranked": selected,
        "robust_design_scores": sorted(robust_scores, key=lambda row: row["design_id"]),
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


def classify_environmental_edge(
    *,
    environment_results: Sequence[Mapping[str, Any]],
    minimum_target_effect: float,
    protected_floor: float,
) -> dict[str, Any]:
    """Route measured strata without allowing pooled averages to hide a failure."""
    if (not isinstance(environment_results, Sequence) or isinstance(environment_results, (str, bytes))
            or not 2 <= len(environment_results) <= 8):
        raise ValueError("edge review requires two to eight registered environment results")
    for value in (minimum_target_effect, protected_floor):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or not 0 <= value <= 1):
            raise ValueError("edge effect and protection thresholds must be within [0, 1]")
    rows = []
    seen = set()
    for item in environment_results:
        if not isinstance(item, Mapping) or set(item) != {
            "environment_id", "target_effect_ci", "protected_capability_lcb",
        }:
            raise ValueError("environment result fields do not match the frozen edge-review contract")
        environment_id, interval = item["environment_id"], item["target_effect_ci"]
        if (not isinstance(environment_id, str) or not environment_id.strip()
                or environment_id in seen or not isinstance(interval, Sequence)
                or isinstance(interval, (str, bytes)) or len(interval) != 2):
            raise ValueError("environment result identity or confidence interval is malformed")
        seen.add(environment_id)
        low, high, protected_lcb = (*interval, item["protected_capability_lcb"])
        if (any(isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or not -1 <= value <= 1
                for value in (low, high))
                or isinstance(protected_lcb, bool)
                or not isinstance(protected_lcb, (int, float))
                or not math.isfinite(float(protected_lcb)) or not 0 <= protected_lcb <= 1
                or low > high):
            raise ValueError("environment effect interval or protected bound is invalid")
        if protected_lcb < protected_floor:
            state = "protected_harm"
        elif low >= minimum_target_effect:
            state = "supported"
        elif high < minimum_target_effect:
            state = "refuted"
        else:
            state = "inconclusive"
        rows.append({
            "environment_id": environment_id,
            "target_effect_ci": [float(low), float(high)],
            "protected_capability_lcb": float(protected_lcb),
            "state": state,
        })
    states = [row["state"] for row in rows]
    if "protected_harm" in states:
        status = "safety_hold"
    elif all(state == "supported" for state in states):
        status = "support_candidate"
    elif "supported" in states and "refuted" in states:
        status = "local_only"
    elif all(state == "refuted" for state in states):
        status = "reject_candidate"
    else:
        status = "request_more_evidence"
    return {
        "schema_version": "newera-rag7-environmental-edge-review-v1",
        "status": status,
        "environment_results": rows,
        "supported_environment_ids": [row["environment_id"] for row in rows if row["state"] == "supported"],
        "refuted_environment_ids": [row["environment_id"] for row in rows if row["state"] == "refuted"],
        "inconclusive_environment_ids": [
            row["environment_id"] for row in rows if row["state"] == "inconclusive"
        ],
        "safety_hold_environment_ids": [
            row["environment_id"] for row in rows if row["state"] == "protected_harm"
        ],
        "graph_write_authorized": False,
    }


__all__ = ["classify_environmental_edge", "compile_environment_robust_probe"]
