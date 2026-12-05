"""GPU-only causal utility critic and auditable randomized-outcome estimators.

The neural model is restricted to ROCm ``cuda:0``. The statistical helpers are
device-independent so an independent auditor can recompute reports without
loading training tensors or source text.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0


@dataclass(frozen=True)
class CausalUtilityPrediction:
    """Action-conditional utility, risk, and compute-cost predictions."""

    utility_mean: torch.Tensor
    utility_variance: torch.Tensor
    risk_probability: torch.Tensor
    gpu_cost_mean: torch.Tensor


class RAG7CausalUtilityCritic(nn.Module):
    """Predict potential utility/risk/cost for actions under a governed state."""

    def __init__(self, *, context_features: int, action_count: int, hidden_size: int = 96):
        super().__init__()
        if context_features <= 0 or action_count < 2 or hidden_size <= 0:
            raise ValueError("context and action dimensions must be positive; at least two actions are required")
        self.context_features = context_features
        self.action_count = action_count
        self.context_encoder = nn.Sequential(
            nn.Linear(context_features, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.action_embedding = nn.Embedding(action_count, hidden_size)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
        )
        self.utility_head = nn.Linear(hidden_size, 1)
        self.log_variance_head = nn.Linear(hidden_size, 1)
        self.risk_head = nn.Linear(hidden_size, 1)
        self.log_gpu_cost_head = nn.Linear(hidden_size, 1)

    def forward(self, context: torch.Tensor, action_ids: torch.Tensor) -> CausalUtilityPrediction:
        device = require_rocm_cuda0(torch, "cuda:0")
        require_model_on_rocm_cuda0(torch, self, name="RAG7 causal utility critic")
        if context.device != device or action_ids.device != device:
            raise RuntimeError("critic inputs must remain on ROCm cuda:0; CPU fallback is disabled")
        if context.ndim != 2 or context.shape[1] != self.context_features:
            raise ValueError("context must have shape [observations,context_features]")
        if action_ids.shape != (context.shape[0],) or action_ids.dtype != torch.long:
            raise ValueError("action_ids must be int64 with one registered action per observation")
        if (not bool(torch.isfinite(context).all().item())
                or bool((action_ids < 0).any().item())
                or bool((action_ids >= self.action_count).any().item())):
            raise ValueError("critic context must be finite and action IDs must be in range")
        hidden = self.fusion(torch.cat((self.context_encoder(context), self.action_embedding(action_ids)), dim=-1))
        variance = F.softplus(self.log_variance_head(hidden).squeeze(-1)) + 1e-5
        return CausalUtilityPrediction(
            utility_mean=self.utility_head(hidden).squeeze(-1),
            utility_variance=variance,
            risk_probability=torch.sigmoid(self.risk_head(hidden).squeeze(-1)),
            gpu_cost_mean=F.softplus(self.log_gpu_cost_head(hidden).squeeze(-1)),
        )


def build_gpu_causal_utility_critic(
    *, context_features: int, action_count: int, hidden_size: int = 96,
) -> RAG7CausalUtilityCritic:
    """Create the critic only after the fail-closed ROCm ``cuda:0`` gate."""
    device = require_rocm_cuda0(torch, "cuda:0")
    model = RAG7CausalUtilityCritic(
        context_features=context_features, action_count=action_count, hidden_size=hidden_size,
    ).to(device)
    require_model_on_rocm_cuda0(torch, model, name="RAG7 causal utility critic")
    return model


def causal_critic_loss(
    prediction: CausalUtilityPrediction,
    *, utility_target: torch.Tensor,
    risk_target: torch.Tensor,
    gpu_cost_target: torch.Tensor,
    sample_weight: torch.Tensor,
) -> torch.Tensor:
    """Propensity-weighted heteroscedastic utility/risk/cost training loss."""
    tensors = (prediction.utility_mean, prediction.utility_variance, prediction.risk_probability,
               prediction.gpu_cost_mean, utility_target, risk_target, gpu_cost_target, sample_weight)
    if any(value.device != prediction.utility_mean.device for value in tensors):
        raise RuntimeError("critic targets and weights must remain on the model device")
    shape = prediction.utility_mean.shape
    if any(value.shape != shape for value in tensors):
        raise ValueError("critic predictions, targets, and weights must have identical one-dimensional shape")
    if (any(not bool(torch.isfinite(value).all().item()) for value in tensors)
            or bool((sample_weight <= 0).any().item())
            or bool((risk_target < 0).any().item()) or bool((risk_target > 1).any().item())
            or bool((gpu_cost_target <= 0).any().item())):
        raise ValueError("critic targets must be finite, risks in [0,1], costs positive, and weights positive")
    weights = sample_weight / sample_weight.mean()
    utility_nll = 0.5 * (
        (utility_target - prediction.utility_mean).square() / prediction.utility_variance
        + prediction.utility_variance.log()
    )
    risk_bce = F.binary_cross_entropy(prediction.risk_probability, risk_target, reduction="none")
    cost_error = F.smooth_l1_loss(prediction.gpu_cost_mean.log(), gpu_cost_target.log(), reduction="none")
    return (weights * (utility_nll + risk_bce + cost_error)).mean()


def validate_randomized_outcomes(
    rows: Sequence[Mapping[str, Any]], *, action_count: int,
    minimum_probability: float = 1e-6,
) -> dict[str, Any]:
    """Validate content-free logged assignments and report overlap before OPE."""
    if action_count < 2 or not rows:
        raise ValueError("randomized outcome validation needs rows and at least two actions")
    required = {"unit_id", "source_family", "action", "outcome", "propensity", "tokens", "initial_state_sha256"}
    unit_ids: set[str] = set()
    counts = [0] * action_count
    probabilities: list[float] = []
    family_counts: dict[str, int] = {}
    for row in rows:
        if required - row.keys():
            raise ValueError(f"randomized outcome row is missing fields: {sorted(required - row.keys())}")
        unit_id, family = row["unit_id"], row["source_family"]
        action, outcome, propensity, tokens = row["action"], row["outcome"], row["propensity"], row["tokens"]
        if not isinstance(unit_id, str) or not unit_id or unit_id in unit_ids:
            raise ValueError("randomized outcome unit IDs must be unique nonempty strings")
        if not isinstance(family, str) or not family or not isinstance(row["initial_state_sha256"], str):
            raise ValueError("source family and initial-state digest are required")
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < action_count:
            raise ValueError("logged action is outside the preregistered action set")
        if isinstance(outcome, bool) or not isinstance(outcome, (int, float)) or not math.isfinite(outcome):
            raise ValueError("observed outcome must be finite numeric data")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            raise ValueError("realized token budget must be a positive integer")
        if isinstance(propensity, bool) or not isinstance(propensity, (int, float)) or not math.isfinite(propensity):
            raise ValueError("logged assignment propensity must be finite")
        if not minimum_probability <= propensity <= 1.0:
            raise ValueError("logged propensity violates the preregistered positivity bound")
        if row.get("randomized") is not True or row.get("authorization_gate_passed") is not True:
            raise PermissionError("only randomized actions after the hard authorization gate are admissible")
        unit_ids.add(unit_id)
        counts[action] += 1
        probabilities.append(float(propensity))
        family_counts[family] = family_counts.get(family, 0) + 1
    if min(counts) == 0:
        raise ValueError("the randomized log contains no observed outcome for at least one preregistered action")
    return {
        "status": "pass",
        "observations": len(rows),
        "source_families": len(family_counts),
        "observations_per_action": counts,
        "minimum_logged_propensity": min(probabilities),
        "maximum_logged_propensity": max(probabilities),
        "minimum_action_count": min(counts),
        "families_per_action_max_imbalance": max(
            abs(sum(1 for row in rows if row["source_family"] == family and row["action"] == action)
                - sum(1 for row in rows if row["source_family"] == family and row["action"] != action))
            for family in family_counts for action in range(action_count)
        ),
    }


def paired_effect_report(
    rows: Sequence[Mapping[str, Any]], *, treatment: str, control: str,
    metric_direction: str = "higher_is_better", bootstrap_replicates: int = 4000,
    randomization_replicates: int = 100_000, seed: int = 20261111,
) -> dict[str, Any]:
    """Estimate a verified half-probability matched effect with cluster CI and RI.

    Pair inclusion requires exactly one randomized treatment and control unit.
    With one-half marginal assignment probabilities, the within-pair orientation
    is exchangeable; unequal propensities are rejected instead of analyzed with
    an unweighted paired mean. Assignment events must be verified before rows
    reach this statistical layer.
    """
    if (not isinstance(treatment, str) or not treatment.strip()
            or not isinstance(control, str) or not control.strip() or treatment == control):
        raise ValueError("paired effect report requires two distinct registered arms")
    if metric_direction not in {"higher_is_better", "lower_is_better"}:
        raise ValueError("metric_direction must be higher_is_better or lower_is_better")
    if (isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int)
            or bootstrap_replicates < 100):
        raise ValueError("at least 100 family-cluster bootstrap replicates are required")
    if (isinstance(randomization_replicates, bool) or not isinstance(randomization_replicates, int)
            or randomization_replicates < 100):
        raise ValueError("at least 100 randomization replicates are required")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("paired effect seed must be an integer")
    required = {
        "experiment_id", "unit_id", "pair_id", "source_family", "arm", "outcome",
        "assignment_probability", "randomized", "authorization_gate_passed", "tokens",
        "token_budget", "initial_state_sha256", "evaluation_suite_sha256", "governance_snapshot_id", "pool_id",
        "preregistration_sha256", "assignment_id", "assignment_event_sha256", "metric_name",
        "metric_direction",
    }
    if not rows or any(not isinstance(row, Mapping) or required - row.keys() for row in rows):
        raise ValueError("paired outcomes are empty or omit required assignment/control bindings")
    experiment_ids = {row["experiment_id"] for row in rows}
    if (len(experiment_ids) != 1 or any(not isinstance(item, str) or not item.strip()
                                         for item in experiment_ids)):
        raise ValueError("one paired report must contain exactly one registered experiment")
    pairs: dict[str, dict[str, Mapping[str, Any]]] = {}
    seen_units: set[str] = set()
    seen_assignment_ids: set[str] = set()
    seen_assignment_hashes: set[str] = set()
    sha_fields = (
        "initial_state_sha256", "evaluation_suite_sha256", "preregistration_sha256",
        "assignment_event_sha256",
    )
    for row in rows:
        pair_id, arm = row.get("pair_id"), row.get("arm")
        unit_id = row.get("unit_id")
        if not isinstance(pair_id, str) or not pair_id or arm not in {treatment, control}:
            raise ValueError("every paired outcome must identify a registered pair and arm")
        if not isinstance(unit_id, str) or not unit_id or unit_id in seen_units:
            raise ValueError("paired outcome unit IDs must be unique nonempty strings")
        seen_units.add(unit_id)
        if (row.get("randomized") is not True or row.get("authorization_gate_passed") is not True):
            raise PermissionError("paired outcomes require verified randomization after the hard access gate")
        probability = row.get("assignment_probability")
        if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(float(probability)) or not math.isclose(
                    float(probability), 0.5, rel_tol=0.0, abs_tol=1e-12,
                )):
            raise ValueError("unweighted paired identification requires one-half assignment probability")
        for field in sha_fields:
            value = row.get(field)
            if (not isinstance(value, str) or len(value) != 64
                    or any(character not in "0123456789abcdef" for character in value)):
                raise ValueError(f"paired outcome requires a valid {field}")
        assignment_id = row.get("assignment_id")
        assignment_hash = row.get("assignment_event_sha256")
        if (not isinstance(assignment_id, str) or not assignment_id.strip()
                or not isinstance(row.get("pool_id"), str) or not row["pool_id"].strip()
                or not isinstance(row.get("metric_name"), str) or not row["metric_name"].strip()
                or row.get("metric_direction") != metric_direction):
            raise ValueError("paired outcome metric or assignment binding differs from the registered analysis")
        if assignment_id in seen_assignment_ids or assignment_hash in seen_assignment_hashes:
            raise ValueError("paired outcome reuses an assignment identity or event digest")
        seen_assignment_ids.add(assignment_id)
        seen_assignment_hashes.add(assignment_hash)
        family = row.get("source_family")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("paired outcomes require a source-family cluster")
        for field in ("tokens", "token_budget"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("paired outcomes require positive integer token controls")
        if row["tokens"] > row["token_budget"]:
            raise ValueError("paired outcome tokens exceed its registered budget")
        outcome = row.get("outcome")
        if (isinstance(outcome, bool) or not isinstance(outcome, (int, float))
                or not math.isfinite(float(outcome))):
            raise ValueError("paired outcome metric must be finite numeric data")
        arms = pairs.setdefault(pair_id, {})
        if arm in arms:
            raise ValueError(f"duplicate arm for matched pair {pair_id}")
        arms[arm] = row
    if not pairs or any(set(arms) != {treatment, control} for arms in pairs.values()):
        raise ValueError("every matched pair must contain exactly one treatment and control outcome")
    differences: dict[str, list[float]] = {}
    pair_differences: list[float] = []
    raw_differences: list[float] = []
    fixed_fields = (
        "experiment_id", "source_family", "tokens", "token_budget", "initial_state_sha256",
        "evaluation_suite_sha256", "governance_snapshot_id", "pool_id", "preregistration_sha256",
        "metric_name", "metric_direction",
    )
    for pair_id in sorted(pairs):
        left, right = pairs[pair_id][treatment], pairs[pair_id][control]
        for key in fixed_fields:
            if left.get(key) != right.get(key):
                raise ValueError(f"matched pair {pair_id} differs on fixed field {key}")
        if left["unit_id"] == right["unit_id"]:
            raise ValueError(f"matched pair {pair_id} must contain two distinct randomized units")
        treatment_value, control_value = float(left["outcome"]), float(right["outcome"])
        raw = treatment_value - control_value
        improvement = raw if metric_direction == "higher_is_better" else -raw
        family = str(left["source_family"])
        differences.setdefault(family, []).append(improvement)
        pair_differences.append(improvement)
        raw_differences.append(raw)
    families = sorted(differences)
    if len(families) < 2:
        raise ValueError("family-cluster uncertainty requires at least two independent source families")
    rng = random.Random(seed)
    bootstrap: list[float] = []
    for _ in range(bootstrap_replicates):
        sampled = [rng.choice(families) for _ in families]
        values = [value for family in sampled for value in differences[family]]
        bootstrap.append(sum(values) / len(values))
    bootstrap.sort()
    low = bootstrap[int(0.025 * (bootstrap_replicates - 1))]
    high = bootstrap[int(0.975 * (bootstrap_replicates - 1))]
    mean = sum(pair_differences) / len(pair_differences)
    absolute_observed = abs(mean)
    if len(pair_differences) <= 20:
        extreme = 0
        permutation_count = 1 << len(pair_differences)
        for assignment in range(permutation_count):
            randomized_mean = sum(
                difference if assignment & (1 << index) else -difference
                for index, difference in enumerate(pair_differences)
            ) / len(pair_differences)
            if abs(randomized_mean) >= absolute_observed - 1e-15:
                extreme += 1
        randomization_p = extreme / permutation_count
        randomization_method = "exact_within_pair_sign_flip_sharp_null"
        randomization_draws = permutation_count
    else:
        randomization_rng = random.Random(seed + 1)
        extreme = 0
        for _ in range(randomization_replicates):
            randomized_mean = sum(
                difference if randomization_rng.getrandbits(1) else -difference
                for difference in pair_differences
            ) / len(pair_differences)
            if abs(randomized_mean) >= absolute_observed - 1e-15:
                extreme += 1
        randomization_p = (extreme + 1) / (randomization_replicates + 1)
        randomization_method = "monte_carlo_within_pair_sign_flip_sharp_null"
        randomization_draws = randomization_replicates
    return {
        "status": "pass",
        "estimand": (
            "mean treatment-minus-control potential-outcome contrast among pair-eligible units, "
            "conditional on a fixed initial state, exact authorized pool, token budget, and evaluation suite"
        ),
        "treatment": treatment,
        "control": control,
        "metric_direction": metric_direction,
        "pairs": len(pair_differences),
        "source_families": len(families),
        "raw_treatment_minus_control_mean": sum(raw_differences) / len(raw_differences),
        "paired_improvement_mean": mean,
        "family_cluster_bootstrap_95_percentile_ci": [low, high],
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "family_clustered": True,
        "paired_assignment_probability": 0.5,
        "identification_assumptions": [
            "assignment event and execution outcome were independently verified",
            "treatment and control action implementations are consistent within registered versions",
            "half-probability randomized assignment with positivity",
            "no cross-unit interference within the measured training/evaluation window",
            "pair eligibility and matching controls were fixed before assignment",
        ],
        "randomization_inference": {
            "null": "sharp zero treatment effect for every paired unit",
            "two_sided_p_value": randomization_p,
            "method": randomization_method,
            "sign_assignments_evaluated": randomization_draws,
            "seed": seed + 1,
        },
    }


def calibration_report(
    observed: Sequence[float], predicted_mean: Sequence[float], predicted_variance: Sequence[float],
    *, bins: int = 10,
) -> dict[str, Any]:
    """Report continuous-outcome calibration and predictive interval coverage."""
    if not (len(observed) == len(predicted_mean) == len(predicted_variance)) or not observed:
        raise ValueError("calibration arrays must have equal nonzero length")
    if bins < 2:
        raise ValueError("calibration needs at least two bins")
    triples = [(float(y), float(mu), float(var)) for y, mu, var in zip(
        observed, predicted_mean, predicted_variance, strict=True,
    )]
    if any(not all(math.isfinite(value) for value in item) or item[2] <= 0 for item in triples):
        raise ValueError("calibration values must be finite with strictly positive predicted variances")
    ordered = sorted(triples, key=lambda item: item[1])
    bin_errors: list[float] = []
    bin_rows: list[dict[str, float | int]] = []
    for index in range(bins):
        start, end = index * len(ordered) // bins, (index + 1) * len(ordered) // bins
        group = ordered[start:end]
        if not group:
            continue
        actual = sum(row[0] for row in group) / len(group)
        predicted = sum(row[1] for row in group) / len(group)
        bin_errors.append(abs(actual - predicted))
        bin_rows.append({"count": len(group), "mean_prediction": predicted, "mean_observed": actual})
    count = len(triples)
    mean_residual = sum(y - mu for y, mu, _ in triples) / count
    mean_variance = sum(var for _, _, var in triples) / count
    coverage_90 = sum(abs(y - mu) <= 1.6448536269514722 * math.sqrt(var)
                      for y, mu, var in triples) / count
    coverage_95 = sum(abs(y - mu) <= 1.959963984540054 * math.sqrt(var)
                      for y, mu, var in triples) / count
    mse = sum((y - mu) ** 2 for y, mu, _ in triples) / count
    return {
        "observations": count,
        "mean_prediction_error_observed_minus_predicted": mean_residual,
        "rmse": math.sqrt(mse),
        "mean_predicted_standard_deviation": math.sqrt(mean_variance),
        "equal_count_bin_expected_calibration_error": sum(bin_errors) / len(bin_errors),
        "predictive_interval_coverage_90": coverage_90,
        "predictive_interval_coverage_95": coverage_95,
        "calibration_bins": bin_rows,
    }


def off_policy_value_report(
    *, actions: Sequence[int], outcomes: Sequence[float], behavior_probabilities: Sequence[Sequence[float]],
    target_probabilities: Sequence[Sequence[float]], cross_fitted_q_values: Sequence[Sequence[float]],
    minimum_probability: float = 0.01,
) -> dict[str, Any]:
    """Compute IPS, SNIPS, and cross-fitted doubly-robust value with support diagnostics."""
    n = len(actions)
    matrices = (behavior_probabilities, target_probabilities, cross_fitted_q_values)
    if n == 0 or len(outcomes) != n or any(len(matrix) != n for matrix in matrices):
        raise ValueError("OPE inputs must have equal nonzero observation counts")
    action_count = len(behavior_probabilities[0])
    if action_count < 2 or any(len(row) != action_count for matrix in matrices for row in matrix):
        raise ValueError("OPE policy and Q matrices must share a fixed action dimension")
    weights: list[float] = []
    ips_values: list[float] = []
    dr_values: list[float] = []
    target_mass_supported = 0.0
    target_mass_total = 0.0
    for index in range(n):
        action = actions[index]
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < action_count:
            raise ValueError("OPE action ID falls outside the frozen policy action set")
        behavior = [float(value) for value in behavior_probabilities[index]]
        target = [float(value) for value in target_probabilities[index]]
        q = [float(value) for value in cross_fitted_q_values[index]]
        outcome = float(outcomes[index])
        if any(not math.isfinite(value) or value < 0 for value in behavior + target):
            raise ValueError("OPE policy probabilities must be finite and nonnegative")
        if abs(sum(behavior) - 1.0) > 1e-6 or abs(sum(target) - 1.0) > 1e-6:
            raise ValueError("OPE behavior and target probabilities must each sum to one")
        if not all(math.isfinite(value) for value in q) or not math.isfinite(outcome):
            raise ValueError("OPE outcomes and cross-fitted Q values must be finite")
        logged_probability = behavior[action]
        if logged_probability < minimum_probability:
            raise PermissionError("logged action violates the preregistered OPE overlap threshold")
        ratio = target[action] / logged_probability
        weights.append(ratio)
        ips_values.append(ratio * outcome)
        direct = sum(probability * value for probability, value in zip(target, q, strict=True))
        dr_values.append(direct + ratio * (outcome - q[action]))
        target_mass_total += sum(target)
        target_mass_supported += sum(p for p, b in zip(target, behavior, strict=True) if b >= minimum_probability)
    weight_sum = sum(weights)
    sum_squares = sum(weight * weight for weight in weights)
    support_coverage = target_mass_supported / target_mass_total
    return {
        "status": "pass" if support_coverage >= 0.99 else "unsupported_target_policy_mass",
        "observations": n,
        "ips_policy_value": sum(ips_values) / n,
        "self_normalized_ips_policy_value": sum(ips_values) / weight_sum if weight_sum else None,
        "cross_fitted_doubly_robust_policy_value": sum(dr_values) / n,
        "effective_sample_size": weight_sum * weight_sum / sum_squares if sum_squares else 0.0,
        "effective_sample_size_fraction": (weight_sum * weight_sum / sum_squares / n) if sum_squares else 0.0,
        "maximum_importance_weight": max(weights),
        "supported_target_policy_mass": support_coverage,
        "positivity_threshold": minimum_probability,
        "q_values_must_be_cross_fitted": True,
    }


__all__ = [
    "CausalUtilityPrediction", "RAG7CausalUtilityCritic", "build_gpu_causal_utility_critic",
    "causal_critic_loss", "validate_randomized_outcomes", "paired_effect_report",
    "calibration_report", "off_policy_value_report",
]
