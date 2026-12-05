"""Bounded, content-free search over preregistered RAG7 curation methods.

This module compiles probabilities for an external randomized executor. It does
not run method code, authorize records, train a model, or update a checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "newera-rag7-bounded-policy-search-v1"
SEARCH_MODES = frozenset({"method_guided_ucb", "flat_uniform"})
METHOD_FAMILIES = frozenset({
    "static",
    "adapt_reweight",
    "rag_rank",
    "state_selector",
    "robust_set",
    "abstain",
})
_HEX_256 = re.compile(r"[0-9a-f]{64}\Z")
_PREREG_FIELDS = frozenset({
    "schema_version", "experiment_id", "search_mode", "round_index", "action_registry",
    "model_sha256", "initial_checkpoint_sha256", "train_pool_sha256", "evaluation_suite_sha256",
    "evaluation_config_sha256", "evaluation_split", "token_budget", "gpu_cost_cap_ms",
    "risk_penalty", "cost_penalty", "temperature", "exploration_bonus", "minimum_probability",
    "max_history_observations", "protected_metric_ids", "rollback_checkpoint_sha256",
    "action_execution_contract_sha256",
})
_OBSERVATION_FIELDS = frozenset({
    "observation_id", "round_index", "unit_id", "action_id", "source_family_id", "assignment_probability",
    "assignment_event_sha256", "training_receipt_sha256", "evaluation_event_sha256",
    "action_implementation_sha256", "action_config_sha256", "action_execution_contract_sha256",
    "evaluation_split", "evaluation_suite_sha256", "evaluation_config_sha256", "model_sha256",
    "initial_checkpoint_sha256", "train_pool_sha256", "token_budget", "utility", "risk", "gpu_cost_ms",
})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _HEX_256.fullmatch(value) is not None


def _finite(value: Any, *, low: float | None = None, high: float | None = None) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and (low is None or number >= low) and (high is None or number <= high)


def _validate_preregistration(preregistration: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(preregistration, Mapping) or set(preregistration) != _PREREG_FIELDS:
        raise ValueError("policy-search preregistration fields do not match the frozen schema")
    frozen = dict(preregistration)
    if (frozen.get("schema_version") != SCHEMA_VERSION
            or not isinstance(frozen.get("experiment_id"), str) or not frozen["experiment_id"].strip()
            or not isinstance(frozen.get("search_mode"), str)
            or frozen.get("search_mode") not in SEARCH_MODES
            or type(frozen.get("round_index")) is not int or frozen["round_index"] < 0
            or not isinstance(frozen.get("evaluation_split"), str)
            or frozen.get("evaluation_split") not in {"development", "validation"}
            or type(frozen.get("token_budget")) is not int or frozen["token_budget"] <= 0
            or type(frozen.get("max_history_observations")) is not int
            or frozen["max_history_observations"] < 0):
        raise ValueError("policy-search preregistration has an invalid identity, split, or budget")
    for field in (
        "model_sha256", "initial_checkpoint_sha256", "train_pool_sha256",
        "evaluation_suite_sha256", "evaluation_config_sha256", "rollback_checkpoint_sha256",
        "action_execution_contract_sha256",
    ):
        if not _valid_sha(frozen.get(field)):
            raise ValueError(f"policy-search preregistration requires a valid {field}")
    if frozen["rollback_checkpoint_sha256"] != frozen["initial_checkpoint_sha256"]:
        raise ValueError("rollback point must be the preregistered initial checkpoint")
    if (not _finite(frozen.get("gpu_cost_cap_ms"), low=0.001)
            or not _finite(frozen.get("risk_penalty"), low=0)
            or not _finite(frozen.get("cost_penalty"), low=0)
            or not _finite(frozen.get("temperature"), low=0.001)
            or not _finite(frozen.get("exploration_bonus"), low=0)
            or not _finite(frozen.get("minimum_probability"), low=1e-9)):
        raise ValueError("policy-search objective parameters must be finite and nonnegative")
    actions = frozen.get("action_registry")
    if not isinstance(actions, list) or len(actions) < 2:
        raise ValueError("policy search requires at least two preregistered method actions")
    normalized: list[dict[str, str]] = []
    identifiers: set[str] = set()
    for action in actions:
        if not isinstance(action, Mapping) or set(action) != {
            "action_id", "method_family", "implementation_sha256", "config_sha256",
        }:
            raise ValueError("each method action must bind its ID, family, implementation, and config")
        action_id = action.get("action_id")
        family = action.get("method_family")
        if (not isinstance(action_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.:-]{1,95}", action_id)
                or action_id in identifiers or not isinstance(family, str) or family not in METHOD_FAMILIES
                or not _valid_sha(action.get("implementation_sha256"))
                or not _valid_sha(action.get("config_sha256"))):
            raise ValueError("method action registry contains an invalid or duplicate action")
        identifiers.add(action_id)
        normalized.append({
            "action_id": action_id,
            "method_family": str(family),
            "implementation_sha256": str(action["implementation_sha256"]),
            "config_sha256": str(action["config_sha256"]),
        })
    if normalized != sorted(normalized, key=lambda item: item["action_id"]):
        raise ValueError("method actions must be sorted by action_id for canonical replay")
    if len({item["method_family"] for item in normalized}) < 2:
        raise ValueError("policy search must compare at least two distinct method families")
    floor = float(frozen["minimum_probability"])
    if floor * len(normalized) >= 1.0:
        raise ValueError("minimum action probability leaves no probability mass for search")
    metrics = frozen.get("protected_metric_ids")
    if (not isinstance(metrics, list) or not metrics
            or any(not isinstance(item, str) or not item.strip() for item in metrics)
            or metrics != sorted(set(metrics))):
        raise ValueError("protected evaluation metrics must be nonempty, unique, and sorted")
    frozen["action_registry"] = normalized
    return frozen


def _validate_observations(
    observations: Sequence[Mapping[str, Any]], preregistration: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
        raise ValueError("policy-search history must be a sequence of outcome observations")
    if len(observations) > preregistration["max_history_observations"]:
        raise ValueError("policy-search history exceeds the preregistered observation budget")
    actions = {row["action_id"]: row for row in preregistration["action_registry"]}
    normalized: list[dict[str, Any]] = []
    seen_observations: set[str] = set()
    seen_units: set[tuple[int, str]] = set()
    for observation in observations:
        if not isinstance(observation, Mapping) or set(observation) != _OBSERVATION_FIELDS:
            raise ValueError("policy-search outcome fields do not match the frozen schema")
        row = dict(observation)
        if (not isinstance(row.get("observation_id"), str) or not row["observation_id"].strip()
                or row["observation_id"] in seen_observations
                or type(row.get("round_index")) is not int
                or not 0 <= row["round_index"] < preregistration["round_index"]
                or not isinstance(row.get("unit_id"), str) or not row["unit_id"].strip()
                or not isinstance(row.get("source_family_id"), str) or not row["source_family_id"].strip()
                or not isinstance(row.get("action_id"), str)
                or row.get("action_id") not in actions
                or not _finite(row.get("assignment_probability"), low=float(preregistration["minimum_probability"]), high=1)
                or row.get("evaluation_split") != preregistration["evaluation_split"]
                or type(row.get("token_budget")) is not int
                or row["token_budget"] != preregistration["token_budget"]):
            raise ValueError("policy-search observation violates round, action, split, or budget scope")
        unit = (row["round_index"], row["unit_id"])
        if unit in seen_units:
            raise ValueError("policy-search history assigns more than one action to an experimental unit")
        seen_units.add(unit)
        seen_observations.add(row["observation_id"])
        for field in (
            "assignment_event_sha256", "training_receipt_sha256", "evaluation_event_sha256",
            "action_implementation_sha256", "action_config_sha256", "action_execution_contract_sha256",
            "evaluation_suite_sha256", "evaluation_config_sha256", "model_sha256",
            "initial_checkpoint_sha256", "train_pool_sha256",
        ):
            if not _valid_sha(row.get(field)):
                raise ValueError(f"policy-search observation requires a valid {field}")
        bindings = (
            ("evaluation_suite_sha256", "evaluation_suite_sha256"),
            ("evaluation_config_sha256", "evaluation_config_sha256"),
            ("model_sha256", "model_sha256"),
            ("initial_checkpoint_sha256", "initial_checkpoint_sha256"),
            ("train_pool_sha256", "train_pool_sha256"),
        )
        if any(row[key] != preregistration[expected] for key, expected in bindings):
            raise ValueError("policy-search observation differs from the fixed model/pool/evaluation contract")
        registered_action = actions[row["action_id"]]
        if (row["action_implementation_sha256"] != registered_action["implementation_sha256"]
                or row["action_config_sha256"] != registered_action["config_sha256"]
                or row["action_execution_contract_sha256"]
                != preregistration["action_execution_contract_sha256"]):
            raise ValueError("policy-search observation differs from the frozen method implementation/config")
        if (not _finite(row.get("utility"), low=0, high=1)
                or not _finite(row.get("risk"), low=0, high=1)
                or not _finite(row.get("gpu_cost_ms"), low=0)):
            raise ValueError("policy-search outcomes must contain bounded utility/risk and measured GPU cost")
        normalized.append(row)
    return sorted(normalized, key=lambda item: (item["round_index"], item["source_family_id"], item["action_id"]))


def _action_statistics(
    preregistration: Mapping[str, Any], observations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for observation in observations:
        grouped[str(observation["action_id"])].append(observation)
    total_clusters = len({str(row["source_family_id"]) for row in observations})
    result: list[dict[str, Any]] = []
    for action in preregistration["action_registry"]:
        rows = grouped[action["action_id"]]
        n = len(rows)
        weights = [1.0 / float(row["assignment_probability"]) for row in rows]
        utilities = [float(row["utility"]) for row in rows]
        risks = [float(row["risk"]) for row in rows]
        costs = [min(float(row["gpu_cost_ms"]) / float(preregistration["gpu_cost_cap_ms"]), 1.0)
                 for row in rows]
        if n:
            total_weight = sum(weights)
            mean_utility = sum(weight * value for weight, value in zip(weights, utilities, strict=True)) / total_weight
            mean_risk = sum(weight * value for weight, value in zip(weights, risks, strict=True)) / total_weight
            mean_cost = sum(weight * value for weight, value in zip(weights, costs, strict=True)) / total_weight
            net = mean_utility - float(preregistration["risk_penalty"]) * mean_risk
            net -= float(preregistration["cost_penalty"]) * mean_cost
            effective_sample_size = total_weight**2 / sum(weight**2 for weight in weights)
            cluster_scores: dict[str, float] = defaultdict(float)
            for row, weight, utility, risk, cost in zip(rows, weights, utilities, risks, costs, strict=True):
                observed_net = utility - float(preregistration["risk_penalty"]) * risk
                observed_net -= float(preregistration["cost_penalty"]) * cost
                cluster_scores[str(row["source_family_id"])] += weight * (observed_net - net) / total_weight
            cluster_count = len(cluster_scores)
            if cluster_count < 2:
                standard_error = 1.0
                uncertainty_status = "insufficient_source_family_clusters"
            else:
                cluster_variance = cluster_count / (cluster_count - 1) * sum(
                    score**2 for score in cluster_scores.values()
                )
                standard_error = math.sqrt(max(cluster_variance, 0.0))
                uncertainty_status = "source_family_cluster_sandwich_approximation"
        else:
            mean_utility, mean_risk, mean_cost, net = 0.0, 1.0, 1.0, 0.0
            effective_sample_size, cluster_count = 0.0, 0
            standard_error = 1.0
            uncertainty_status = "no_observations_conservative_unknown"
        exploration = float(preregistration["exploration_bonus"]) * math.sqrt(
            math.log1p(total_clusters) / (min(effective_sample_size, float(cluster_count)) + 1)
        )
        result.append({
            "action_id": action["action_id"],
            "method_family": action["method_family"],
            "observation_count": n,
            "effective_sample_size": effective_sample_size,
            "source_family_cluster_count": cluster_count,
            "mean_utility": mean_utility,
            "mean_risk": mean_risk,
            "mean_normalized_gpu_cost": mean_cost,
            "mean_net_value": net,
            "standard_error_net_value": standard_error,
            "uncertainty_status": uncertainty_status,
            "inverse_propensity_weight_max": max(weights, default=0.0),
            "exploration_bonus": exploration,
            "search_score": net + exploration + 1.96 * standard_error,
        })
    return result


def _probabilities(
    preregistration: Mapping[str, Any], statistics: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    floor = float(preregistration["minimum_probability"])
    n_actions = len(statistics)
    if preregistration["search_mode"] == "flat_uniform":
        base = [1.0 / n_actions] * n_actions
    else:
        scores = [float(row["search_score"]) for row in statistics]
        maximum = max(scores)
        temperature = float(preregistration["temperature"])
        exponentials = [math.exp(max(-60.0, min(0.0, (score - maximum) / temperature)))
                        for score in scores]
        denominator = sum(exponentials)
        softmax = [value / denominator for value in exponentials]
        base = [floor + (1.0 - n_actions * floor) * value for value in softmax]
    return [
        {"action_id": row["action_id"], "method_family": row["method_family"],
         "probability": probability}
        for row, probability in zip(statistics, base, strict=True)
    ]


def compile_policy_search_round(
    preregistration: Mapping[str, Any],
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compile a bounded action distribution over one frozen method registry.

    Observation hashes are integrity bindings only. A trusted executor must
    independently validate RAG5 receipts, assignments, and evaluation events.
    """
    frozen = _validate_preregistration(preregistration)
    history = _validate_observations(observations, frozen)
    statistics = _action_statistics(frozen, history)
    probabilities = _probabilities(frozen, statistics)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "bounded_method_family_policy_search_proposal",
        "status": "recommendation_only",
        "experiment_id": frozen["experiment_id"],
        "round_index": frozen["round_index"],
        "search_mode": frozen["search_mode"],
        "preregistration_sha256": _digest(frozen),
        "history_sha256": _digest(history),
        "action_registry": frozen["action_registry"],
        "action_statistics": statistics,
        "action_probabilities": probabilities,
        "evaluation_binding": {
            "split": frozen["evaluation_split"],
            "suite_sha256": frozen["evaluation_suite_sha256"],
            "config_sha256": frozen["evaluation_config_sha256"],
            "model_sha256": frozen["model_sha256"],
            "initial_checkpoint_sha256": frozen["initial_checkpoint_sha256"],
            "train_pool_sha256": frozen["train_pool_sha256"],
            "token_budget": frozen["token_budget"],
            "protected_metric_ids": frozen["protected_metric_ids"],
        },
        "rollback": {
            "checkpoint_sha256": frozen["rollback_checkpoint_sha256"],
            "requires_new_checkpoint_and_dev_validation_before_acceptance": True,
        },
        "execution": {
            "method_code_executed": False,
            "training_performed": False,
            "authorization_verified": False,
            "final_or_test_accessed": False,
            "outcome_hashes_authenticated": False,
            "execution_receipt": None,
        },
        "limitations": [
            "Method-guided UCB is a bounded search heuristic, not a novel learning algorithm.",
            "Flat-uniform is a same-action-space exploration comparator, not an unscaffolded LLM agent.",
            "Digest-checked observation references are not producer authentication or causal estimates.",
            "A returned probability is not assignment; live RAG5 gates and a registered executor remain mandatory.",
        ],
    }
    payload["plan_sha256"] = _digest(payload)
    return payload


def verify_policy_search_round(
    plan: Mapping[str, Any],
    preregistration: Mapping[str, Any],
    observations: Sequence[Mapping[str, Any]],
) -> bool:
    """Independently replay the frozen policy calculation and all scope bindings."""
    try:
        expected = compile_policy_search_round(preregistration, observations)
        supplied = dict(plan)
        supplied_digest = supplied.pop("plan_sha256", None)
        return (
            supplied_digest == _digest(supplied)
            and supplied_digest == expected["plan_sha256"]
            and supplied == {key: value for key, value in expected.items() if key != "plan_sha256"}
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def compare_policy_search_modes(
    preregistration: Mapping[str, Any],
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare method-guided and flat distributions under the same frozen contract."""
    frozen = _validate_preregistration(preregistration)
    history = _validate_observations(observations, frozen)
    variants: dict[str, Any] = {}
    for mode in sorted(SEARCH_MODES):
        variant = dict(frozen)
        variant["search_mode"] = mode
        variants[mode] = compile_policy_search_round(variant, history)
    guided = {row["action_id"]: row["probability"]
              for row in variants["method_guided_ucb"]["action_probabilities"]}
    flat = {row["action_id"]: row["probability"]
            for row in variants["flat_uniform"]["action_probabilities"]}
    return {
        "schema_version": SCHEMA_VERSION,
        "comparison_type": "same_registered_action_space_policy_distribution",
        "status": "offline_comparison_only",
        "experiment_id": frozen["experiment_id"],
        "round_index": frozen["round_index"],
        "preregistration_sha256": _digest(frozen),
        "history_sha256": _digest(history),
        "method_guided_plan_sha256": variants["method_guided_ucb"]["plan_sha256"],
        "flat_uniform_plan_sha256": variants["flat_uniform"]["plan_sha256"],
        "action_probability_delta_guided_minus_flat": {
            action_id: guided[action_id] - flat[action_id] for action_id in sorted(guided)
        },
        "method_guided_entropy_nats": -sum(value * math.log(value) for value in guided.values()),
        "flat_uniform_entropy_nats": -sum(value * math.log(value) for value in flat.values()),
        "no_scaffold_agent_comparison": "not_performed",
        "outcome_performance_comparison": "not_performed",
    }


__all__ = [
    "METHOD_FAMILIES", "SCHEMA_VERSION", "SEARCH_MODES", "compile_policy_search_round",
    "compare_policy_search_modes", "verify_policy_search_round",
]
