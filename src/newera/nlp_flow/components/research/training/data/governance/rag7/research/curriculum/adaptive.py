"""Finite-horizon, proposal-only curriculum planning over synthetic scenarios.

The exact dynamic program can interleave information-gathering probes and
training interventions, then branch on hash-bound observations. Version 1
accepts synthetic fixtures only. It never reads source payloads, authorizes a
pool, assigns an action, runs training, or changes a checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "newera-rag7-adaptive-curriculum-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}$")
_CASE_FIELDS = {
    "schema_version", "experiment_id", "training_split", "evaluation_split", "scope", "bindings",
    "upstream_capability_request", "worlds", "capabilities", "actions", "budget_units", "horizon",
    "cost_penalty", "risk_penalty",
}
_BINDING_FIELDS = {
    "state_sha256", "evaluation_event_sha256", "evaluation_suite_sha256", "capability_graph_sha256",
    "train_pool_sha256", "action_catalog_sha256", "authorization_policy_sha256", "upstream_request_sha256",
}
_SCOPE_FIELDS = {
    "provenance_mode", "content_payload_present", "authorization_live_check_performed",
    "training_performed", "final_or_test_accessed",
}
_WORLD_FIELDS = {"world_id", "probability"}
_CAPABILITY_FIELDS = {"capability_id", "role", "current_score", "target_score", "weight", "protected_floor"}
_ACTION_FIELDS = {"action_id", "kind", "cost_units", "outcomes"}
_OUTCOME_FIELDS = {"world_id", "observation_id", "score_delta", "risk"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _finite(value: Any, *, low: float | None = None, high: float | None = None) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and (low is None or float(value) >= low)
        and (high is None or float(value) <= high)
    )


def _validate_case(case: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(case, Mapping) or set(case) != _CASE_FIELDS:
        raise ValueError("adaptive curriculum case does not match the frozen schema")
    frozen = dict(case)
    if (frozen["schema_version"] != SCHEMA_VERSION
            or not isinstance(frozen["experiment_id"], str)
            or not re.fullmatch(r"[a-z][a-z0-9_.:-]{1,95}", frozen["experiment_id"])
            or frozen["training_split"] != "train"
            or frozen["evaluation_split"] not in {"development", "validation"}):
        raise PermissionError("adaptive curriculum requires train-only proposals and an open evaluation split")
    scope = frozen["scope"]
    if (not isinstance(scope, Mapping) or set(scope) != _SCOPE_FIELDS
            or scope["provenance_mode"] != "synthetic_fixture_only"
            or scope["content_payload_present"] is not False
            or scope["authorization_live_check_performed"] is not False
            or scope["training_performed"] is not False
            or scope["final_or_test_accessed"] is not False):
        raise PermissionError("v1 curriculum planner accepts synthetic content-free fixtures only")
    bindings = frozen["bindings"]
    if not isinstance(bindings, Mapping) or set(bindings) != _BINDING_FIELDS:
        raise ValueError("adaptive curriculum requires complete state, evaluation, pool, and contract hashes")
    if any(not isinstance(bindings[field], str) or _SHA256.fullmatch(bindings[field]) is None
           for field in _BINDING_FIELDS):
        raise ValueError("adaptive curriculum bindings must be SHA-256 digests")
    from ...core.training_demand.capability_request import verify_capability_request

    request = frozen["upstream_capability_request"]
    if (not isinstance(request, Mapping) or not verify_capability_request(dict(request))
            or request.get("request_mode") != "strengthen"
            or request.get("training_candidate_retrieval_allowed") is not True
            or request.get("authorization_state") != "not_verified"
            or request.get("model_mutation_allowed") is not False
            or request.get("execution") != "recommendation_only"):
        raise PermissionError("curriculum compilation requires an integrity-valid non-authorizing strengthen request")
    if (bindings["upstream_request_sha256"] != request.get("request_sha256")
            or bindings["state_sha256"] != request.get("source_training_need_plan_sha256")
            or bindings["evaluation_event_sha256"] != request.get("evaluation_binding", {}).get("evaluation_event_sha256")
            or bindings["evaluation_suite_sha256"] != request.get("evaluation_binding", {}).get("suite_sha256")):
        raise ValueError("capability-request, evaluation, and curriculum state bindings do not match")
    request_capabilities: dict[str, tuple[str, float, float, float | None]] = {}
    for row in request.get("targets", []):
        request_capabilities[row["capability_id"]] = (
            "target", float(row["observed_score"]), float(row["registered_target_score"]), None,
        )
    for row in request.get("protected_capabilities", []):
        request_capabilities[row["capability_id"]] = (
            "protected", float(row["observed_score"]), float(row["observed_score"]),
            float(row["minimum_score"]),
        )
    actual_capabilities = {
        row["capability_id"]: (
            row["role"], float(row["current_score"]), float(row["target_score"]),
            None if row["protected_floor"] is None else float(row["protected_floor"]),
        )
        for row in frozen["capabilities"]
    }
    if request_capabilities != actual_capabilities:
        raise ValueError("curriculum target/floor state differs from the verified capability request")
    if bindings["capability_graph_sha256"] != _digest(frozen["capabilities"]):
        raise ValueError("capability graph digest does not match the frozen capability states")
    if bindings["action_catalog_sha256"] != _digest(frozen["actions"]):
        raise ValueError("action catalog digest does not match the frozen content-free action set")

    if (type(frozen["budget_units"]) is not int or frozen["budget_units"] < 1
            or type(frozen["horizon"]) is not int or not 1 <= frozen["horizon"] <= 5
            or not _finite(frozen["cost_penalty"], low=0)
            or not _finite(frozen["risk_penalty"], low=0)):
        raise ValueError("adaptive curriculum budget, horizon, or penalty is invalid")

    worlds = frozen["worlds"]
    if not isinstance(worlds, list) or not 1 <= len(worlds) <= 16:
        raise ValueError("exact curriculum planning supports 1..16 latent synthetic worlds")
    world_ids: list[str] = []
    world_probabilities: dict[str, float] = {}
    for world in worlds:
        if not isinstance(world, Mapping) or set(world) != _WORLD_FIELDS:
            raise ValueError("curriculum world schema is invalid")
        world_id = world["world_id"]
        probability = world["probability"]
        if (not isinstance(world_id, str) or not world_id or world_id in world_probabilities
                or not _finite(probability, low=0, high=1)):
            raise ValueError("curriculum world identity or prior is invalid")
        world_ids.append(world_id)
        world_probabilities[world_id] = float(probability)
    if world_ids != sorted(world_ids) or not math.isclose(sum(world_probabilities.values()), 1.0, abs_tol=1e-9):
        raise ValueError("curriculum worlds must be sorted and priors must sum to one")

    capabilities = frozen["capabilities"]
    if not isinstance(capabilities, list) or not 1 <= len(capabilities) <= 16:
        raise ValueError("adaptive curriculum requires 1..16 target or protected capabilities")
    capability_ids: list[str] = []
    for capability in capabilities:
        if not isinstance(capability, Mapping) or set(capability) != _CAPABILITY_FIELDS:
            raise ValueError("curriculum capability schema is invalid")
        row = dict(capability)
        if (not isinstance(row["capability_id"], str) or not row["capability_id"]
                or row["role"] not in {"target", "protected"}
                or not _finite(row["current_score"], low=0, high=1)
                or not _finite(row["target_score"], low=0, high=1)
                or not _finite(row["weight"], low=0)):
            raise ValueError("curriculum capability identity, role, score, or weight is invalid")
        if row["role"] == "target" and row["target_score"] <= row["current_score"]:
            raise ValueError("target capability must have a positive gap to close")
        floor = row["protected_floor"]
        if floor is not None and (not _finite(floor, low=0, high=1) or floor > row["current_score"]):
            raise ValueError("protected capability floor must be finite and no higher than its current score")
        capability_ids.append(row["capability_id"])
    if capability_ids != sorted(capability_ids) or len(set(capability_ids)) != len(capability_ids):
        raise ValueError("curriculum capability IDs must be unique and sorted")

    actions = frozen["actions"]
    if not isinstance(actions, list) or not 2 <= len(actions) <= 12:
        raise ValueError("exact adaptive curriculum planning supports 2..12 registered actions")
    action_ids: list[str] = []
    for action in actions:
        if not isinstance(action, Mapping) or set(action) != _ACTION_FIELDS:
            raise ValueError("curriculum action schema is invalid")
        row = dict(action)
        action_id = row["action_id"]
        if (not isinstance(action_id, str) or not re.fullmatch(r"[a-z][a-z0-9_.:-]{1,95}", action_id)
                or row["kind"] not in {"diagnose", "train", "repair", "retrieve_more"}
                or type(row["cost_units"]) is not int or row["cost_units"] < 1):
            raise ValueError("curriculum action identity, kind, or cost is invalid")
        outcomes = row["outcomes"]
        if not isinstance(outcomes, list) or len(outcomes) != len(world_ids):
            raise ValueError("each curriculum action must define exactly one outcome for every world")
        observed_worlds: list[str] = []
        for outcome in outcomes:
            if not isinstance(outcome, Mapping) or set(outcome) != _OUTCOME_FIELDS:
                raise ValueError("curriculum action outcome schema is invalid")
            if (outcome["world_id"] not in world_probabilities
                    or not isinstance(outcome["observation_id"], str) or not outcome["observation_id"]
                    or not _finite(outcome["risk"], low=0, high=1)):
                raise ValueError("curriculum action outcome identity or risk is invalid")
            deltas = outcome["score_delta"]
            if not isinstance(deltas, Mapping) or set(deltas) != set(capability_ids):
                raise ValueError("each action outcome must bind a delta for every capability")
            if any(not _finite(delta, low=-1, high=1) for delta in deltas.values()):
                raise ValueError("curriculum score deltas must be finite and bounded")
            if row["kind"] == "diagnose" and any(float(delta) != 0 for delta in deltas.values()):
                raise ValueError("diagnostic actions cannot directly change capability scores")
            observed_worlds.append(str(outcome["world_id"]))
        if observed_worlds != world_ids:
            raise ValueError("action outcomes must follow the canonical world order")
        action_ids.append(action_id)
    if action_ids != sorted(action_ids) or len(set(action_ids)) != len(action_ids):
        raise ValueError("curriculum action IDs must be unique and sorted")
    return frozen


def _terminal_utility(case: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]], belief: Mapping[str, float]) -> float:
    expected = 0.0
    for world_id, probability in belief.items():
        value = 0.0
        for capability in case["capabilities"]:
            current = float(capability["current_score"])
            score = float(scores[world_id][capability["capability_id"]])
            if capability["role"] == "target":
                gap = float(capability["target_score"]) - current
                progress = min(1.0, max(0.0, (score - current) / gap))
                value += float(capability["weight"]) * progress
            else:
                value -= float(capability["weight"]) * max(0.0, current - score)
        expected += float(probability) * value
    return expected


def _state_feasible(case: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]]) -> bool:
    for capability in case["capabilities"]:
        floor = capability["protected_floor"]
        if floor is None:
            continue
        if any(float(state[capability["capability_id"]]) + 1e-12 < float(floor) for state in scores.values()):
            return False
    return True


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def compile_adaptive_curriculum(case: Mapping[str, Any]) -> dict[str, Any]:
    """Compile an exact finite-horizon policy tree for the frozen synthetic case."""
    frozen = _validate_case(case)
    world_ids = [row["world_id"] for row in frozen["worlds"]]
    priors = {row["world_id"]: float(row["probability"]) for row in frozen["worlds"]}
    outcomes = {
        action["action_id"]: {row["world_id"]: row for row in action["outcomes"]}
        for action in frozen["actions"]
    }
    initial_scores = {
        world_id: {row["capability_id"]: float(row["current_score"]) for row in frozen["capabilities"]}
        for world_id in world_ids
    }
    if not _state_feasible(frozen, initial_scores):
        raise ValueError("initial synthetic state violates a protected-capability floor")

    @lru_cache(maxsize=None)
    def solve(
        belief_items: tuple[tuple[str, float], ...],
        score_items: tuple[tuple[str, tuple[tuple[str, float], ...]], ...],
        used_actions: tuple[str, ...],
        remaining_budget: int,
        remaining_horizon: int,
    ) -> dict[str, Any]:
        belief = {world_id: probability for world_id, probability in belief_items}
        scores = {world_id: dict(values) for world_id, values in score_items}
        stop_value = _terminal_utility(frozen, scores, belief)
        best = {
            "node_type": "stop",
            "action_id": None,
            "observation_probability": 1.0,
            "expected_objective": stop_value,
            "expected_terminal_utility": stop_value,
            "expected_cost_units": 0.0,
            "expected_risk": 0.0,
            "belief": [{"world_id": key, "probability": value} for key, value in sorted(belief.items())],
            "branches": [],
            "stop_reason": "horizon_exhausted" if remaining_horizon == 0 else "no_positive_value_action",
        }
        if remaining_horizon == 0 or remaining_budget == 0:
            return best
        used = set(used_actions)
        for action in frozen["actions"]:
            action_id = action["action_id"]
            cost = int(action["cost_units"])
            if action_id in used or cost > remaining_budget:
                continue
            grouped: dict[str, list[str]] = {}
            next_scores_all: dict[str, dict[str, float]] = {}
            expected_risk = 0.0
            feasible = True
            for world_id, probability in belief.items():
                outcome = outcomes[action_id][world_id]
                expected_risk += probability * float(outcome["risk"])
                deltas = outcome["score_delta"]
                next_scores = {
                    capability_id: min(1.0, max(0.0, score + float(deltas[capability_id])))
                    for capability_id, score in scores[world_id].items()
                }
                next_scores_all[world_id] = next_scores
                if any(
                    cap["protected_floor"] is not None
                    and next_scores[cap["capability_id"]] + 1e-12 < float(cap["protected_floor"])
                    for cap in frozen["capabilities"]
                ):
                    feasible = False
                    break
                grouped.setdefault(str(outcome["observation_id"]), []).append(world_id)
            if not feasible:
                continue
            branches: list[dict[str, Any]] = []
            expected_objective = -float(frozen["cost_penalty"]) * cost
            expected_objective -= float(frozen["risk_penalty"]) * expected_risk
            expected_terminal = 0.0
            expected_cost = float(cost)
            expected_total_risk = expected_risk
            for observation_id, branch_worlds in sorted(grouped.items()):
                branch_probability = sum(belief[world_id] for world_id in branch_worlds)
                branch_belief = {
                    world_id: belief[world_id] / branch_probability for world_id in branch_worlds
                }
                branch_scores = {world_id: next_scores_all[world_id] for world_id in branch_worlds}
                branch_score_items = tuple(
                    (world_id, tuple(sorted(branch_scores[world_id].items())))
                    for world_id in sorted(branch_scores)
                )
                child = solve(
                    tuple(sorted(branch_belief.items())), branch_score_items,
                    tuple(sorted((*used, action_id))), remaining_budget - cost, remaining_horizon - 1,
                )
                expected_objective += branch_probability * float(child["expected_objective"])
                expected_terminal += branch_probability * float(child["expected_terminal_utility"])
                expected_cost += branch_probability * float(child["expected_cost_units"])
                expected_total_risk += branch_probability * float(child["expected_risk"])
                branches.append({
                    "observation_id": observation_id,
                    "branch_probability": branch_probability,
                    "child": child,
                })
            if expected_objective > float(best["expected_objective"]) + 1e-12:
                best = {
                    "node_type": "action",
                    "action_id": action_id,
                    "action_kind": action["kind"],
                    "action_cost_units": cost,
                    "observation_probability": 1.0,
                    "expected_objective": expected_objective,
                    "expected_terminal_utility": expected_terminal,
                    "expected_cost_units": expected_cost,
                    "expected_risk": expected_total_risk,
                    "belief": [{"world_id": key, "probability": value} for key, value in sorted(belief.items())],
                    "branches": branches,
                    "stop_reason": None,
                }
        return best

    root = solve(
        tuple(sorted(priors.items())),
        tuple((world_id, tuple(sorted(initial_scores[world_id].items()))) for world_id in world_ids),
        (), int(frozen["budget_units"]), int(frozen["horizon"]),
    )
    plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "adaptive_capability_gap_curriculum_proposal",
        "status": "proposal_only",
        "experiment_id": frozen["experiment_id"],
        "input_sha256": _digest(frozen),
        "planner_implementation_sha256": _source_sha256(),
        "scope": {
            "training_split": frozen["training_split"],
            "evaluation_split": frozen["evaluation_split"],
            "provenance_mode": "synthetic_fixture_only",
            "content_payload_read": False,
            "authorization_verified": False,
            "assignment_made": False,
            "training_performed": False,
            "checkpoint_changed": False,
            "final_or_test_accessed": False,
        },
        "bindings": dict(frozen["bindings"]),
        "budget_units": frozen["budget_units"],
        "horizon": frozen["horizon"],
        "decision_tree": root,
        "limitations": [
            "The latent worlds and outcome model are synthetic and fully specified by the protocol.",
            "Exact planning is a small-instance oracle, not a scalable learned policy.",
            "A proposal is not a RAG5 randomized assignment, live authorization, batch read, or optimizer update.",
            "No neural model or GPU computation is involved in this combinatorial planner slice.",
        ],
    }
    plan["plan_sha256"] = _digest(plan)
    return plan
