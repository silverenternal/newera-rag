"""Exact small-pool robust planner for governed multi-capability interventions."""
from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any, Mapping


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _action_blockers(action: Mapping[str, Any], case_scope: str) -> list[str]:
    blockers = []
    if action.get("action_class") in {"source_intervention", "training_repair"}:
        evidence = action.get("evidence_grade")
        accepted = evidence in {"randomized_intervention", "oracle_verified_synthetic"}
        if not accepted:
            blockers.append("effect_evidence_not_identified")
        auth_ok = action.get("authorization_current") is True
        if case_scope == "synthetic_only":
            auth_ok = auth_ok and action.get("authorization_scope") == "synthetic_fixture"
        if not auth_ok:
            blockers.append("exact_authorization_not_current_for_scope")
    if action.get("action_class") == "training_repair" and action.get("task_oracle_status") != "pass":
        blockers.append("task_oracle_not_independently_verified")
    return blockers


def _portfolio_metrics(action_ids: tuple[str, ...], actions: Mapping[str, Mapping[str, Any]],
                       capabilities: list[Mapping[str, Any]]) -> dict[str, Any]:
    chosen = [actions[action_id] for action_id in action_ids]
    cost = sum(float(action["cost_units"]) for action in chosen)
    effects = {}
    for capability in capabilities:
        capability_id = capability["capability_id"]
        lower = sum(float(action["effects"][capability_id][0]) for action in chosen)
        upper = sum(float(action["effects"][capability_id][1]) for action in chosen)
        effects[capability_id] = {"lower": lower, "upper": upper}
    target_ratios = [
        effects[item["capability_id"]]["lower"] / max(float(item["minimum_gain"]), 1e-12)
        for item in capabilities if item["role"] == "target" and float(item["minimum_gain"]) > 0
    ]
    protected_margins = [
        effects[item["capability_id"]]["lower"] - float(item["minimum_delta"])
        for item in capabilities if item["role"] == "protected"
    ]
    targets_pass = all(
        effects[item["capability_id"]]["lower"] + 1e-12 >= float(item["minimum_gain"])
        for item in capabilities if item["role"] == "target"
    )
    protected_pass = all(margin >= -1e-12 for margin in protected_margins)
    return {
        "action_ids": list(action_ids), "cost_units": cost, "effects": effects,
        "worst_target_ratio": min(target_ratios, default=1.0),
        "minimum_protected_margin": min(protected_margins, default=0.0),
        "targets_pass": targets_pass, "protected_floors_pass": protected_pass,
        "robust_feasible": targets_pass and protected_pass,
    }


def _enumerate(case: Mapping[str, Any], budget: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    action_rows = {row["action_id"]: row for row in case["actions"]}
    eligible = [
        action_id for action_id, action in action_rows.items()
        if action["action_class"] in {"source_intervention", "training_repair"}
        and not _action_blockers(action, case["scope"])
    ]
    feasible = []
    for size in range(len(eligible) + 1):
        for combination in itertools.combinations(sorted(eligible), size):
            metrics = _portfolio_metrics(combination, action_rows, case["capabilities"])
            if metrics["cost_units"] <= budget + 1e-12 and metrics["robust_feasible"]:
                feasible.append(metrics)
    pareto = []
    for row in feasible:
        dominated = any(
            other is not row
            and other["worst_target_ratio"] >= row["worst_target_ratio"]
            and other["minimum_protected_margin"] >= row["minimum_protected_margin"]
            and other["cost_units"] <= row["cost_units"]
            and (
                other["worst_target_ratio"] > row["worst_target_ratio"]
                or other["minimum_protected_margin"] > row["minimum_protected_margin"]
                or other["cost_units"] < row["cost_units"]
            )
            for other in feasible
        )
        if not dominated:
            pareto.append(row)
    pareto.sort(key=lambda item: (item["cost_units"], -item["worst_target_ratio"], item["action_ids"]))
    return feasible, pareto


def compile_robust_portfolio(case: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Enumerate robustly feasible intervention sets for one isolated scenario.

    Effect intervals are interpreted adversarially: target gains use their lower
    bounds and protected capability deltas must meet floors at their lower bounds.
    The exact enumeration is a control-plane oracle, not a neural fallback.
    """
    if case.get("scope") != "synthetic_only" or protocol.get("production_execution_enabled") is not False:
        raise PermissionError("this planner only evaluates isolated synthetic proposals")
    budget = float(protocol["budget_units"])
    if len(case.get("actions", [])) > int(protocol["max_actions_exact"]):
        raise ValueError("action pool exceeds the registered exact-enumeration limit")
    action_rows = {row["action_id"]: row for row in case["actions"]}
    if len(action_rows) != len(case["actions"]):
        raise ValueError("action IDs must be unique")
    for action in case["actions"]:
        if set(action.get("effects", {})) != {item["capability_id"] for item in case["capabilities"]}:
            raise ValueError("every action must bind an interval for every capability")
        if any(len(pair) != 2 or float(pair[0]) > float(pair[1]) for pair in action["effects"].values()):
            raise ValueError("action effect intervals are malformed")
        if float(action["cost_units"]) < 0:
            raise ValueError("action cost must be nonnegative")

    feasible, pareto = _enumerate(case, budget)
    if case.get("no_action_required") is True:
        route = "monitor"
        selected = None
    elif feasible:
        route = "training_portfolio_proposal"
        selected = min(
            feasible,
            key=lambda item: (item["cost_units"], -item["worst_target_ratio"],
                              -item["minimum_protected_margin"], item["action_ids"]),
        )
    else:
        eligible_probe = [
            action for action in case["actions"]
            if action["action_class"] == "evidence_probe" and action.get("proposal_only") is True
        ]
        route = "request_evidence" if eligible_probe else "abstain"
        selected = None
    blocked = {
        action["action_id"]: _action_blockers(action, case["scope"])
        for action in case["actions"] if _action_blockers(action, case["scope"])
    }
    body = {
        "case_id": case["case_id"], "case_sha256": _digest(case), "route": route,
        "selected_portfolio": selected, "pareto_frontier": pareto,
        "robust_feasible_portfolio_count": len(feasible), "blocked_actions": blocked,
        "action_count": len(case["actions"]), "budget_units": budget,
        "action_space_is_exactly_enumerated": True,
        "worst_case_interval_semantics": True,
        "proposal_only": True, "training_performed": False,
    }
    return {**body, "decision_sha256": _digest(body)}
