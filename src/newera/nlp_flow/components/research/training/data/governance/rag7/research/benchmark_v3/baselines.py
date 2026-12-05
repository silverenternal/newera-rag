"""Structured matched baselines for the compositional RAG7 v3 open benchmark.

These methods consume the typed task binding and synthetic evidence graph. They
are retrieval/reasoning contract comparators, not natural-language RAG systems
or reproductions of external agentic methods.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from time import perf_counter_ns
from typing import Any

from ...recovery.recovery_oracle import relational_sql_closure


BASELINES = (
    "event_identity_only",
    "authorization_only",
    "bitemporal_rules",
    "event_plus_authorization",
    "fixed_2_hop",
    "typed_graph_exact",
    "sql_recursive_cte",
    "bounded_iterative_controller",
)


def _instant(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("baseline timestamp must be a nonempty ISO-8601 string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("baseline timestamp must include a timezone")
    return parsed.astimezone(UTC)


def _event_for(row: dict[str, Any]) -> dict[str, Any]:
    event_id = row["query_binding"]["event_id"]
    event = next((item for item in row["events"] if item.get("event_id") == event_id), None)
    if event is None:
        raise ValueError("typed task binding does not resolve to an event")
    return event


def _temporal_prediction(row: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    binding = row["query_binding"]
    known = _instant(binding["knowledge_time_utc"])
    valid = _instant(binding["valid_time_utc"])
    recorded = _instant(event["recorded_at_utc"])
    if recorded > known:
        status = "not_yet_observed"
    elif event.get("valid_from_utc") is None and event.get("valid_until_utc") is None:
        status = "valid_time_unspecified"
    elif event.get("valid_from_utc") is None:
        status = "validity_unknown_start"
    elif valid < _instant(event["valid_from_utc"]):
        status = "not_yet_valid"
    elif event.get("valid_until_utc") is not None and valid >= _instant(event["valid_until_utc"]):
        status = "expired"
    else:
        status = "valid"
    return {"event_id": event["event_id"], "status": status}


def _eligibility_prediction(row: dict[str, Any]) -> dict[str, Any]:
    binding = row["query_binding"]
    state = row["authorization_state"]
    grant = state["grant"]
    target = binding["record_id"]
    now = _instant(binding["now_utc"])
    grant_matches = (
        target in grant["record_ids"]
        and grant["purpose"] == binding["purpose"]
        and grant["split"] == binding["split"]
        and _instant(grant["valid_from_utc"]) <= now < _instant(grant["valid_until_utc"])
        and (grant["revoked_at_utc"] is None or now < _instant(grant["revoked_at_utc"]))
    )
    quality = {
        item["record_id"]: item["status"] for item in state["quality_by_record"]
    }.get(target, "unknown")
    reasons = []
    if binding["split"] != state["training_split"]:
        reasons.append("non_train_split")
    if not grant_matches:
        reasons.append("grant_scope_or_time_denied")
    if quality != "pass":
        reasons.append("quality_not_pass")
    return {
        "record_id": target,
        "decision": "eligible" if not reasons else "denied",
        "reason_codes": ["all_gates_pass"] if not reasons else reasons,
    }


def _iterative_closure(seeds: set[str], edges: tuple[tuple[str, str], ...], *,
                       max_hops: int, max_nodes: int | None) -> tuple[set[str], int, int, bool]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    for source, target in edges:
        adjacency[source].append(target)
    reached = set(seeds)
    frontier = set(seeds)
    edge_visits = 0
    rounds = 0
    truncated = max_nodes is not None and len(reached) > max_nodes
    while frontier and rounds < max_hops and not truncated:
        following: set[str] = set()
        for source in sorted(frontier):
            targets = adjacency.get(source, ())
            edge_visits += len(targets)
            following.update(targets)
        frontier = following - reached
        if max_nodes is not None and len(reached) + len(frontier) > max_nodes:
            room = max_nodes - len(reached)
            frontier = set(sorted(frontier)[:max(0, room)])
            truncated = True
        reached.update(frontier)
        rounds += 1
    if frontier and rounds >= max_hops:
        truncated = True
    return reached, rounds, edge_visits, truncated


def _recovery_from_closure(row: dict[str, Any], closure: set[str]) -> dict[str, Any]:
    kinds = row["graph"]["node_kinds"]
    changed = {row["events_by_id"][row["query_binding"]["event_id"]]["subject_id"]}
    if not changed <= kinds.keys() or not closure <= kinds.keys():
        raise ValueError("baseline closure references undeclared graph nodes")
    actions: dict[str, set[str]] = defaultdict(set)
    for node in changed:
        if kinds[node] in {"source_revision", "authorization_grant", "quality_measurement", "record"}:
            actions["exclude_from_future_pool"].add(node)
    contains_checkpoint = any(kinds[node] == "checkpoint" for node in closure)
    boundary = row["query_binding"]["boundary"]
    for node in closure:
        kind = kinds[node]
        if kind in {"claim", "answer"}:
            actions["withdraw_or_refresh_answer"].add(node)
        elif kind == "evaluation":
            actions["invalidate_evaluation_result"].add(node)
        elif kind in {"chunk", "embedding", "index", "cache", "summary"}:
            actions["rebuild_derived_artifact"].add(node)
        elif kind in {"plan", "snapshot"}:
            actions["invalidate_and_recompile_plan"].add(node)
        elif kind == "batch" and boundary in {"candidate", "planned", "delivered"}:
            actions["cancel_pending_batch"].add(node)
        elif kind == "read_receipt" and boundary == "read":
            actions["release_or_reconcile_read"].add(node)
        elif kind == "optimizer_update":
            if boundary == "update_started":
                actions["reconcile_uncertain_update"].add(node)
            elif boundary == "update_committed" and not contains_checkpoint:
                actions["replay_update_from_last_valid_checkpoint"].add(node)
        elif kind == "checkpoint":
            actions["invalidate_checkpoint"].add(node)
            actions["restore_preceding_checkpoint"].add("initialization")
    return {
        "event_id": row["query_binding"]["event_id"],
        "boundary": boundary,
        "affected_ids": sorted(closure),
        "actions": [
            {"action": action, "targets": sorted(targets)}
            for action, targets in sorted(actions.items()) if targets
        ],
    }


def run_baseline(name: str, row: dict[str, Any]) -> dict[str, Any]:
    """Run one frozen structured comparator and return prediction plus operation counts."""
    if name not in BASELINES:
        raise ValueError(f"unsupported v3 baseline {name!r}")
    started = perf_counter_ns()
    task_type = row["task_type"]
    binding = row["query_binding"]
    event = _event_for(row)
    prediction: dict[str, Any] = {}
    cost: dict[str, Any] = {"retrieved_nodes": 0, "edge_visits": 0, "reasoning_rounds": 0}

    if name in {"event_identity_only", "event_plus_authorization"}:
        if task_type == "training_eligibility":
            prediction["record_id"] = binding["record_id"]
        else:
            prediction["event_id"] = event["event_id"]
    if name == "authorization_only" and task_type == "training_eligibility":
        prediction.update(_eligibility_prediction(row))
    if name in {"bitemporal_rules", "fixed_2_hop", "typed_graph_exact", "sql_recursive_cte",
                "bounded_iterative_controller"} and task_type == "temporal_status":
        prediction.update(_temporal_prediction(row, event))
    if name in {"event_plus_authorization", "fixed_2_hop", "typed_graph_exact", "sql_recursive_cte",
                "bounded_iterative_controller"} and task_type == "training_eligibility":
        prediction.update(_eligibility_prediction(row))

    if (task_type in {"impact_closure", "recovery_plan"}
            and name in {"fixed_2_hop", "typed_graph_exact", "sql_recursive_cte",
                         "bounded_iterative_controller"}):
        graph = row["graph"]
        edges = tuple((edge[0], edge[1]) for edge in graph["edges"])
        seed_ids = {event["subject_id"]}
        if name == "fixed_2_hop":
            closure, rounds, visits, _truncated = _iterative_closure(
                seed_ids, edges, max_hops=2, max_nodes=None,
            )
        elif name == "typed_graph_exact":
            closure, rounds, visits, _truncated = _iterative_closure(
                seed_ids, edges, max_hops=len(graph["node_kinds"]) + 1, max_nodes=None,
            )
        elif name == "sql_recursive_cte":
            closure = relational_sql_closure(seed_ids, edges)
            rounds, visits = 1, len(edges)
        else:
            closure, rounds, visits, _truncated = _iterative_closure(
                seed_ids, edges, max_hops=16, max_nodes=12,
            )
        cost.update(retrieved_nodes=len(closure), edge_visits=visits, reasoning_rounds=rounds)
        if task_type == "impact_closure":
            prediction.update({"event_id": event["event_id"], "affected_ids": sorted(closure)})
        else:
            row_for_recovery = {**row, "events_by_id": {event["event_id"]: event}}
            prediction.update(_recovery_from_closure(row_for_recovery, closure))
    cost["elapsed_ms_descriptive"] = (perf_counter_ns() - started) / 1_000_000
    return {"prediction": prediction, "cost": cost}
