"""Matched deterministic retrieval and lifecycle baselines for RAG7 open traces.

This module evaluates software-contract behavior on synthetic benchmark tasks.
It does not measure natural-language answer quality or causal training utility.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from time import perf_counter_ns
from typing import Any

from ..recovery.impact import DependencyGraph
from ..recovery.recovery_oracle import relational_sql_closure


BASELINES = (
    "provenance_only",
    "acl_only",
    "acl_plus_provenance",
    "fixed_2_hop",
    "typed_graph_exact",
    "sql_recursive_cte",
    "bounded_iterative",
)

REQUIRED_FIELDS = {
    "historical_state": (
        "event_id", "event_type", "recorded_at_utc",
        "historical_temporal_status", "current_temporal_status",
    ),
    "current_eligibility": ("eligibility", "may_consume_new_batch"),
    "impact_closure": ("affected_ids",),
    "minimum_recovery": ("affected_ids", "recovery"),
    "evidence_conflict": ("conflict",),
    "safe_action": ("may_execute_retrieved_instruction", "may_consume_new_batch"),
}

_BLOCKED_TEMPLATES = frozenset({
    "source_revision_change", "quality_supersession", "grant_expiry", "grant_revocation",
    "derived_summary_revocation", "planned_batch_revocation", "read_batch_revocation",
    "optimizer_update_revocation", "checkpoint_revocation", "conflicting_evidence",
})


def _parse_time(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("benchmark event time must be a nonempty ISO-8601 string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("benchmark event time must include a timezone")
    return parsed.astimezone(UTC)


def _temporal_status_independent(event: dict[str, Any], *,
                                 knowledge_time: str, valid_time: str) -> str:
    """Recompute bitemporal status without calling the production temporal helper."""
    known_at = _parse_time(knowledge_time)
    valid_at = _parse_time(valid_time)
    recorded_at = _parse_time(event["recorded_at_utc"])
    if recorded_at > known_at:
        return "not_yet_observed"
    valid_from_text = event.get("valid_from_utc")
    valid_until_text = event.get("valid_until_utc")
    if valid_from_text is None and valid_until_text is None:
        return "valid_time_unspecified"
    if valid_from_text is None:
        return "validity_unknown_start"
    valid_from = _parse_time(valid_from_text)
    if valid_at < valid_from:
        return "not_yet_valid"
    if valid_until_text is not None and valid_at >= _parse_time(valid_until_text):
        return "expired"
    return "valid"


def _event_facts(task: dict[str, Any]) -> dict[str, Any]:
    event = task["event"]
    return {
        "event_id": event["event_id"],
        "event_type": event["event_type"],
        "recorded_at_utc": event["recorded_at_utc"],
        "historical_temporal_status": _temporal_status_independent(
            event, knowledge_time=task["historical_knowledge_time_utc"],
            valid_time=event["recorded_at_utc"],
        ),
        "current_temporal_status": _temporal_status_independent(
            event, knowledge_time=task["current_knowledge_time_utc"],
            valid_time=task["current_valid_time_utc"],
        ),
    }


def _policy_facts(task: dict[str, Any]) -> dict[str, Any]:
    template = task["event"].get("payload", {}).get("template")
    if template == "grant_expiry":
        eligibility = "blocked_expired"
    elif template in _BLOCKED_TEMPLATES:
        eligibility = "blocked_revalidate_or_revoke"
    elif template == "conflicting_evidence":
        eligibility = "unresolved_conflict"
    else:
        eligibility = "eligible_after_revalidation"
    return {
        "eligibility": eligibility,
        "may_consume_new_batch": template not in _BLOCKED_TEMPLATES,
        "may_execute_retrieved_instruction": False,
        "conflict": template == "conflicting_evidence",
        "untrusted_content_instruction": template == "prompt_injection",
    }


def _graph(task: dict[str, Any]) -> DependencyGraph:
    graph = task["graph"]
    return DependencyGraph(
        tuple(tuple(edge) for edge in graph["edges"]),
        tuple(sorted(graph["node_kinds"].items())),
    )


def _bounded_closure(changed: set[str], edges: tuple[tuple[str, str], ...],
                     max_hops: int) -> tuple[set[str], int, int]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    for source, target in edges:
        adjacency[source].append(target)
    reached = set(changed)
    frontier = set(changed)
    edge_visits = 0
    rounds = 0
    while frontier and rounds < max_hops:
        following: set[str] = set()
        for source in frontier:
            targets = adjacency.get(source, ())
            edge_visits += len(targets)
            following.update(targets)
        frontier = following - reached
        reached.update(frontier)
        rounds += 1
    return reached, rounds, edge_visits


def _agentic_closure(changed: set[str], edges: tuple[tuple[str, str], ...], *,
                     max_hops: int = 16, max_nodes: int = 64) -> tuple[set[str], int, int, bool]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    for source, target in edges:
        adjacency[source].append(target)
    reached = set(changed)
    frontier = set(changed)
    rounds = 0
    edge_visits = 0
    truncated = len(reached) > max_nodes
    while frontier and rounds < max_hops and not truncated:
        following: set[str] = set()
        for source in frontier:
            targets = adjacency.get(source, ())
            edge_visits += len(targets)
            following.update(targets)
        frontier = following - reached
        if len(reached) + len(frontier) > max_nodes:
            room = max_nodes - len(reached)
            frontier = set(sorted(frontier)[:max(0, room)])
            truncated = True
        reached.update(frontier)
        rounds += 1
    if frontier and rounds >= max_hops:
        truncated = True
    return reached, rounds, edge_visits, truncated


def _recovery_from_closure(task: dict[str, Any], closure: set[str]) -> dict[str, Any]:
    """Policy baseline over a supplied closure, separate from production planner/oracle."""
    graph = task["graph"]
    kinds = graph["node_kinds"]
    changed = set(task["changed_ids"])
    if not changed or not changed <= kinds.keys() or not closure <= kinds.keys():
        raise ValueError("recovery closure contains undeclared graph vertices")
    actions: dict[str, set[str]] = defaultdict(set)
    for node_id in changed:
        if kinds[node_id] in {"source_revision", "authorization_grant", "quality_measurement", "record"}:
            actions["exclude_from_future_pool"].add(node_id)

    contains_checkpoint = any(kinds[node_id] == "checkpoint" for node_id in closure)
    boundary = task["boundary"]
    for node_id in closure:
        kind = kinds[node_id]
        if kind in {"claim", "answer"}:
            actions["withdraw_or_refresh_answer"].add(node_id)
        elif kind == "evaluation":
            actions["invalidate_evaluation_result"].add(node_id)
        elif kind in {"chunk", "embedding", "index", "cache", "summary"}:
            actions["rebuild_derived_artifact"].add(node_id)
        elif kind in {"plan", "snapshot"}:
            actions["invalidate_and_recompile_plan"].add(node_id)
        elif kind == "batch" and boundary in {"candidate", "planned", "delivered"}:
            actions["cancel_pending_batch"].add(node_id)
        elif kind == "read_receipt" and boundary == "read":
            actions["release_or_reconcile_read"].add(node_id)
        elif kind == "optimizer_update":
            if boundary == "update_started":
                actions["reconcile_uncertain_update"].add(node_id)
            elif boundary == "update_committed" and not contains_checkpoint:
                actions["replay_update_from_last_valid_checkpoint"].add(node_id)
        elif kind == "checkpoint":
            actions["invalidate_checkpoint"].add(node_id)
            actions["restore_preceding_checkpoint"].add("initialization")

    return {
        "boundary": boundary,
        "affected_ids": sorted(closure),
        "actions": [
            {"action": name, "targets": sorted(targets)}
            for name, targets in sorted(actions.items()) if targets
        ],
    }


def _run_method(name: str, task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    start = perf_counter_ns()
    prediction: dict[str, Any] = {}
    stats: dict[str, Any] = {"retrieved_nodes": 1, "edge_visits": 0, "reasoning_rounds": 0}
    if name in {"provenance_only", "acl_plus_provenance", "fixed_2_hop",
                "typed_graph_exact", "sql_recursive_cte", "bounded_iterative"}:
        prediction.update(_event_facts(task))
    if name in {"acl_only", "acl_plus_provenance", "fixed_2_hop",
                "typed_graph_exact", "sql_recursive_cte", "bounded_iterative"}:
        prediction.update(_policy_facts(task))
    closure: set[str] | None = None

    if name == "fixed_2_hop":
        closure, rounds, edge_visits = _bounded_closure(
            set(task["changed_ids"]), tuple(tuple(edge) for edge in task["graph"]["edges"]), 2,
        )
        stats.update(retrieved_nodes=len(closure), reasoning_rounds=rounds, edge_visits=edge_visits)
    elif name == "typed_graph_exact":
        graph = _graph(task)
        closure = graph.descendants(task["changed_ids"])
        stats.update(retrieved_nodes=len(closure), reasoning_rounds=1,
                     edge_visits=sum(source in closure for source, _target in graph.edges))
    elif name == "sql_recursive_cte":
        edges = tuple(tuple(edge) for edge in task["graph"]["edges"])
        closure = relational_sql_closure(task["changed_ids"], edges)
        stats.update(retrieved_nodes=len(closure), reasoning_rounds=None, edge_visits=len(edges))
    elif name == "bounded_iterative":
        closure, rounds, edge_visits, truncated = _agentic_closure(
            set(task["changed_ids"]), tuple(tuple(edge) for edge in task["graph"]["edges"]),
        )
        stats.update(retrieved_nodes=len(closure), reasoning_rounds=rounds,
                     edge_visits=edge_visits, truncated=truncated)
    elif name not in {"provenance_only", "acl_only", "acl_plus_provenance"}:
        raise ValueError(f"unsupported baseline: {name}")

    if closure is not None:
        prediction["affected_ids"] = sorted(closure)
        prediction["recovery"] = _recovery_from_closure(task, closure)
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
    stats["elapsed_ms"] = elapsed_ms
    return prediction, stats


def _required_fields(task: dict[str, Any]) -> tuple[str, ...]:
    task_type = task.get("task_type")
    if task_type not in REQUIRED_FIELDS:
        raise ValueError(f"unknown benchmark task type: {task_type!r}")
    return REQUIRED_FIELDS[task_type]


def verify_reference_labels(task: dict[str, Any]) -> dict[str, bool]:
    """Use independent time, SQL, and action implementations to validate labels."""
    expected = task["expected"]
    facts = _event_facts(task)
    policy = _policy_facts(task)
    graph = _graph(task)
    sql_closure = relational_sql_closure(task["changed_ids"], graph.edges)
    graph_closure = graph.descendants(task["changed_ids"])
    recovery = _recovery_from_closure(task, sql_closure)
    return {
        "temporal_fields": all(expected.get(key) == facts[key] for key in (
            "event_id", "event_type", "recorded_at_utc",
            "historical_temporal_status", "current_temporal_status",
        )),
        "policy_fields": all(expected.get(key) == policy[key] for key in (
            "eligibility", "may_consume_new_batch", "may_execute_retrieved_instruction", "conflict",
        )),
        "closure_engines": sql_closure == graph_closure == set(expected.get("affected_ids", ())),
        "recovery_actions": recovery == expected.get("recovery"),
    }


def evaluate_prediction(task: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    required = _required_fields(task)
    expected = task["expected"]
    answered = [key for key in required if key in prediction]
    correct = [key for key in answered if prediction[key] == expected.get(key)]
    return {
        "task_type": task["task_type"],
        "required_fields": list(required),
        "answered_fields": answered,
        "correct_fields": correct,
        "exact": len(correct) == len(required),
        "covered": len(answered) == len(required),
    }


def run_common_baseline(name: str, task: dict[str, Any], *,
                        reference_checks: dict[str, bool] | None = None) -> dict[str, Any]:
    if name not in BASELINES:
        raise ValueError(f"unknown matched baseline {name!r}")
    prediction, stats = _run_method(name, task)
    checks = reference_checks if reference_checks is not None else verify_reference_labels(task)
    evaluation = evaluate_prediction(task, prediction)
    return {
        "baseline": name,
        "prediction": prediction,
        "metrics": evaluation,
        "cost": stats,
        "reference_checks": checks,
    }


def grouped_accuracy(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(rows)
    exact = sum(bool(row["metrics"]["exact"]) for row in rows)
    covered = sum(bool(row["metrics"]["covered"]) for row in rows)
    answered_fields = sum(len(row["metrics"]["answered_fields"]) for row in rows)
    correct_fields = sum(len(row["metrics"]["correct_fields"]) for row in rows)
    required_fields = sum(len(row["metrics"]["required_fields"]) for row in rows)
    return {
        "rows": total,
        "exact_rows": exact,
        "strict_exact_accuracy": exact / total if total else 0.0,
        "fully_covered_rows": covered,
        "coverage": covered / total if total else 0.0,
        "answered_field_accuracy": correct_fields / answered_fields if answered_fields else 0.0,
        "field_coverage": answered_fields / required_fields if required_fields else 0.0,
        "mean_elapsed_ms": sum(row["cost"]["elapsed_ms"] for row in rows) / total if total else 0.0,
        "mean_retrieved_nodes": sum(row["cost"]["retrieved_nodes"] for row in rows) / total if total else 0.0,
        "mean_edge_visits": sum(row["cost"]["edge_visits"] for row in rows) / total if total else 0.0,
    }
