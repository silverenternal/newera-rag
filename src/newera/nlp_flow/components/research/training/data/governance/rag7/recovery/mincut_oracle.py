"""Small-graph exhaustive oracle for minimum governance recovery cuts.

This module deliberately avoids the production max-flow implementation. It
uses direct reachability and exhaustive target subsets and is intended for
fixtures/dev benchmark graphs, where it serves as an independent optimality
check rather than as the scalable solver.
"""
from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Iterable, Mapping


_BOUNDARIES = {
    "candidate", "planned", "delivered", "read", "update_started",
    "update_committed", "checkpoint_saved", "evaluation_completed",
}
_SOURCE_KINDS = {"source_revision", "authorization_grant", "quality_measurement", "record"}
_OUTPUT_KINDS = {
    "claim", "answer", "evidence_bundle", "derived_artifact", "chunk", "embedding",
    "index", "cache", "summary", "evaluation",
}
_COST_COMPONENTS = (
    "gpu_rebuild_milliseconds",
    "replay_tokens",
    "discarded_unaffected_work_units",
    "quality_loss_micropoints",
    "overremoved_records",
)
_ALLOWED_ACTIONS = {
    "exclude_from_future_pool", "withdraw_or_refresh_answer", "invalidate_evaluation_result",
    "rebuild_derived_artifact", "invalidate_and_recompile_plan", "cancel_pending_batch",
    "release_or_reconcile_read", "reconcile_uncertain_update",
    "replay_update_from_last_valid_checkpoint", "invalidate_checkpoint", "restore_preceding_checkpoint",
}


def _repair_action(kind: str, boundary: str, *, affected_checkpoint: bool) -> str | None:
    if kind in {"answer", "claim"}:
        return "withdraw_or_refresh_answer"
    if kind == "evaluation":
        return "invalidate_evaluation_result"
    if kind in _OUTPUT_KINDS - {"answer", "claim", "evaluation"}:
        return "rebuild_derived_artifact"
    if kind in {"plan", "snapshot"}:
        return "invalidate_and_recompile_plan"
    if kind == "checkpoint":
        return "invalidate_checkpoint"
    if kind == "batch":
        return "cancel_pending_batch" if boundary in {"candidate", "planned", "delivered"} else None
    if kind == "read_receipt" and boundary == "read":
        return "release_or_reconcile_read"
    if kind == "optimizer_update":
        if boundary == "update_started":
            return "reconcile_uncertain_update"
        if boundary == "update_committed" and not affected_checkpoint:
            return "replay_update_from_last_valid_checkpoint"
    return None


def _sink_kinds(boundary: str, *, affected_checkpoint: bool) -> set[str]:
    sinks = set(_OUTPUT_KINDS)
    by_boundary = {
        "candidate": set(),
        "planned": {"plan", "snapshot"},
        "delivered": {"batch"},
        "read": {"read_receipt"},
        "update_started": {"optimizer_update"},
        "update_committed": {"checkpoint"} if affected_checkpoint else {"optimizer_update"},
        "checkpoint_saved": {"checkpoint"},
        "evaluation_completed": {"evaluation"},
    }
    sinks.update(by_boundary[boundary])
    return sinks


def oracle_minimum_recovery_cut(
    node_kinds: dict[str, str],
    edges: Iterable[tuple[str, str]],
    changed_ids: Iterable[str],
    *,
    boundary: str,
    max_candidates: int = 22,
    node_costs: Mapping[str, Mapping[str, int]] | None = None,
    cost_weights: tuple[int, int, int, int, int] | None = None,
    allowed_actions: Iterable[str] | None = None,
) -> dict[str, object]:
    """Exhaustively find an optimal separator, independently of the flow solver."""
    if boundary not in _BOUNDARIES:
        raise ValueError("unknown lifecycle boundary in minimum-cut oracle")
    changed = set(changed_ids)
    if not changed or not changed <= node_kinds.keys():
        raise ValueError("oracle changed IDs must be declared graph nodes")
    relation = tuple(edges)
    reached = set(changed)
    while True:
        expanded = reached | {target for source, target in relation if source in reached}
        if expanded == reached:
            break
        reached = expanded
    affected_checkpoint = any(node_kinds[node] == "checkpoint" for node in reached)
    sink_kinds = _sink_kinds(boundary, affected_checkpoint=affected_checkpoint)
    sinks = tuple(sorted(node for node in reached if node_kinds[node] in sink_kinds))
    action_policy = _ALLOWED_ACTIONS if allowed_actions is None else set(allowed_actions)
    if not action_policy <= _ALLOWED_ACTIONS:
        raise ValueError("weighted oracle policy contains an unknown recovery action")
    candidates = tuple(sorted(
        node for node in reached
        if (action := _repair_action(
            node_kinds[node], boundary, affected_checkpoint=affected_checkpoint,
        )) is not None and action in action_policy
    ))
    if len(candidates) > max_candidates:
        raise ValueError("exhaustive minimum-cut oracle candidate limit exceeded")
    if (node_costs is None) != (cost_weights is None):
        raise ValueError("weighted oracle requires both per-node costs and policy weights")
    if node_costs is not None:
        if set(node_costs) != set(candidates):
            raise ValueError("weighted oracle needs exactly one vector per actionable target")
        if (not isinstance(cost_weights, tuple) or len(cost_weights) != len(_COST_COMPONENTS)
                or any(type(weight) is not int or weight <= 0 for weight in cost_weights)):
            raise ValueError("weighted oracle requires five positive integer policy weights")
        for vector in node_costs.values():
            if (set(vector) != set(_COST_COMPONENTS)
                    or any(type(vector[name]) is not int or vector[name] < 0 for name in _COST_COMPONENTS)):
                raise ValueError("weighted oracle received a malformed cost vector")
    adjacency: dict[str, list[str]] = {}
    for source, target in relation:
        adjacency.setdefault(source, []).append(target)

    def separates(cut: frozenset[str]) -> bool:
        active = changed - cut
        visited = set(active)
        queue = deque(sorted(active))
        while queue:
            source = queue.popleft()
            for target in adjacency.get(source, ()):
                if target in cut or target in visited:
                    continue
                visited.add(target)
                queue.append(target)
        return not (visited & set(sinks))

    best: tuple[int, int, tuple[str, ...]] | None = None
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            cut = frozenset(subset)
            if separates(cut):
                if node_costs is None:
                    return {
                        "repair_cut": list(subset),
                        "protected_sinks": list(sinks),
                        "cut_cardinality": size,
                        "objective_cost": size,
                        "candidate_count": len(candidates),
                        "oracle": "exhaustive subset enumeration plus independent reachability",
                    }
                assert cost_weights is not None
                score = sum(
                    node_costs[node_id][name] * weight
                    for node_id in subset
                    for name, weight in zip(_COST_COMPONENTS, cost_weights, strict=True)
                )
                candidate_result = (score, size, subset)
                if best is None or candidate_result < best:
                    best = candidate_result
    if best is None:
        raise ValueError("oracle found no separator in the declared repair action vocabulary")
    score, size, subset = best
    totals = {
        name: sum(node_costs[node_id][name] for node_id in subset)
        for name in _COST_COMPONENTS
    }
    return {
        "repair_cut": list(subset),
        "protected_sinks": list(sinks),
        "cut_cardinality": size,
        "objective_cost": score,
        "cost_components": totals,
        "candidate_count": len(candidates),
        "oracle": "exhaustive weighted subset enumeration plus independent reachability",
    }


def verify_recovery_cut(
    node_kinds: dict[str, str],
    edges: Iterable[tuple[str, str]],
    changed_ids: Iterable[str],
    repair_cut: Iterable[str],
    *,
    boundary: str,
) -> bool:
    """Independently check that a supplied target set disconnects every protected sink."""
    if boundary not in _BOUNDARIES:
        raise ValueError("unknown lifecycle boundary in minimum-cut verifier")
    changed = set(changed_ids)
    cut = set(repair_cut)
    if not changed or not changed <= node_kinds.keys() or not cut <= node_kinds.keys():
        raise ValueError("changed IDs and cut targets must be declared graph nodes")
    relation = tuple(edges)
    affected = set(changed)
    while True:
        expanded = affected | {target for source, target in relation if source in affected}
        if expanded == affected:
            break
        affected = expanded
    affected_checkpoint = any(node_kinds[node] == "checkpoint" for node in affected)
    sink_kinds = _sink_kinds(boundary, affected_checkpoint=affected_checkpoint)
    sinks = {node for node in affected if node_kinds[node] in sink_kinds}
    if not cut <= affected:
        return False
    adjacency: dict[str, list[str]] = {}
    for source, target in relation:
        adjacency.setdefault(source, []).append(target)
    visited = changed - cut
    queue = deque(sorted(visited))
    while queue:
        source = queue.popleft()
        for target in adjacency.get(source, ()):
            if target in cut or target in visited:
                continue
            visited.add(target)
            queue.append(target)
    return not (visited & sinks)
