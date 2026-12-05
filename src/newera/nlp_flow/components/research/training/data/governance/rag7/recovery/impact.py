"""Typed event impact closure and deterministic minimum-recovery recommendations."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable


BOUNDARIES = (
    "candidate",
    "planned",
    "delivered",
    "read",
    "update_started",
    "update_committed",
    "checkpoint_saved",
    "evaluation_completed",
)

ALLOWED_ACTIONS = frozenset({
    "exclude_from_future_pool",
    "withdraw_or_refresh_answer",
    "invalidate_evaluation_result",
    "rebuild_derived_artifact",
    "invalidate_and_recompile_plan",
    "cancel_pending_batch",
    "release_or_reconcile_read",
    "reconcile_uncertain_update",
    "replay_update_from_last_valid_checkpoint",
    "invalidate_checkpoint",
    "restore_preceding_checkpoint",
})


@dataclass(frozen=True)
class DependencyGraph:
    """Directed dependency graph; edges point from changed input to derived artifact."""

    edges: tuple[tuple[str, str], ...]
    node_kinds: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        kinds = dict(self.node_kinds)
        if len(kinds) != len(self.node_kinds) or any(not key or not value for key, value in kinds.items()):
            raise ValueError("node kinds must have unique nonempty identifiers")
        seen: set[tuple[str, str]] = set()
        for source, target in self.edges:
            if source == target or source not in kinds or target not in kinds:
                raise ValueError("impact edges need distinct, typed endpoints")
            if (source, target) in seen:
                raise ValueError("impact edges must be unique")
            seen.add((source, target))

    @property
    def kinds(self) -> dict[str, str]:
        return dict(self.node_kinds)

    def descendants(self, changed: Iterable[str]) -> set[str]:
        kinds = self.kinds
        seeds = set(changed)
        if not seeds or not seeds <= kinds.keys():
            raise ValueError("changed nodes must be nonempty members of the graph")
        adjacency: dict[str, list[str]] = defaultdict(list)
        for source, target in self.edges:
            adjacency[source].append(target)
        reached = set(seeds)
        queue = deque(sorted(seeds))
        while queue:
            current = queue.popleft()
            for target in adjacency.get(current, ()):
                if target not in reached:
                    reached.add(target)
                    queue.append(target)
        return reached


def relational_closure_oracle(changed: Iterable[str],
                              edges: Iterable[tuple[str, str]]) -> set[str]:
    """Fixed-point oracle independent of the graph traversal implementation."""
    reached = set(changed)
    if not reached:
        raise ValueError("oracle requires at least one changed node")
    relation = tuple(edges)
    while True:
        following = reached | {
            target for source, target in relation if source in reached
        }
        if following == reached:
            return reached
        reached = following


@dataclass(frozen=True)
class RecoveryPlan:
    boundary: str
    affected_ids: tuple[str, ...]
    actions: tuple[tuple[str, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        if self.boundary not in BOUNDARIES:
            raise ValueError("unknown training lifecycle boundary")
        if len(self.affected_ids) != len(set(self.affected_ids)):
            raise ValueError("recovery impact IDs must be unique")
        for action, targets in self.actions:
            if action not in ALLOWED_ACTIONS or not targets:
                raise ValueError("recovery plan contains an unsupported or empty action")

    def to_dict(self) -> dict[str, object]:
        return {
            "boundary": self.boundary,
            "affected_ids": list(self.affected_ids),
            "actions": [{"action": action, "targets": list(targets)}
                        for action, targets in self.actions],
        }


def plan_minimum_recovery(
    graph: DependencyGraph,
    changed_ids: Iterable[str],
    *,
    boundary: str,
    preceding_checkpoints: dict[str, str | None] | None = None,
) -> RecoveryPlan:
    """Produce conservative, deterministic actions; this function never executes them."""
    if boundary not in BOUNDARIES:
        raise ValueError("unknown training lifecycle boundary")
    changed = set(changed_ids)
    affected = graph.descendants(changed)
    kinds = graph.kinds
    targets: dict[str, set[str]] = defaultdict(set)

    for node_id in changed:
        if kinds[node_id] in {
            "source_revision", "authorization_grant", "quality_measurement", "record",
        }:
            targets["exclude_from_future_pool"].add(node_id)
    has_affected_checkpoint = any(kinds[node_id] == "checkpoint" for node_id in affected)
    for node_id in affected:
        kind = kinds[node_id]
        if kind in {"answer", "claim"}:
            targets["withdraw_or_refresh_answer"].add(node_id)
        elif kind == "evaluation":
            targets["invalidate_evaluation_result"].add(node_id)
        elif kind in {"chunk", "embedding", "index", "cache", "summary"}:
            targets["rebuild_derived_artifact"].add(node_id)
        elif kind in {"plan", "snapshot"}:
            targets["invalidate_and_recompile_plan"].add(node_id)
        elif kind == "batch" and boundary in {"candidate", "planned", "delivered"}:
            targets["cancel_pending_batch"].add(node_id)
        elif kind == "read_receipt" and boundary == "read":
            targets["release_or_reconcile_read"].add(node_id)
        elif kind == "optimizer_update":
            if boundary == "update_started":
                targets["reconcile_uncertain_update"].add(node_id)
            elif boundary == "update_committed" and not has_affected_checkpoint:
                targets["replay_update_from_last_valid_checkpoint"].add(node_id)

    checkpoints = sorted(node_id for node_id in affected if kinds[node_id] == "checkpoint")
    for checkpoint in checkpoints:
        targets["invalidate_checkpoint"].add(checkpoint)
        predecessor = (preceding_checkpoints or {}).get(checkpoint)
        if predecessor is None:
            targets["restore_preceding_checkpoint"].add("initialization")
        elif predecessor not in affected and kinds.get(predecessor) == "checkpoint":
            targets["restore_preceding_checkpoint"].add(predecessor)
        else:
            targets["restore_preceding_checkpoint"].add("latest_unaffected_ancestor")

    actions = tuple(
        (name, tuple(sorted(ids)))
        for name, ids in sorted(targets.items())
        if ids
    )
    return RecoveryPlan(boundary, tuple(sorted(affected)), actions)
