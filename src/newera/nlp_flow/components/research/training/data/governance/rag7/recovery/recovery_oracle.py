"""Independent fixed-point and policy oracle for RAG7 recovery evaluation."""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from typing import Iterable


_VALID_BOUNDARIES = {
    "candidate", "planned", "delivered", "read", "update_started",
    "update_committed", "checkpoint_saved", "evaluation_completed",
}


def relational_sql_closure(seeds: Iterable[str], edges: Iterable[tuple[str, str]]) -> set[str]:
    """Evaluate transitive impact closure in SQLite, independent of Python graph walkers."""
    seed_ids = sorted(set(seeds))
    relation = tuple(edges)
    if not seed_ids or any(not isinstance(item, str) or not item for item in seed_ids):
        raise ValueError("SQL closure requires nonempty seed identifiers")
    if any(not isinstance(edge, tuple) or len(edge) != 2
           or any(not isinstance(item, str) or not item for item in edge)
           for edge in relation):
        raise ValueError("SQL closure edges must contain nonempty string endpoints")
    with sqlite3.connect(":memory:") as connection:
        connection.executescript(
            "CREATE TABLE seeds(node_id TEXT PRIMARY KEY);"
            "CREATE TABLE edges(source_id TEXT NOT NULL,target_id TEXT NOT NULL,"
            "PRIMARY KEY(source_id,target_id));"
        )
        connection.executemany("INSERT INTO seeds VALUES(?)", ((item,) for item in seed_ids))
        connection.executemany("INSERT OR IGNORE INTO edges VALUES(?,?)", relation)
        rows = connection.execute(
            "WITH RECURSIVE closure(node_id) AS ("
            "SELECT node_id FROM seeds UNION "
            "SELECT edges.target_id FROM edges JOIN closure ON edges.source_id=closure.node_id"
            ") SELECT node_id FROM closure ORDER BY node_id"
        ).fetchall()
    return {row[0] for row in rows}


def oracle_recovery(
    node_kinds: dict[str, str],
    edges: Iterable[tuple[str, str]],
    changed_ids: Iterable[str],
    *,
    boundary: str,
    preceding_checkpoints: dict[str, str | None] | None = None,
) -> dict[str, object]:
    """Compute closure by relational iteration and recovery labels without production code."""
    if boundary not in _VALID_BOUNDARIES:
        raise ValueError("unknown lifecycle boundary in independent oracle")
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

    descendants: dict[str, list[str]] = defaultdict(list)
    for source, target in relation:
        descendants[source].append(target)
    # The adjacency is intentionally used only to assert that the relational closure
    # contains every one-hop transition; it does not share the production traversal.
    if any(target not in reached for source in reached for target in descendants[source]):
        raise AssertionError("independent oracle fixed point is internally inconsistent")

    actions: dict[str, set[str]] = defaultdict(set)
    for node_id in changed:
        if node_kinds[node_id] in {
            "source_revision", "authorization_grant", "quality_measurement", "record",
        }:
            actions["exclude_from_future_pool"].add(node_id)

    contains_checkpoint = any(node_kinds[item] == "checkpoint" for item in reached)
    for node_id in reached:
        kind = node_kinds[node_id]
        if kind in {"claim", "answer"}:
            actions["withdraw_or_refresh_answer"].add(node_id)
        if kind == "evaluation":
            actions["invalidate_evaluation_result"].add(node_id)
        if kind in {"chunk", "embedding", "index", "cache", "summary"}:
            actions["rebuild_derived_artifact"].add(node_id)
        if kind in {"plan", "snapshot"}:
            actions["invalidate_and_recompile_plan"].add(node_id)
        if kind == "batch" and boundary in {"candidate", "planned", "delivered"}:
            actions["cancel_pending_batch"].add(node_id)
        if kind == "read_receipt" and boundary == "read":
            actions["release_or_reconcile_read"].add(node_id)
        if kind == "optimizer_update":
            if boundary == "update_started":
                actions["reconcile_uncertain_update"].add(node_id)
            elif boundary == "update_committed" and not contains_checkpoint:
                actions["replay_update_from_last_valid_checkpoint"].add(node_id)

    for checkpoint in sorted(item for item in reached if node_kinds[item] == "checkpoint"):
        actions["invalidate_checkpoint"].add(checkpoint)
        previous = (preceding_checkpoints or {}).get(checkpoint)
        if previous is None:
            actions["restore_preceding_checkpoint"].add("initialization")
        elif previous not in reached and node_kinds.get(previous) == "checkpoint":
            actions["restore_preceding_checkpoint"].add(previous)
        else:
            actions["restore_preceding_checkpoint"].add("latest_unaffected_ancestor")

    return {
        "boundary": boundary,
        "affected_ids": sorted(reached),
        "actions": [
            {"action": name, "targets": sorted(targets)}
            for name, targets in sorted(actions.items()) if targets
        ],
    }
