"""Authorized metadata/context projection and training artifact access."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from .contract import AccessDecision, Purpose, _decide_access_with_policy_version, _policy_version, decide_access
from ..runtime.store import GovernanceStore


def filter_retrieval_context(
    graph: dict[str, Any], *, purpose: Purpose | str, routes: dict[str, dict[str, Any]],
    datasets: dict[str, dict[str, Any]], reviewer_id: str | None = None,
    split_by_dataset: dict[str, str] | None = None,
    row_allowed_uses: dict[str, list[str]] | None = None,
    task_route: str | None = None,
) -> tuple[dict[str, Any], list[AccessDecision]]:
    """Return only nodes whose dataset content is authorized for this query."""
    decisions: dict[str, AccessDecision] = {}
    for dataset_id, dataset in datasets.items():
        decisions[dataset_id] = decide_access(
            dataset, routes, purpose, split=(split_by_dataset or {}).get(dataset_id),
            reviewer_id=reviewer_id, row_allowed_uses=(row_allowed_uses or {}).get(dataset_id),
            task_route=task_route,
        )
    nodes = []
    for node in graph.get("nodes", []):
        dataset_id = node.get("dataset_id")
        if node.get("type") in {"dataset", "route", "gate", "evidence", "manifest", "source_contract", "split"}:
            # Governance metadata can explain a deny without returning body text.
            nodes.append(node)
        elif dataset_id in decisions:
            if node.get("type") in {"record", "chunk"}:
                dataset = datasets.get(dataset_id, {})
                scoped = {**dataset, **node, "id": node.get("id"), "dataset_id": dataset_id}
                decision = decide_access(
                    scoped, routes, purpose, split=node.get("split"), reviewer_id=reviewer_id,
                    row_allowed_uses=node.get("allowed_uses"), task_route=task_route,
                )
                if decision.allowed:
                    nodes.append(node)
            elif decisions[dataset_id].allowed:
                nodes.append(node)
    allowed_ids = {node["id"] for node in nodes}
    edges = [edge for edge in graph.get("edges", [])
             if edge.get("subject") in allowed_ids and edge.get("object") in allowed_ids]
    return ({**graph, "nodes": nodes, "edges": edges,
             "access_purpose": purpose.value if isinstance(purpose, Purpose) else str(purpose)},
            list(decisions.values()))


def require_approved_training_data(
    dataset: dict[str, Any], routes: dict[str, dict[str, Any]], purpose: Purpose | str,
    *, split: str, row_allowed_uses: list[str] | None, task_route: str | None = None,
) -> AccessDecision:
    """Shared fail-closed authorization primitive used before opening examples."""
    decision = decide_access(dataset, routes, purpose, split=split,
                             row_allowed_uses=row_allowed_uses, task_route=task_route)
    return decision.require()


def search_content(store: GovernanceStore, query: str, *, datasets: dict[str, dict[str, Any]],
                   routes: dict[str, dict[str, Any]], purpose: Purpose | str,
                   splits: dict[str, str], row_allowed_uses: dict[str, list[str]] | None = None,
                   reviewer_id: str | None = None, task_route: str | None = None,
                   limit: int = 10, record_ids: list[str] | None = None) -> tuple[list[dict[str, Any]], list[AccessDecision]]:
    """Policy-filter candidate datasets before FTS and retain explicit denies."""
    return search_content_batch(
        store, [query], datasets=datasets, routes=routes, purpose=purpose, splits=splits,
        row_allowed_uses=row_allowed_uses, reviewer_id=reviewer_id, task_route=task_route,
        limit=limit, record_ids=record_ids,
    )[0]


def search_content_batch(
    store: GovernanceStore,
    queries: list[str],
    *,
    datasets: dict[str, dict[str, Any]],
    routes: dict[str, dict[str, Any]],
    purpose: Purpose | str,
    splits: dict[str, str],
    row_allowed_uses: dict[str, list[str]] | None = None,
    reviewer_id: str | None = None,
    task_route: str | None = None,
    limit: int = 10,
    record_ids: list[str] | None = None,
) -> list[tuple[list[dict[str, Any]], list[AccessDecision]]]:
    """Authorize one common scope once, audit each query, and batch lexical search."""
    if not isinstance(queries, list) or len(queries) > 100 or any(
        not isinstance(query, str) for query in queries
    ):
        raise ValueError("content query batch must contain at most 100 strings")
    if not queries:
        return []
    if purpose == Purpose.METADATA_DISCOVERY or purpose == Purpose.METADATA_DISCOVERY.value:
        raise PermissionError("metadata discovery cannot return corpus text")
    # The store revalidates this exact version before returning any source text.
    # Resolve it once so a large record batch does not reread and hash policy JSON
    # separately for every row decision.
    policy_version = _policy_version()
    records = (store.searchable_records(set(datasets)) if record_ids is None else
               store.searchable_records(set(datasets), record_ids=record_ids))
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_dataset.setdefault(record["dataset_id"], []).append(record)
    decisions: list[AccessDecision] = []
    for dataset_id, dataset in datasets.items():
        indexed = by_dataset.get(dataset_id, [])
        if not indexed:
            decisions.append(_decide_access_with_policy_version(
                dataset, routes, purpose, split=splits.get(dataset_id),
                row_allowed_uses=(row_allowed_uses or {}).get(dataset_id),
                reviewer_id=reviewer_id, task_route=task_route,
                policy_version=policy_version,
            ))
            continue
        for record in indexed:
            if record["revoked"]:
                continue
            row_uses = record.get("allowed_uses", [])
            requested_uses = (row_allowed_uses or {}).get(dataset_id)
            if requested_uses is not None:
                requested = set(requested_uses)
                row_uses = [use for use in row_uses if use in requested]
            effective = {**record, "id": record["id"], "dataset_id": dataset_id,
                         "content_access": dataset.get("content_access"),
                         "dataset_access_valid_until": dataset.get("access_valid_until")}
            decision = _decide_access_with_policy_version(
                effective, routes, purpose,
                split=record["split"], reviewer_id=reviewer_id,
                row_allowed_uses=row_uses, task_route=task_route,
                policy_version=policy_version,
            )
            requested_split = splits.get(dataset_id)
            if requested_split is not None and requested_split != record["split"]:
                decision = replace(decision, allowed=False,
                                   reason="requested split does not match indexed record")
            decisions.append(decision)
    store.record_access_decisions_batch(decisions, queries=queries)
    allowed = {decision.record_id for decision in decisions if decision.allowed and decision.record_id}
    if not allowed:
        return [([], list(decisions)) for _query in queries]
    results = store.search_batch(queries, decisions=decisions, purpose=purpose, limit=limit)
    return [(hits, list(decisions)) for hits in results]
