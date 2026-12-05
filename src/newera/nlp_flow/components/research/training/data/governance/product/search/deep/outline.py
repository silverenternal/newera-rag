"""Select a bounded follow-up scope from a source-bound document outline."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from itertools import combinations
import json
import re
from typing import Any

from ....policy.contract import AccessDecision, Purpose
from ....runtime.store import GovernanceStore


_SEARCH_OPTIONS = {
    "datasets", "routes", "purpose", "splits", "embedder", "reviewer_id", "task_route", "row_allowed_uses",
}


def _train_search_scope(options: dict[str, Any]) -> tuple[Purpose, dict[str, str]]:
    if (not isinstance(options, dict) or options.keys() - _SEARCH_OPTIONS
            or {"datasets", "routes", "purpose", "splits", "embedder"} - options.keys()):
        raise ValueError("source outline requires one explicit access scope")
    purpose, splits = Purpose(options["purpose"]), options["splits"]
    if (not isinstance(splits, dict) or not splits or not isinstance(options["datasets"], dict)
            or set(splits) != set(options["datasets"]) or any(split != "train" for split in splits.values())):
        raise PermissionError("source outline requires a train-only dataset scope")
    return purpose, splits


def _outline_relations(payload: bytes, expected_sha256: str) -> dict[str, dict[str, None]]:
    """Load exact source edges with stable input order and no duplicated links."""
    if (not isinstance(payload, bytes) or len(payload) > 1024 * 1024
            or sha256(payload).hexdigest() != expected_sha256):
        raise PermissionError("document outline differs from the bound source artifact")
    payload_object = json.loads(payload)
    if (not isinstance(payload_object, dict)
            or payload_object.get("schema") != "newera-reviewed-document-outline-v1"
            or not isinstance(payload_object.get("relations"), list)):
        raise ValueError("invalid reviewed document outline")

    relations: dict[str, dict[str, None]] = {}
    for edge in payload_object["relations"]:
        if not isinstance(edge, dict):
            raise ValueError("invalid document outline relation")
        parent, child = edge.get("parent_record_id"), edge.get("child_record_id")
        source_line = edge.get("source_line", edge.get("summary_line"))
        if (not isinstance(parent, str) or not parent or not isinstance(child, str) or not child
                or parent == child or type(source_line) is not int or source_line < 1):
            raise ValueError("outline relation requires distinct endpoints and a source position")
        relations.setdefault(parent, {})[child] = None
    return relations


def scoped_outline_children(
    payload: bytes, *, expected_sha256: str, parent_record_id: str,
    store: GovernanceStore, decisions: list[AccessDecision], purpose: Purpose | str, limit: int = 8,
) -> list[str]:
    """Return direct children that can be re-ranked under the current grant."""
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("outline follow-up requires a limit from 1 to 32")
    relations = _outline_relations(payload, expected_sha256)
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    authorized = store._authorized_record_ids(decisions, purpose_value)
    if not parent_record_id or parent_record_id not in authorized:
        raise PermissionError("outline follow-up parent is outside the authorized record scope")
    return [child for child in relations.get(parent_record_id, {}) if child in authorized][:limit]


def search_source_outline_followup(
    store: GovernanceStore, query: str, *, payload: bytes, expected_sha256: str,
    decisions: list[AccessDecision], search_options: dict[str, Any], limit: int = 3,
    guide_dataset_id: str | None = None,
) -> dict[str, Any]:
    """Find one authorized guide section and recover evidence from its direct examples.

    The caller supplies live decisions for the broader search scope and the
    registered outline digest. The same purpose and train-only scope apply to
    both hops. Return companion chunks so consumers can apply their own bundle
    budget and evidence validation before delivery.
    """
    from ....runtime.retrieval import search_hybrid_batch
    from ..service import search_records

    if (type(limit) is not int or not 1 <= limit <= 8
            or not isinstance(query, str) or not query.strip()):
        raise ValueError("source outline follow-up requires bounded search and one explicit access scope")
    purpose, splits = _train_search_scope(search_options)
    options = dict(search_options)
    relations = _outline_relations(payload, expected_sha256)
    generation = store.generation()
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    authorized = store._authorized_record_ids(decisions, purpose.value)
    if any(split != "train" or dataset not in splits for dataset, split in authorized.values()):
        raise PermissionError("source outline decisions exceed the requested train scope")
    if guide_dataset_id is not None and guide_dataset_id not in splits:
        raise PermissionError("source outline guide is outside the requested train scope")
    guide_ids = sorted(parent for parent, children in relations.items()
                       if parent in authorized
                       and (guide_dataset_id is None or authorized[parent][0] == guide_dataset_id)
                       and any(child in authorized for child in children))
    if len(guide_ids) > 100:
        raise ValueError("source outline exceeds the 100-section selection budget")
    result = {"guide_record_id": None, "child_count": 0, "evidence_chunks": [],
              "outline_sha256": expected_sha256, "governance_generation": generation}
    if guide_ids:
        guides, _, _ = search_records(store, query, record_ids=guide_ids, candidate_limit=20, limit=1, **options)
        if guides:
            parent_id = guides[0]["record_stable_id"]
            child_ids = [child for child in relations[parent_id] if child in authorized][:8]
            (hits, _), = search_hybrid_batch(store, [query], record_ids=child_ids, limit=limit, **options)
            if any(hit["record_stable_id"] not in child_ids for hit in hits):
                raise PermissionError("source outline follow-up escaped the authorized examples")
            result.update(guide_record_id=parent_id, child_count=len(child_ids), evidence_chunks=hits)
    if (store._authorized_record_ids(decisions, purpose.value) != authorized or store.generation() != generation
            or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("source outline scope changed during retrieval")
    return result


def repair_source_outline_evidence(
    store: GovernanceStore, query: str, *, initial_chunk_ids: list[str],
    required_roles: set[str], check_roles: Callable[[str], set[str]],
    guide_dataset_id: str | None, payload: bytes, expected_sha256: str,
    decisions: list[AccessDecision], search_options: dict[str, Any], result_limit: int,
    role_identifiers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fill missing teaching roles within the original result budget.

    The caller supplies a deterministic role checker built from the training
    request. An explicit guide allows two navigation hops. Without a guide,
    declared identifiers for missing roles allow one focused search. Both
    initial and proposed chunks are reloaded under the live grant. A joint
    replacement must add a role without dropping any verified role.
    """
    if (type(result_limit) is not int or not 1 <= result_limit <= 32
            or not isinstance(initial_chunk_ids, list) or len(initial_chunk_ids) > result_limit
            or any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in initial_chunk_ids)
            or len(set(initial_chunk_ids)) != len(initial_chunk_ids)
            or not isinstance(required_roles, set) or not required_roles
            or any(not isinstance(role, str) or not role for role in required_roles)
            or not callable(check_roles)
            or (guide_dataset_id is not None and (not isinstance(guide_dataset_id, str) or not guide_dataset_id))):
        raise ValueError("outline repair requires unique initial chunks, named roles and a fixed result limit")
    required_roles = required_roles.copy()
    identifiers = {} if role_identifiers is None else role_identifiers
    if (not isinstance(identifiers, dict) or len(identifiers) > 8 or not identifiers.keys() <= required_roles
            or any(not isinstance(term, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", term)
                   for term in identifiers.values())):
        raise ValueError("outline repair identifiers must name up to eight required roles and code identifiers")
    purpose, splits = _train_search_scope(search_options)
    if guide_dataset_id is not None and guide_dataset_id not in splits:
        raise PermissionError("outline repair guide is outside the requested train scope")
    generation = store.generation()
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    authorized = store._authorized_record_ids(decisions, purpose.value)
    if any(split != "train" or dataset not in splits for dataset, split in authorized.values()):
        raise PermissionError("outline repair decisions exceed the requested train scope")

    def load(chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        rows = store.read_authorized_chunk_batch(
            chunk_ids, decisions=decisions, purpose=purpose, limit=result_limit, include_citation=True,
        )
        by_id = {row["id"]: row for row in rows}
        if (len(rows) != len(chunk_ids) or set(by_id) != set(chunk_ids)
                or any(authorized.get(row["record_stable_id"]) != (row["dataset_id"], row["split"]) for row in rows)):
            raise PermissionError("outline repair cannot reload the current authorized evidence")
        return [by_id[chunk_id] for chunk_id in chunk_ids]

    def verified_roles(row: dict[str, Any]) -> set[str]:
        found = check_roles(row["content"])
        if not isinstance(found, set) or not found <= required_roles:
            raise ValueError("outline repair role checker returned unknown roles")
        return found.copy()

    selected = load(initial_chunk_ids)
    selected_roles = [verified_roles(row) for row in selected]
    covered = set().union(*selected_roles)
    guide_record_id = None
    strategy = None
    proposed = []
    if covered != required_roles and guide_dataset_id is not None:
        followup = search_source_outline_followup(
            store, query, payload=payload, expected_sha256=expected_sha256, decisions=decisions,
            search_options=search_options, guide_dataset_id=guide_dataset_id, limit=min(3, result_limit),
        )
        guide_record_id = followup["guide_record_id"]
        proposed = followup["evidence_chunks"]
        strategy = "source_outline"
    elif focused_identifiers := sorted({term for role, term in identifiers.items() if role not in covered}):
        from ....runtime.retrieval import search_hybrid_batch

        (proposed, _), = search_hybrid_batch(
            store, [" ".join(focused_identifiers)], limit=min(3, result_limit), **search_options,
        )
        strategy = "role_identifiers"
    new_ids = list(dict.fromkeys(hit["id"] for hit in proposed if hit["id"] not in initial_chunk_ids))
    if len(new_ids) > min(3, result_limit):
        raise ValueError("outline repair exceeded its three-chunk follow-up budget")
    candidates = load(new_ids)
    rows = [*selected, *candidates]
    roles = [*selected_roles, *(verified_roles(row) for row in candidates)]
    best = tuple(range(len(selected)))
    initial_coverage = covered
    new_indices = range(len(selected), len(rows))
    for count in range(1, len(candidates) + 1):
        # Adding at most three chunks needs at most three replacements. Try
        # dropping lower-ranked initial evidence first for deterministic ties.
        removed = max(0, len(selected) + count - result_limit)
        for additions in combinations(new_indices, count):
            for drops in combinations(reversed(range(len(selected))), removed):
                keep = tuple(index for index in range(len(selected)) if index not in drops) + additions
                proposed_coverage = set().union(*(roles[index] for index in keep))
                if initial_coverage <= proposed_coverage and len(proposed_coverage) > len(covered):
                    best, covered = keep, proposed_coverage
            if covered == required_roles:
                break
        if covered == required_roles:
            break
    if (store._authorized_record_ids(decisions, purpose.value) != authorized or store.generation() != generation
            or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("outline repair scope changed during retrieval")
    return {
        "evidence_chunks": [rows[index] for index in best],
        "complete": covered == required_roles,
        "verified_roles": sorted(covered), "missing_roles": sorted(required_roles - covered),
        "guide_record_id": guide_record_id, "repair_strategy": strategy, "governance_generation": generation,
    }
