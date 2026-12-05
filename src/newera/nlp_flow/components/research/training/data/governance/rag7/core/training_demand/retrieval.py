"""ROCm-only governed candidate retrieval for compiled model-state needs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from datetime import UTC, datetime

from ....policy.contract import Purpose, ROUTE_BY_PURPOSE
from ....provenance.snapshot import _route_snapshot_fingerprint, check_snapshot
from ....provenance.records import TRAINING_DATA_SHAPES
from ....runtime.gpu import require_rocm_cuda0
from ....runtime.retrieval import (
    DENSE_QUERY_BATCH_SIZE,
    Embedder,
    LocalE5Embedder,
    _recheck_hybrid_scope,
    search_hybrid_batch,
)
from ....runtime.store import GovernanceStore
from .compiler import verify_training_need_plan
from .scoring.rust_dialects import find_rust_training_witnesses
from .scoring.rust_roles import RUST_ERROR_ROLES


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RRF_K = 60


def _filter_hits_by_allowed_shapes(
    hits: list[dict[str, Any]], allowed_shapes: list[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Enforce typed source-shape constraints using only explicit record metadata.

    Every indexed hit is a source window. Specialized shapes match only the
    source-level controlled label; absent labels never get inferred from prose,
    URL, license, or retrieval rank.
    """
    if allowed_shapes is None:
        return hits, {"input": len(hits), "accepted": len(hits), "rejected": 0}
    if (not isinstance(allowed_shapes, list) or not allowed_shapes
            or any(not isinstance(shape, str) or shape not in TRAINING_DATA_SHAPES | {"source_window"}
                   for shape in allowed_shapes)
            or len(allowed_shapes) != len(set(allowed_shapes))):
        raise ValueError("failure signature contains invalid allowed data shapes")
    allowed = set(allowed_shapes)
    accepted = []
    for hit in hits:
        citation = hit.get("citation") if isinstance(hit, dict) else None
        explicit_shape = citation.get("training_data_shape") if isinstance(citation, dict) else None
        if "source_window" in allowed or explicit_shape in allowed:
            accepted.append(hit)
    return accepted, {"input": len(hits), "accepted": len(accepted),
                      "rejected": len(hits) - len(accepted)}


def _declared_rust_operation(demand: dict[str, Any]) -> str | None:
    signature = demand.get("failure_signature")
    language = signature.get("language") if isinstance(signature, dict) else None
    operation = demand.get("capability_id")
    if (isinstance(language, str) and language.casefold() == "rust"
            and isinstance(operation, str) and operation in RUST_ERROR_ROLES):
        return operation
    return None


def _prioritize_rust_operation_witnesses(
    demand: dict[str, Any],
    hits: list[dict[str, Any]],
    parsed_roles: dict[str, frozenset[str]],
) -> tuple[list[dict[str, Any]], int]:
    """Rerank declared Rust operations by direct syntax within each exact candidate window."""
    operation = _declared_rust_operation(demand)
    if operation is None:
        return hits, 0

    witnesses = []
    remaining = []
    for hit in hits:
        content = hit.get("content")
        digest = hit.get("content_sha256")
        if not isinstance(content, str) or hashlib.sha256(content.encode()).hexdigest() != digest:
            raise PermissionError("Rust evidence window no longer matches its content digest")
        if digest not in parsed_roles:
            parsed_roles[digest] = frozenset(span.role for span in find_rust_training_witnesses(content))
        (witnesses if operation in parsed_roles[digest] else remaining).append(hit)
    return [*witnesses, *remaining], len(witnesses)


def _expand_allocated_query_variants(
    demands: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], str, int]], int]:
    """Expand each allocated demand into bounded, equally weighted query variants."""
    expanded: list[tuple[dict[str, Any], str, int]] = []
    allocated_tokens = 0
    seen_allocations: set[tuple[str, str]] = set()
    for demand in demands:
        if not isinstance(demand, dict):
            raise ValueError("training-need demand must be an object")
        if demand.get("budget_state") != "allocated":
            continue
        query = demand.get("query_text")
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ValueError("allocated demand is missing its registered retrieval query")
        variants = demand.get("query_variants", [query.strip()])
        if (not isinstance(variants, list) or not variants or len(variants) > 5
                or any(not isinstance(item, str) or not item.strip() or len(item) > 512 for item in variants)
                or len(variants) != len(set(item.strip() for item in variants))):
            raise ValueError("query_variants must contain 1..5 unique bounded strings")
        allocated = demand.get("allocated_token_budget")
        priority = demand.get("priority")
        if (isinstance(allocated, bool) or not isinstance(allocated, int) or allocated < 1
                or isinstance(priority, bool) or not isinstance(priority, (int, float))):
            raise ValueError("allocated demand has invalid token budget or priority")
        try:
            priority_value = float(priority)
        except OverflowError as error:
            raise ValueError("allocated demand priority must be finite and in (0,1]") from error
        if not math.isfinite(priority_value) or not 0 < priority_value <= 1:
            raise ValueError("allocated demand has invalid token budget or priority")
        identity = (str(demand.get("capability_id")), str(demand.get("metric_id")))
        if identity not in seen_allocations:
            allocated_tokens += allocated
            seen_allocations.add(identity)
        divided = dict(demand)
        divided["priority"] = priority_value / len(variants)
        expanded.extend((divided, variant.strip(), index) for index, variant in enumerate(variants))
    if len(expanded) > 96:
        raise ValueError("failure-specific retrieval exceeds the registered 96-query GPU budget")
    return expanded, allocated_tokens


def _share_rust_operation_witnesses(
    rows: list[dict[str, Any]], parsed_roles: dict[str, frozenset[str]],
) -> list[dict[str, Any]]:
    """Associate verified operations across queries in one live, authorized pool."""
    groups: dict[tuple[str, str], list[int]] = {}
    pooled: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        demand = row["demand"]
        operation = _declared_rust_operation(demand)
        if operation is None:
            continue
        signature = demand["failure_signature"]
        if any(signature.get(field) for field in ("api", "version", "prerequisites")):
            continue
        groups.setdefault((operation, demand["metric_id"]), []).append(index)
        for hit in row["hits"]:
            pooled.setdefault(hit["id"], {**hit, "origin_query_sha256": row["query_sha256"]})

    extended = rows.copy()
    for (operation, _), indices in groups.items():
        primary = rows[indices[0]]
        covered = {
            hit["record_stable_id"] for index in indices for hit in rows[index]["hits"]
            if operation in parsed_roles.get(hit["content_sha256"], ())
        }
        shapes = primary["demand"]["failure_signature"].get("allowed_data_shapes")
        hits, _ = _filter_hits_by_allowed_shapes(list(pooled.values()), shapes)
        additional = []
        for hit in hits:
            record = hit["record_stable_id"]
            if record not in covered and operation in parsed_roles.get(hit["content_sha256"], ()):
                additional.append(hit)
                covered.add(record)
        if additional:
            extended[indices[0]] = {**primary, "shared_syntax_hits": additional}
    return extended


def _retain_demand_evidence(candidate: dict[str, Any], limit: int) -> None:
    """Cover distinct training demands before adding further evidence for their query variants."""
    chunks = candidate["evidence_chunks"]
    demands = candidate["supporting_demands"].values()
    strengths: dict[str, dict[tuple[str, str, str], float]] = {key: {} for key in chunks}
    syntax_roles: dict[str, set[str]] = {key: set() for key in chunks}
    for identity, demand in candidate["supporting_demands"].items():
        for chunk_id, rank in demand["hit_ranks"].items():
            strengths[chunk_id][identity] = demand["priority"] / (_RRF_K + rank)
        for chunk_id in demand["syntax_hits"]:
            syntax_roles[chunk_id].add(identity[0])

    chosen: set[str] = set()
    covered: dict[tuple[str, str, str], float] = {}
    represented: set[tuple[str, str]] = set()
    represented_syntax: set[str] = set()
    while len(chosen) < min(limit, len(chunks)):
        def preference(chunk_id: str) -> tuple[int, float, float, float, str]:
            votes = strengths[chunk_id]
            new_demand_gain = math.fsum(score for key, score in votes.items() if key[:2] not in represented)
            gain = math.fsum(max(0.0, score - covered.get(key, 0.0)) for key, score in votes.items())
            syntax_gain = len(syntax_roles[chunk_id] - represented_syntax)
            return -syntax_gain, -new_demand_gain, -gain, -math.fsum(votes.values()), chunk_id

        best = min((chunk_id for chunk_id in chunks if chunk_id not in chosen), key=preference)
        chosen.add(best)
        represented_syntax.update(syntax_roles[best])
        for key, score in strengths[best].items():
            represented.add(key[:2])
            covered[key] = max(covered.get(key, 0.0), score)

    retained_demands = []
    for demand in demands:
        ranks = demand.pop("hit_ranks")
        shared = demand.pop("shared_hits")
        demand.pop("syntax_hits")
        demand.pop("priority")
        witnesses = sorted(chosen.intersection(ranks))
        if witnesses:
            demand["rank"] = min(ranks[chunk_id] for chunk_id in witnesses)
            demand["evidence_chunks"] = [
                {**{field: chunks[chunk_id][field] for field in ("chunk_id", "chunk_sha256", "source_char_range")},
                 **({"retrieval_association": "shared_pool_syntax_witness",
                     "origin_query_sha256": shared[chunk_id]} if chunk_id in shared else {})}
                for chunk_id in witnesses
            ]
            if shared.keys() & set(witnesses):
                demand["retrieval_association"] = "observed_hit_or_shared_pool_syntax_witness"
            retained_demands.append(demand)
    candidate["priority_score"] = math.fsum(covered.values())
    candidate["supporting_demands"] = sorted(
        retained_demands, key=lambda row: (row["capability_id"], row["metric_id"], row["rank"], row["query_sha256"]),
    )
    candidate["evidence_chunks"] = [chunks[chunk_id] for chunk_id in sorted(chosen)]


def _merge_ranked_hits(
    demand_results: list[dict[str, Any]],
    *,
    max_evidence_chunks_per_record: int = 3,
    parsed_rust_roles: dict[str, frozenset[str]] | None = None,
) -> list[dict[str, Any]]:
    """Merge per-need hybrid ranks once per record without returning source text or claiming entailment."""
    if (isinstance(max_evidence_chunks_per_record, bool)
            or not isinstance(max_evidence_chunks_per_record, int)
            or not 1 <= max_evidence_chunks_per_record <= 100):
        raise ValueError("max_evidence_chunks_per_record must be in [1,100]")
    merged: dict[str, dict[str, Any]] = {}
    roles_by_digest = parsed_rust_roles or {}
    for result in demand_results:
        demand = result.get("demand") if isinstance(result, dict) else None
        hits = result.get("hits") if isinstance(result, dict) else None
        priority = demand.get("priority") if isinstance(demand, dict) else None
        query_sha256 = result.get("query_sha256") if isinstance(result, dict) else None
        if (not isinstance(demand, dict)
                or not isinstance(demand.get("capability_id"), str) or not demand["capability_id"]
                or not isinstance(demand.get("metric_id"), str) or not demand["metric_id"]
                or isinstance(priority, bool) or not isinstance(priority, (int, float))
                or not isinstance(query_sha256, str) or _SHA256.fullmatch(query_sha256) is None
                or not isinstance(hits, list)):
            raise ValueError("demand hit result has malformed identity, priority, hash, or hit list")
        try:
            priority = float(priority)
        except OverflowError as error:
            raise ValueError("demand priority must be finite and in (0,1]") from error
        if not math.isfinite(priority) or not 0 < priority <= 1:
            raise ValueError("demand priority must be finite and in (0,1]")
        shared_hits = result.get("shared_syntax_hits", [])
        operation = _declared_rust_operation(demand)
        for rank, hit in enumerate([*hits, *shared_hits], start=1):
            if not isinstance(hit, dict):
                raise PermissionError("hybrid retrieval returned a malformed chunk hit")
            citation = hit.get("citation")
            record_id = hit.get("record_stable_id")
            chunk_id = hit.get("id")
            chunk_sha256 = hit.get("content_sha256")
            if (not isinstance(citation, dict) or not isinstance(record_id, str) or not record_id
                    or not isinstance(chunk_id, str) or not chunk_id
                    or not isinstance(chunk_sha256, str) or _SHA256.fullmatch(chunk_sha256) is None
                    or not isinstance(citation.get("dataset_id"), str) or not citation["dataset_id"]
                    or citation.get("record_stable_id") != record_id or citation.get("split") != "train"):
                raise PermissionError("hybrid retrieval returned malformed or non-train evidence")
            item = merged.setdefault(record_id, {
                "record_id": record_id,
                "dataset_id": citation.get("dataset_id"),
                "source_family": citation.get("source_family") or citation.get("dataset_id"),
                "upstream_revision": citation.get("upstream_revision"),
                "license": citation.get("license"),
                "split": "train",
                "supporting_demands": {},
                "evidence_chunks": {},
            })
            current_metadata = {
                "dataset_id": citation.get("dataset_id"),
                "source_family": citation.get("source_family") or citation.get("dataset_id"),
                "upstream_revision": citation.get("upstream_revision"),
                "license": citation.get("license"),
            }
            if any(item[field] != value for field, value in current_metadata.items()):
                raise PermissionError("one stable record ID resolved to inconsistent source metadata")
            demand_key = (demand["capability_id"], demand["metric_id"], query_sha256)
            matching_demand = item["supporting_demands"].setdefault(demand_key, {
                "capability_id": demand["capability_id"],
                "metric_id": demand["metric_id"],
                "query_sha256": query_sha256,
                "query_variant_index": result.get("query_variant_index", 0),
                "failure_type": (demand.get("failure_signature", {}).get("failure_type")
                                 if isinstance(demand.get("failure_signature"), dict) else None),
                "retrieval_association": "observed_hit",
                "task_support": "unverified",
                "observed_training_effect": "unverified",
                "hit_ranks": {},
                "syntax_hits": set(),
                "shared_hits": {},
                "priority": priority,
            })
            if matching_demand["priority"] != priority:
                raise ValueError("one exact demand resolved to different priorities")
            ranks = matching_demand["hit_ranks"]
            ranks[chunk_id] = min(rank, ranks.get(chunk_id, rank))
            syntactic = operation is not None and operation in roles_by_digest.get(chunk_sha256, ())
            if syntactic:
                matching_demand["syntax_hits"].add(chunk_id)
            if rank > len(hits):
                origin = hit.get("origin_query_sha256")
                if not syntactic or not isinstance(origin, str) or _SHA256.fullmatch(origin) is None:
                    raise PermissionError("shared-pool association lacks a verified operation and origin query")
                matching_demand["shared_hits"][chunk_id] = origin
            source_range = citation.get("source_char_range")
            chunk = item["evidence_chunks"].setdefault(chunk_id, {
                "chunk_id": chunk_id,
                "chunk_sha256": chunk_sha256,
                "source_char_range": source_range,
                "quality": {key: value for key, value in citation.items() if key.startswith("quality_")},
            })
            if chunk["chunk_sha256"] != chunk_sha256 or chunk["source_char_range"] != source_range:
                raise PermissionError("one chunk ID resolved to inconsistent source evidence")
    for item in merged.values():
        _retain_demand_evidence(item, max_evidence_chunks_per_record)
        item["semantic_support"] = "unverified"
        item["support_evidence_levels"] = {
            "retrieval_association": "observed_hit",
            "task_support": "unverified",
            "observed_training_effect": "unverified",
        }
        item["evidence_obligations_state"] = "pending"
    return sorted(
        merged.values(),
        key=lambda item: (-item["priority_score"], str(item["source_family"]), item["record_id"]),
    )


def _compile_scan_receipt(
    decisions: list[Any],
    *,
    plan_sha256: str,
    governance_snapshot_id: str,
    store_generation: int,
    route: str,
    purpose: str,
    query_sha256s: list[str],
) -> dict[str, Any]:
    """Bind the complete policy-evaluated record scope searched by this retrieval."""
    rows = []
    seen: set[str] = set()
    for decision in decisions:
        record_id = getattr(decision, "record_id", None)
        if record_id is None:
            continue
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise PermissionError("retrieval scope contains duplicate or malformed record decisions")
        seen.add(record_id)
        dataset_id = getattr(decision, "dataset_id", None)
        split = getattr(decision, "split", None)
        revision_value = getattr(decision, "upstream_revision", None)
        revision = revision_value if isinstance(revision_value, str) and revision_value else "unknown"
        allowed = getattr(decision, "allowed", None)
        if (not isinstance(dataset_id, str) or not dataset_id or not isinstance(split, str) or not split
                or getattr(decision, "purpose", None) != purpose
                or not isinstance(allowed, bool) or (allowed and split != "train")):
            raise PermissionError("retrieval scan scope contains invalid purpose, split, or access state")
        rows.append({
            "record_id": record_id,
            "dataset_id": dataset_id,
            "split": split,
            "upstream_revision": revision,
            "allowed": allowed,
            "policy_version": getattr(decision, "policy_version", None),
            "valid_until": getattr(decision, "valid_until", None),
        })
    rows.sort(key=lambda row: (row["dataset_id"], row["record_id"]))
    allowed_rows = [row for row in rows if row["allowed"] and row["split"] == "train"]
    denied_train_rows = [row for row in rows if not row["allowed"] and row["split"] == "train"]
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in allowed_rows:
        grouped.setdefault((row["dataset_id"], row["upstream_revision"]), []).append(row["record_id"])
    source_versions = []
    for (dataset_id, revision), record_ids in sorted(grouped.items()):
        source_versions.append({
            "dataset_id": dataset_id,
            "upstream_revision": revision,
            "split": "train",
            "record_count": len(record_ids),
            "record_ids_sha256": hashlib.sha256(json.dumps(
                sorted(record_ids), separators=(",", ":"),
            ).encode("utf-8")).hexdigest(),
        })
    scope = {
        "schema_version": "newera-training-demand-search-scope-v1",
        "training_need_plan_sha256": plan_sha256,
        "governance_snapshot_id": governance_snapshot_id,
        "store_generation": store_generation,
        "route": route,
        "purpose": purpose,
        "query_sha256s": query_sha256s,
        "record_decisions": rows,
        "search_method": "full_authorized_lexical_and_dense_index_scope_topk_output",
    }
    scope_sha256 = hashlib.sha256(json.dumps(
        scope, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    allowed_count = len(allowed_rows)
    return {
        "authorized_pool_count": allowed_count,
        "scanned_record_count": allowed_count,
        "unscanned_record_count": 0,
        "permission_filtered_count": len(denied_train_rows),
        "scan_budget_complete": True,
        "candidate_window_inventory_complete": False,
        "scan_scope_sha256": scope_sha256,
        "scanned_source_versions": source_versions,
    }


def retrieve_training_demand_candidates(
    plan: dict[str, Any],
    *,
    store: GovernanceStore,
    governance_snapshot: dict[str, Any],
    kgraph_root: Path | None = None,
    datasets: dict[str, dict[str, Any]],
    routes: dict[str, dict[str, Any]],
    splits: dict[str, str],
    embedder: Embedder,
    row_allowed_uses: dict[str, list[str]] | None = None,
    reviewer_id: str | None = None,
    per_demand_limit: int = 20,
    local_authorization_profile: Path | None = None,
    registry_path: Path | None = None,
    database_path: Path | None = None,
) -> dict[str, Any]:
    """Retrieve train-only candidates against current access decisions using ROCm `cuda:0`.

    The caller supplies datasets/routes from the authoritative current catalog
    manager. Retrieval ranking is advisory; the training snapshot compiler and
    RAG5 loader/fence must still independently establish exact eligibility.
    """
    if not verify_training_need_plan(plan):
        raise PermissionError("training-need plan integrity check failed")
    if plan.get("training_split") != "train" or not isinstance(plan.get("demands"), list):
        raise PermissionError("candidate retrieval requires a compiled train-split demand plan")
    if not isinstance(governance_snapshot, dict) or not governance_snapshot.get("snapshot_id"):
        raise PermissionError("candidate retrieval requires a content-addressed governance snapshot")
    plan_budget = plan.get("token_budget")
    if isinstance(plan_budget, bool) or not isinstance(plan_budget, int) or plan_budget < 1:
        raise ValueError("training-need plan must contain a positive token budget")
    if plan.get("status") not in {"ready_for_governed_retrieval", "partial_evaluation_evidence"}:
        raise ValueError("training-need plan has no sufficiently supported retrieval demand")
    if len(plan["demands"]) > 64:
        raise ValueError("training-need plan exceeds the registered demand limit")
    try:
        purpose = Purpose(plan.get("training_purpose"))
        route = ROUTE_BY_PURPOSE[purpose]
    except (TypeError, ValueError, KeyError) as error:
        raise PermissionError("training-need plan has no registered training route") from error
    if purpose.value not in {
        Purpose.CAUSAL_PRETRAINING.value,
        Purpose.TOKENIZER_FITTING.value,
        Purpose.INSTRUCTION_SFT.value,
        Purpose.DEFENSIVE_SECURITY_SFT.value,
        Purpose.STRUCTURED_GENERATION.value,
    }:
        raise PermissionError("candidate retrieval purpose is not an allowlisted training purpose")
    if str(getattr(embedder, "device", "")) != "cuda:0":
        raise RuntimeError("neural training-data retrieval requires ROCm cuda:0; CPU fallback is disabled")
    if not isinstance(embedder, LocalE5Embedder):
        raise RuntimeError("RAG7 retrieval requires the pinned local E5 embedder implementation")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("ROCm PyTorch is required for training-data retrieval") from error
    require_rocm_cuda0(torch, "cuda:0")
    if not datasets or set(splits) != set(datasets) or any(split != "train" for split in splits.values()):
        raise PermissionError("retrieval scope must bind every dataset exclusively to the train split")
    if route not in routes or not callable(getattr(embedder, "encode_queries_device", None)):
        raise PermissionError("retrieval requires the registered route and device-resident query encoder")
    snapshot_routes = governance_snapshot.get("routes")
    if not isinstance(snapshot_routes, dict) or set(snapshot_routes) != set(routes):
        raise PermissionError("loaded route catalog differs from the governance snapshot route set")
    for route_id, route_value in routes.items():
        snapshot_route = snapshot_routes.get(route_id)
        if (not isinstance(snapshot_route, dict)
                or snapshot_route.get("route_sha256") != _route_snapshot_fingerprint(route_value)):
            raise PermissionError("loaded route catalog differs from its snapshot fingerprint")
    if not set(datasets) <= set(routes[route].get("eligible_dataset_ids", [])):
        raise PermissionError("retrieval datasets are not all eligible for the bound training route")
    enable_telemetry = getattr(embedder, "enable_device_telemetry", None)
    read_telemetry = getattr(embedder, "device_execution_report", None)
    if not callable(enable_telemetry) or not callable(read_telemetry):
        raise RuntimeError("RAG7 retrieval requires auditable ROCm device-execution telemetry")
    enable_dense_telemetry = getattr(store, "enable_dense_gpu_telemetry", None)
    read_dense_telemetry = getattr(store, "dense_device_execution_report", None)
    if not callable(enable_dense_telemetry) or not callable(read_dense_telemetry):
        raise RuntimeError("RAG7 retrieval requires auditable ROCm dense-search telemetry")
    if not 1 <= per_demand_limit <= 100:
        raise ValueError("per_demand_limit must be in [1,100]")

    if database_path is not None:
        store_path = next(row[2] for row in store.connection.execute("PRAGMA database_list") if row[1] == "main")
        if not store_path or Path(store_path).resolve() != Path(database_path).resolve(strict=True):
            raise PermissionError("retrieval store differs from the governance snapshot database")
    start_generation = store.generation()
    start_data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    snapshot_generation = governance_snapshot.get("governance_database", {}).get("generation")
    if snapshot_generation != start_generation:
        raise PermissionError("governance snapshot and store generation do not match")
    freshness = check_snapshot(
        governance_snapshot, kgraph_root=kgraph_root, local_authorization_profile=local_authorization_profile,
        registry_path=registry_path, database_path=database_path,
    )
    if freshness.get("status") != "fresh":
        raise PermissionError("governance snapshot is stale before state-driven retrieval")
    allocated_demands, allocated_tokens = _expand_allocated_query_variants(plan["demands"])
    if not allocated_demands:
        raise ValueError("training-need plan contains no allocated retrieval demands")
    if allocated_tokens > plan_budget:
        raise PermissionError("demand allocations exceed the compiled token budget")

    enable_telemetry()
    enable_dense_telemetry()
    query_results = search_hybrid_batch(
        store,
        [query for _demand, query, _variant_index in allocated_demands],
        datasets=datasets,
        routes=routes,
        purpose=purpose,
        splits=splits,
        embedder=embedder,
        row_allowed_uses=row_allowed_uses,
        reviewer_id=reviewer_id,
        task_route=route,
        limit=per_demand_limit,
    )
    demand_results: list[dict[str, Any]] = []
    parsed_rust_roles: dict[str, frozenset[str]] = {}
    rust_operation_witnesses = 0
    access_counts = {"allowed": 0, "denied": 0}
    scope_decisions: list[Any] | None = None
    for (demand, query, variant_index), (hits, decisions) in zip(allocated_demands, query_results, strict=True):
        if scope_decisions is None:
            scope_decisions = decisions
        elif decisions != scope_decisions:
            raise PermissionError("retrieval queries did not share one frozen policy-evaluated scan scope")
        access_counts["allowed"] += sum(bool(decision.allowed) for decision in decisions)
        access_counts["denied"] += sum(not decision.allowed for decision in decisions)
        signature = demand.get("failure_signature")
        allowed_shapes = signature.get("allowed_data_shapes") if isinstance(signature, dict) else None
        shape_filtered_hits, shape_filter = _filter_hits_by_allowed_shapes(hits, allowed_shapes)
        ranked_hits, witness_count = _prioritize_rust_operation_witnesses(demand, shape_filtered_hits, parsed_rust_roles)
        rust_operation_witnesses += witness_count
        demand_results.append({
            "demand": demand,
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "query_variant_index": variant_index,
            "hits": ranked_hits,
            "data_shape_filter": shape_filter,
        })
    gpu_execution = read_telemetry()
    dense_gpu_execution = read_dense_telemetry()
    if not isinstance(gpu_execution, dict) or not isinstance(dense_gpu_execution, dict):
        raise RuntimeError("retrieval GPU telemetry providers returned malformed reports")
    forward_batches = gpu_execution.get("forward_batches")
    forward_examples = gpu_execution.get("forward_examples")
    forward_tokens = gpu_execution.get("forward_tokens")
    elapsed_ms = gpu_execution.get("measured_gpu_forward_ms")
    if (gpu_execution.get("requested_device") != "cuda:0"
            or gpu_execution.get("actual_model_device") != "cuda:0"
            or not isinstance(gpu_execution.get("rocm_hip_version"), str)
            or not gpu_execution["rocm_hip_version"]
            or not isinstance(gpu_execution.get("gpu_name"), str)
            or not gpu_execution["gpu_name"]
            or isinstance(forward_batches, bool) or not isinstance(forward_batches, int)
            or forward_batches < 1
            or isinstance(forward_examples, bool) or not isinstance(forward_examples, int)
            or forward_examples != len(demand_results)
            or isinstance(forward_tokens, bool) or not isinstance(forward_tokens, int)
            or forward_tokens < 1
            or isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float))
            or not math.isfinite(float(elapsed_ms)) or elapsed_ms < 0):
        raise RuntimeError("retrieval encoder did not prove measured ROCm cuda:0 execution")
    dense_batches = dense_gpu_execution.get("matrix_multiply_and_topk_batches")
    dense_queries = dense_gpu_execution.get("query_vectors_scored")
    dense_elapsed_ms = dense_gpu_execution.get("measured_gpu_dense_ms")
    dense_gpu_execution["query_batch_size"] = DENSE_QUERY_BATCH_SIZE
    expected_dense_batches = math.ceil(len(demand_results) / dense_gpu_execution["query_batch_size"])
    if (dense_gpu_execution.get("requested_device") != "cuda:0"
            or not isinstance(dense_gpu_execution.get("rocm_hip_version"), str)
            or not dense_gpu_execution["rocm_hip_version"]
            or dense_gpu_execution["rocm_hip_version"] != gpu_execution["rocm_hip_version"]
            or not isinstance(dense_gpu_execution.get("gpu_name"), str)
            or not dense_gpu_execution["gpu_name"]
            or dense_gpu_execution["gpu_name"] != gpu_execution["gpu_name"]
            or isinstance(dense_batches, bool) or not isinstance(dense_batches, int)
            or dense_batches < 0
            or isinstance(dense_queries, bool) or not isinstance(dense_queries, int)
            or dense_queries < 0
            or isinstance(dense_elapsed_ms, bool)
            or not isinstance(dense_elapsed_ms, (int, float))
            or not math.isfinite(float(dense_elapsed_ms)) or dense_elapsed_ms < 0
            or (dense_batches == 0 and dense_queries != 0)
            or (dense_batches > 0 and (
                access_counts["allowed"] == 0
                or dense_batches != expected_dense_batches
                or dense_queries != len(demand_results)
            ))):
        raise RuntimeError("dense retrieval did not prove bounded ROCm cuda:0 execution")
    dense_gpu_execution["status"] = (
        "scored" if dense_batches else (
            "not_scored_no_authorized_records" if access_counts["allowed"] == 0
            else "not_scored_no_indexed_vectors"
        )
    )
    end_generation = store.generation()
    if start_generation != end_generation:
        raise PermissionError("governance store changed during state-driven retrieval; discard every candidate")
    if check_snapshot(
        governance_snapshot, kgraph_root=kgraph_root, local_authorization_profile=local_authorization_profile,
        registry_path=registry_path, database_path=database_path,
    ).get("status") != "fresh":
        raise PermissionError("governance snapshot changed during state-driven retrieval; discard every candidate")
    demand_results = _share_rust_operation_witnesses(demand_results, parsed_rust_roles)
    merged = _merge_ranked_hits(demand_results, parsed_rust_roles=parsed_rust_roles)
    _recheck_hybrid_scope(store, scope_decisions or [], purpose, start_generation, start_data_version)
    scan_receipt = _compile_scan_receipt(
        scope_decisions or [],
        plan_sha256=plan["plan_sha256"],
        governance_snapshot_id=governance_snapshot["snapshot_id"],
        store_generation=end_generation,
        route=route,
        purpose=purpose.value,
        query_sha256s=[row["query_sha256"] for row in demand_results],
    )
    report = {
        "schema_version": 3,
        "retrieval_type": "state_conditioned_governed_candidates",
        "training_need_plan_sha256": plan["plan_sha256"],
        "governance_snapshot_id": governance_snapshot["snapshot_id"],
        "governance_store_generation": end_generation,
        "training_purpose": purpose.value,
        "training_route": route,
        "training_split": "train",
        "embedding_model_revision": getattr(embedder, "model_revision", None),
        "requested_device": "cuda:0",
        "gpu_execution": gpu_execution,
        "dense_gpu_execution": dense_gpu_execution,
        "candidate_count": len(merged),
        "access_decision_counts": access_counts,
        "rust_operation_ranking": {
            "policy": "direct_syntax_within_live_candidate_then_hybrid_order_v2",
            "verified_syntax_matches_across_query_variants": rust_operation_witnesses,
            "shared_pool_syntax_associations": sum(len(row.get("shared_syntax_hits", ())) for row in demand_results),
        },
        "data_shape_filter": {
            "input_hits": sum(row["data_shape_filter"]["input"] for row in demand_results),
            "accepted_hits": sum(row["data_shape_filter"]["accepted"] for row in demand_results),
            "rejected_hits": sum(row["data_shape_filter"]["rejected"] for row in demand_results),
            "semantics": "source_window is implicit; specialized shapes require explicit controlled source metadata",
        },
        "search_scope_receipt": scan_receipt,
        "candidates": merged,
        "candidate_authorization": "rechecked_by_policy_scoped_hybrid_retrieval; must be rechecked before read and optimizer commit",
        "execution": "candidate_retrieval_only",
        "semantic_support": "not_verified_by_retrieval_rank",
        "retrieved_at_utc": datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z"),
    }
    encoded = json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return {**report, "retrieval_report_sha256": hashlib.sha256(encoded).hexdigest()}
