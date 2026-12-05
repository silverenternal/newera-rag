"""Bind state-conditioned retrieval candidates to a RAG5 train snapshot.

The bridge turns an advisory RAG7 ranking into a replayable proposal. RAG5's
snapshot compiler remains authoritative for route, split, row grant, quality,
license, revision, and content-hash checks. This module never reads source text
and never reserves a batch or performs an optimizer update.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .....policy.contract import Purpose, ROUTE_BY_PURPOSE, _policy_version, decide_access
from .....provenance.snapshot import check_snapshot
from .....rag5.contracts import make_evidence_bundle, make_training_plan
from .....runtime.context import current_runtime_context
from .....runtime.training_snapshot import compile_training_snapshot
from ..compiler import verify_training_need_plan
from ..retrieval import _expand_allocated_query_variants
from ..state_events import (
    TrainingStateEvent,
    validate_training_state_history,
    verify_state_event_plan_binding,
)

RECORD_HIT_COVERAGE = "retrieval_hit_only_semantic_support_unverified"
DELIVERED_CHUNK_COVERAGE = "delivered_chunk_retrieval_hit_semantic_support_unverified"


def _repository_root() -> Path:
    return current_runtime_context().require_project_root()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _state_binding_expiry_utc(binding: dict[str, Any]) -> datetime | None:
    """Return the hard expiry for a v3 learner-state-bound training plan."""
    if binding.get("schema_version") != "newera-rag7-rag5-demand-snapshot-binding-v3":
        return None
    validation = binding.get("state_history_validation")
    if not isinstance(validation, dict):
        raise PermissionError("state-bound plan lacks its state freshness receipt")
    observed_text = validation.get("latest_observed_at_utc")
    max_age = validation.get("max_age_seconds")
    if (not isinstance(observed_text, str)
            or isinstance(max_age, bool) or not isinstance(max_age, int) or max_age <= 0):
        raise PermissionError("state-bound plan has no valid learner-state freshness window")
    try:
        observed = datetime.fromisoformat(observed_text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionError("state-bound plan observation time is malformed") from exc
    if observed.tzinfo is None:
        raise PermissionError("state-bound plan observation time must include a timezone")
    return observed.astimezone(UTC) + timedelta(seconds=max_age)


def _require_state_binding_fresh_at(binding: dict[str, Any], *, now_utc: datetime) -> datetime | None:
    expiry = _state_binding_expiry_utc(binding)
    if expiry is not None and expiry <= now_utc.astimezone(UTC):
        raise PermissionError("learner state expired before training-plan registration")
    return expiry


def _valid_gpu_execution_telemetry(
    retrieval_report: Any,
    *,
    min_forward_examples: int = 1,
) -> bool:
    if isinstance(min_forward_examples, bool) or not isinstance(min_forward_examples, int) or min_forward_examples < 1:
        return False
    if not isinstance(retrieval_report, dict):
        return False
    gpu = retrieval_report.get("gpu_execution")
    if not isinstance(gpu, dict):
        return False
    examples = gpu.get("forward_examples")
    tokens = gpu.get("forward_tokens")
    forward_ms = gpu.get("measured_gpu_forward_ms")
    if (not isinstance(examples, int) or isinstance(examples, bool) or examples < min_forward_examples
            or not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1
            or isinstance(forward_ms, bool) or not isinstance(forward_ms, (int, float))):
        return False
    try:
        measured_ms = float(forward_ms)
    except OverflowError:
        return False
    encoder_valid = (
        retrieval_report.get("requested_device") == "cuda:0"
        and gpu.get("requested_device") == "cuda:0"
        and gpu.get("actual_model_device") == "cuda:0"
        and isinstance(gpu.get("rocm_hip_version"), str) and bool(gpu["rocm_hip_version"])
        and isinstance(gpu.get("gpu_name"), str) and bool(gpu["gpu_name"])
        and math.isfinite(measured_ms) and measured_ms >= 0
    )
    if not encoder_valid:
        return False
    schema_version = retrieval_report.get("schema_version")
    if type(schema_version) is not int:
        return False
    if schema_version == 1:
        return True
    if schema_version not in {2, 3}:
        return False
    return _valid_dense_gpu_execution_telemetry(
        retrieval_report, expected_queries=min_forward_examples,
    )


def _valid_dense_gpu_execution_telemetry(
    retrieval_report: dict[str, Any], *, expected_queries: int,
) -> bool:
    dense = retrieval_report.get("dense_gpu_execution")
    encoder = retrieval_report.get("gpu_execution")
    counts = retrieval_report.get("access_decision_counts")
    if not isinstance(dense, dict) or not isinstance(encoder, dict) or not isinstance(counts, dict):
        return False
    batches = dense.get("matrix_multiply_and_topk_batches")
    queries = dense.get("query_vectors_scored")
    query_batch_size = dense.get("query_batch_size")
    elapsed_ms = dense.get("measured_gpu_dense_ms")
    allowed = counts.get("allowed")
    denied = counts.get("denied")
    if (isinstance(batches, bool) or not isinstance(batches, int) or batches < 0
            or isinstance(queries, bool) or not isinstance(queries, int) or queries < 0
            or isinstance(query_batch_size, bool) or not isinstance(query_batch_size, int)
            or not 1 <= query_batch_size <= 100
            or isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float))
            or isinstance(allowed, bool) or not isinstance(allowed, int) or allowed < 0
            or isinstance(denied, bool) or not isinstance(denied, int) or denied < 0):
        return False
    try:
        measured_ms = float(elapsed_ms)
    except OverflowError:
        return False
    if (dense.get("requested_device") != "cuda:0"
            or not isinstance(dense.get("rocm_hip_version"), str) or not dense["rocm_hip_version"]
            or not isinstance(dense.get("gpu_name"), str) or not dense["gpu_name"]
            or dense["rocm_hip_version"] != encoder.get("rocm_hip_version")
            or dense["gpu_name"] != encoder.get("gpu_name")
            or not math.isfinite(measured_ms) or measured_ms < 0):
        return False
    if batches:
        return (
            allowed > 0
            and dense.get("status") == "scored"
            and batches == math.ceil(expected_queries / query_batch_size)
            and queries == expected_queries
        )
    if queries != 0:
        return False
    if measured_ms != 0:
        return False
    if allowed == 0:
        return dense.get("status") == "not_scored_no_authorized_records"
    return dense.get("status") == "not_scored_no_indexed_vectors"


def _valid_demand_coverage_summary(summary: Any) -> bool:
    if not isinstance(summary, dict):
        return False
    policies = {
        "weighted_retrieval_query_coverage_improved_over_hybrid_top_k",
        "hybrid_top_k_retained_no_coverage_gain",
        "hybrid_rank_no_query_support_available",
    }
    if (summary.get("selection_policy") not in policies
            or summary.get("support_interpretation") not in {RECORD_HIT_COVERAGE, DELIVERED_CHUNK_COVERAGE}):
        return False
    integer_fields = (
        "allocated_demand_count", "selected_demand_count", "legacy_hybrid_top_k_selected_demand_count",
    )
    if any(isinstance(summary.get(field), bool) or not isinstance(summary.get(field), int)
           or summary[field] < 0 for field in integer_fields):
        return False
    number_fields = (
        "total_priority_weight", "selected_priority_weight", "legacy_hybrid_top_k_priority_weight",
        "coverage_gain_over_legacy_hybrid_top_k",
    )
    numbers: dict[str, float] = {}
    for field in number_fields:
        value = summary.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return False
        numbers[field] = float(value)
    allocated = summary["allocated_demand_count"]
    selected = summary["selected_demand_count"]
    legacy_selected = summary["legacy_hybrid_top_k_selected_demand_count"]
    total_weight = numbers["total_priority_weight"]
    selected_weight = numbers["selected_priority_weight"]
    legacy_weight = numbers["legacy_hybrid_top_k_priority_weight"]
    gain = numbers["coverage_gain_over_legacy_hybrid_top_k"]
    if (selected > allocated or legacy_selected > allocated or total_weight < 0
            or selected_weight < 0 or legacy_weight < 0 or gain < -1e-12
            or selected_weight > total_weight + 1e-12 or legacy_weight > total_weight + 1e-12
            or not math.isclose(selected_weight - legacy_weight, gain, rel_tol=0.0, abs_tol=1e-12)):
        return False
    for field, weight in (
        ("weighted_retrieval_query_coverage", selected_weight),
        ("legacy_hybrid_top_k_weighted_retrieval_query_coverage", legacy_weight),
    ):
        ratio = summary.get(field)
        if total_weight == 0:
            if ratio is not None:
                return False
        elif (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
              or not math.isfinite(float(ratio))
              or not math.isclose(float(ratio), weight / total_weight, rel_tol=0.0, abs_tol=1e-12)):
            return False
    uncovered = summary.get("uncovered_demands")
    if not isinstance(uncovered, list) or len(uncovered) != allocated - selected:
        return False
    uncovered_weight = 0.0
    for item in uncovered:
        if (not isinstance(item, dict)
                or set(item) != {"capability_id", "metric_id", "query_sha256", "priority_weight"}
                or not isinstance(item["capability_id"], str) or not item["capability_id"]
                or not isinstance(item["metric_id"], str) or not item["metric_id"]
                or not isinstance(item["query_sha256"], str) or len(item["query_sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in item["query_sha256"])):
            return False
        weight = item["priority_weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or weight <= 0:
            return False
        uncovered_weight += float(weight)
    record_hash = summary.get("legacy_hybrid_top_k_record_ids_sha256")
    return (
        isinstance(record_hash, str) and len(record_hash) == 64
        and all(char in "0123456789abcdef" for char in record_hash)
        and math.isclose(total_weight - selected_weight, uncovered_weight, rel_tol=0.0, abs_tol=1e-12)
        and (
            (summary["selection_policy"] == "weighted_retrieval_query_coverage_improved_over_hybrid_top_k"
             and gain > 0)
            or (summary["selection_policy"] == "hybrid_top_k_retained_no_coverage_gain" and abs(gain) <= 1e-12)
            or (summary["selection_policy"] == "hybrid_rank_no_query_support_available"
                and selected == legacy_selected == 0 and abs(gain) <= 1e-12)
        )
    )


def _allocated_demand_weights(training_need_plan: dict[str, Any]) -> dict[tuple[str, str, str], float]:
    weights: dict[tuple[str, str, str], float] = {}
    variants, _ = _expand_allocated_query_variants(training_need_plan.get("demands", []))
    for demand, query, _ in variants:
        capability_id = demand.get("capability_id")
        metric_id = demand.get("metric_id")
        if (not isinstance(capability_id, str) or not capability_id
                or not isinstance(metric_id, str) or not metric_id):
            raise ValueError("allocated training demand has invalid capability or metric identity")
        query_sha256 = hashlib.sha256(query.encode("utf-8")).hexdigest()
        key = (capability_id, metric_id, query_sha256)
        if key in weights:
            raise ValueError("training-need plan contains duplicate allocated retrieval demands")
        weights[key] = demand["priority"]
    return weights


def _candidate_demand_support(
    candidate: dict[str, Any],
    demand_weights: dict[tuple[str, str, str], float],
) -> set[tuple[str, str, str]]:
    rows = candidate.get("supporting_demands", [])
    if not isinstance(rows, list):
        raise ValueError("candidate supporting_demands must be a list")
    support: set[tuple[str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("candidate demand-support reference must be an object")
        capability_id = row.get("capability_id")
        metric_id = row.get("metric_id")
        query_sha256 = row.get("query_sha256")
        if (not isinstance(capability_id, str) or not capability_id
                or not isinstance(metric_id, str) or not metric_id
                or not isinstance(query_sha256, str) or len(query_sha256) != 64
                or any(char not in "0123456789abcdef" for char in query_sha256)):
            raise ValueError("candidate demand-support reference has a malformed identity or query hash")
        key = (capability_id, metric_id, query_sha256)
        rank = row.get("rank")
        if (key not in demand_weights or isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
            raise PermissionError("candidate demand support is detached from the allocated training-need plan")
        evidence_chunks = row.get("evidence_chunks")
        candidate_chunks = candidate.get("evidence_chunks")
        if not isinstance(evidence_chunks, list) or not evidence_chunks or not isinstance(candidate_chunks, list):
            raise PermissionError("candidate demand association must cite exact evidence chunks")
        candidate_hashes = {item.get("chunk_id"): item.get("chunk_sha256") for item in candidate_chunks
                            if isinstance(item, dict)}
        for chunk in evidence_chunks:
            if (not isinstance(chunk, dict) or not isinstance(chunk.get("chunk_id"), str)
                    or not isinstance(chunk.get("chunk_sha256"), str)
                    or candidate_hashes.get(chunk["chunk_id"]) != chunk["chunk_sha256"]):
                raise PermissionError("demand association cites a chunk absent from the candidate evidence")
        support.add(key)
    return support


def _candidate_chunk_demand_support(
    candidate: dict[str, Any], demand_weights: dict[tuple[str, str, str], float],
) -> dict[str, set[tuple[str, str, str]]]:
    """Return retrieval associations at chunk granularity, never record granularity."""
    support: dict[str, set[tuple[str, str, str]]] = {}
    for row in candidate.get("supporting_demands", []):
        key = (row["capability_id"], row["metric_id"], row["query_sha256"])
        for evidence in row["evidence_chunks"]:
            support.setdefault(evidence["chunk_id"], set()).add(key)
    return support


def _select_by_weighted_demand_coverage(
    eligible: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    limit: int,
    demand_weights: dict[tuple[str, str, str], float],
    evidence_options: dict[str, dict[str, set[tuple[str, str, str]]]],
    support_interpretation: str,
) -> tuple[
    list[tuple[dict[str, Any], dict[str, Any]]], dict[str, Any],
    dict[str, list[dict[str, Any]]], dict[str, str],
]:
    """Choose one evidence chunk per record and measure coverage at that granularity."""
    coverage_enabled = bool(demand_weights) and any(any(options.values()) for options in evidence_options.values())
    remaining = set(demand_weights)
    pool = list(eligible)
    greedy_selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    greedy_chunks: dict[str, str] = {}

    def weight(keys: set[tuple[str, str, str]]) -> float:
        return math.fsum(demand_weights[key] for key in sorted(keys))

    total_by_chunk = {
        record_id: {chunk_id: weight(support) for chunk_id, support in options.items()}
        for record_id, options in evidence_options.items()
    }

    def best_chunk(record_id: str, uncovered: set[tuple[str, str, str]]) -> tuple[float, int, str]:
        gain, count, _total, chunk_id = min(
            (-weight(support & uncovered), -len(support & uncovered), -total_by_chunk[record_id][chunk_id], chunk_id)
            for chunk_id, support in evidence_options[record_id].items()
        )
        return gain, count, chunk_id

    while pool and len(greedy_selected) < limit:
        def selection_key(
            pair: tuple[dict[str, Any], dict[str, Any]],
        ) -> tuple[float, int, float, str, str, str]:
            candidate, _source = pair
            gain, count, chunk_id = best_chunk(candidate["record_id"], remaining)
            return (
                gain,
                count,
                -float(candidate["priority_score"]),
                str(candidate.get("source_family") or candidate.get("dataset_id") or ""),
                candidate["record_id"],
                chunk_id,
            )

        _, _, _, _, record_id, chunk_id = min(map(selection_key, pool))
        chosen = next(pair for pair in pool if pair[0]["record_id"] == record_id)
        pool.remove(chosen)
        greedy_selected.append(chosen)
        greedy_chunks[record_id] = chunk_id
        remaining.difference_update(evidence_options[record_id][chunk_id])

    # A high-weight demand may have multiple witnesses. Reassign a record to a
    # complementary chunk when another selected record can cover that demand.
    for record_id, current_chunk in greedy_chunks.items():
        if len(evidence_options[record_id]) == 1:
            continue
        covered_elsewhere = set().union(*(
            evidence_options[other_id][chunk_id]
            for other_id, chunk_id in greedy_chunks.items() if other_id != record_id
        ))
        gain, _, chunk_id = best_chunk(record_id, set(demand_weights) - covered_elsewhere)
        if -gain > weight(evidence_options[record_id][current_chunk] - covered_elsewhere):
            greedy_chunks[record_id] = chunk_id

    legacy_top_k = eligible[:limit]
    all_demands = set(demand_weights)
    legacy_chunks = {
        candidate["record_id"]: best_chunk(candidate["record_id"], all_demands)[2]
        for candidate, _source in legacy_top_k
    }

    def coverage_for(
        selection: list[tuple[dict[str, Any], dict[str, Any]]],
        chunks: dict[str, str],
    ) -> tuple[set[tuple[str, str, str]], dict[str, list[dict[str, Any]]]]:
        covered: set[tuple[str, str, str]] = set()
        marginal: dict[str, list[dict[str, Any]]] = {}
        for candidate, _source in selection:
            record_id = candidate["record_id"]
            newly_covered = sorted(evidence_options[record_id][chunks[record_id]] - covered)
            marginal[record_id] = [
                {
                    "capability_id": key[0],
                    "metric_id": key[1],
                    "query_sha256": key[2],
                    "priority_weight": demand_weights[key],
                }
                for key in newly_covered
            ]
            covered.update(newly_covered)
        return covered, marginal

    greedy_covered, greedy_marginal = coverage_for(greedy_selected, greedy_chunks)
    legacy_covered, legacy_marginal = coverage_for(legacy_top_k, legacy_chunks)
    total_weight = math.fsum(demand_weights[key] for key in sorted(demand_weights))
    greedy_weight = math.fsum(demand_weights[key] for key in sorted(greedy_covered))
    legacy_weight = math.fsum(demand_weights[key] for key in sorted(legacy_covered))
    if not coverage_enabled:
        selected = legacy_top_k
        selected_chunks = legacy_chunks
        covered, marginal_coverage = legacy_covered, legacy_marginal
        selection_policy = "hybrid_rank_no_query_support_available"
    elif greedy_weight > legacy_weight:
        selected = greedy_selected
        selected_chunks = greedy_chunks
        covered, marginal_coverage = greedy_covered, greedy_marginal
        selection_policy = "weighted_retrieval_query_coverage_improved_over_hybrid_top_k"
    else:
        selected = legacy_top_k
        selected_chunks = legacy_chunks
        covered, marginal_coverage = legacy_covered, legacy_marginal
        selection_policy = "hybrid_top_k_retained_no_coverage_gain"
    selected_weight = math.fsum(demand_weights[key] for key in sorted(covered))
    summary = {
        "selection_policy": selection_policy,
        "support_interpretation": support_interpretation,
        "allocated_demand_count": len(demand_weights),
        "selected_demand_count": len(covered),
        "total_priority_weight": total_weight,
        "selected_priority_weight": selected_weight,
        "weighted_retrieval_query_coverage": selected_weight / total_weight if total_weight else None,
        "legacy_hybrid_top_k_selected_demand_count": len(legacy_covered),
        "legacy_hybrid_top_k_priority_weight": legacy_weight,
        "legacy_hybrid_top_k_weighted_retrieval_query_coverage": (
            legacy_weight / total_weight if total_weight else None
        ),
        "coverage_gain_over_legacy_hybrid_top_k": selected_weight - legacy_weight,
        "legacy_hybrid_top_k_record_ids_sha256": hashlib.sha256(
            json.dumps(
                [candidate["record_id"] for candidate, _source in legacy_top_k],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "uncovered_demands": [
            {
                "capability_id": key[0],
                "metric_id": key[1],
                "query_sha256": key[2],
                "priority_weight": demand_weights[key],
            }
            for key in sorted(set(demand_weights) - covered)
        ],
    }
    return selected, summary, marginal_coverage, selected_chunks


def _verify_demand_selection_replay(
    training_need_plan: dict[str, Any],
    retrieval_report: dict[str, Any],
    binding: dict[str, Any],
    ranked_records: list[dict[str, Any]],
) -> bool:
    """Recompute the bound selection and coverage metrics from the frozen retrieval pool."""
    candidate_ids = binding.get("retrieved_candidate_ids")
    candidates = retrieval_report.get("candidates")
    audit = binding.get("selection_audit")
    if (not isinstance(candidate_ids, list) or not candidate_ids
            or not isinstance(candidates, list) or len(candidates) != len(candidate_ids)
            or not isinstance(audit, list) or len(audit) != len(candidate_ids)):
        return False
    demand_weights = _allocated_demand_weights(training_need_plan)
    if not demand_weights:
        return False
    if (retrieval_report.get("schema_version") != 3
            or retrieval_report.get("retrieval_type") != "state_conditioned_governed_candidates"
            or retrieval_report.get("training_need_plan_sha256") != training_need_plan.get("plan_sha256")
            or retrieval_report.get("governance_snapshot_id") != binding.get("governance_snapshot_id")
            or retrieval_report.get("governance_store_generation") != binding.get("store_generation")
            or retrieval_report.get("training_purpose") != training_need_plan.get("training_purpose")
            or retrieval_report.get("training_route") != training_need_plan.get("training_route")
            or retrieval_report.get("training_split") != "train"
            or retrieval_report.get("execution") != "candidate_retrieval_only"
            or retrieval_report.get("semantic_support") != "not_verified_by_retrieval_rank"
            or isinstance(retrieval_report.get("candidate_count"), bool)
            or retrieval_report.get("candidate_count") != len(candidates)
            or not _valid_gpu_execution_telemetry(
                retrieval_report, min_forward_examples=len(demand_weights),
            )):
        return False
    model_revision = retrieval_report.get("embedding_model_revision")
    if not isinstance(model_revision, str) or not model_revision:
        return False
    by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return False
        record_id = candidate.get("record_id")
        score = candidate.get("priority_score")
        if (not isinstance(record_id, str) or not record_id or record_id in by_id
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(float(score)) or float(score) <= 0
                or candidate.get("split") != "train"
                or candidate.get("semantic_support") != "unverified"
                or candidate.get("evidence_obligations_state") != "pending"):
            return False
        by_id[record_id] = candidate
    ordered = sorted(
        candidates,
        key=lambda item: (-float(item["priority_score"]),
                          str(item.get("source_family") or item.get("dataset_id") or ""),
                          item["record_id"]),
    )
    ordered_ids = [item["record_id"] for item in ordered]
    if candidate_ids != ordered_ids:
        return False

    audit_by_id: dict[str, dict[str, Any]] = {}
    for row in audit:
        if (not isinstance(row, dict) or not isinstance(row.get("record_id"), str)
                or row["record_id"] in audit_by_id or row.get("state") not in {"selected", "excluded"}):
            return False
        audit_by_id[row["record_id"]] = row
    if set(audit_by_id) != set(candidate_ids):
        return False

    cap_reasons = {
        "outside_improved_demand_coverage_selection_cap",
        "outside_legacy_hybrid_top_k_selection_cap",
        "outside_hybrid_rank_selection_cap",
    }
    eligible_ids = {
        record_id for record_id, row in audit_by_id.items()
        if row["state"] == "selected"
        or (row["state"] == "excluded" and row.get("reason") in cap_reasons)
    }
    expected_retrieval_ranks = {record_id: rank for rank, record_id in enumerate(ordered_ids, start=1)}
    for record_id in eligible_ids:
        row = audit_by_id[record_id]
        retrieval_rank = row.get("retrieval_rank")
        if (isinstance(retrieval_rank, bool) or not isinstance(retrieval_rank, int)
                or retrieval_rank != expected_retrieval_ranks[record_id]):
            return False
    eligible = [(by_id[record_id], {}) for record_id in ordered_ids if record_id in eligible_ids]
    support_by_record = {
        record_id: _candidate_demand_support(candidate, demand_weights)
        for record_id, candidate in by_id.items()
    }
    support_by_chunk = {
        record_id: _candidate_chunk_demand_support(candidate, demand_weights)
        for record_id, candidate in by_id.items()
    }
    interpretation = binding["demand_coverage"]["support_interpretation"]
    if interpretation == DELIVERED_CHUNK_COVERAGE:
        inventory = binding.get("eligible_evidence_chunk_ids")
        if not isinstance(inventory, dict) or set(inventory) != eligible_ids:
            return False
        evidence_options = {}
        for record_id, chunk_ids in inventory.items():
            candidate_chunk_ids = {item["chunk_id"] for item in by_id[record_id]["evidence_chunks"]}
            if (not isinstance(chunk_ids, list) or not chunk_ids
                    or any(not isinstance(chunk_id, str) or chunk_id not in candidate_chunk_ids
                           for chunk_id in chunk_ids)
                    or chunk_ids != sorted(set(chunk_ids))):
                return False
            evidence_options[record_id] = {
                chunk_id: support_by_chunk[record_id].get(chunk_id, set()) for chunk_id in chunk_ids
            }
    else:
        if "eligible_evidence_chunk_ids" in binding:
            return False
        evidence_options = {record_id: {"": support} for record_id, support in support_by_record.items()}
    selected_ids = binding.get("selected_record_ids")
    if not isinstance(selected_ids, list) or not selected_ids:
        return False
    replayed, summary, marginal, replayed_chunks = _select_by_weighted_demand_coverage(
        eligible,
        limit=len(selected_ids),
        demand_weights=demand_weights,
        evidence_options=evidence_options,
        support_interpretation=interpretation,
    )
    replayed_ids = [candidate["record_id"] for candidate, _source in replayed]
    ranked_ids = [row.get("record_id") for row in ranked_records]
    if (replayed_ids != ranked_ids or summary != binding.get("demand_coverage")
            or sorted(replayed_ids) != selected_ids):
        return False

    policy = summary["selection_policy"]
    expected_cap_reason = {
        "weighted_retrieval_query_coverage_improved_over_hybrid_top_k": (
            "outside_improved_demand_coverage_selection_cap"
        ),
        "hybrid_top_k_retained_no_coverage_gain": "outside_legacy_hybrid_top_k_selection_cap",
        "hybrid_rank_no_query_support_available": "outside_hybrid_rank_selection_cap",
    }[policy]
    for record_id in eligible_ids - set(replayed_ids):
        if audit_by_id[record_id].get("reason") != expected_cap_reason:
            return False
    selected_audit = [row for row in audit if row["state"] == "selected"]
    selected_audit.sort(key=lambda row: row.get("rank", 0))
    if len(selected_audit) != len(replayed_ids):
        return False
    for rank, (record_id, row) in enumerate(zip(replayed_ids, selected_audit, strict=True), start=1):
        audit_rank = row.get("rank")
        if (row.get("record_id") != record_id or isinstance(audit_rank, bool)
                or not isinstance(audit_rank, int) or audit_rank != rank
                or row.get("newly_covered_demands") != marginal[record_id]):
            return False
        evidence_chunk_id = ranked_records[rank - 1].get("evidence_chunk_id")
        candidate_chunk_ids = {item.get("chunk_id") for item in by_id[record_id].get("evidence_chunks", [])
                               if isinstance(item, dict)}
        if not isinstance(evidence_chunk_id, str) or evidence_chunk_id not in candidate_chunk_ids:
            return False
        if interpretation == DELIVERED_CHUNK_COVERAGE:
            matching_digests = {
                item["chunk_sha256"] for item in by_id[record_id]["evidence_chunks"]
                if item["chunk_id"] == evidence_chunk_id
            }
            if (evidence_chunk_id != replayed_chunks[record_id]
                    or {ranked_records[rank - 1].get("evidence_chunk_sha256")} != matching_digests):
                return False
        expected_support = [
            {"capability_id": key[0], "metric_id": key[1], "query_sha256": key[2],
             "priority_weight": demand_weights[key], "evidence_chunk_id": evidence_chunk_id}
            for key in sorted(support_by_chunk[record_id].get(evidence_chunk_id, set()))
        ]
        if ranked_records[rank - 1].get("supported_demands", []) != expected_support:
            return False
        if policy == "weighted_retrieval_query_coverage_improved_over_hybrid_top_k":
            expected_reason = (
                "new_retrieval_demand_coverage_gain_over_hybrid_top_k"
                if marginal[record_id] else "hybrid_rank_after_coverage_saturated"
            )
        elif policy == "hybrid_top_k_retained_no_coverage_gain":
            expected_reason = "legacy_hybrid_top_k_retained_no_coverage_gain"
        else:
            expected_reason = "hybrid_rank_no_query_support_available"
        if row.get("reason") != expected_reason:
            return False
    return True


def compile_state_conditioned_training_snapshot(
    training_need_plan: dict[str, Any],
    retrieval_report: dict[str, Any],
    *,
    routes: dict[str, dict[str, Any]],
    governance_snapshot_id: str,
    store_generation: int,
    tokenizer_path: Path,
    preprocessing_path: Path,
    available_records: dict[str, dict[str, Any]],
    available_chunks: dict[str, dict[str, Any]],
    local_authorization: dict[str, Any] | None = None,
    max_records: int = 100,
    seed: int = 17,
    max_tokens: int | None = None,
    max_examples: int | None = None,
    max_exposures: int = 1,
    sequence_length: int = 512,
) -> dict[str, Any]:
    """Compile one hash-linked RAG7 retrieval into the existing RAG5 snapshot contract.

    Candidates are sorted and selected deterministically. The complete retrieved
    pool remains replayable in ``candidate_ids``; only the bounded selected subset
    enters the snapshot. Current row eligibility is prefiltered for selection and
    then independently rechecked by ``compile_training_snapshot``.
    """
    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    if training_need_plan.get("status") not in {
        "ready_for_governed_retrieval", "partial_evaluation_evidence",
    } or not training_need_plan.get("demands"):
        raise PermissionError("only a nonempty, sufficiently supported demand plan can enter the bridge")

    purpose_name = training_need_plan.get("training_purpose")
    try:
        purpose = Purpose(purpose_name)
    except (TypeError, ValueError) as error:
        raise PermissionError("training-need plan has an unsupported purpose") from error
    route_id = training_need_plan.get("training_route")
    if (training_need_plan.get("training_split") != "train"
            or ROUTE_BY_PURPOSE.get(purpose) != route_id
            or not isinstance(route_id, str) or not route_id
            or routes.get(route_id, {}).get("status") not in {"ready", "ready_local_only"}):
        raise PermissionError("training-need plan does not bind a currently ready train route")
    if not governance_snapshot_id:
        raise PermissionError("current governance snapshot identity is required")
    _nonnegative_int(store_generation, "store_generation")
    token_budget = _positive_int(training_need_plan.get("token_budget"), "training-need token_budget")
    selected_limit = _positive_int(max_records, "max_records")
    example_limit = selected_limit if max_examples is None else min(
        selected_limit, _positive_int(max_examples, "max_examples"),
    )
    exposure_limit = _positive_int(max_exposures, "max_exposures")
    sequence = _positive_int(sequence_length, "sequence_length")
    if sequence < 2 or selected_limit > 100:
        raise ValueError("sequence_length must be at least two and max_records cannot exceed 100")
    effective_token_budget = token_budget if max_tokens is None else _positive_int(max_tokens, "max_tokens")
    if effective_token_budget > token_budget:
        raise PermissionError("RAG5 snapshot token budget exceeds the compiled RAG7 need budget")
    demand_weights = _allocated_demand_weights(training_need_plan)
    if not demand_weights:
        raise PermissionError("state-conditioned retrieval requires at least one allocated training demand")

    if (retrieval_report.get("schema_version") != 3
            or retrieval_report.get("retrieval_type") != "state_conditioned_governed_candidates"
            or retrieval_report.get("training_need_plan_sha256") != training_need_plan["plan_sha256"]
            or retrieval_report.get("governance_snapshot_id") != governance_snapshot_id
            or retrieval_report.get("governance_store_generation") != store_generation
            or retrieval_report.get("training_purpose") != purpose.value
            or retrieval_report.get("training_route") != route_id
            or retrieval_report.get("training_split") != "train"
            or retrieval_report.get("execution") != "candidate_retrieval_only"
            or retrieval_report.get("semantic_support") != "not_verified_by_retrieval_rank"):
        raise PermissionError("retrieval report is detached from the current demand or governance state")
    if not _valid_gpu_execution_telemetry(
        retrieval_report, min_forward_examples=len(demand_weights),
    ):
        raise RuntimeError("RAG7 retrieval report lacks mandatory ROCm cuda:0 execution telemetry")
    model_revision = retrieval_report.get("embedding_model_revision")
    if not isinstance(model_revision, str) or not model_revision:
        raise PermissionError("retrieval report must bind the dense model revision")

    candidates = retrieval_report.get("candidates")
    if (not isinstance(candidates, list) or not candidates
            or retrieval_report.get("candidate_count") != len(candidates)):
        raise ValueError("retrieval report must contain its declared nonempty candidate pool")
    by_id: dict[str, dict[str, Any]] = {}
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("retrieved candidate must be an object")
        record_id = item.get("record_id")
        score = item.get("priority_score")
        if (not isinstance(record_id, str) or not record_id or record_id in by_id
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(float(score)) or float(score) <= 0
                or item.get("split") != "train"
                or item.get("semantic_support") != "unverified"
                or item.get("evidence_obligations_state") != "pending"):
            raise ValueError("candidate identity, ranking, split, or evidence state is malformed")
        by_id[record_id] = item

    ordered = sorted(
        candidates,
        key=lambda item: (-float(item["priority_score"]),
                          str(item.get("source_family") or item.get("dataset_id") or ""),
                          item["record_id"]),
    )
    if [item["record_id"] for item in candidates] != [item["record_id"] for item in ordered]:
        raise ValueError("candidate pool is not in the retrieval adapter's canonical order")
    retrieval_ranks = {item["record_id"]: rank for rank, item in enumerate(ordered, start=1)}
    for item in ordered:
        _candidate_demand_support(item, demand_weights)
    support_by_chunk = {
        item["record_id"]: _candidate_chunk_demand_support(item, demand_weights)
        for item in ordered
    }

    eligible: list[tuple[dict[str, Any], dict[str, Any]]] = []
    selection_audit: list[dict[str, Any]] = []
    live_evidence: dict[str, dict[str, dict[str, str]]] = {}
    for candidate in ordered:
        record_id = candidate["record_id"]
        source = available_records.get(record_id)
        if source is None:
            selection_audit.append({"record_id": record_id, "state": "excluded",
                                    "reason": "record_absent_from_current_governance_store"})
            continue
        if source.get("dataset_id") != candidate.get("dataset_id"):
            raise PermissionError("retrieved dataset identity differs from the current governed record")
        for field in ("upstream_revision", "license"):
            if candidate.get(field) != source.get(field):
                raise PermissionError(f"retrieval report {field} differs from the current governed record")
        if source.get("split") != "train":
            selection_audit.append({"record_id": record_id, "state": "excluded",
                                    "reason": "current_record_is_not_train_split"})
            continue
        decision = decide_access(
            source, routes, Purpose.TRAINING_SELECTION,
            split=source.get("split"), row_allowed_uses=source.get("allowed_uses"), task_route=route_id,
        )
        if not decision.allowed:
            selection_audit.append({"record_id": record_id, "state": "excluded",
                                    "reason": decision.reason})
            continue
        chunks = candidate.get("evidence_chunks")
        if not isinstance(chunks, list) or not chunks:
            selection_audit.append({"record_id": record_id, "state": "excluded",
                                    "reason": "candidate_has_no_citable_evidence_chunk"})
            continue
        current_evidence: dict[str, dict[str, Any]] = {}
        for evidence in chunks:
            if not isinstance(evidence, dict):
                raise ValueError("candidate evidence references must be objects")
            chunk_id, chunk_hash = evidence.get("chunk_id"), evidence.get("chunk_sha256")
            lineage = available_chunks.get(chunk_id) if isinstance(chunk_id, str) else None
            if (isinstance(lineage, dict) and lineage.get("record_id") == record_id
                    and lineage.get("content_sha256") == chunk_hash and lineage.get("split") == "train"
                    and lineage.get("revoked") is False):
                current_evidence[chunk_id] = {"chunk_id": chunk_id, "content_sha256": chunk_hash}
        if not current_evidence:
            selection_audit.append({"record_id": record_id, "state": "excluded",
                                    "reason": "no_current_nonrevoked_train_evidence_chunk"})
            continue
        live_evidence[record_id] = current_evidence
        eligible.append((candidate, source))

    evidence_options = {
        record_id: {chunk_id: support_by_chunk[record_id].get(chunk_id, set()) for chunk_id in chunks}
        for record_id, chunks in live_evidence.items()
    }
    selected, demand_coverage, marginal_coverage, selected_chunks = _select_by_weighted_demand_coverage(
        eligible,
        limit=example_limit,
        demand_weights=demand_weights,
        evidence_options=evidence_options,
        support_interpretation=DELIVERED_CHUNK_COVERAGE,
    )
    if not selected:
        raise PermissionError("no retrieved candidate survives current route, row, and chunk checks")
    selected_ids = [candidate["record_id"] for candidate, _source in selected]
    evidence_by_record = {
        record_id: live_evidence[record_id][chunk_id] for record_id, chunk_id in selected_chunks.items()
    }
    candidate_ids = [item["record_id"] for item in ordered]
    selected_set = set(selected_ids)
    exclusion_reason = {
        "weighted_retrieval_query_coverage_improved_over_hybrid_top_k": (
            "outside_improved_demand_coverage_selection_cap"
        ),
        "hybrid_top_k_retained_no_coverage_gain": "outside_legacy_hybrid_top_k_selection_cap",
        "hybrid_rank_no_query_support_available": "outside_hybrid_rank_selection_cap",
    }[demand_coverage["selection_policy"]]
    for eligible_rank, (candidate, _source) in enumerate(eligible, start=1):
        if candidate["record_id"] not in selected_set:
            selection_audit.append({"record_id": candidate["record_id"], "state": "excluded",
                                    "rank": eligible_rank,
                                    "retrieval_rank": retrieval_ranks[candidate["record_id"]],
                                    "reason": exclusion_reason})
    for rank, (candidate, _source) in enumerate(selected, start=1):
        record_id = candidate["record_id"]
        newly_covered = marginal_coverage[record_id]
        if demand_coverage["selection_policy"] == "hybrid_top_k_retained_no_coverage_gain":
            reason = "legacy_hybrid_top_k_retained_no_coverage_gain"
        elif demand_coverage["selection_policy"] == "hybrid_rank_no_query_support_available":
            reason = "hybrid_rank_no_query_support_available"
        elif newly_covered:
            reason = "new_retrieval_demand_coverage_gain_over_hybrid_top_k"
        else:
            reason = "hybrid_rank_after_coverage_saturated"
        selection_audit.append({"record_id": candidate["record_id"], "state": "selected",
                                "rank": rank, "retrieval_rank": retrieval_ranks[record_id],
                                "newly_covered_demands": newly_covered,
                                "reason": reason})

    demand_refs = [
        {"capability_id": item["capability_id"], "metric_id": item["metric_id"],
         "query_sha256": hashlib.sha256(item["query_text"].encode("utf-8")).hexdigest(),
         "allocated_token_budget": item["allocated_token_budget"]}
        for item in training_need_plan["demands"]
        if item.get("budget_state") == "allocated"
    ]
    composite_query_sha256 = _digest(demand_refs)
    selected_support_states = [
        bool(evidence_options[record_id][selected_chunks[record_id]])
        for record_id in selected_ids
    ]
    demand_conditioning_available = bool(selected_support_states) and all(selected_support_states)
    if demand_conditioning_available:
        demand_conditioning_state = "retrieval_evidence_available"
    elif any(selected_support_states):
        demand_conditioning_state = "partial_query_evidence"
    else:
        demand_conditioning_state = "unavailable_no_query_evidence"
    static_rank = {
        "query_sha256": composite_query_sha256,
        "method": "hybrid",
        "selection_policy": demand_coverage["selection_policy"],
        "demand_conditioned": demand_conditioning_available,
        "demand_conditioning_state": demand_conditioning_state,
        "demand_coverage": demand_coverage,
        "model_revision": model_revision,
        "candidate_ids_sha256": hashlib.sha256(
            json.dumps(sorted(candidate_ids), separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "governance_snapshot_id": governance_snapshot_id,
        "store_generation": store_generation,
        "ranked_records": [
            {"record_id": record_id, "rank": rank,
             "evidence_chunk_id": evidence_by_record[record_id]["chunk_id"],
             "evidence_chunk_sha256": evidence_by_record[record_id]["content_sha256"],
             "supported_demands": [
                 {"capability_id": key[0], "metric_id": key[1], "query_sha256": key[2],
                  "priority_weight": demand_weights[key],
                  "evidence_chunk_id": evidence_by_record[record_id]["chunk_id"]}
                 for key in sorted(support_by_chunk[record_id].get(
                     evidence_by_record[record_id]["chunk_id"], set()))
             ]}
            for rank, record_id in enumerate(selected_ids, start=1)
        ],
    }
    proposal = {
        "route": route_id,
        "purpose": purpose.value,
        "candidate_ids": candidate_ids,
        "records": [{"id": record_id, "sampling_weight": 1.0} for record_id in selected_ids],
        "governance_snapshot_id": governance_snapshot_id,
        "store_generation": store_generation,
        "static_rag_ranking": static_rank,
        "plan": {
            "seed": seed,
            "max_tokens": effective_token_budget,
            "max_examples": min(example_limit, len(selected_ids)),
            "max_exposures": exposure_limit,
            "packing": {"sequence_length": sequence, "strategy": "record_boundary"},
            "sampler_version": "weighted-cyclic-v1",
        },
    }
    if local_authorization is not None:
        proposal["local_authorization"] = local_authorization
    snapshot = compile_training_snapshot(
        proposal,
        routes=routes,
        governance_snapshot_id=governance_snapshot_id,
        tokenizer_path=tokenizer_path,
        preprocessing_path=preprocessing_path,
        available_records=available_records,
        available_chunks=available_chunks,
        store_generation=store_generation,
    )
    selected_snapshot_ids = [item["id"] for item in snapshot["records"]]
    if selected_snapshot_ids != sorted(selected_ids):
        raise RuntimeError("RAG5 snapshot compiler changed the state-conditioned selected record set")

    receipt_body = {
        "schema_version": "newera-rag7-rag5-demand-snapshot-binding-v2",
        "training_need_plan_sha256": training_need_plan["plan_sha256"],
        "retrieval_report_sha256": _digest(retrieval_report),
        "governance_snapshot_id": governance_snapshot_id,
        "store_generation": store_generation,
        "composite_query_sha256": composite_query_sha256,
        "retrieved_candidate_ids": candidate_ids,
        "selected_record_ids": selected_snapshot_ids,
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot_sha256": _digest(snapshot),
        "selection_audit": selection_audit,
        "demand_coverage": demand_coverage,
        "eligible_evidence_chunk_ids": {record_id: sorted(chunks) for record_id, chunks in live_evidence.items()},
        "local_authorization_profile_sha256": (
            local_authorization.get("profile_sha256") if local_authorization else None
        ),
        "local_authorization_valid_until_utc": (
            local_authorization.get("valid_until_utc") if local_authorization else None
        ),
        "authorization_state": "rechecked_by_rag5_snapshot_compiler; must be rechecked at read and optimizer commit",
        "semantic_support": "unverified_by_retrieval_rank",
        "source_payload_saved": False,
        "batch_reserved": False,
        "optimizer_updates": 0,
        "execution": "snapshot_compiled_only",
    }
    receipt = {**receipt_body, "binding_sha256": _digest(receipt_body)}
    return {"proposal": proposal, "snapshot": snapshot, "binding": receipt}


def compile_state_conditioned_training_snapshot_from_state_history(
    training_need_plan: dict[str, Any],
    retrieval_report: dict[str, Any],
    *,
    state_history_events: list[dict[str, Any] | TrainingStateEvent],
    state_event: dict[str, Any] | TrainingStateEvent,
    state_as_of_utc: str,
    state_max_age_seconds: int,
    **snapshot_options: Any,
) -> dict[str, Any]:
    """Compile a governed snapshot only from a fresh, plan-matched learner state.

    This is the state-aware C03 entry point. The legacy bridge remains available
    for replaying historical audit artifacts; new adaptive callers should use
    this function so stale or detached development feedback cannot produce a
    batch proposal.
    """
    parsed_event = state_event if isinstance(state_event, TrainingStateEvent) else TrainingStateEvent.from_dict(state_event)
    state_validation = validate_training_state_history(
        state_history_events,
        as_of_utc=state_as_of_utc,
        max_age_seconds=state_max_age_seconds,
        expected_suite_id=parsed_event.dev_suite_id,
        expected_suite_sha256=parsed_event.dev_suite_sha256,
    )
    if (state_validation["status"] != "fresh" or not state_validation["proposal_allowed"]
            or state_validation["latest_event_id"] != parsed_event.event_id
            or state_validation["latest_event_sha256"] != parsed_event.sha256):
        raise PermissionError("batch proposal requires the current fresh event at the end of state history")
    state_plan_binding = verify_state_event_plan_binding(training_need_plan, parsed_event)
    result = compile_state_conditioned_training_snapshot(
        training_need_plan,
        retrieval_report,
        **snapshot_options,
    )
    body = {key: value for key, value in result["binding"].items() if key != "binding_sha256"}
    body.update({
        "schema_version": "newera-rag7-rag5-demand-snapshot-binding-v3",
        "state_history_validation": state_validation,
        "state_plan_binding": state_plan_binding,
    })
    result["binding"] = {**body, "binding_sha256": _digest(body)}
    result["state_history_validation"] = state_validation
    return result


def verify_demand_snapshot_binding(
    training_need_plan: dict[str, Any], retrieval_report: dict[str, Any],
    snapshot: dict[str, Any], binding: dict[str, Any],
) -> bool:
    """Recompute the RAG7→RAG5 binding; this is integrity, not an authorization signature."""
    binding_schema = binding.get("schema_version") if isinstance(binding, dict) else None
    if (not verify_training_need_plan(training_need_plan)
            or not isinstance(binding, dict)
            or binding_schema not in {
                "newera-rag7-rag5-demand-snapshot-binding-v1",
                "newera-rag7-rag5-demand-snapshot-binding-v2",
                "newera-rag7-rag5-demand-snapshot-binding-v3",
            }):
        return False
    body = {key: value for key, value in binding.items() if key != "binding_sha256"}
    try:
        candidate_ids = binding.get("retrieved_candidate_ids")
        if (not isinstance(candidate_ids, list)
                or len(candidate_ids) != len(set(candidate_ids))
                or any(not isinstance(item, str) or not item for item in candidate_ids)):
            return False
        ranking = snapshot.get("selection_trace", {}).get("rag_ranking", {})
        ranked_records = ranking.get("ranked_records", [])
        if not isinstance(ranked_records, list):
            return False
        if any(
            not isinstance(row, dict)
            or not isinstance(row.get("record_id"), str)
            or isinstance(row.get("rank"), bool)
            or not isinstance(row.get("rank"), int)
            for row in ranked_records
        ):
            return False
        demand_refs = [
            {"capability_id": item["capability_id"], "metric_id": item["metric_id"],
             "query_sha256": hashlib.sha256(item["query_text"].encode("utf-8")).hexdigest(),
             "allocated_token_budget": item["allocated_token_budget"]}
            for item in training_need_plan["demands"]
            if item.get("budget_state") == "allocated"
        ]
        expected_query_sha256 = _digest(demand_refs)
        if binding_schema == "newera-rag7-rag5-demand-snapshot-binding-v3":
            state_validation = binding.get("state_history_validation")
            state_plan = binding.get("state_plan_binding")
            if (not isinstance(state_validation, dict) or not isinstance(state_plan, dict)
                    or state_validation.get("status") != "fresh"
                    or state_validation.get("proposal_allowed") is not True
                    or state_validation.get("latest_event_id") != state_plan.get("state_event_id")
                    or state_validation.get("latest_event_sha256") != state_plan.get("state_event_sha256")
                    or state_validation.get("latest_step") != state_plan.get("checkpoint_step")
                    or state_validation.get("latest_checkpoint_sha256") != state_plan.get("checkpoint_sha256")
                    or state_validation.get("development_suite_id") != state_plan.get("dev_suite_id")
                    or state_validation.get("development_suite_sha256") != state_plan.get("dev_suite_sha256")
                    or state_validation.get("latest_observed_at_utc") != state_plan.get("observed_at_utc")
                    or state_plan.get("plan_sha256") != training_need_plan.get("plan_sha256")):
                return False
            state_plan_body = {key: value for key, value in state_plan.items() if key != "binding_sha256"}
            if state_plan.get("binding_sha256") != _digest(state_plan_body):
                return False
        if (not _valid_gpu_execution_telemetry(
                retrieval_report, min_forward_examples=max(1, len(_allocated_demand_weights(training_need_plan))),
        )
                or retrieval_report.get("schema_version") != 3
                or retrieval_report.get("retrieval_type") != "state_conditioned_governed_candidates"
                or retrieval_report.get("training_need_plan_sha256") != training_need_plan["plan_sha256"]
                or retrieval_report.get("governance_snapshot_id") != binding.get("governance_snapshot_id")
                or retrieval_report.get("governance_store_generation") != binding.get("store_generation")
                or retrieval_report.get("training_purpose") != training_need_plan.get("training_purpose")
                or retrieval_report.get("training_route") != training_need_plan.get("training_route")
                or retrieval_report.get("training_split") != "train"
                or retrieval_report.get("execution") != "candidate_retrieval_only"
                or retrieval_report.get("semantic_support") != "not_verified_by_retrieval_rank"
                or isinstance(retrieval_report.get("candidate_count"), bool)
                or retrieval_report.get("candidate_count") != len(candidate_ids)
                or not isinstance(retrieval_report.get("embedding_model_revision"), str)
                or not retrieval_report.get("embedding_model_revision")
                or binding.get("composite_query_sha256") != expected_query_sha256
                or ranking.get("query_sha256") != expected_query_sha256
                or ranking.get("retrieval_method") != "hybrid"
                or ranking.get("embedding_model_revision") != retrieval_report.get("embedding_model_revision")
                or snapshot.get("route") != training_need_plan.get("training_route")
                or snapshot.get("purpose") != training_need_plan.get("training_purpose")):
            return False
        expected_pool_hash = hashlib.sha256(
            json.dumps(sorted(candidate_ids), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        ranked_ids = [row.get("record_id") for row in ranked_records]
        selected_ids = binding.get("selected_record_ids")
        return (
            binding.get("binding_sha256") == _digest(body)
            and binding.get("training_need_plan_sha256") == training_need_plan["plan_sha256"]
            and binding.get("retrieval_report_sha256") == _digest(retrieval_report)
            and binding.get("snapshot_id") == snapshot.get("snapshot_id")
            and binding.get("snapshot_sha256") == _digest(snapshot)
            and (
                binding_schema == "newera-rag7-rag5-demand-snapshot-binding-v1"
                or (
                    _valid_demand_coverage_summary(binding.get("demand_coverage"))
                    and _verify_demand_selection_replay(
                        training_need_plan, retrieval_report, binding, ranked_records,
                    )
                )
            )
            and binding.get("governance_snapshot_id") == snapshot.get("governance_snapshot_id")
            and isinstance(binding.get("store_generation"), int)
            and not isinstance(binding.get("store_generation"), bool)
            and binding.get("store_generation") >= 0
            and snapshot.get("candidate_pool_ids_sha256") == expected_pool_hash
            and isinstance(selected_ids, list)
            and sorted(ranked_ids) == selected_ids
            and [row.get("rank") for row in ranked_records] == list(range(1, len(ranked_ids) + 1))
            and selected_ids == [row["id"] for row in snapshot.get("records", [])]
            and binding.get("semantic_support") == "unverified_by_retrieval_rank"
            and binding.get("source_payload_saved") is False
            and binding.get("batch_reserved") is False
            and isinstance(binding.get("optimizer_updates"), int)
            and not isinstance(binding.get("optimizer_updates"), bool)
            and binding.get("optimizer_updates") == 0
        )
    except (AttributeError, KeyError, OverflowError, PermissionError, TypeError, ValueError):
        return False


def register_state_conditioned_training_plan(
    training_need_plan: dict[str, Any],
    retrieval_report: dict[str, Any],
    snapshot: dict[str, Any],
    binding: dict[str, Any],
    *,
    store,
    governance_snapshot: dict[str, Any],
    kgraph_root: Path | None = None,
    artifact_paths: dict[str, Path],
    local_authorization_profile_path: Path | None = None,
    registry_path: Path | None = None,
    database_path: Path | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Register an exact, dependency-linked RAG5 plan without reserving its batch.

    Persisted RAG7 plan/report/snapshot/binding objects become first-class RAG5
    dependencies. The returned training plan is executable only through RAG5's
    separate read and optimizer fences; this function never reserves or consumes.
    """
    if not verify_demand_snapshot_binding(training_need_plan, retrieval_report, snapshot, binding):
        raise PermissionError("RAG7 demand-to-snapshot binding failed integrity verification")
    if binding.get("snapshot_persisted") is not True:
        raise PermissionError("the exact RAG5 training snapshot must first be persisted")
    if store.generation() != binding["store_generation"]:
        raise PermissionError("governance store generation changed since candidate snapshot compilation")
    if governance_snapshot.get("snapshot_id") != binding.get("governance_snapshot_id"):
        raise PermissionError("current governance snapshot differs from the compiled demand binding")
    if governance_snapshot.get("governance_database", {}).get("generation") != binding.get("store_generation"):
        raise PermissionError("governance snapshot generation differs from the compiled demand binding")
    if check_snapshot(
        governance_snapshot, kgraph_root=kgraph_root,
        local_authorization_profile=local_authorization_profile_path,
        registry_path=registry_path, database_path=database_path,
    ).get("status") != "fresh":
        raise PermissionError("governance snapshot is stale at RAG5 plan registration")
    current_snapshot = store.load_training_snapshot(
        snapshot["snapshot_id"], current_snapshot_id=governance_snapshot["snapshot_id"],
    )
    if current_snapshot != snapshot:
        raise PermissionError("persisted governance snapshot differs from the RAG7 bridge artifact")

    required_artifacts = {
        "training_need_plan", "retrieval_report", "training_snapshot", "binding",
        "governance_snapshot", "training_data_registry", "tokenizer", "preprocessing_contract",
        "embedding_model_config", "embedding_model_weights",
    }
    if not isinstance(artifact_paths, dict) or not required_artifacts <= artifact_paths.keys():
        raise ValueError("artifact_paths must bind plan, report, snapshot, receipt, governance, tokenizer, and preprocessing")
    if binding.get("local_authorization_profile_sha256"):
        if local_authorization_profile_path is None:
            raise PermissionError("the RAG7 bridge used a local authorization profile which must be rebound")
        profile_path = Path(local_authorization_profile_path)
        if profile_path.is_symlink():
            raise PermissionError("local authorization profile cannot be a symbolic link")
        if hashlib.sha256(profile_path.read_bytes()).hexdigest() != binding["local_authorization_profile_sha256"]:
            raise PermissionError("local authorization profile differs from the RAG7 snapshot binding")
        artifact_paths = {**artifact_paths, "local_authorization_profile": profile_path}
    elif local_authorization_profile_path is not None:
        raise PermissionError("unexpected local authorization profile supplied to a profile-free binding")

    def _relative_artifact(label: str, path_value: Path) -> tuple[str, str]:
        path = Path(path_value)
        if path.is_symlink():
            raise PermissionError(f"{label} artifact cannot be a symbolic link")
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or not resolved.is_relative_to(_repository_root().resolve()):
            raise PermissionError(f"{label} must be a regular file inside the repository")
        relative = resolved.relative_to(_repository_root().resolve()).as_posix()
        return store.rag5.external_file_dependency(relative)

    external_dependencies: dict[str, str] = {}
    for label, path_value in artifact_paths.items():
        key, digest = _relative_artifact(label, path_value)
        external_dependencies[key] = digest

    embedding_config = json.loads(
        Path(artifact_paths["embedding_model_config"]).read_text(encoding="utf-8"),
    )
    embedding = embedding_config.get("embedding") if isinstance(embedding_config, dict) else None
    if (not isinstance(embedding, dict)
            or embedding.get("revision") != retrieval_report.get("embedding_model_revision")):
        raise PermissionError("retrieval model revision differs from its current pinned model config")
    local_model_path = embedding.get("local_path")
    if not isinstance(local_model_path, str) or Path(local_model_path).is_absolute():
        raise PermissionError("embedding config must name a repository-relative local model path")
    expected_weights = (_repository_root() / local_model_path / "model.safetensors").resolve(strict=True)
    if Path(artifact_paths["embedding_model_weights"]).resolve(strict=True) != expected_weights:
        raise PermissionError("embedding weights path differs from the pinned model configuration")
    with expected_weights.open("rb") as stream:
        weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights_sha256 != embedding.get("weight_sha256"):
        raise PermissionError("local retrieval model weights differ from the pinned model config digest")

    record_ids = list(binding["selected_record_ids"])
    if not record_ids:
        raise PermissionError("a RAG5 delivery plan requires at least one selected train record")
    records = store.training_records()
    if any(record_id not in records for record_id in record_ids):
        raise PermissionError("a selected record is absent from the current nonrevoked governance catalog")
    rank_rows = snapshot.get("selection_trace", {}).get("rag_ranking", {}).get("ranked_records", [])
    citations = [
        {"record_id": row["record_id"], "chunk_id": row["evidence_chunk_id"],
         "content_sha256": row["evidence_chunk_sha256"]}
        for row in rank_rows
    ]
    if {item["record_id"] for item in citations} != set(record_ids):
        raise PermissionError("RAG5 evidence citations do not cover the exact selected record set")

    purpose = snapshot["purpose"]
    record_dependencies = store.rag5.capture_record_versions(record_ids, purpose=purpose)
    policy_dependency = {"policy:access": _policy_version()}
    base_dependencies = {**record_dependencies, **policy_dependency, **external_dependencies}
    plan_object_id = "urn:newera:rag7:training-need:" + training_need_plan["plan_sha256"]
    report_digest = _digest(retrieval_report)
    report_object_id = "urn:newera:rag7:candidate-report:" + report_digest
    snapshot_object_id = "urn:newera:rag7:training-snapshot:" + snapshot["snapshot_id"]
    binding_object_id = "urn:newera:rag7:demand-binding:" + binding["binding_sha256"]

    plan_object_dependencies = {
        **record_dependencies, **policy_dependency,
        **{key: value for key, value in external_dependencies.items()
           if key == "external_file:" + Path(artifact_paths["training_need_plan"]).resolve().relative_to(
               _repository_root().resolve()).as_posix()},
    }
    report_relative = Path(artifact_paths["retrieval_report"]).resolve(strict=True).relative_to(
        _repository_root().resolve()).as_posix()
    report_file_key = "external_file:" + report_relative
    report_object_dependencies = {
        **record_dependencies, **policy_dependency,
        report_file_key: external_dependencies[report_file_key],
    }
    snapshot_relative = Path(artifact_paths["training_snapshot"]).resolve(strict=True).relative_to(
        _repository_root().resolve()).as_posix()
    snapshot_file_key = "external_file:" + snapshot_relative
    snapshot_object_dependencies = {
        **record_dependencies, **policy_dependency,
        snapshot_file_key: external_dependencies[snapshot_file_key],
        **{key: value for key, value in external_dependencies.items()
           if key in {
               "external_file:" + Path(artifact_paths["tokenizer"]).resolve(strict=True).relative_to(
                   _repository_root().resolve()).as_posix(),
               "external_file:" + Path(artifact_paths["preprocessing_contract"]).resolve(strict=True).relative_to(
                   _repository_root().resolve()).as_posix(),
           }},
    }
    snapshot_payload = {
        "schema_version": "newera-rag7-rag5-snapshot-object-v1",
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot_sha256": _digest(snapshot),
        "governance_snapshot_id": binding["governance_snapshot_id"],
        "store_generation": binding["store_generation"],
        "selected_record_ids": record_ids,
    }
    binding_object_dependencies = {
        **base_dependencies,
        "object:" + plan_object_id: _digest(training_need_plan),
        "object:" + report_object_id: _digest(retrieval_report),
        "object:" + snapshot_object_id: _digest(snapshot_payload),
    }

    now = datetime.now(UTC)
    expiry_candidates = [now + timedelta(hours=1)]
    state_expiry = _require_state_binding_fresh_at(binding, now_utc=now)
    if state_expiry is not None:
        expiry_candidates.append(state_expiry)
    local_expiry = binding.get("local_authorization_valid_until_utc")
    if local_expiry:
        expiry_candidates.append(datetime.fromisoformat(local_expiry.replace("Z", "+00:00")))
    for record_id in record_ids:
        row = records[record_id]
        for field in ("access_valid_until", "dataset_access_valid_until"):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise PermissionError(f"selected record {record_id} has no current {field}")
            expiry_candidates.append(datetime.fromisoformat(value.replace("Z", "+00:00")))
        purpose_expiry = row.get("purpose_valid_until", {}).get(purpose)
        if purpose_expiry:
            expiry_candidates.append(datetime.fromisoformat(purpose_expiry.replace("Z", "+00:00")))
    valid_until = min(value.astimezone(UTC) for value in expiry_candidates)
    if valid_until <= now:
        raise PermissionError("a source or local authorization expires before the RAG5 plan can be registered")

    exclusions = []
    selected_set = set(record_ids)
    audit_reasons = {
        row["record_id"]: row["reason"]
        for row in binding.get("selection_audit", [])
        if row.get("state") == "excluded"
    }
    for candidate_id in binding["retrieved_candidate_ids"]:
        if candidate_id not in selected_set:
            exclusions.append({
                "candidate_id": candidate_id,
                "reason": audit_reasons.get(candidate_id, "excluded_by_retrieval_rank_selection_cap"),
            })

    query = "state-conditioned training demand sha256:" + training_need_plan["plan_sha256"]
    created_at = now.isoformat(timespec="seconds")
    token_budget = snapshot["plan"]["max_tokens"]
    bundle_dependencies = {
        **base_dependencies,
        "object:" + plan_object_id: _digest(training_need_plan),
        "object:" + report_object_id: _digest(retrieval_report),
        "object:" + snapshot_object_id: _digest(snapshot_payload),
        "object:" + binding_object_id: _digest(binding),
    }
    bundle = make_evidence_bundle(
        query=query, purpose=purpose, split="train", dependencies=bundle_dependencies,
        evidence=citations, selected_record_ids=record_ids, exclusions=exclusions,
        token_budget=token_budget, observed_store_generation=binding["store_generation"],
        created_at_utc=created_at,
    )
    route = snapshot["route"]
    effective_batch_id = batch_id or ("rag7-state:" + hashlib.sha256(
        (training_need_plan["plan_sha256"] + snapshot["snapshot_id"]).encode("utf-8")
    ).hexdigest()[:24])
    training_plan = make_training_plan(
        bundle=bundle, route=route, snapshot_id=snapshot["snapshot_id"], record_ids=record_ids,
        tokenizer_sha256=snapshot["tokenizer_sha256"],
        preprocessing_sha256=snapshot["preprocessing_sha256"],
        seed=snapshot["plan"]["seed"], max_tokens=token_budget,
        batches=[{"batch_id": effective_batch_id, "record_ids": record_ids}],
        valid_until_utc=valid_until.isoformat(timespec="seconds"),
        policy_sha256=_policy_version().rsplit(":", 1)[-1],
    )

    connection = store.connection
    try:
        connection.execute("BEGIN IMMEDIATE")
        store.rag5.put_object(
            plan_object_id, "rag7_training_need_plan", training_need_plan, plan_object_dependencies,
        )
        store.rag5.put_object(
            report_object_id, "rag7_candidate_retrieval_report", retrieval_report, report_object_dependencies,
        )
        store.rag5.put_object(
            snapshot_object_id, "rag7_training_snapshot_binding", snapshot_payload, snapshot_object_dependencies,
        )
        store.rag5.put_object(
            binding_object_id, "rag7_demand_snapshot_binding", binding, binding_object_dependencies,
        )
        store.rag5.register_delivery(bundle, training_plan)
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    return {
        "schema_version": "newera-rag7-rag5-training-plan-registration-v1",
        "training_need_plan_sha256": training_need_plan["plan_sha256"],
        "retrieval_report_sha256": report_digest,
        "snapshot_id": snapshot["snapshot_id"],
        "evidence_bundle_id": bundle["bundle_id"],
        "training_plan_id": training_plan["plan_id"],
        "batch_id": effective_batch_id,
        "selected_record_ids": record_ids,
        "valid_until_utc": training_plan["valid_until_utc"],
        "batch_reserved": False,
        "optimizer_updates": 0,
        "final_test_opened": False,
        "execution": "immutable_rag5_plan_registered_only",
    }
