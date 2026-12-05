"""Read-only valid-time comparison for capability lineage views."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ...events import RAG7Event, RAG7EventLedger, temporal_status
from .capability_lineage import compile_capability_lineage_view


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _evidence_map(view: dict[str, Any], evidence_class: str) -> dict[str, dict[str, Any]]:
    rows = view["evidence_classes"][evidence_class]
    return {row["record_id"]: row for row in rows if isinstance(row.get("record_id"), str)}


def _evidence_delta(
    baseline: dict[str, Any], comparison: dict[str, Any], evidence_class: str,
) -> dict[str, list[Any]]:
    before = _evidence_map(baseline, evidence_class)
    after = _evidence_map(comparison, evidence_class)
    shared = before.keys() & after.keys()
    return {
        "added_record_ids": sorted(after.keys() - before.keys()),
        "removed_record_ids": sorted(before.keys() - after.keys()),
        "changed_record_ids": sorted(
            record_id for record_id in shared if before[record_id] != after[record_id]
        ),
    }


def compare_capability_lineage_at_valid_times(
    ledger: RAG7EventLedger,
    training_need_plan: dict[str, Any],
    capability_request: dict[str, Any],
    *,
    capability_id: str,
    metric_id: str,
    knowledge_time_utc: str,
    baseline_valid_time_utc: str,
    comparison_valid_time_utc: str,
    retrieval_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare the same capability lineage at two valid-time cutoffs.

    This replays recorded bitemporal evidence. It does not inject hypothetical
    events, change authorization, or estimate a training intervention effect.
    """
    if baseline_valid_time_utc == comparison_valid_time_utc:
        raise ValueError("valid-time replay requires distinct comparison cutoffs")
    shared = {
        "capability_id": capability_id,
        "metric_id": metric_id,
        "knowledge_time_utc": knowledge_time_utc,
        "retrieval_report": retrieval_report,
    }
    baseline = compile_capability_lineage_view(
        ledger,
        training_need_plan,
        capability_request,
        **shared,
        valid_time_utc=baseline_valid_time_utc,
    )
    comparison = compile_capability_lineage_view(
        ledger,
        training_need_plan,
        capability_request,
        **shared,
        valid_time_utc=comparison_valid_time_utc,
    )

    evidence_deltas = {
        evidence_class: _evidence_delta(baseline, comparison, evidence_class)
        for evidence_class in ("recorded_fact", "retrieval_candidate", "estimated_effect", "unknown")
    }
    before_closures = {
        _digest(item): item for item in baseline["lineage_completeness"]["unresolved_closure"]
    }
    after_closures = {
        _digest(item): item for item in comparison["lineage_completeness"]["unresolved_closure"]
    }
    body = {
        "schema_version": 1,
        "view": "capability_lineage_valid_time_replay",
        "execution": "read_only_bitemporal_comparison",
        "knowledge_time_utc": knowledge_time_utc,
        "baseline_valid_time_utc": baseline_valid_time_utc,
        "comparison_valid_time_utc": comparison_valid_time_utc,
        "capability": baseline["capability"],
        "training_need_plan_sha256": baseline["training_need_plan_sha256"],
        "capability_request_sha256": baseline["capability_request_sha256"],
        "baseline_view_sha256": baseline["view_sha256"],
        "comparison_view_sha256": comparison["view_sha256"],
        "evidence_deltas": evidence_deltas,
        "unresolved_closure_delta": {
            "added": [after_closures[key] for key in sorted(after_closures.keys() - before_closures.keys())],
            "removed": [before_closures[key] for key in sorted(before_closures.keys() - after_closures.keys())],
        },
        "baseline_view": baseline,
        "comparison_view": comparison,
        "authorization_state": "authoritative_live_recheck_required",
        "causal_effect": "not_established_by_valid_time_replay",
        "hypothetical_event_injection": False,
        "model_mutation_allowed": False,
    }
    return {**body, "replay_sha256": _digest(body)}


def _rebuild_hypothetical_event(value: dict[str, Any]) -> RAG7Event:
    fields = {
        "event_id", "event_type", "subject_id", "trace_id", "actor", "recorded_at_utc",
        "valid_from_utc", "valid_until_utc", "payload", "payload_sha256",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("hypothetical event must use the exact serialized RAG7 event schema")
    event = RAG7Event(
        event_type=value["event_type"],
        subject_id=value["subject_id"],
        trace_id=value["trace_id"],
        actor=value["actor"],
        recorded_at_utc=value["recorded_at_utc"],
        valid_from_utc=value["valid_from_utc"],
        valid_until_utc=value["valid_until_utc"],
        payload=value["payload"],
    )
    if event.to_dict() != value:
        raise PermissionError("hypothetical event identity or payload digest does not recompute")
    if event.event_type not in {
        "source_revision_observed", "quality_measurement_observed", "grant_revoked",
        "grant_expired", "derived_artifact_invalidated",
    }:
        raise ValueError("hypothetical replay accepts only source, quality, grant, or derived-state changes")
    record_ids = event.payload.get("record_ids")
    if (not isinstance(record_ids, list) or not record_ids
            or any(not isinstance(item, str) or not item for item in record_ids)
            or record_ids != sorted(set(record_ids))):
        raise ValueError("hypothetical event requires sorted, unique record_ids in its scope")
    return event


def _visible_scope(visible_events: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    known_ids: set[str] = set()
    record_ids: set[str] = set()
    for row in visible_events:
        known_ids.update((row["event_id"], row["subject_id"], row["trace_id"]))
        payload = row["payload"]
        for field in ("record_ids", "referenced_ids", "affected_object_ids"):
            values = payload.get(field, [])
            if isinstance(values, list):
                known_ids.update(value for value in values if isinstance(value, str))
                if field != "affected_object_ids":
                    record_ids.update(value for value in values if isinstance(value, str))
        bindings = payload.get("source_revision_bindings", [])
        if isinstance(bindings, list):
            for binding in bindings:
                if isinstance(binding, dict):
                    record_id = binding.get("record_id")
                    revision_id = binding.get("source_revision_id")
                    if isinstance(record_id, str):
                        record_ids.add(record_id)
                        known_ids.add(record_id)
                    if isinstance(revision_id, str):
                        known_ids.add(revision_id)
    return known_ids, record_ids


def simulate_hypothetical_capability_event(
    ledger: RAG7EventLedger,
    training_need_plan: dict[str, Any],
    capability_request: dict[str, Any],
    *,
    capability_id: str,
    metric_id: str,
    knowledge_time_utc: str,
    valid_time_utc: str,
    hypothetical_event: dict[str, Any],
    retrieval_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a typed change against one capability view without appending it.

    Scope membership is a caller-declared scenario, not proof that the proposed
    event or record mapping is authentic. The output is an impact proposal only.
    """
    event = _rebuild_hypothetical_event(hypothetical_event)
    event_record_ids = event.payload["record_ids"]
    base = compile_capability_lineage_view(
        ledger,
        training_need_plan,
        capability_request,
        capability_id=capability_id,
        metric_id=metric_id,
        knowledge_time_utc=knowledge_time_utc,
        valid_time_utc=valid_time_utc,
        retrieval_report=retrieval_report,
    )
    visible_events = ledger.events_as_of(
        knowledge_time_utc=knowledge_time_utc,
        valid_time_utc=valid_time_utc,
    )
    known_ids, known_records = _visible_scope(visible_events)
    if event.subject_id not in known_ids:
        raise PermissionError("hypothetical event subject is not present in the visible evidence scope")
    if not set(event_record_ids) <= known_records:
        raise PermissionError("hypothetical event scope contains records absent from visible evidence")
    if any(row["event_id"] == event.event_id for row in visible_events):
        raise ValueError("an event already present in the ledger cannot be relabeled hypothetical")

    lineage_record_ids = {
        row["record_id"]
        for evidence_class in ("recorded_fact", "retrieval_candidate", "unknown")
        for row in base["evidence_classes"][evidence_class]
        if isinstance(row.get("record_id"), str)
    }
    affected_ids = sorted(lineage_record_ids & set(event_record_ids))
    event_status = temporal_status(
        event, knowledge_time_utc=knowledge_time_utc, valid_time_utc=valid_time_utc,
    )
    effective = event_status in {"valid", "valid_time_unspecified"}
    consumed_by_id = {
        row["record_id"]: row for row in base["evidence_classes"]["recorded_fact"]
    }
    ancestry_by_event = {
        row["event_id"]: row["checkpoint_sha256"]
        for row in base["checkpoint_ancestry"]
    }
    exposure: list[dict[str, Any]] = []
    for record_id in affected_ids:
        receipt_fact = consumed_by_id.get(record_id)
        checkpoint_ids = sorted({
            ancestry_by_event[event_id]
            for event_id in (receipt_fact or {}).get("event_ids", [])
            if event_id in ancestry_by_event
        })
        exposure.append({
            "record_id": record_id,
            "receipt_backed_consumption": receipt_fact is not None,
            "receipt_scoped_checkpoint_exposure": checkpoint_ids,
            "record_level_causal_effect": "unknown",
        })
    body = {
        "schema_version": 1,
        "view": "capability_lineage_hypothetical_event_replay",
        "execution": "read_only_virtual_event_overlay",
        "base_view_sha256": base["view_sha256"],
        "capability": base["capability"],
        "knowledge_time_utc": knowledge_time_utc,
        "valid_time_utc": valid_time_utc,
        "hypothetical_event": {
            "event_id": event.event_id,
            "event_type": event.event_type,
            "subject_id": event.subject_id,
            "payload_sha256": event.payload_sha256,
            "recorded_at_utc": event.recorded_at_utc,
            "temporal_status": event_status,
            "effective_in_requested_view": effective,
        },
        "scope_binding": {
            "record_ids": sorted(event_record_ids),
            "lineage_overlap_record_ids": affected_ids,
            "scope_provenance": "caller_declared_and_visible_id_checked; not independently authenticated",
        },
        "potential_impact": {
            "records_requiring_authoritative_revalidation": affected_ids if effective else [],
            "receipt_exposure": exposure if effective else [],
            "unresolved_out_of_lineage_record_ids": sorted(set(event_record_ids) - lineage_record_ids),
            "remedy": "proposal_only; live policy and RAG5 receipt/checkpoint review required",
            "causal_effect": "not_established",
        },
        "authorization_state": "not_changed; authoritative live check required",
        "authoritative_event_ledger_modified": False,
        "model_mutation_allowed": False,
        "final_or_test_accessed": False,
    }
    return {**body, "replay_sha256": _digest(body)}
