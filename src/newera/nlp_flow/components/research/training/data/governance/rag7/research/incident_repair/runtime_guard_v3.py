"""Compile governance-event responses over RAG5 checkpoint object identities.

Checkpoint byte digests prove file content; RAG5 object IDs identify a
particular training derivation. This module keeps those identities separate so
byte-identical checkpoints from different plans do not collapse their lineage.
It only emits a proposal and never authorizes, retrieves, mutates, or trains.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RECEIPT_TRANSITIONS = {
    None: {"reserved"},
    "reserved": {"read", "released"},
    "read": {"update_started", "released"},
    "update_started": {"update_committed", "uncertain"},
    "update_committed": {"checkpoint_saved", "uncertain"},
    "checkpoint_saved": {"recovered"},
    "uncertain": {"recovered", "released"},
    "released": set(),
    "recovered": set(),
}
_EVENT_EFFECTS = {"prospective_stop", "quarantine_exposed_checkpoints", "require_model_disgorgement"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def checkpoint_object_id(plan_id: str, batch_id: str, checkpoint_sha256: str) -> str:
    """Return the identity formula used by the RAG5 checkpoint object catalog."""
    return "urn:newera:rag5:checkpoint:" + _digest({
        "plan_id": plan_id,
        "batch_id": batch_id,
        "checkpoint_sha256": checkpoint_sha256,
    })


def make_runtime_event(
    *, event_id: str, committed_generation: int, event_sequence: int,
    affected_record_ids: Sequence[str], policy_effect: str,
) -> dict[str, Any]:
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("runtime event requires a stable ID")
    if (not isinstance(committed_generation, int) or isinstance(committed_generation, bool)
            or committed_generation < 0):
        raise ValueError("runtime event generation must be a nonnegative integer")
    if not isinstance(event_sequence, int) or isinstance(event_sequence, bool) or event_sequence < 1:
        raise ValueError("runtime event sequence must be positive")
    if (not isinstance(affected_record_ids, Sequence) or isinstance(affected_record_ids, (str, bytes))
            or not affected_record_ids or any(not isinstance(item, str) or not item for item in affected_record_ids)
            or len(affected_record_ids) != len(set(affected_record_ids))):
        raise ValueError("runtime event affected records must be unique nonempty IDs")
    if policy_effect not in _EVENT_EFFECTS:
        raise ValueError("runtime event policy effect is unsupported")
    body = {
        "schema_version": "newera-rag7-runtime-governance-event-v3",
        "event_id": event_id,
        "committed_generation": committed_generation,
        "event_sequence": event_sequence,
        "affected_record_ids": sorted(affected_record_ids),
        "policy_effect": policy_effect,
    }
    return {**body, "event_sha256": _digest(body)}


def _verify_event(event: Mapping[str, Any]) -> bool:
    fields = {
        "schema_version", "event_id", "committed_generation", "event_sequence",
        "affected_record_ids", "policy_effect", "event_sha256",
    }
    if not isinstance(event, Mapping) or set(event) != fields:
        return False
    if event.get("schema_version") != "newera-rag7-runtime-governance-event-v3":
        return False
    if (not isinstance(event.get("event_id"), str) or not event["event_id"]
            or not isinstance(event.get("committed_generation"), int)
            or isinstance(event.get("committed_generation"), bool) or event["committed_generation"] < 0
            or not isinstance(event.get("event_sequence"), int)
            or isinstance(event.get("event_sequence"), bool) or event["event_sequence"] < 1
            or event.get("policy_effect") not in _EVENT_EFFECTS
            or not isinstance(event.get("affected_record_ids"), list)
            or not event["affected_record_ids"]
            or any(not isinstance(item, str) or not item for item in event["affected_record_ids"])
            or len(event["affected_record_ids"]) != len(set(event["affected_record_ids"]))
            or not isinstance(event.get("event_sha256"), str)
            or _SHA256.fullmatch(event["event_sha256"]) is None):
        return False
    try:
        return _digest({key: value for key, value in event.items() if key != "event_sha256"}) == event["event_sha256"]
    except (TypeError, ValueError):
        return False


def _event_order_status(event: Mapping[str, Any], history: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    if not isinstance(history, Sequence) or isinstance(history, (str, bytes)):
        return "blocked", "event_history_not_a_sequence"
    by_id: dict[str, Mapping[str, Any]] = {}
    by_sequence: dict[int, Mapping[str, Any]] = {}
    for prior in history:
        if not isinstance(prior, Mapping) or not _verify_event(prior):
            return "blocked", "event_history_contains_invalid_event"
        prior_id = prior["event_id"]
        prior_sequence = prior["event_sequence"]
        if prior_id in by_id or prior_sequence in by_sequence:
            return "blocked", "event_history_contains_duplicate_identity_or_sequence"
        by_id[prior_id] = prior
        by_sequence[prior_sequence] = prior
    existing_id = by_id.get(event["event_id"])
    if existing_id is not None:
        if existing_id["event_sha256"] == event["event_sha256"]:
            return "duplicate", "event_already_processed_idempotently"
        return "blocked", "event_id_reused_with_different_payload"
    existing_sequence = by_sequence.get(event["event_sequence"])
    if existing_sequence is not None:
        return "blocked", "event_sequence_reused_by_another_event"
    if by_sequence and event["event_sequence"] <= max(by_sequence):
        return "blocked", "out_of_order_event_requires_reconciliation"
    return "ready", "ok"


def _validate_receipt_trace(receipts: Sequence[Mapping[str, Any]]) -> tuple[bool, str, list[dict[str, Any]]]:
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        return False, "receipt_trace_not_a_sequence", []
    normalized: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    seen_sequences: set[int] = set()
    for item in receipts:
        if not isinstance(item, Mapping):
            return False, "receipt_trace_contains_non_object", []
        plan_id, batch_id, state, sequence = (
            item.get("plan_id"), item.get("batch_id"), item.get("state"), item.get("event_sequence"),
        )
        record_ids = item.get("record_ids")
        if (not isinstance(plan_id, str) or not plan_id or not isinstance(batch_id, str) or not batch_id
                or state not in _RECEIPT_TRANSITIONS or not isinstance(sequence, int)
                or isinstance(sequence, bool) or sequence < 1 or sequence in seen_sequences
                or not isinstance(record_ids, list) or not record_ids
                or any(not isinstance(record_id, str) or not record_id for record_id in record_ids)
                or len(record_ids) != len(set(record_ids))):
            return False, "receipt_trace_fields_invalid", []
        seen_sequences.add(sequence)
        checkpoint_sha = item.get("checkpoint_sha256")
        checkpoint_id = item.get("checkpoint_object_id")
        if state == "checkpoint_saved":
            if (not isinstance(checkpoint_sha, str) or _SHA256.fullmatch(checkpoint_sha) is None
                    or checkpoint_id != checkpoint_object_id(plan_id, batch_id, checkpoint_sha)):
                return False, "checkpoint_receipt_object_identity_invalid", []
        normalized_item = {
            "plan_id": plan_id,
            "batch_id": batch_id,
            "state": state,
            "event_sequence": sequence,
            "record_ids": sorted(record_ids),
            "step": item.get("step"),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_object_id": checkpoint_id,
            "parent_checkpoint_sha256": item.get("parent_checkpoint_sha256"),
        }
        grouped.setdefault((plan_id, batch_id), []).append(normalized_item)
        normalized.append(normalized_item)
    for transitions in grouped.values():
        transitions.sort(key=lambda row: row["event_sequence"])
        prior_state = None
        for row in transitions:
            if row["state"] not in _RECEIPT_TRANSITIONS[prior_state]:
                return False, "receipt_state_transition_invalid", []
            prior_state = row["state"]
    normalized.sort(key=lambda row: row["event_sequence"])
    return True, "ok", normalized


def _validate_checkpoint_catalog(
    trace: Sequence[Mapping[str, Any]], checkpoint_catalog: Sequence[Mapping[str, Any]],
) -> tuple[bool, str, dict[str, dict[str, Any]]]:
    if not isinstance(checkpoint_catalog, Sequence) or isinstance(checkpoint_catalog, (str, bytes)):
        return False, "checkpoint_catalog_not_a_sequence", {}
    checkpoints: dict[str, dict[str, Any]] = {}
    for row in checkpoint_catalog:
        if not isinstance(row, Mapping):
            return False, "checkpoint_catalog_contains_non_object", {}
        object_id, plan_id, batch_id = row.get("object_id"), row.get("plan_id"), row.get("batch_id")
        digest, step, parent_digest = row.get("checkpoint_sha256"), row.get("step"), row.get("parent_checkpoint_sha256")
        parent_id, status = row.get("parent_checkpoint_object_id"), row.get("status")
        event_sequence, record_ids = row.get("event_sequence"), row.get("record_ids")
        if (not isinstance(object_id, str) or not isinstance(plan_id, str) or not plan_id
                or not isinstance(batch_id, str) or not batch_id
                or not isinstance(digest, str) or _SHA256.fullmatch(digest) is None
                or object_id != checkpoint_object_id(plan_id, batch_id, digest)
                or object_id in checkpoints
                or not isinstance(step, int) or isinstance(step, bool) or step < 1
                or (parent_digest is not None and (not isinstance(parent_digest, str)
                                                    or _SHA256.fullmatch(parent_digest) is None))
                or (parent_id is not None and not isinstance(parent_id, str))
                or status not in {"current", "stale", "quarantined"}
                or not isinstance(event_sequence, int) or isinstance(event_sequence, bool) or event_sequence < 1
                or not isinstance(record_ids, list) or not record_ids
                or any(not isinstance(item, str) or not item for item in record_ids)
                or len(record_ids) != len(set(record_ids))):
            return False, "checkpoint_catalog_row_invalid", {}
        checkpoints[object_id] = {
            "object_id": object_id,
            "plan_id": plan_id,
            "batch_id": batch_id,
            "checkpoint_sha256": digest,
            "step": step,
            "parent_checkpoint_sha256": parent_digest,
            "parent_checkpoint_object_id": parent_id,
            "status": status,
            "event_sequence": event_sequence,
            "record_ids": sorted(record_ids),
        }
    saved_receipts: dict[str, Mapping[str, Any]] = {}
    for receipt in trace:
        if receipt["state"] == "checkpoint_saved":
            object_id = receipt["checkpoint_object_id"]
            if object_id in saved_receipts:
                return False, "checkpoint_receipt_object_duplicated", {}
            saved_receipts[object_id] = receipt
    if set(saved_receipts) != set(checkpoints):
        return False, "checkpoint_catalog_receipt_set_mismatch", {}
    for object_id, checkpoint in checkpoints.items():
        receipt = saved_receipts[object_id]
        if (receipt["event_sequence"] != checkpoint["event_sequence"]
                or receipt["record_ids"] != checkpoint["record_ids"]
                or receipt["step"] != checkpoint["step"]
                or receipt["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
                or receipt["parent_checkpoint_sha256"] != checkpoint["parent_checkpoint_sha256"]):
            return False, "checkpoint_catalog_receipt_binding_mismatch", {}
        parent_id, parent_digest = checkpoint["parent_checkpoint_object_id"], checkpoint["parent_checkpoint_sha256"]
        if parent_digest is None:
            if parent_id is not None:
                return False, "root_checkpoint_has_parent_identity", {}
        else:
            parent = checkpoints.get(parent_id)
            if (parent is None or parent["checkpoint_sha256"] != parent_digest
                    or parent["step"] + 1 != checkpoint["step"]
                    or parent["event_sequence"] >= checkpoint["event_sequence"]):
                return False, "checkpoint_parent_identity_unresolved", {}
    return True, "ok", checkpoints


def compile_runtime_event_response(
    *, event: Mapping[str, Any], receipts: Sequence[Mapping[str, Any]],
    checkpoint_catalog: Sequence[Mapping[str, Any]], current_generation: int,
    synthetic_replacement_pool: Sequence[str] = (), event_history: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Return a proposal from one consistent RAG5 snapshot; never execute it."""
    if not _verify_event(event):
        raise PermissionError("runtime governance event failed schema or digest validation")
    if (not isinstance(current_generation, int) or isinstance(current_generation, bool)
            or current_generation < event["committed_generation"]):
        raise PermissionError("runtime snapshot predates the committed governance event")
    order_status, order_reason = _event_order_status(event, event_history)
    if order_status == "duplicate":
        return _response(event, status="idempotent", action="duplicate_event_noop", reason=order_reason,
                         exposed=[], affected=[], clean=None)
    if order_status == "blocked":
        return _response(event, status="blocked", action="reconcile_event_order", reason=order_reason,
                         exposed=[], affected=[], clean=None)
    trace_ok, trace_reason, trace = _validate_receipt_trace(receipts)
    if not trace_ok:
        return _response(event, status="blocked", action="reconcile_receipt_trace", reason=trace_reason,
                         exposed=[], affected=[], clean=None)
    catalog_ok, catalog_reason, checkpoints = _validate_checkpoint_catalog(trace, checkpoint_catalog)
    if not catalog_ok:
        return _response(event, status="blocked", action="reconcile_checkpoint_chain", reason=catalog_reason,
                         exposed=[], affected=[], clean=None)
    if any(row["event_sequence"] == event["event_sequence"] for row in trace):
        return _response(event, status="blocked", action="reconcile_event_order",
                         reason="policy_event_sequence_collides_with_training_receipt",
                         exposed=[], affected=[], clean=None)
    if (not isinstance(synthetic_replacement_pool, Sequence)
            or isinstance(synthetic_replacement_pool, (str, bytes))
            or any(not isinstance(item, str) or not item for item in synthetic_replacement_pool)):
        raise ValueError("synthetic replacement pool must contain nonempty record IDs")

    affected_records = set(event["affected_record_ids"])
    checkpoint_saved = [row for row in trace if row["state"] == "checkpoint_saved"]
    post_event_commits = [
        row for row in checkpoint_saved
        if row["event_sequence"] > event["event_sequence"] and affected_records.intersection(row["record_ids"])
    ]
    if post_event_commits:
        return _response(event, status="invariant_violation", action="halt_and_quarantine_run",
                         reason="affected_optimizer_commit_linearized_after_policy_event",
                         exposed=post_event_commits, affected=[], clean=None)

    latest_states: dict[tuple[str, str], str] = {}
    for row in trace:
        latest_states[(row["plan_id"], row["batch_id"])] = row["state"]
    if any(state in {"uncertain", "update_started", "update_committed"} for state in latest_states.values()):
        return _response(event, status="blocked", action="reconcile_uncertain_rag5_update",
                         reason="latest_receipt_is_not_a_durable_checkpoint_or_release",
                         exposed=[], affected=[], clean=None)

    exposed = [
        row for row in checkpoint_saved
        if row["event_sequence"] < event["event_sequence"] and affected_records.intersection(row["record_ids"])
    ]
    directly_affected = {row["checkpoint_object_id"] for row in exposed}
    affected_objects = set(directly_affected)
    changed = True
    while changed:
        changed = False
        for object_id, checkpoint in checkpoints.items():
            if (checkpoint["parent_checkpoint_object_id"] in affected_objects
                    and object_id not in affected_objects):
                affected_objects.add(object_id)
                changed = True
    current_affected = [object_id for object_id in affected_objects if checkpoints[object_id]["status"] == "current"]
    if current_affected:
        return _response(
            event, status="invariant_violation", action="quarantine_affected_checkpoint_descendants",
            reason="affected_checkpoint_derivation_remains_current", exposed=exposed,
            affected=[checkpoints[item] for item in sorted(affected_objects)], clean=None,
        )

    replacement_pool = sorted(set(synthetic_replacement_pool))
    if set(replacement_pool).intersection(affected_records):
        raise ValueError("replacement fixture overlaps the affected record set")
    clean = [row for object_id, row in checkpoints.items()
             if object_id not in affected_objects and row["status"] == "current"]
    clean.sort(key=lambda row: (row["step"], row["event_sequence"], row["object_id"]))
    clean_checkpoint = clean[-1] if clean else None
    has_replacement = bool(replacement_pool)
    effect = event["policy_effect"]
    if effect == "require_model_disgorgement" and exposed:
        status, action, reason = "blocked", "require_approved_model_disgorgement", \
            "lineage_exposure_does_not_prove_unlearning"
    elif effect == "quarantine_exposed_checkpoints" and exposed:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        if not clean_checkpoint or not has_replacement:
            action = "request_evidence_or_clean_checkpoint"
        elif clean_checkpoint["event_sequence"] > event["event_sequence"]:
            action = "resume_from_clean_post_event_checkpoint"
        else:
            action = "replay_from_last_clean_ancestor"
        reason = "receipt_backed_exposure_requires_policy_scoped_quarantine"
    elif exposed:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        action = "stop_future_use_and_rebind_current_pool" if status == "proposal_ready" \
            else "request_evidence_or_clean_checkpoint"
        reason = "past_receipt_exposure_is_not_automatically_causal_or_retroactively_invalid"
    else:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        if not clean_checkpoint or not has_replacement:
            action = "request_evidence_or_clean_checkpoint"
        elif clean_checkpoint["event_sequence"] > event["event_sequence"]:
            action = "resume_from_clean_post_event_checkpoint"
        else:
            action = "rebind_current_pool_before_next_update"
        reason = "no_committed_optimizer_exposure_to_affected_records"
    return _response(event, status=status, action=action, reason=reason, exposed=exposed,
                     affected=[checkpoints[item] for item in sorted(affected_objects)], clean=clean_checkpoint,
                     replacement_record_id_sha256=[hashlib.sha256(item.encode()).hexdigest()
                                                   for item in replacement_pool])


def _response(
    event: Mapping[str, Any], *, status: str, action: str, reason: str,
    exposed: Sequence[Mapping[str, Any]], affected: Sequence[Mapping[str, Any]],
    clean: Mapping[str, Any] | None,
    replacement_record_id_sha256: Sequence[str] = (),
) -> dict[str, Any]:
    body = {
        "schema_version": "newera-rag7-runtime-event-response-v3",
        "status": status,
        "action": action,
        "reason": reason,
        "event_sha256": event["event_sha256"],
        "event_sequence": event["event_sequence"],
        "exposed_batch_ids": sorted({row["batch_id"] for row in exposed}),
        "exposed_record_id_sha256": sorted({
            hashlib.sha256(record_id.encode()).hexdigest() for row in exposed for record_id in row["record_ids"]
        }),
        "affected_checkpoint_object_ids": sorted(row["object_id"] for row in affected),
        "affected_checkpoint_sha256": sorted({row["checkpoint_sha256"] for row in affected}),
        "clean_ancestor_checkpoint_object_id": None if clean is None else clean["object_id"],
        "clean_ancestor_checkpoint_sha256": None if clean is None else clean["checkpoint_sha256"],
        "replacement_record_id_sha256": list(replacement_record_id_sha256),
        "authorization_verified": False,
        "retrieval_performed": False,
        "ledger_mutated": False,
        "training_performed": False,
        "model_mutation_allowed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}


__all__ = ["checkpoint_object_id", "compile_runtime_event_response", "make_runtime_event"]
