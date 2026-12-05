"""Compile fail-closed responses to governance events during active training.

The compiler consumes receipt and checkpoint facts supplied by an adapter. It
does not authorize a replacement pool, mutate the RAG5 ledger, or execute a
recovery action. Production use must obtain these facts from one consistent
RAG5 snapshot and recheck authorization at the optimizer fence.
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
_EVENT_EFFECTS = {
    "prospective_stop",
    "quarantine_exposed_checkpoints",
    "require_model_disgorgement",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def make_runtime_event(
    *,
    event_id: str,
    committed_generation: int,
    event_sequence: int,
    affected_record_ids: Sequence[str],
    policy_effect: str,
) -> dict[str, Any]:
    """Build an integrity-bound event envelope for internal adapters/fixtures."""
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
        "schema_version": "newera-rag7-runtime-governance-event-v1",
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
    if event.get("schema_version") != "newera-rag7-runtime-governance-event-v1":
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
            or len(event["affected_record_ids"]) != len(set(event["affected_record_ids"]))):
        return False
    if not isinstance(event.get("event_sha256"), str) or _SHA256.fullmatch(event["event_sha256"]) is None:
        return False
    body = {key: value for key, value in event.items() if key != "event_sha256"}
    try:
        return _digest(body) == event["event_sha256"]
    except (TypeError, ValueError):
        return False


def _validate_receipt_trace(receipts: Sequence[Mapping[str, Any]]) -> tuple[bool, str, list[dict[str, Any]]]:
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        return False, "receipt_trace_not_a_sequence", []
    normalized: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    seen_global_sequences: set[int] = set()
    for item in receipts:
        if not isinstance(item, Mapping):
            return False, "receipt_trace_contains_non_object", []
        batch_id, plan_id, state = item.get("batch_id"), item.get("plan_id"), item.get("state")
        sequence = item.get("event_sequence")
        record_ids = item.get("record_ids")
        if (not isinstance(batch_id, str) or not batch_id or not isinstance(plan_id, str) or not plan_id
                or state not in _RECEIPT_TRANSITIONS or not isinstance(sequence, int)
                or isinstance(sequence, bool) or sequence < 1 or sequence in seen_global_sequences
                or not isinstance(record_ids, list) or not record_ids
                or any(not isinstance(record_id, str) or not record_id for record_id in record_ids)
                or len(record_ids) != len(set(record_ids))):
            return False, "receipt_trace_fields_invalid", []
        seen_global_sequences.add(sequence)
        grouped.setdefault((plan_id, batch_id), []).append(item)
        normalized.append({
            "plan_id": plan_id,
            "batch_id": batch_id,
            "state": state,
            "event_sequence": sequence,
            "record_ids": sorted(record_ids),
            "step": item.get("step"),
            "checkpoint_sha256": item.get("checkpoint_sha256"),
            "parent_checkpoint_sha256": item.get("parent_checkpoint_sha256"),
        })
    for transitions in grouped.values():
        transitions.sort(key=lambda item: item["event_sequence"])
        previous = None
        for item in transitions:
            if item["state"] not in _RECEIPT_TRANSITIONS[previous]:
                return False, "receipt_state_transition_invalid", []
            previous = item["state"]
    normalized.sort(key=lambda item: item["event_sequence"])
    return True, "ok", normalized


def compile_runtime_event_response(
    *,
    event: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
    checkpoint_catalog: Sequence[Mapping[str, Any]],
    current_generation: int,
    synthetic_replacement_pool: Sequence[str] = (),
) -> dict[str, Any]:
    """Compile a proposal-only response to an already committed policy event.

    ``event_sequence`` and each receipt's ``event_sequence`` must come from the
    same ordered event ledger. Replacement record IDs are treated as synthetic
    planning inputs only; they do not grant authority or permit retrieval.
    """
    if not _verify_event(event):
        raise PermissionError("runtime governance event failed schema or digest validation")
    if (not isinstance(current_generation, int) or isinstance(current_generation, bool)
            or current_generation < event["committed_generation"]):
        raise PermissionError("runtime snapshot predates the committed governance event")
    trace_ok, trace_reason, trace = _validate_receipt_trace(receipts)
    if not trace_ok:
        return _response(
            event, status="blocked", action="reconcile_receipt_trace",
            reason=trace_reason, exposed=[], affected_checkpoints=[], clean_checkpoint=None,
        )
    if not isinstance(checkpoint_catalog, Sequence) or isinstance(checkpoint_catalog, (str, bytes)):
        raise ValueError("checkpoint catalog must be a sequence")
    if (not isinstance(synthetic_replacement_pool, Sequence)
            or isinstance(synthetic_replacement_pool, (str, bytes))
            or any(not isinstance(item, str) or not item for item in synthetic_replacement_pool)):
        raise ValueError("synthetic replacement pool must contain nonempty record IDs")
    checkpoints: dict[str, dict[str, Any]] = {}
    for checkpoint in checkpoint_catalog:
        if not isinstance(checkpoint, Mapping):
            raise ValueError("checkpoint catalog contains a non-object")
        digest = checkpoint.get("checkpoint_sha256")
        step = checkpoint.get("step")
        parent = checkpoint.get("parent_checkpoint_sha256")
        status = checkpoint.get("status")
        if (not isinstance(digest, str) or _SHA256.fullmatch(digest) is None
                or not isinstance(step, int) or isinstance(step, bool) or step < 1
                or (parent is not None and (not isinstance(parent, str) or _SHA256.fullmatch(parent) is None))
                or status not in {"current", "stale", "quarantined"}
                or digest in checkpoints):
            raise ValueError("checkpoint catalog row is malformed or duplicated")
        checkpoints[digest] = {
            "checkpoint_sha256": digest,
            "step": step,
            "parent_checkpoint_sha256": parent,
            "status": status,
            "record_ids": sorted(checkpoint.get("record_ids", [])),
            "event_sequence": checkpoint.get("event_sequence"),
        }
    for checkpoint in checkpoints.values():
        parent = checkpoint["parent_checkpoint_sha256"]
        if parent is not None:
            if parent not in checkpoints or checkpoints[parent]["step"] + 1 != checkpoint["step"]:
                return _response(
                    event, status="blocked", action="reconcile_checkpoint_chain",
                    reason="checkpoint_parent_missing_or_step_gap", exposed=[],
                    affected_checkpoints=[], clean_checkpoint=None,
                )

    affected = set(event["affected_record_ids"])
    committed = [row for row in trace if row["state"] == "checkpoint_saved"]
    committed_after_event = [
        row for row in committed
        if row["event_sequence"] > event["event_sequence"] and affected.intersection(row["record_ids"])
    ]
    if committed_after_event:
        return _response(
            event, status="invariant_violation", action="halt_and_quarantine_run",
            reason="affected_optimizer_commit_linearized_after_policy_event",
            exposed=committed_after_event, affected_checkpoints=[], clean_checkpoint=None,
        )

    latest_states: dict[tuple[str, str], str] = {}
    for row in trace:
        latest_states[(row["plan_id"], row["batch_id"])] = row["state"]
    if any(state in {"uncertain", "update_started", "update_committed"} for state in latest_states.values()):
        return _response(
            event, status="blocked", action="reconcile_uncertain_rag5_update",
            reason="latest_receipt_is_not_a_durable_checkpoint_or_release",
            exposed=[], affected_checkpoints=[], clean_checkpoint=None,
        )

    exposed = [
        row for row in committed
        if row["event_sequence"] < event["event_sequence"] and affected.intersection(row["record_ids"])
    ]
    directly_exposed = {
        row["checkpoint_sha256"] for row in exposed if row.get("checkpoint_sha256") is not None
    }
    if any(digest not in checkpoints for digest in directly_exposed):
        return _response(
            event, status="blocked", action="reconcile_checkpoint_chain",
            reason="committed_exposure_checkpoint_missing_from_catalog", exposed=exposed,
            affected_checkpoints=[], clean_checkpoint=None,
        )

    affected_checkpoints = set(directly_exposed)
    changed = True
    while changed:
        changed = False
        for digest, checkpoint in checkpoints.items():
            if checkpoint["parent_checkpoint_sha256"] in affected_checkpoints and digest not in affected_checkpoints:
                affected_checkpoints.add(digest)
                changed = True

    clean = [
        item for digest, item in checkpoints.items()
        if digest not in affected_checkpoints and item["status"] == "current"
    ]
    clean.sort(key=lambda item: (item["step"], item["event_sequence"] or 0, item["checkpoint_sha256"]))
    clean_checkpoint = None if not clean else clean[-1]["checkpoint_sha256"]
    replacement_pool = sorted(set(synthetic_replacement_pool))
    has_replacement = bool(replacement_pool) and not affected.intersection(replacement_pool)
    effect = event["policy_effect"]
    if effect == "require_model_disgorgement" and exposed:
        status, action, reason = "blocked", "require_approved_model_disgorgement", "lineage_exposure_does_not_prove_unlearning"
    elif effect == "quarantine_exposed_checkpoints" and exposed:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        action = "replay_from_last_clean_ancestor" if status == "proposal_ready" else "request_evidence_or_clean_checkpoint"
        reason = "receipt_backed_exposure_requires_policy_scoped_quarantine"
    elif exposed:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        action = "stop_future_use_and_rebind_current_pool" if status == "proposal_ready" else "request_evidence_or_clean_checkpoint"
        reason = "past_receipt_exposure_is_not_automatically_causal_or_retroactively_invalid"
    else:
        status = "proposal_ready" if clean_checkpoint and has_replacement else "blocked"
        action = "rebind_current_pool_before_next_update" if status == "proposal_ready" else "request_evidence_or_clean_checkpoint"
        reason = "no_committed_optimizer_exposure_to_affected_records"

    return _response(
        event, status=status, action=action, reason=reason, exposed=exposed,
        affected_checkpoints=[checkpoints[item] for item in sorted(affected_checkpoints)],
        clean_checkpoint=clean_checkpoint,
        replacement_record_id_sha256=[hashlib.sha256(item.encode("utf-8")).hexdigest()
                                       for item in replacement_pool],
    )


def _response(
    event: Mapping[str, Any], *, status: str, action: str, reason: str,
    exposed: Sequence[Mapping[str, Any]], affected_checkpoints: Sequence[Mapping[str, Any]],
    clean_checkpoint: str | None, replacement_record_id_sha256: Sequence[str] = (),
) -> dict[str, Any]:
    body = {
        "schema_version": "newera-rag7-runtime-event-response-v1",
        "status": status,
        "action": action,
        "reason": reason,
        "event_sha256": event["event_sha256"],
        "event_sequence": event["event_sequence"],
        "exposed_batch_ids": sorted({row["batch_id"] for row in exposed}),
        "exposed_record_id_sha256": sorted({
            hashlib.sha256(record_id.encode("utf-8")).hexdigest()
            for row in exposed for record_id in row["record_ids"]
        }),
        "affected_checkpoint_sha256": sorted(
            item["checkpoint_sha256"] if isinstance(item, Mapping) else str(item)
            for item in affected_checkpoints
        ),
        "clean_ancestor_checkpoint_sha256": clean_checkpoint,
        "replacement_record_id_sha256": list(replacement_record_id_sha256),
        "authorization_verified": False,
        "retrieval_performed": False,
        "ledger_mutated": False,
        "training_performed": False,
        "model_mutation_allowed": False,
        "execution": "proposal_only",
    }
    return {**body, "response_sha256": _digest(body)}


__all__ = ["compile_runtime_event_response", "make_runtime_event"]
