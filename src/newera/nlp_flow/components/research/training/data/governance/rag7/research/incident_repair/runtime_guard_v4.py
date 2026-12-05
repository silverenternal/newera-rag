"""Compile runtime recovery proposals within an explicit training-run identity.

The caller must provide a run registry reconstructed from one authoritative
ledger snapshot. This module validates the supplied object/receipt identities,
but a plain hash is not a signature and does not authenticate that adapter.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import runtime_guard_v3 as base


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def make_run_binding(*, run_id: str, plan_id: str) -> dict[str, str]:
    if not isinstance(run_id, str) or not run_id or not isinstance(plan_id, str) or not plan_id:
        raise ValueError("run binding requires nonempty run and plan IDs")
    body = {"schema_version": "newera-rag7-run-plan-binding-v1", "run_id": run_id, "plan_id": plan_id}
    return {**body, "binding_sha256": _digest(body)}


def make_run_context(
    *, run_id: str, plan_ids: Sequence[str], current_checkpoint_object_id: str,
    current_step: int, current_generation: int, event_sequence: int,
    registry_sha256: str,
) -> dict[str, Any]:
    if (not isinstance(run_id, str) or not run_id or not isinstance(plan_ids, Sequence)
            or isinstance(plan_ids, (str, bytes)) or not plan_ids
            or any(not isinstance(item, str) or not item for item in plan_ids)
            or len(plan_ids) != len(set(plan_ids))
            or not isinstance(current_checkpoint_object_id, str) or not current_checkpoint_object_id
            or not isinstance(current_step, int) or isinstance(current_step, bool) or current_step < 1
            or not isinstance(current_generation, int) or isinstance(current_generation, bool) or current_generation < 0
            or not isinstance(event_sequence, int) or isinstance(event_sequence, bool) or event_sequence < 1
            or not isinstance(registry_sha256, str) or _SHA256.fullmatch(registry_sha256) is None):
        raise ValueError("run context fields invalid")
    body = {
        "schema_version": "newera-rag7-training-run-context-v1",
        "run_id": run_id,
        "plan_ids": sorted(plan_ids),
        "current_checkpoint_object_id": current_checkpoint_object_id,
        "current_step": current_step,
        "next_step": current_step + 1,
        "snapshot_generation": current_generation,
        "event_sequence": event_sequence,
        "registry_sha256": registry_sha256,
    }
    return {**body, "context_sha256": _digest(body)}


def make_recovery_binding(
    *, event_sha256: str, run_id: str, source_checkpoint_object_id: str,
    recovery_plan_id: str, recovery_batch_id: str, recovered_checkpoint_object_id: str,
    committed_event_sequence: int,
) -> dict[str, Any]:
    if (not isinstance(event_sha256, str) or _SHA256.fullmatch(event_sha256) is None
            or not isinstance(run_id, str) or not run_id
            or not isinstance(source_checkpoint_object_id, str) or not source_checkpoint_object_id
            or not isinstance(recovery_plan_id, str) or not recovery_plan_id
            or not isinstance(recovery_batch_id, str) or not recovery_batch_id
            or not isinstance(recovered_checkpoint_object_id, str) or not recovered_checkpoint_object_id
            or not isinstance(committed_event_sequence, int) or isinstance(committed_event_sequence, bool)
            or committed_event_sequence < 1):
        raise ValueError("recovery binding fields invalid")
    body = {
        "schema_version": "newera-rag7-runtime-recovery-binding-v1",
        "event_sha256": event_sha256,
        "run_id": run_id,
        "source_checkpoint_object_id": source_checkpoint_object_id,
        "recovery_plan_id": recovery_plan_id,
        "recovery_batch_id": recovery_batch_id,
        "recovered_checkpoint_object_id": recovered_checkpoint_object_id,
        "committed_event_sequence": committed_event_sequence,
    }
    return {**body, "binding_sha256": _digest(body)}


def _run_registry(
    bindings: Sequence[Mapping[str, Any]],
) -> tuple[bool, str, dict[str, str]]:
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        return False, "run_registry_not_a_sequence", {}
    mapping: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    normalized: list[dict[str, str]] = []
    for row in bindings:
        if not isinstance(row, Mapping) or set(row) != {
            "schema_version", "run_id", "plan_id", "binding_sha256",
        }:
            return False, "run_registry_row_invalid", {}
        body = {key: row[key] for key in ("schema_version", "run_id", "plan_id")}
        if (row["schema_version"] != "newera-rag7-run-plan-binding-v1"
                or not isinstance(row["run_id"], str) or not row["run_id"]
                or not isinstance(row["plan_id"], str) or not row["plan_id"]
                or not isinstance(row["binding_sha256"], str)
                or _digest(body) != row["binding_sha256"]):
            return False, "run_registry_digest_invalid", {}
        pair = (row["run_id"], row["plan_id"])
        if pair in seen or (row["plan_id"] in mapping and mapping[row["plan_id"]] != row["run_id"]):
            return False, "run_registry_duplicate_or_conflicting_plan", {}
        seen.add(pair)
        mapping[row["plan_id"]] = row["run_id"]
        normalized.append(dict(row))
    return True, "ok", mapping


def _verify_context(context: Mapping[str, Any], run_plan_ids: set[str], registry_sha256: str) -> bool:
    fields = {
        "schema_version", "run_id", "plan_ids", "current_checkpoint_object_id", "current_step",
        "next_step", "snapshot_generation", "event_sequence", "registry_sha256", "context_sha256",
    }
    if not isinstance(context, Mapping) or set(context) != fields:
        return False
    if (not isinstance(context.get("current_step"), int) or isinstance(context.get("current_step"), bool)
            or not isinstance(context.get("next_step"), int) or isinstance(context.get("next_step"), bool)
            or not isinstance(context.get("current_checkpoint_object_id"), str)
            or not context["current_checkpoint_object_id"]):
        return False
    body = {key: value for key, value in context.items() if key != "context_sha256"}
    return (
        context.get("schema_version") == "newera-rag7-training-run-context-v1"
        and isinstance(context.get("run_id"), str) and bool(context["run_id"])
        and isinstance(context.get("plan_ids"), list)
        and context["plan_ids"] == sorted(run_plan_ids)
        and context.get("registry_sha256") == registry_sha256
        and context.get("next_step") == context.get("current_step") + 1
        and context["current_step"] >= 1
        and isinstance(context.get("snapshot_generation"), int)
        and not isinstance(context.get("snapshot_generation"), bool)
        and isinstance(context.get("event_sequence"), int) and not isinstance(context.get("event_sequence"), bool)
        and context["event_sequence"] >= 1
        and _digest(body) == context.get("context_sha256")
    )


def _is_ancestor(
    ancestor_id: str, descendant_id: str, checkpoints: Mapping[str, Mapping[str, Any]],
) -> bool:
    seen: set[str] = set()
    current = descendant_id
    while current in checkpoints and current not in seen:
        if current == ancestor_id:
            return True
        seen.add(current)
        parent = checkpoints[current].get("parent_checkpoint_object_id")
        if parent is None:
            return False
        current = parent
    return False


def compile_runtime_event_response(
    *, event: Mapping[str, Any], receipts: Sequence[Mapping[str, Any]],
    checkpoint_catalog: Sequence[Mapping[str, Any]], current_generation: int,
    synthetic_replacement_pool: Sequence[str], run_context: Mapping[str, Any] | None,
    run_bindings: Sequence[Mapping[str, Any]], recovery_bindings: Sequence[Mapping[str, Any]] = (),
    event_history: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Return an exact-run proposal; block when run or recovery identity is ambiguous."""
    if not base._verify_event(event):
        raise PermissionError("runtime governance event failed schema or digest validation")
    if run_context is None:
        return base._response(event, status="blocked", action="request_run_context",
                              reason="stable_training_run_context_missing", exposed=[], affected=[], clean=None)
    registry_ok, registry_reason, plan_to_run = _run_registry(run_bindings)
    if not registry_ok:
        return base._response(event, status="blocked", action="reconcile_run_registry", reason=registry_reason,
                              exposed=[], affected=[], clean=None)
    run_id = run_context.get("run_id") if isinstance(run_context, Mapping) else None
    if not isinstance(run_id, str) or not run_id:
        return base._response(event, status="blocked", action="request_run_context",
                              reason="training_run_id_missing", exposed=[], affected=[], clean=None)
    run_plan_ids = {plan_id for plan_id, owner in plan_to_run.items() if owner == run_id}
    registry_sha256 = _digest(sorted(run_bindings, key=lambda item: (item["run_id"], item["plan_id"])))
    if not run_plan_ids or not _verify_context(run_context, run_plan_ids, registry_sha256):
        return base._response(event, status="blocked", action="reconcile_run_context",
                              reason="run_context_does_not_match_bound_plan_registry",
                              exposed=[], affected=[], clean=None)
    if (run_context["snapshot_generation"] != current_generation
            or run_context["event_sequence"] < event["event_sequence"]):
        return base._response(event, status="blocked", action="reconcile_run_context",
                              reason="run_context_snapshot_is_stale_or_predates_event",
                              exposed=[], affected=[], clean=None)
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        return base._response(event, status="blocked", action="reconcile_receipt_trace",
                              reason="receipt_trace_not_a_sequence", exposed=[], affected=[], clean=None)
    if any(row.get("plan_id") not in plan_to_run for row in receipts if isinstance(row, Mapping)):
        return base._response(event, status="blocked", action="reconcile_run_registry",
                              reason="receipt_plan_missing_from_run_registry", exposed=[], affected=[], clean=None)
    if not isinstance(checkpoint_catalog, Sequence) or isinstance(checkpoint_catalog, (str, bytes)):
        return base._response(event, status="blocked", action="reconcile_checkpoint_chain",
                              reason="checkpoint_catalog_not_a_sequence", exposed=[], affected=[], clean=None)
    checkpoints: dict[str, Mapping[str, Any]] = {}
    for row in checkpoint_catalog:
        if not isinstance(row, Mapping):
            return base._response(event, status="blocked", action="reconcile_checkpoint_chain",
                                  reason="checkpoint_catalog_contains_non_object", exposed=[], affected=[], clean=None)
        plan_id = row.get("plan_id")
        owner = row.get("run_id")
        if owner != plan_to_run.get(plan_id):
            return base._response(event, status="blocked", action="reconcile_run_registry",
                                  reason="checkpoint_run_identity_does_not_match_plan_registry",
                                  exposed=[], affected=[], clean=None)
        object_id = row.get("object_id")
        if not isinstance(object_id, str) or object_id in checkpoints:
            return base._response(event, status="blocked", action="reconcile_checkpoint_chain",
                                  reason="checkpoint_object_identity_duplicated_or_missing",
                                  exposed=[], affected=[], clean=None)
        checkpoints[object_id] = row
    current_id = run_context["current_checkpoint_object_id"]
    current_checkpoint = checkpoints.get(current_id)
    if (current_checkpoint is None or current_checkpoint.get("plan_id") not in run_plan_ids
            or current_checkpoint.get("step") != run_context["current_step"]):
        return base._response(event, status="blocked", action="reconcile_run_context",
                              reason="exact_current_checkpoint_not_bound_to_active_run",
                              exposed=[], affected=[], clean=None)
    if any(row.get("plan_id") not in plan_to_run for row in checkpoint_catalog if isinstance(row, Mapping)):
        return base._response(event, status="blocked", action="reconcile_run_registry",
                              reason="checkpoint_plan_missing_from_run_registry", exposed=[], affected=[], clean=None)
    run_receipts = [row for row in receipts if row["plan_id"] in run_plan_ids]
    run_catalog = [dict(row) for row in checkpoint_catalog if row["plan_id"] in run_plan_ids]
    if not isinstance(recovery_bindings, Sequence) or isinstance(recovery_bindings, (str, bytes)):
        return base._response(event, status="blocked", action="reconcile_recovery_binding",
                              reason="recovery_bindings_not_a_sequence", exposed=[], affected=[], clean=None)
    recovery_bindings = list(recovery_bindings)
    if any(not isinstance(row, Mapping) for row in recovery_bindings):
        return base._response(event, status="blocked", action="reconcile_recovery_binding",
                              reason="recovery_binding_not_an_object", exposed=[], affected=[], clean=None)
    relevant_bindings = [row for row in recovery_bindings
                         if row.get("event_sha256") == event["event_sha256"] and row.get("run_id") == run_id]
    if len(relevant_bindings) > 1:
        return base._response(event, status="blocked", action="reconcile_recovery_binding",
                              reason="multiple_recovery_bindings_for_event_and_run",
                              exposed=[], affected=[], clean=None)
    binding = relevant_bindings[0] if relevant_bindings else None
    if binding is not None:
        fields = {
            "schema_version", "event_sha256", "run_id", "source_checkpoint_object_id",
            "recovery_plan_id", "recovery_batch_id", "recovered_checkpoint_object_id",
            "committed_event_sequence", "binding_sha256",
        }
        body = {key: value for key, value in binding.items() if key != "binding_sha256"}
        recovered = checkpoints.get(binding.get("recovered_checkpoint_object_id"))
        source_id = binding.get("source_checkpoint_object_id")
        committed = [row for row in run_receipts
                     if row.get("state") == "checkpoint_saved"
                     and row.get("event_sequence") == binding.get("committed_event_sequence")
                     and row.get("plan_id") == binding.get("recovery_plan_id")
                     and row.get("batch_id") == binding.get("recovery_batch_id")]
        if (set(binding) != fields or binding.get("schema_version") != "newera-rag7-runtime-recovery-binding-v1"
                or binding.get("event_sha256") != event["event_sha256"] or binding.get("run_id") != run_id
                or not isinstance(binding.get("binding_sha256"), str)
                or _digest(body) != binding["binding_sha256"] or recovered is None
                or recovered.get("object_id") != run_context["current_checkpoint_object_id"]
                or recovered.get("plan_id") != binding.get("recovery_plan_id")
                or recovered.get("batch_id") != binding.get("recovery_batch_id")
                or binding.get("recovery_plan_id") not in run_plan_ids
                or not isinstance(source_id, str) or not _is_ancestor(source_id, recovered["object_id"], checkpoints)
                or len(committed) != 1 or committed[0].get("checkpoint_object_id") != recovered["object_id"]):
            return base._response(event, status="blocked", action="reconcile_recovery_binding",
                                  reason="recovery_binding_does_not_match_run_lineage_and_committed_receipt",
                                  exposed=[], affected=[], clean=None)
        if binding["committed_event_sequence"] <= event["event_sequence"]:
            return base._response(event, status="blocked", action="reconcile_recovery_binding",
                                  reason="recovery_checkpoint_did_not_commit_after_policy_event",
                                  exposed=[], affected=[], clean=None)
    elif current_checkpoint.get("event_sequence", 0) > event["event_sequence"]:
        return base._response(event, status="blocked", action="request_recovery_binding",
                              reason="post_event_checkpoint_lacks_recovery_binding",
                              exposed=[], affected=[], clean=None)

    response = base.compile_runtime_event_response(
        event=event, receipts=run_receipts, checkpoint_catalog=run_catalog,
        current_generation=current_generation, synthetic_replacement_pool=synthetic_replacement_pool,
        event_history=event_history,
    )
    selected_id = response.get("clean_ancestor_checkpoint_object_id")
    if selected_id is not None:
        if not _is_ancestor(selected_id, current_id, checkpoints):
            return base._response(event, status="blocked", action="reconcile_checkpoint_lineage",
                                  reason="compiler_selected_checkpoint_outside_active_run_ancestry",
                                  exposed=[], affected=[], clean=None)
        if binding is not None and selected_id != binding["recovered_checkpoint_object_id"]:
            return base._response(event, status="blocked", action="reconcile_recovery_binding",
                                  reason="safe_post_event_resume_does_not_match_committed_recovery_binding",
                                  exposed=[], affected=[], clean=None)
    response["run_id_sha256"] = hashlib.sha256(run_id.encode()).hexdigest()
    response["active_run_checkpoint_object_id"] = current_id
    response["execution"] = "proposal_only"
    response.pop("response_sha256", None)
    response["response_sha256"] = _digest({key: value for key, value in response.items()
                                           if key != "response_sha256"})
    return response
