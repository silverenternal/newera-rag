"""Content-minimized hash-chain traces for non-consuming selector shadow runs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Callable, Mapping, Sequence

import torch

from ....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _valid_sha(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _contains_forbidden_keys(value: Any) -> bool:
    forbidden = {"text", "body", "source_text", "prompt", "token_ids", "payload"}
    if isinstance(value, Mapping):
        return any(key in forbidden or _contains_forbidden_keys(child) for key, child in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_keys(child) for child in value)
    return False


def eligible_record_set_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """Hash the exact stable-ID/content-digest pool used by a shadow decision."""
    rows = sorted((str(row["record_id"]), str(row["content_sha256"])) for row in records)
    return _digest(_canonical({"eligible_record_bindings": rows}))


def _validate_candidates(candidate_records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for record in candidate_records:
        record_id, content_hash = record.get("record_id"), record.get("content_sha256")
        if (not isinstance(record_id, str) or not record_id or record_id in rows
                or not _valid_sha(content_hash)
                or record.get("eligible") is not True or record.get("split") != "train"
                or record.get("revoked") is not False or record.get("training_use") is not True
                or isinstance(record.get("effective_tokens"), bool)
                or not isinstance(record.get("effective_tokens"), int)
                or record["effective_tokens"] <= 0):
            raise PermissionError("shadow candidates must be unique, current, train-split, and loader-qualified")
        rows[record_id] = record
    return rows


def _decision_id(event: Mapping[str, Any]) -> str:
    material = dict(event)
    material.pop("decision_id", None)
    return _digest(_canonical(material))


def build_shadow_trace_event(
    *,
    run_id: str,
    governance_snapshot_id: str,
    pool_id: str,
    candidate_records: Sequence[Mapping[str, Any]],
    proposal: Mapping[str, Any],
    authorization_recheck: Callable[[], Mapping[str, Any]],
    checked_at_utc: str,
    policy_sha256: str,
    state_sha256: str,
    event_snapshot_sha256: str,
    pre_authorization_binding_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind a proposal to the currently eligible metadata pool without consuming rows.

    The callback must recheck the exact record set through the authoritative
    governed loader/store immediately before this event is returned. This
    function never treats the callback result as authorization for an update.
    """
    if not all(isinstance(value, str) and value for value in (
        run_id, governance_snapshot_id, pool_id, checked_at_utc,
    )) or not all(_valid_sha(value) for value in (policy_sha256, state_sha256, event_snapshot_sha256)):
        raise ValueError("shadow trace requires run/snapshot identities and SHA-256 policy/state/event bindings")
    if not candidate_records:
        raise PermissionError("shadow proposal cannot run without a governed eligible pool")
    rows = _validate_candidates(candidate_records)
    selected = proposal.get("candidate_ids")
    utilities = proposal.get("estimated_utility")
    deviations = proposal.get("estimated_standard_deviation")
    budget, cost = proposal.get("token_budget"), proposal.get("token_cost")
    if (proposal.get("status") != "proposal_only" or not isinstance(selected, list) or not selected
            or not all(isinstance(item, str) and item for item in selected)
            or len(selected) != len(set(selected)) or not set(selected) <= rows.keys()
            or not isinstance(utilities, list) or not isinstance(deviations, list)
            or len(utilities) != len(selected) or len(deviations) != len(selected)
            or isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
            or isinstance(cost, bool) or not isinstance(cost, int) or not 1 <= cost <= budget):
        raise ValueError("shadow proposal must be a nonempty bounded proposal over the exact eligible pool")
    expected_cost = sum(int(rows[record_id]["effective_tokens"]) for record_id in selected)
    if expected_cost != cost:
        raise ValueError("shadow proposal token cost differs from the governed pool metadata")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           for value in (*utilities, *deviations)):
        raise ValueError("shadow utility and uncertainty estimates must be numeric")
    if any(not math.isfinite(float(value)) for value in (*utilities, *deviations)):
        raise ValueError("shadow utility and uncertainty estimates must be finite")
    if any(float(value) < 0 for value in deviations):
        raise ValueError("shadow uncertainty estimates cannot be negative")

    receipt = dict(authorization_recheck())
    exact_set_sha = eligible_record_set_sha256(candidate_records)
    if (receipt.get("status") != "pass"
            or receipt.get("governance_snapshot_id") != governance_snapshot_id
            or receipt.get("pool_id") != pool_id
            or receipt.get("eligible_record_set_sha256") != exact_set_sha
            or receipt.get("checked_at_utc") != checked_at_utc
            or not _valid_sha(receipt.get("authorization_binding_sha256"))):
        raise PermissionError("live authorization recheck does not bind the exact shadow candidate scope")
    if pre_authorization_binding_sha256 is not None and not _valid_sha(pre_authorization_binding_sha256):
        raise ValueError("pre-score authorization binding must be a SHA-256 digest")
    event = {
        "schema_version": "newera-rag7-shadow-proposal-v1",
        "run_id": run_id,
        "governance_snapshot_id": governance_snapshot_id,
        "pool_id": pool_id,
        "eligible_record_count": len(rows),
        "eligible_record_set_sha256": exact_set_sha,
        "authorization_binding_sha256": receipt["authorization_binding_sha256"],
        "pre_authorization_binding_sha256": pre_authorization_binding_sha256,
        "post_authorization_binding_sha256": receipt["authorization_binding_sha256"],
        "authorization_checked_at_utc": checked_at_utc,
        "policy_sha256": policy_sha256,
        "state_sha256": state_sha256,
        "event_snapshot_sha256": event_snapshot_sha256,
        "proposal_candidate_ids": list(selected),
        "proposal_content_binding_sha256": eligible_record_set_sha256(
            [rows[record_id] for record_id in selected]
        ),
        "estimated_utility": [float(value) for value in utilities],
        "estimated_standard_deviation": [float(value) for value in deviations],
        "token_budget": budget,
        "token_cost": cost,
        "mode": "shadow_only",
        "randomized_assignment": False,
        "logged_propensity": None,
        "eligible_for_off_policy_evaluation": False,
        "optimizer_consumption_authorized": False,
    }
    event["decision_id"] = _decision_id(event)
    return event


def execute_shadow_proposal(
    *,
    controller: torch.nn.Module,
    feature_builder: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, torch.Tensor]],
    candidate_records: Sequence[Mapping[str, Any]],
    authorization_recheck: Callable[[], Mapping[str, Any]],
    run_id: str,
    governance_snapshot_id: str,
    pool_id: str,
    token_budget: int,
    risk_aversion: float,
    trace_path: Path,
    repository_data_root: Path,
    policy_sha256: str,
    state_sha256: str,
    event_snapshot_sha256: str,
) -> dict[str, Any]:
    """Run neural scoring between live scope checks and append a non-consuming trace."""
    device = require_rocm_cuda0(torch, "cuda:0")
    if not candidate_records:
        raise PermissionError("shadow scoring requires a nonempty governed candidate pool")
    if (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0
            or isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (int, float))
            or not math.isfinite(float(risk_aversion)) or risk_aversion < 0):
        raise ValueError("shadow token budget and risk aversion must be valid before neural scoring")
    _validate_candidates(candidate_records)
    exact_set_sha = eligible_record_set_sha256(candidate_records)

    def checked_receipt() -> dict[str, Any]:
        receipt = dict(authorization_recheck())
        if (receipt.get("status") != "pass"
                or receipt.get("governance_snapshot_id") != governance_snapshot_id
                or receipt.get("pool_id") != pool_id
                or receipt.get("eligible_record_set_sha256") != exact_set_sha
                or not isinstance(receipt.get("checked_at_utc"), str)
                or not _valid_sha(receipt.get("authorization_binding_sha256"))):
            raise PermissionError("shadow authorization check is stale or has a different eligible pool")
        return receipt

    precheck = checked_receipt()
    features = dict(feature_builder(candidate_records))
    if not features or any(not torch.is_tensor(value) or value.device != device for value in features.values()):
        raise RuntimeError("shadow neural features must be tensors already placed on ROCm cuda:0")
    require_model_on_rocm_cuda0(torch, controller, name="RAG7 shadow controller")
    was_training = controller.training
    controller.eval()
    try:
        with torch.no_grad():
            predictions = controller(**features)
    finally:
        controller.train(was_training)
    from ..controller import propose_token_bounded_batch

    record_ids = [str(record["record_id"]) for record in candidate_records]
    token_costs = torch.tensor(
        [int(record["effective_tokens"]) for record in candidate_records],
        dtype=torch.long, device=device,
    )
    proposal = propose_token_bounded_batch(
        predictions,
        candidate_ids=record_ids,
        token_costs=token_costs,
        token_budget=token_budget,
        risk_aversion=risk_aversion,
    )
    postcheck = checked_receipt()
    event = build_shadow_trace_event(
        run_id=run_id,
        governance_snapshot_id=governance_snapshot_id,
        pool_id=pool_id,
        candidate_records=candidate_records,
        proposal=proposal,
        authorization_recheck=lambda: postcheck,
        checked_at_utc=postcheck["checked_at_utc"],
        policy_sha256=policy_sha256,
        state_sha256=state_sha256,
        event_snapshot_sha256=event_snapshot_sha256,
        pre_authorization_binding_sha256=precheck["authorization_binding_sha256"],
    )
    trace_hash = append_shadow_trace(
        trace_path, event, repository_data_root=repository_data_root,
    )
    return {"proposal": proposal, "event": event, "event_sha256": trace_hash}


def append_shadow_trace(path: Path, event: Mapping[str, Any], *, repository_data_root: Path) -> str:
    """Append one owner-only hash-chained event beneath the ignored data root."""
    root = repository_data_root.resolve()
    destination = path.resolve()
    if not destination.is_relative_to(root) or destination == root:
        raise PermissionError("shadow trace must be stored below the ignored repository data root")
    if _contains_forbidden_keys(event):
        raise ValueError("shadow trace cannot store source text, prompts, tokens, or payloads")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(destination, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        metadata = os.fstat(descriptor)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o077
                or metadata.st_nlink != 1):
            raise PermissionError("shadow trace must be a private regular file with no group/other access")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            existing = stream.read()
        previous = "0" * 64
        sequence = 0
        seen_decisions: set[str] = set()
        for line in existing.splitlines():
            envelope = json.loads(line)
            body = envelope.get("event")
            if (not isinstance(body, dict) or envelope.get("sequence") != sequence
                    or envelope.get("previous_sha256") != previous
                    or not isinstance(body.get("run_id"), str)
                    or not isinstance(body.get("decision_id"), str)
                    or body["decision_id"] in seen_decisions):
                raise ValueError("existing shadow trace chain is malformed or duplicated")
            encoded = _canonical({"sequence": sequence, "previous_sha256": previous, "event": body})
            current = _digest(encoded)
            if envelope.get("event_sha256") != current:
                raise ValueError("existing shadow trace hash chain does not verify")
            seen_decisions.add(body["decision_id"])
            previous = current
            sequence += 1
        decision_id = event.get("decision_id")
        if not isinstance(decision_id, str) or decision_id != _decision_id(event):
            raise ValueError("shadow trace decision ID does not match its event payload")
        if decision_id in seen_decisions:
            raise ValueError("shadow trace decision IDs are append-once")
        envelope = {
            "sequence": sequence,
            "previous_sha256": previous,
            "event": dict(event),
        }
        event_hash = _digest(_canonical(envelope))
        envelope["event_sha256"] = event_hash
        payload = memoryview(_canonical(envelope) + b"\n")
        while payload:
            written = os.write(descriptor, payload)
            if written <= 0:
                raise OSError("shadow trace append made no progress")
            payload = payload[written:]
        os.fsync(descriptor)
        return event_hash
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def verify_shadow_trace(path: Path) -> dict[str, Any]:
    """Verify sequence, append-only hash links, unique runs, and no raw-content fields."""
    previous = "0" * 64
    seen_decisions: set[str] = set()
    count = 0
    for line in path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope.get("event")
        if not isinstance(event, dict):
            raise ValueError("shadow trace envelope is missing its event object")
        if (envelope.get("sequence") != count or envelope.get("previous_sha256") != previous
                or event.get("decision_id") in seen_decisions or event.get("mode") != "shadow_only"
                or event.get("randomized_assignment") is not False
                or event.get("logged_propensity") is not None
                or event.get("eligible_for_off_policy_evaluation") is not False
                or event.get("optimizer_consumption_authorized") is not False
                or not isinstance(event.get("decision_id"), str)
                or event.get("decision_id") != _decision_id(event)):
            raise ValueError("shadow trace ordering, uniqueness, or non-consumption contract failed")
        if _contains_forbidden_keys(event):
            raise ValueError("shadow trace contains a forbidden raw content field")
        current = _digest(_canonical({
            "sequence": count, "previous_sha256": previous, "event": event,
        }))
        if envelope.get("event_sha256") != current:
            raise ValueError("shadow trace event hash does not match its content")
        seen_decisions.add(str(event["decision_id"]))
        previous = current
        count += 1
    return {"status": "pass", "events": count, "tail_sha256": previous, "raw_source_text_present": False}


__all__ = [
    "append_shadow_trace", "build_shadow_trace_event", "eligible_record_set_sha256",
    "execute_shadow_proposal", "verify_shadow_trace",
]
