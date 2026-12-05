"""Bind randomized RAG7 assignments to exact RAG5 training batches before reads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from datetime import UTC, datetime
from typing import Any, Callable, Mapping, Sequence

from ...core.events import RAG7Event
from ....rag5.contracts import sha256
from ....rag5.ledger import RAG5Ledger
from .randomized_pilot import verify_assignment_ledger


def randomized_training_implementation_sha256() -> str:
    """Hash the source adapter whose identity is attached to a selection event."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _action_artifact_sha256(path: Path, repository_data_root: Path) -> str:
    root = repository_data_root.resolve(strict=True)
    if path.is_symlink():
        raise PermissionError("randomized action artifact cannot be a symbolic link")
    artifact = path.resolve(strict=True)
    if not artifact.is_relative_to(root) or not artifact.is_file():
        raise PermissionError("randomized action manifest must be a regular file inside the private data root")
    return hashlib.sha256(artifact.read_bytes()).hexdigest()


def _verified_assignment(path: Path, assignment_id: str) -> tuple[dict[str, Any], str]:
    verify_assignment_ledger(path)
    for line in path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope["event"]
        if event.get("assignment_id") == assignment_id:
            return event, str(envelope["event_sha256"])
    raise PermissionError("randomized training selection references no verified assignment")


def verify_assignment_reference(path: Path, assignment_id: str, expected_event_sha256: str) -> None:
    """Recheck the external assignment chain at the optimizer boundary."""
    _assignment, event_sha256 = _verified_assignment(path, assignment_id)
    if event_sha256 != expected_event_sha256:
        raise PermissionError("randomized assignment event changed after batch selection")


def load_verified_assignment(path: Path, assignment_id: str, expected_event_sha256: str) -> dict[str, Any]:
    """Return the exact replayed assignment only when its hash-chain link matches."""
    assignment, event_sha256 = _verified_assignment(path, assignment_id)
    if event_sha256 != expected_event_sha256:
        raise PermissionError("randomized assignment event changed after batch selection")
    return assignment


def _normalize_selection(
    assignment: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, action_artifact_sha256: str,
) -> list[dict[str, Any]]:
    preregistration = assignment.get("preregistration")
    if (not isinstance(preregistration, Mapping)
            or preregistration.get("schema_version") != "newera-rag7-randomized-pilot-prereg-v2"):
        raise PermissionError("training consumption requires an assignment with action-bound preregistration v2")
    action_hashes = preregistration.get("action_implementation_sha256")
    action_sha256 = action_hashes.get(assignment.get("assigned_action")) if isinstance(action_hashes, Mapping) else None
    if not isinstance(action_sha256, str) or action_artifact_sha256 != action_sha256:
        raise PermissionError("action manifest bytes do not match the implementation frozen for the assigned action")
    candidates = {row["record_id"]: row for row in assignment["candidate_content_bindings"]}
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("randomized selection rows must be mappings")
        record_id = row.get("record_id")
        candidate = candidates.get(record_id) if isinstance(record_id, str) else None
        if (candidate is None or record_id in seen
                or row.get("content_sha256") != candidate["content_sha256"]
                or row.get("effective_tokens") != candidate["effective_tokens"]):
            raise PermissionError("selected batch contains an unassigned, duplicated, or modified source record")
        seen.add(record_id)
        normalized.append({
            "record_id": record_id,
            "content_sha256": candidate["content_sha256"],
            "effective_tokens": candidate["effective_tokens"],
        })
    normalized.sort(key=lambda item: item["record_id"])
    if (not normalized or sum(item["effective_tokens"] for item in normalized) > assignment["token_budget"]):
        raise PermissionError("randomized selection is empty or exceeds its preregistered token budget")
    return normalized


def prepare_randomized_batch(
    *,
    assignment_ledger_path: Path,
    assignment_id: str,
    plan: dict[str, Any],
    batch_id: str,
    selected_record_bindings: Sequence[Mapping[str, Any]],
    action_artifact_path: Path,
    repository_data_root: Path,
    authorization_recheck: Callable[[], Mapping[str, Any]],
    ledger: RAG5Ledger,
    recorded_at_utc: str | None = None,
) -> dict[str, Any]:
    """Atomically persist the action-to-batch decision and reserve the exact RAG5 batch.

    Call this before any training snapshot loader reads a selected source. The later
    ``optimizer_fence`` must receive the returned ``selection_event_id``; it consumes
    that authorization once, rechecks the exact read receipt, and keeps RAG5's live
    authorizer/dependency checks in force.
    """
    assignment, assignment_event_sha256 = _verified_assignment(assignment_ledger_path, assignment_id)
    action_artifact_sha = _action_artifact_sha256(action_artifact_path, repository_data_root)
    selected = _normalize_selection(
        assignment, selected_record_bindings, action_artifact_sha256=action_artifact_sha,
    )
    preregistration = assignment["preregistration"]
    action_sha256 = preregistration["action_implementation_sha256"][assignment["assigned_action"]]
    selected_ids = [row["record_id"] for row in selected]
    realized_tokens = sum(row["effective_tokens"] for row in selected)
    if ledger.connection.in_transaction:
        raise RuntimeError("randomized selection preparation requires a durable top-level transaction")
    try:
        ledger.connection.execute("BEGIN IMMEDIATE")
        current_plan, bundle = ledger.load_plan(plan["plan_id"])
        batch = next((item for item in current_plan["batches"] if item["batch_id"] == batch_id), None)
        if (current_plan != plan or batch is None or batch["record_ids"] != selected_ids
                or plan["record_ids"] != selected_ids or bundle.get("split") != "train"
                or plan["snapshot_id"] != assignment["governance_snapshot_id"]
                or plan["max_tokens"] < realized_tokens):
            raise PermissionError("RAG5 plan/batch does not exactly realize the randomized training selection")
        ledger.check_versions(plan["dependencies"])
        receipt = dict(authorization_recheck())
        if (receipt.get("status") != "pass"
                or receipt.get("governance_snapshot_id") != assignment["governance_snapshot_id"]
                or receipt.get("pool_id") != assignment["pool_id"]
                or receipt.get("eligible_record_set_sha256") != assignment["eligible_record_set_sha256"]
                or receipt.get("initial_state_sha256") != assignment["initial_state_sha256"]
                or isinstance(receipt.get("store_generation"), bool)
                or not isinstance(receipt.get("store_generation"), int)
                or receipt["store_generation"] < assignment["store_generation"]
                or receipt["store_generation"] != ledger._generation()
                or not isinstance(receipt.get("authorization_binding_sha256"), str)
                or len(receipt["authorization_binding_sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in receipt["authorization_binding_sha256"])):
            raise PermissionError("fresh authorization does not cover the assigned pool and current store generation")
        prior = ledger.connection.execute(
            "SELECT 1 FROM rag7_events WHERE event_type='randomized_batch_selected' AND subject_id=?",
            ("urn:newera:rag7:randomized-selection:" + assignment_id,),
        ).fetchone()
        if prior is not None:
            raise PermissionError("randomized assignment already has an immutable selected batch")
        event = RAG7Event(
            event_type="randomized_batch_selected",
            subject_id="urn:newera:rag7:randomized-selection:" + assignment_id,
            trace_id=plan["plan_id"],
            actor="rag7-randomized-training-bridge",
            recorded_at_utc=recorded_at_utc or datetime.now(UTC).isoformat(timespec="microseconds"),
            payload={
                "assignment_id": assignment_id,
                "assignment_event_sha256": assignment_event_sha256,
                "assigned_action": assignment["assigned_action"],
                "action_implementation_sha256": action_sha256,
                "selection_implementation_sha256": randomized_training_implementation_sha256(),
                "initial_state_sha256": assignment["initial_state_sha256"],
                "eligible_record_set_sha256": assignment["eligible_record_set_sha256"],
                "pool_id": assignment["pool_id"],
                "governance_snapshot_id": assignment["governance_snapshot_id"],
                "store_generation": receipt["store_generation"],
                "authorization_binding_sha256": receipt["authorization_binding_sha256"],
                "plan_id": plan["plan_id"],
                "plan_sha256": sha256(plan),
                "batch_id": batch_id,
                "route": plan["route"],
                "split": bundle["split"],
                "token_budget": assignment["token_budget"],
                "effective_tokens": realized_tokens,
                "selected_record_bindings": selected,
            },
        )
        selection_event_id = ledger.rag7_events.append(event)
        ledger.reserve_batch(plan, batch_id)
        return {
            "status": "reserved_before_read",
            "assignment_id": assignment_id,
            "assigned_action": assignment["assigned_action"],
            "selection_event_id": selection_event_id,
            "plan_id": plan["plan_id"],
            "batch_id": batch_id,
            "selected_record_bindings": selected,
            "effective_tokens": realized_tokens,
            "store_generation": receipt["store_generation"],
        }
    except BaseException:
        if ledger.connection.in_transaction:
            ledger.connection.rollback()
        raise


__all__ = [
    "prepare_randomized_batch", "randomized_training_implementation_sha256", "verify_assignment_reference",
    "load_verified_assignment",
]
