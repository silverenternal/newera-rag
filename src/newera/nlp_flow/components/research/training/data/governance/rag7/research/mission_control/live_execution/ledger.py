"""Append-only mission transitions bound to persisted RAG5 GPU receipts."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from .....rag5.contracts import sha256
from ..controller import compile_mission_action, verify_action_certificate
from .receipts import validate_gpu_receipt_chain

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ZERO_HASH = "0" * 64
_LEDGER_SCHEMA = "newera-rag7-live-execution-ledger-v1"
_EVENT_SCHEMA = "newera-rag7-live-execution-event-v1"

DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS live_execution_heads (
    mission_id TEXT PRIMARY KEY,
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    state_revision INTEGER NOT NULL CHECK(state_revision >= 0),
    state_sha256 TEXT NOT NULL,
    event_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS live_execution_events (
    mission_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    event_id TEXT NOT NULL UNIQUE,
    event_json TEXT NOT NULL,
    previous_event_sha256 TEXT NOT NULL,
    event_sha256 TEXT NOT NULL UNIQUE,
    PRIMARY KEY(mission_id, sequence)
);
CREATE TRIGGER IF NOT EXISTS live_execution_events_no_update
BEFORE UPDATE ON live_execution_events
BEGIN SELECT RAISE(ABORT,'live execution events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS live_execution_events_no_delete
BEFORE DELETE ON live_execution_events
BEGIN SELECT RAISE(ABORT,'live execution events are append-only'); END;
"""


def _state_digest(state: dict[str, Any]) -> str:
    return sha256(state)


def _validate_snapshot(value: Any, *, state: dict[str, Any], label: str) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != {"store_generation", "event_cursor"}:
        raise ValueError(f"{label} snapshot must contain only generation and event cursor")
    generation, cursor = value["store_generation"], value["event_cursor"]
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in (generation, cursor)):
        raise ValueError(f"{label} snapshot counters must be nonnegative integers")
    governance = state.get("governance", {})
    if (governance.get("store_generation") != generation
            or governance.get("observed_generation") != generation
            or governance.get("event_cursor") != cursor
            or governance.get("latest_event_cursor") != cursor
            or governance.get("pending_event_ids") != []):
        raise PermissionError(f"{label} snapshot is not current in the mission state")
    return {"store_generation": generation, "event_cursor": cursor}


def _validate_loader_observation(value: Any, record_ids: list[str], receipts: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema_version", "records"}:
        raise ValueError("loader observation must use the content-minimized v1 contract")
    if value.get("schema_version") != "newera-rag7-governed-loader-observation-v1":
        raise ValueError("unsupported governed-loader observation schema")
    records = value.get("records")
    if not isinstance(records, list) or len(records) != len(record_ids):
        raise ValueError("loader observation must account for every authorized record")
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"record_id", "content_sha256", "effective_targets"}:
            raise ValueError("loader observation contains a forbidden or missing field")
        record_id = record.get("record_id")
        content_digest = record.get("content_sha256")
        targets = record.get("effective_targets")
        if (not isinstance(record_id, str) or not record_id
                or not isinstance(content_digest, str) or _SHA256.fullmatch(content_digest) is None
                or not isinstance(targets, int) or isinstance(targets, bool) or targets < 1
                or record_id in by_id):
            raise ValueError("loader observation has invalid record identity, digest, or token count")
        by_id[record_id] = record
    if sorted(by_id) != record_ids:
        raise PermissionError("governed loader returned a different set of source records")
    committed_targets = receipts[-1].get("effective_targets")
    if any(record["effective_targets"] != committed_targets for record in records):
        raise ValueError("loader token counts differ from the committed RAG5 batch")
    return {"schema_version": value["schema_version"], "records": [by_id[key] for key in record_ids]}


def _validate_transition(
    *,
    state: dict[str, Any],
    certificate: dict[str, Any],
    next_state: dict[str, Any],
    plan_id: str,
    batch_id: str,
    record_ids: list[str],
    checkpoint_sha256: str,
    step: int,
    receipts: list[dict[str, Any]],
    payload_sha256s: list[str],
    loader_observation: dict[str, Any],
    snapshot_before: dict[str, Any],
    snapshot_after: dict[str, Any],
) -> dict[str, Any]:
    if (not verify_action_certificate(state, certificate)
            or certificate != compile_mission_action(state)
            or certificate.get("action") != "execute_next_batch"):
        raise PermissionError("live execution requires the exact controller-approved execute_next_batch action")
    required_facts = {
        "live_authorizer", "fresh_rag5_reservation", "governed_loader_source_hash",
        "optimizer_fence", "checkpoint_saved_receipt",
    }
    if not required_facts <= set(certificate.get("required_facts", [])):
        raise PermissionError("mission certificate omits a required live execution proof obligation")
    if (state.get("constraints", {}).get("split") != "train"
            or state["constraints"].get("final_or_test_accessed") is not False
            or state["constraints"].get("route_authorization") != "verified_granted"):
        raise PermissionError("mission state is not an authorized train-only execution")
    if (not isinstance(next_state, dict)
            or next_state.get("mission_id") != state.get("mission_id")
            or next_state.get("revision") != state.get("revision", -2) + 1
            or next_state.get("schema_version") != state.get("schema_version")):
        raise ValueError("live mission transition must advance exactly one revision")
    if (not isinstance(plan_id, str) or plan_id != state.get("course", {}).get("plan_id")
            or not isinstance(batch_id, str) or batch_id != state.get("course", {}).get("next_batch_id")):
        raise PermissionError("executed plan/batch differs from the controller-bound next batch")
    if (next_state.get("training", {}).get("commit_state") != "committed"
            or next_state["training"].get("checkpoint_status") != "saved"
            or next_state.get("bindings", {}).get("checkpoint_sha256") != checkpoint_sha256):
        raise ValueError("post-state must bind the committed update and saved checkpoint")
    if (not isinstance(record_ids, list) or not record_ids
            or any(not isinstance(item, str) or not item for item in record_ids)
            or record_ids != sorted(set(record_ids))):
        raise ValueError("receipt record IDs must be nonempty, unique, and sorted")
    if receipts[-1].get("record_ids") != record_ids:
        raise PermissionError("committed receipt source IDs differ from the mission transition")
    before = _validate_snapshot(snapshot_before, state=state, label="pre-execution")
    after = _validate_snapshot(snapshot_after, state=next_state, label="post-execution")
    if (after["store_generation"] < before["store_generation"]
            or after["event_cursor"] < before["event_cursor"]):
        raise ValueError("governance snapshot counters cannot move backwards")
    receipt_summary = validate_gpu_receipt_chain(
        receipts,
        plan_id=plan_id,
        batch_id=batch_id,
        record_ids=record_ids,
        checkpoint_sha256=checkpoint_sha256,
        step=step,
        payload_sha256s=payload_sha256s,
    )
    loader = _validate_loader_observation(loader_observation, record_ids, receipts)
    return {"loader": loader, "receipt_chain": receipt_summary, "snapshot_before": before, "snapshot_after": after}


class LiveExecutionLedger:
    """Persist only controller-bound, receipt-backed GPU execution transitions."""

    def __init__(self, path: Path, *, data_root: Path):
        self.data_root = data_root.resolve(strict=True)
        if path.is_symlink():
            raise PermissionError("live execution ledger cannot be a symlink")
        parent = path.parent.resolve(strict=True)
        resolved = parent / path.name
        if not parent.is_relative_to(self.data_root) or (resolved.exists() and not resolved.resolve().is_relative_to(self.data_root)):
            raise PermissionError("live execution ledger must remain under the private data root")
        parent.chmod(0o700)
        self.path = resolved
        self.connection = sqlite3.connect(resolved, isolation_level=None, timeout=30.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(DDL)

    def append_gpu_execution(
        self,
        *,
        state: dict[str, Any],
        certificate: dict[str, Any],
        next_state: dict[str, Any],
        plan_id: str,
        batch_id: str,
        record_ids: list[str],
        checkpoint_sha256: str,
        step: int,
        receipts: list[dict[str, Any]],
        payload_sha256s: list[str],
        loader_observation: dict[str, Any],
        snapshot_before: dict[str, Any],
        snapshot_after: dict[str, Any],
    ) -> dict[str, Any]:
        validated = _validate_transition(
            state=state, certificate=certificate, next_state=next_state,
            plan_id=plan_id, batch_id=batch_id, record_ids=record_ids,
            checkpoint_sha256=checkpoint_sha256, step=step, receipts=receipts,
            payload_sha256s=payload_sha256s, loader_observation=loader_observation,
            snapshot_before=snapshot_before, snapshot_after=snapshot_after,
        )
        mission_id = state["mission_id"]
        from_hash, to_hash = _state_digest(state), _state_digest(next_state)
        event_identity = {
            "mission_id": mission_id,
            "from_state_sha256": from_hash,
            "to_state_sha256": to_hash,
            "receipt_chain_sha256": validated["receipt_chain"]["receipt_chain_sha256"],
            "action_certificate_sha256": sha256(certificate),
            "plan_id": plan_id,
            "batch_id": batch_id,
            "checkpoint_sha256": checkpoint_sha256,
            "step": step,
            "loader_observation": validated["loader"],
            "snapshot_before": validated["snapshot_before"],
            "snapshot_after": validated["snapshot_after"],
        }
        event_id = "urn:newera:rag7:mission-execution:" + sha256(event_identity)
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            existing = connection.execute(
                "SELECT event_json FROM live_execution_events WHERE event_id=?", (event_id,),
            ).fetchone()
            if existing is not None:
                event = json.loads(existing["event_json"])
                connection.commit()
                return event
            head = connection.execute(
                "SELECT * FROM live_execution_heads WHERE mission_id=?", (mission_id,),
            ).fetchone()
            if head is None:
                if state.get("revision") != 0:
                    raise PermissionError("a new live mission must begin at revision zero")
                sequence, previous_hash = 0, _ZERO_HASH
            else:
                if (head["state_revision"] != state["revision"]
                        or head["state_sha256"] != from_hash):
                    raise PermissionError("execution transition is stale against the durable mission head")
                sequence, previous_hash = head["sequence"] + 1, head["event_sha256"]
            body = {
                "schema_version": _EVENT_SCHEMA,
                "ledger_schema_version": _LEDGER_SCHEMA,
                "mission_id": mission_id,
                "sequence": sequence,
                "event_id": event_id,
                "action": certificate["action"],
                "from_revision": state["revision"],
                "to_revision": next_state["revision"],
                "from_state": state,
                "to_state": next_state,
                "from_state_sha256": from_hash,
                "to_state_sha256": to_hash,
                "action_certificate": certificate,
                "action_certificate_sha256": sha256(certificate),
                "plan_id": plan_id,
                "batch_id": batch_id,
                "record_ids": list(record_ids),
                "checkpoint_sha256": checkpoint_sha256,
                "step": step,
                "receipt_chain": validated["receipt_chain"],
                "loader_observation": validated["loader"],
                "snapshot_before": validated["snapshot_before"],
                "snapshot_after": validated["snapshot_after"],
                "previous_event_sha256": previous_hash,
            }
            event = {**body, "event_sha256": sha256(body)}
            event_text = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            connection.execute(
                "INSERT INTO live_execution_events VALUES(?,?,?,?,?,?)",
                (mission_id, sequence, event_id, event_text, previous_hash, event["event_sha256"]),
            )
            if head is None:
                connection.execute(
                    "INSERT INTO live_execution_heads VALUES(?,?,?,?,?)",
                    (mission_id, sequence, next_state["revision"], to_hash, event["event_sha256"]),
                )
            else:
                connection.execute(
                    "UPDATE live_execution_heads SET sequence=?,state_revision=?,state_sha256=?,event_sha256=? "
                    "WHERE mission_id=?",
                    (sequence, next_state["revision"], to_hash, event["event_sha256"], mission_id),
                )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        return event

    def integrity_check(self) -> str:
        row = self.connection.execute("PRAGMA integrity_check").fetchone()
        return str(row[0])

    def close(self) -> None:
        self.connection.close()
        self.path.chmod(0o600)

    def __enter__(self) -> "LiveExecutionLedger":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
