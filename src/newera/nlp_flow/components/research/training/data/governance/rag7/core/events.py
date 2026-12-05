"""Append-only, bitemporal governance events with explicit unknown-time semantics."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


EVENT_TYPES = frozenset({
    "source_revision_observed",
    "quality_measurement_observed",
    "grant_issued",
    "grant_expired",
    "grant_revoked",
    "retrieval_published",
    "prompt_injection_detected",
    "evidence_conflict_detected",
    "randomized_batch_selected",
    "plan_compiled",
    "batch_reserved",
    "batch_read",
    "optimizer_update_started",
    "optimizer_update_committed",
    "checkpoint_saved",
    "evaluation_completed",
    "derived_artifact_invalidated",
    "recovery_action_recorded",
})

RAW_CONTENT_KEYS = frozenset({
    "text", "raw_text", "source_text", "source_content", "content", "body",
    "query", "query_text", "document_text",
})

DDL = """
CREATE TABLE IF NOT EXISTS rag7_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    valid_from_utc TEXT,
    valid_until_utc TEXT,
    payload_json TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS rag7_events_by_subject_time
    ON rag7_events(subject_id, recorded_at_utc, event_type);
CREATE INDEX IF NOT EXISTS rag7_events_by_trace
    ON rag7_events(trace_id, recorded_at_utc, event_id);
CREATE TRIGGER IF NOT EXISTS rag7_events_no_update BEFORE UPDATE ON rag7_events
    BEGIN SELECT RAISE(ABORT, 'RAG7 events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS rag7_events_no_delete BEFORE DELETE ON rag7_events
    BEGIN SELECT RAISE(ABORT, 'RAG7 events are append-only'); END;
"""


def _utc(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _check_payload(value: Any, path: str = "payload") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in RAW_CONTENT_KEYS:
                raise ValueError(f"{path} must store hashes and identifiers, not raw source content")
            _check_payload(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_payload(child, f"{path}[{index}]")


def _validate_evaluation_event(subject_id: str, payload: dict[str, Any]) -> None:
    required = {
        "evaluation_id", "checkpoint_sha256", "checkpoint_step", "evaluation_suite_id",
        "evaluation_suite_sha256", "evaluation_config_sha256", "metrics_sha256", "split",
    }
    if set(payload) != required:
        raise ValueError("evaluation event must contain only the fixed hash-bound result fields")
    for key in ("evaluation_id", "evaluation_suite_id"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"evaluation event requires a nonempty {key}")
    if subject_id != "urn:newera:rag7:evaluation:" + payload["evaluation_id"]:
        raise ValueError("evaluation event subject must bind its evaluation ID")
    for key in ("checkpoint_sha256", "evaluation_suite_sha256", "evaluation_config_sha256", "metrics_sha256"):
        if not isinstance(payload[key], str) or re.fullmatch(r"[0-9a-f]{64}", payload[key]) is None:
            raise ValueError(f"evaluation event has an invalid {key}")
    checkpoint_step = payload["checkpoint_step"]
    if not isinstance(checkpoint_step, int) or isinstance(checkpoint_step, bool) or checkpoint_step < 1:
        raise ValueError("evaluation event checkpoint_step must be a positive integer")
    split = payload["split"]
    if not isinstance(split, str) or split not in {"development", "validation", "test"}:
        raise PermissionError("evaluation events may reference development, validation, or test splits only")


def _validate_randomized_batch_selection(subject_id: str, payload: dict[str, Any]) -> None:
    required = {
        "assignment_id", "assignment_event_sha256", "assigned_action",
        "action_implementation_sha256", "selection_implementation_sha256",
        "initial_state_sha256", "eligible_record_set_sha256", "pool_id",
        "governance_snapshot_id", "store_generation", "authorization_binding_sha256",
        "plan_id", "plan_sha256", "batch_id", "route", "split", "token_budget",
        "effective_tokens", "selected_record_bindings",
    }
    if set(payload) != required:
        raise ValueError("randomized batch selection has an unsupported field set")
    for key in (
        "assignment_event_sha256", "action_implementation_sha256", "selection_implementation_sha256",
        "initial_state_sha256", "eligible_record_set_sha256", "authorization_binding_sha256", "plan_sha256",
    ):
        if not isinstance(payload[key], str) or re.fullmatch(r"[0-9a-f]{64}", payload[key]) is None:
            raise ValueError(f"randomized batch selection has an invalid {key}")
    for key in (
        "assignment_id", "assigned_action", "pool_id", "governance_snapshot_id", "plan_id", "batch_id", "route",
    ):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"randomized batch selection requires a nonempty {key}")
    if (subject_id != "urn:newera:rag7:randomized-selection:" + payload["assignment_id"]
            or payload["split"] != "train"):
        raise PermissionError("randomized selection subject or training split is invalid")
    for key in ("store_generation", "token_budget", "effective_tokens"):
        if isinstance(payload[key], bool) or not isinstance(payload[key], int) or payload[key] < 0:
            raise ValueError(f"randomized batch selection {key} must be a nonnegative integer")
    if payload["token_budget"] < 1 or payload["effective_tokens"] < 1:
        raise ValueError("randomized batch selection requires a positive token budget and selection")
    rows = payload["selected_record_bindings"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("randomized selection requires exact selected-record bindings")
    identifiers: list[str] = []
    total_tokens = 0
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"record_id", "content_sha256", "effective_tokens"}
                or not isinstance(row["record_id"], str) or not row["record_id"]
                or not isinstance(row["content_sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", row["content_sha256"]) is None
                or isinstance(row["effective_tokens"], bool) or not isinstance(row["effective_tokens"], int)
                or row["effective_tokens"] <= 0):
            raise ValueError("randomized selection contains a malformed record binding")
        identifiers.append(row["record_id"])
        total_tokens += row["effective_tokens"]
    if (identifiers != sorted(set(identifiers)) or total_tokens != payload["effective_tokens"]
            or total_tokens > payload["token_budget"]):
        raise PermissionError("randomized selection is duplicated, miscounted, or over budget")


def _validate_source_revision_bindings(event_type: str, payload: dict[str, Any]) -> None:
    """Validate receipt-attached source revision identities without copying source text."""
    bindings = payload.get("source_revision_bindings")
    if bindings is None:
        return
    if event_type not in {
        "batch_reserved", "batch_read", "optimizer_update_started",
        "optimizer_update_committed", "checkpoint_saved", "recovery_action_recorded",
    }:
        raise ValueError("source revision bindings are valid only on training receipt events")
    record_ids = payload.get("record_ids")
    if (not isinstance(record_ids, list) or not record_ids
            or not all(isinstance(item, str) and item for item in record_ids)
            or record_ids != sorted(set(record_ids))):
        raise ValueError("source revision bindings require sorted unique record_ids")
    if not isinstance(bindings, list) or len(bindings) != len(record_ids):
        raise ValueError("source revision bindings must cover every receipt record exactly once")
    required = {
        "record_id", "dataset_id", "upstream_revision", "split", "content_sha256", "source_revision_id",
    }
    bound_record_ids = []
    for binding in bindings:
        if not isinstance(binding, dict) or set(binding) != required:
            raise ValueError("source revision binding fields do not match the fixed schema")
        for key in ("record_id", "dataset_id", "upstream_revision", "split"):
            if not isinstance(binding[key], str) or not binding[key]:
                raise ValueError(f"source revision binding requires a nonempty {key}")
        content_sha256 = binding["content_sha256"]
        if (not isinstance(content_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", content_sha256) is None):
            raise ValueError("source revision binding content_sha256 is malformed")
        identity = {key: binding[key] for key in (
            "record_id", "dataset_id", "upstream_revision", "split", "content_sha256",
        )}
        expected = "urn:newera:rag7:source-revision:" + hashlib.sha256(_canonical(identity)).hexdigest()
        if binding["source_revision_id"] != expected:
            raise ValueError("source revision ID does not match its immutable record binding")
        bound_record_ids.append(binding["record_id"])
    if bound_record_ids != record_ids:
        raise ValueError("source revision binding record IDs differ from the receipt scope")


@dataclass(frozen=True)
class RAG7Event:
    """One immutable assertion/action event with transaction and optional valid time."""

    event_type: str
    subject_id: str
    trace_id: str
    actor: str
    recorded_at_utc: str
    payload: dict[str, Any]
    valid_from_utc: str | None = None
    valid_until_utc: str | None = None
    event_id: str = field(init=False)
    payload_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError("unsupported RAG7 event type")
        for name in ("subject_id", "trace_id", "actor"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not isinstance(self.payload, dict):
            raise TypeError("RAG7 event payload must be a JSON object")
        _check_payload(self.payload)
        if self.event_type == "evaluation_completed":
            _validate_evaluation_event(self.subject_id, self.payload)
        if self.event_type == "randomized_batch_selected":
            _validate_randomized_batch_selection(self.subject_id, self.payload)
        _validate_source_revision_bindings(self.event_type, self.payload)
        encoded_payload = _canonical(self.payload)
        payload_sha256 = hashlib.sha256(encoded_payload).hexdigest()
        recorded = _utc(self.recorded_at_utc, "recorded_at_utc")
        valid_from = _utc(self.valid_from_utc, "valid_from_utc") if self.valid_from_utc else None
        valid_until = _utc(self.valid_until_utc, "valid_until_utc") if self.valid_until_utc else None
        if valid_from and valid_until and valid_until <= valid_from:
            raise ValueError("valid_until_utc must be later than valid_from_utc")
        identity = {
            "event_type": self.event_type,
            "subject_id": self.subject_id,
            "trace_id": self.trace_id,
            "actor": self.actor,
            "recorded_at_utc": recorded,
            "valid_from_utc": valid_from,
            "valid_until_utc": valid_until,
            "payload_sha256": payload_sha256,
        }
        event_id = "urn:newera:rag7:event:" + hashlib.sha256(_canonical(identity)).hexdigest()
        object.__setattr__(self, "recorded_at_utc", recorded)
        object.__setattr__(self, "valid_from_utc", valid_from)
        object.__setattr__(self, "valid_until_utc", valid_until)
        object.__setattr__(self, "payload_sha256", payload_sha256)
        object.__setattr__(self, "event_id", event_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "subject_id": self.subject_id,
            "trace_id": self.trace_id,
            "actor": self.actor,
            "recorded_at_utc": self.recorded_at_utc,
            "valid_from_utc": self.valid_from_utc,
            "valid_until_utc": self.valid_until_utc,
            "payload": self.payload,
            "payload_sha256": self.payload_sha256,
        }


def temporal_status(event: RAG7Event | dict[str, Any], *,
                    knowledge_time_utc: str, valid_time_utc: str) -> str:
    """Return what was knowable and temporally valid without inventing missing dates."""
    row = event.to_dict() if isinstance(event, RAG7Event) else event
    known_at = _utc(knowledge_time_utc, "knowledge_time_utc")
    valid_at = _utc(valid_time_utc, "valid_time_utc")
    if row["recorded_at_utc"] > known_at:
        return "not_yet_observed"
    valid_from = row.get("valid_from_utc")
    valid_until = row.get("valid_until_utc")
    if valid_from is None and valid_until is None:
        return "valid_time_unspecified"
    if valid_from is None:
        return "validity_unknown_start"
    if valid_at < valid_from:
        return "not_yet_valid"
    if valid_until is not None and valid_at >= valid_until:
        return "expired"
    return "valid"


class RAG7EventLedger:
    """SQLite event sink. It records evidence state but never grants data access."""

    def __init__(self, connection: sqlite3.Connection, *, initialize: bool = True):
        self.connection = connection
        if initialize:
            self.connection.executescript(DDL)
        else:
            # Read-only query processes must not execute schema DDL as a side effect.
            self.connection.execute("SELECT 1 FROM rag7_events LIMIT 0")

    def append(self, event: RAG7Event) -> str:
        if self.connection.in_transaction is False:
            self.connection.execute("BEGIN IMMEDIATE")
            own_transaction = True
        else:
            own_transaction = False
        try:
            encoded = _canonical(event.payload).decode("utf-8")
            existing = self.connection.execute(
                "SELECT event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,"
                "valid_until_utc,payload_json,payload_sha256 FROM rag7_events WHERE event_id=?",
                (event.event_id,),
            ).fetchone()
            expected = (
                event.event_type, event.subject_id, event.trace_id, event.actor,
                event.recorded_at_utc, event.valid_from_utc, event.valid_until_utc,
                encoded, event.payload_sha256,
            )
            if existing is not None:
                if tuple(existing) != expected:
                    raise ValueError("RAG7 event identity collision")
                if own_transaction:
                    self.connection.commit()
                return event.event_id
            self.connection.execute(
                "INSERT INTO rag7_events VALUES(?,?,?,?,?,?,?,?,?,?)",
                (event.event_id, event.event_type, event.subject_id, event.trace_id, event.actor,
                 event.recorded_at_utc, event.valid_from_utc, event.valid_until_utc,
                 encoded, event.payload_sha256),
            )
            if own_transaction:
                self.connection.commit()
            return event.event_id
        except BaseException:
            if own_transaction:
                self.connection.rollback()
            raise

    def events_as_of(self, *, knowledge_time_utc: str,
                     valid_time_utc: str) -> list[dict[str, Any]]:
        known_at = _utc(knowledge_time_utc, "knowledge_time_utc")
        valid_at = _utc(valid_time_utc, "valid_time_utc")
        cursor = self.connection.execute(
            "SELECT * FROM rag7_events WHERE recorded_at_utc<=? "
            "ORDER BY recorded_at_utc,event_id",
            (known_at,),
        )
        column_names = [column[0] for column in cursor.description]
        rows = cursor.fetchall()
        result = []
        for row in rows:
            row = dict(zip(column_names, row, strict=True))
            payload = json.loads(row["payload_json"])
            if hashlib.sha256(_canonical(payload)).hexdigest() != row["payload_sha256"]:
                raise ValueError("RAG7 event payload hash mismatch")
            event = {
                "event_id": row["event_id"],
                "event_type": row["event_type"],
                "subject_id": row["subject_id"],
                "trace_id": row["trace_id"],
                "actor": row["actor"],
                "recorded_at_utc": row["recorded_at_utc"],
                "valid_from_utc": row["valid_from_utc"],
                "valid_until_utc": row["valid_until_utc"],
                "payload": payload,
                "payload_sha256": row["payload_sha256"],
            }
            event["temporal_status"] = temporal_status(
                event, knowledge_time_utc=known_at, valid_time_utc=valid_at,
            )
            result.append(event)
        return result
