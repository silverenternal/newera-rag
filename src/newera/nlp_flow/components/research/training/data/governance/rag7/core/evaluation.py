"""Hash-bound evaluation event production for already completed dev/validation runs."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .events import RAG7Event, RAG7EventLedger, _canonical, _utc


def _stable_file_sha256(path: Path) -> str:
    """Hash a regular non-symlink file and reject byte changes during the read."""
    if path.is_symlink():
        raise PermissionError("evaluation artifacts cannot be symbolic links")
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("evaluation artifact must be a regular file")
    descriptor = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        digest = hashlib.sha256()
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    before_signature = (before.st_dev, before.st_ino, before.st_size,
                        before.st_mtime_ns, before.st_ctime_ns)
    after_signature = (after.st_dev, after.st_ino, after.st_size,
                       after.st_mtime_ns, after.st_ctime_ns)
    if before_signature != after_signature:
        raise OSError("evaluation artifact changed while its digest was computed")
    return digest.hexdigest()


def _checkpoint_is_committed(connection: sqlite3.Connection, *, checkpoint_sha256: str,
                             checkpoint_step: int, evaluated_at_utc: str) -> bool:
    subject_id = "urn:newera:rag7:checkpoint:" + checkpoint_sha256
    rows = connection.execute(
        "SELECT event_id,trace_id,actor,recorded_at_utc,valid_from_utc,valid_until_utc,"
        "payload_json,payload_sha256 FROM rag7_events "
        "WHERE event_type='checkpoint_saved' AND subject_id=?",
        (subject_id,),
    ).fetchall()
    for row in rows:
        event_id, trace_id, actor, recorded_at, valid_from, valid_until, payload_json, payload_sha256 = row
        payload = json.loads(payload_json)
        if hashlib.sha256(_canonical(payload)).hexdigest() != payload_sha256:
            raise ValueError("checkpoint event payload hash mismatch")
        event = RAG7Event(
            event_type="checkpoint_saved", subject_id=subject_id, trace_id=trace_id,
            actor=actor, recorded_at_utc=recorded_at,
            valid_from_utc=valid_from, valid_until_utc=valid_until,
            payload=payload,
        )
        if event.event_id != event_id:
            raise ValueError("checkpoint event identity mismatch")
        if (payload.get("checkpoint_sha256") == checkpoint_sha256
                and type(payload.get("step")) is int
                and payload.get("step") == checkpoint_step
                and event.recorded_at_utc <= evaluated_at_utc):
            return True
    return False


def _existing_evaluation_id(connection: sqlite3.Connection, event: RAG7Event) -> str | None:
    """Make evaluation IDs immutable and retry-safe, independent of event timestamps."""
    rows = connection.execute(
        "SELECT event_id,trace_id,actor,recorded_at_utc,valid_from_utc,valid_until_utc,"
        "payload_json,payload_sha256 FROM rag7_events "
        "WHERE event_type='evaluation_completed' AND subject_id=?",
        (event.subject_id,),
    ).fetchall()
    if len(rows) > 1:
        raise ValueError("evaluation_id is already bound to multiple ledger events")
    for row in rows:
        event_id, trace_id, actor, recorded_at, valid_from, valid_until, payload_json, payload_sha256 = row
        payload = json.loads(payload_json)
        if hashlib.sha256(_canonical(payload)).hexdigest() != payload_sha256:
            raise ValueError("existing evaluation event payload hash mismatch")
        existing = RAG7Event(
            event_type="evaluation_completed", subject_id=event.subject_id, trace_id=trace_id,
            actor=actor, recorded_at_utc=recorded_at,
            valid_from_utc=valid_from, valid_until_utc=valid_until,
            payload=payload,
        )
        if existing.event_id != event_id:
            raise ValueError("existing evaluation event identity mismatch")
        if existing.payload != event.payload:
            raise PermissionError("evaluation_id is already bound to different result hashes")
        return existing.event_id
    return None


def record_evaluation_artifact(
    connection: sqlite3.Connection,
    *,
    evaluation_id: str,
    checkpoint_path: Path,
    checkpoint_step: int,
    evaluation_suite_id: str,
    evaluation_suite_path: Path,
    evaluation_config_path: Path,
    metrics_path: Path,
    split: str,
    trace_id: str,
    actor: str,
    recorded_at_utc: str,
) -> str:
    """Append hashes for a completed development/validation evaluation.

    Final/test evaluation is deliberately excluded from this local producer;
    it requires the separately frozen confirmatory protocol and authorization.
    No metric values, prompts, examples, or source text are copied to the ledger.
    """
    if split not in {"development", "validation"}:
        raise PermissionError("this producer accepts development or validation results only")
    if connection.in_transaction:
        raise RuntimeError("evaluation event recording requires an isolated durable transaction")
    if not isinstance(checkpoint_step, int) or isinstance(checkpoint_step, bool) or checkpoint_step < 1:
        raise ValueError("checkpoint_step must be a positive integer")
    for field, value in (("evaluation_id", evaluation_id),
                         ("evaluation_suite_id", evaluation_suite_id),
                         ("trace_id", trace_id), ("actor", actor)):
        if not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError(f"{field} must be a nonempty string of at most 256 characters")
    evaluated_at = _utc(recorded_at_utc, "recorded_at_utc")
    ledger = RAG7EventLedger(connection)
    checkpoint_sha256 = _stable_file_sha256(checkpoint_path)
    if not _checkpoint_is_committed(
            connection, checkpoint_sha256=checkpoint_sha256,
            checkpoint_step=checkpoint_step, evaluated_at_utc=evaluated_at):
        raise PermissionError("evaluation checkpoint has no prior matching committed RAG7 event")

    payload: dict[str, Any] = {
        "evaluation_id": evaluation_id,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_step": checkpoint_step,
        "evaluation_suite_id": evaluation_suite_id,
        "evaluation_suite_sha256": _stable_file_sha256(evaluation_suite_path),
        "evaluation_config_sha256": _stable_file_sha256(evaluation_config_path),
        "metrics_sha256": _stable_file_sha256(metrics_path),
        "split": split,
    }
    event = RAG7Event(
        event_type="evaluation_completed",
        subject_id="urn:newera:rag7:evaluation:" + evaluation_id,
        trace_id=trace_id,
        actor=actor,
        recorded_at_utc=evaluated_at,
        payload=payload,
    )
    # Serialize the immutable evaluation_id check and append. Without one write
    # lock, two processes could both observe no existing event and bind the same
    # ID to two different metric hashes.
    connection.execute("BEGIN IMMEDIATE")
    try:
        existing_event_id = _existing_evaluation_id(connection, event)
        if existing_event_id is not None:
            connection.commit()
            return existing_event_id
        event_id = ledger.append(event)
        connection.commit()
        return event_id
    except BaseException:
        if connection.in_transaction:
            connection.rollback()
        raise
