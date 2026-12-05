"""Append-only RAG7-39 ledger for content-free, independently checked observations."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any


LEDGER_SCHEMA_VERSION = "newera-rag7-mission-observation-ledger-v1"
EVENT_SCHEMA_VERSION = "newera-rag7-mission-observation-v1"
MISSION_ID = "rag7-40-live-provenance-revalidation"
ZERO_HASH = "0" * 64
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS mission_observation_heads (
    mission_id TEXT PRIMARY KEY,
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    event_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mission_observation_events (
    mission_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    observation_id TEXT NOT NULL UNIQUE,
    event_json TEXT NOT NULL,
    previous_event_sha256 TEXT NOT NULL,
    event_sha256 TEXT NOT NULL UNIQUE,
    PRIMARY KEY(mission_id, sequence)
);
CREATE TRIGGER IF NOT EXISTS mission_observation_events_no_update
BEFORE UPDATE ON mission_observation_events
BEGIN SELECT RAISE(ABORT,'mission observations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS mission_observation_events_no_delete
BEFORE DELETE ON mission_observation_events
BEGIN SELECT RAISE(ABORT,'mission observations are append-only'); END;
"""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _report_summary(report: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
    if report.get("schema_version") != "newera-rag7-live-provenance-revalidation-audit-v1":
        raise ValueError("unsupported live provenance audit report")
    query = report.get("query")
    live = report.get("live_revalidation")
    controls = report.get("controls")
    episodes = live.get("episode_results") if isinstance(live, dict) else None
    candidate_ids = report.get("retrieved_episode_ids")
    if (not isinstance(query, dict) or query.get("split") != "train"
            or query.get("route") != "causal_pretraining"
            or not isinstance(candidate_ids, list) or not isinstance(episodes, list)
            or not isinstance(controls, dict)):
        raise PermissionError("mission observation requires an exact train-only provenance audit")
    required_live_controls = {
        "governance_database_open_mode": "read-only",
        "source_payload_read": False,
        "final_test_opened": False,
        "optimizer_updates": 0,
        "training_actions_authorized": False,
    }
    if any(live.get(key) != value for key, value in required_live_controls.items()):
        raise PermissionError("mission observation requires a read-only, non-training live audit")
    required_controls = {
        "canonical_governance_open_mode": "read-only",
        "source_payload_read": False,
        "source_payload_returned": False,
        "final_test_opened": False,
        "optimizer_updates": 0,
        "model_mutation": False,
        "repair_effect_eligible_episodes": 0,
        "training_actions_authorized": False,
    }
    if any(controls.get(key) != value for key, value in required_controls.items()):
        raise PermissionError("mission observation cannot record an audit with training or payload effects")
    if any(not isinstance(row, dict) or row.get("training_action_authorized") is not False
           or row.get("repair_effect_eligible") is not False
           or row.get("source_payload_read") is not False for row in episodes):
        raise PermissionError("episode result attempts to claim training authorization or repair effect")
    source_manifest = report.get("episode_artifact_manifest_sha256")
    source_verification = report.get("episode_artifact_verification_sha256")
    if not _is_sha256(source_manifest) or not _is_sha256(source_verification):
        raise ValueError("live provenance audit lacks source artifact verification digests")
    if verification.get("status") not in {"pass", "fail"}:
        raise ValueError("mission observation requires an explicit independent verification result")
    if verification.get("report_sha256") != report.get("_report_sha256"):
        raise PermissionError("independent verification is detached from the audit report")

    status_counts: dict[str, int] = {}
    check_count = 0
    passed_check_count = 0
    for row in episodes:
        status = row.get("status")
        checks = row.get("checks")
        if not isinstance(status, str) or not isinstance(checks, dict):
            raise ValueError("live episode result has malformed status or check set")
        status_counts[status] = status_counts.get(status, 0) + 1
        check_count += len(checks)
        passed_check_count += sum(value is True for value in checks.values())

    return {
        "audit_status": report.get("status"),
        "audit_verification_status": verification["status"],
        "audit_verification_checks_passed": verification.get("checks_passed"),
        "audit_verification_checks_total": verification.get("checks_total"),
        "candidate_count": len(candidate_ids),
        "episode_count": len(episodes),
        "episode_status_counts": dict(sorted(status_counts.items())),
        "episode_check_count": check_count,
        "episode_checks_passed": passed_check_count,
        "snapshot_stable": live.get("stable_snapshot") is True,
        "generation_before": live.get("governance_generation_before"),
        "generation_after": live.get("governance_generation_after"),
        "data_version_before": live.get("sqlite_data_version_before"),
        "data_version_after": live.get("sqlite_data_version_after"),
        "source_manifest_sha256": source_manifest,
        "source_verification_sha256": source_verification,
        "effect_qualification": "not_assessed_provenance_only",
        "source_payload_read": False,
        "source_payload_returned": False,
        "final_test_opened": False,
        "optimizer_updates": 0,
        "model_mutation": False,
        "training_actions_authorized": False,
    }


def append_live_revalidation_observation(
    ledger_path: Path,
    *,
    report: dict[str, Any],
    report_sha256: str,
    verification: dict[str, Any],
    verification_sha256: str,
    audit_manifest_sha256: str,
    recorded_at_utc: str | None = None,
    data_root: Path,
) -> dict[str, Any]:
    """Append a post-audit observation; this records evidence, never a controller action."""
    for name, value in (
        ("report_sha256", report_sha256),
        ("verification_sha256", verification_sha256),
        ("audit_manifest_sha256", audit_manifest_sha256),
    ):
        if not _is_sha256(value):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    report_for_validation = {**report, "_report_sha256": report_sha256}
    summary = _report_summary(report_for_validation, verification)
    observation_id = digest({
        "mission_id": MISSION_ID,
        "report_sha256": report_sha256,
        "verification_sha256": verification_sha256,
        "audit_manifest_sha256": audit_manifest_sha256,
    })
    if recorded_at_utc is None:
        recorded_at_utc = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    try:
        parsed_time = datetime.fromisoformat(recorded_at_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("recorded_at_utc must be an ISO-8601 timestamp") from error
    if parsed_time.tzinfo is None:
        raise ValueError("recorded_at_utc must include a timezone")

    data_root = data_root.resolve(strict=True)
    if ledger_path.is_symlink():
        raise PermissionError("mission observation ledger cannot be a symlink")
    parent = ledger_path.parent.resolve(strict=True)
    path = parent / ledger_path.name
    if not parent.is_relative_to(data_root) or (path.exists() and not path.resolve().is_relative_to(data_root)):
        raise PermissionError("mission observation ledger must remain inside the private data root")
    parent.chmod(0o700)

    connection = sqlite3.connect(path, isolation_level=None, timeout=30.0)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript(DDL)
        connection.execute("BEGIN IMMEDIATE")
        try:
            existing = connection.execute(
                "SELECT event_json FROM mission_observation_events WHERE observation_id=?",
                (observation_id,),
            ).fetchone()
            if existing is not None:
                event = json.loads(existing["event_json"])
                connection.commit()
                return event
            head = connection.execute(
                "SELECT sequence,event_sha256 FROM mission_observation_heads WHERE mission_id=?",
                (MISSION_ID,),
            ).fetchone()
            sequence = 0 if head is None else int(head["sequence"]) + 1
            previous_hash = ZERO_HASH if head is None else str(head["event_sha256"])
            body = {
                "schema_version": EVENT_SCHEMA_VERSION,
                "mission_id": MISSION_ID,
                "sequence": sequence,
                "event_kind": "post_audit_live_provenance_observation",
                "observation_id": observation_id,
                "report_sha256": report_sha256,
                "verification_sha256": verification_sha256,
                "audit_manifest_sha256": audit_manifest_sha256,
                "previous_event_sha256": previous_hash,
                "recorded_at_utc": recorded_at_utc,
                "observation": summary,
                "controller_action_executed": False,
                "model_mutation": False,
                "authorization_effect": "none",
            }
            event_hash = digest(body)
            event = {**body, "event_sha256": event_hash}
            connection.execute(
                "INSERT INTO mission_observation_events VALUES(?,?,?,?,?,?)",
                (MISSION_ID, sequence, observation_id, canonical_bytes(event).decode("utf-8"),
                 previous_hash, event_hash),
            )
            if head is None:
                connection.execute(
                    "INSERT INTO mission_observation_heads VALUES(?,?,?)",
                    (MISSION_ID, sequence, event_hash),
                )
            else:
                connection.execute(
                    "UPDATE mission_observation_heads SET sequence=?,event_sha256=? WHERE mission_id=?",
                    (sequence, event_hash, MISSION_ID),
                )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    finally:
        connection.close()
    path.chmod(0o600)
    return event
