"""Append-only mission decision/transition ledger for RAG7-39 experiments."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from .controller import compile_mission_action, verify_action_certificate

LEDGER_SCHEMA_VERSION = "newera-rag7-mission-ledger-v1"
EVENT_SCHEMA_VERSION = "newera-rag7-mission-ledger-event-v1"
OUTCOME_SCHEMA_VERSION = "newera-rag7-mission-action-outcome-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ZERO_HASH = "0" * 64

DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS mission_heads (
    mission_id TEXT PRIMARY KEY,
    sequence INTEGER NOT NULL,
    state_revision INTEGER NOT NULL,
    state_sha256 TEXT NOT NULL,
    state_json TEXT NOT NULL,
    last_event_sha256 TEXT NOT NULL,
    terminal INTEGER NOT NULL CHECK(terminal IN (0,1))
);
CREATE TABLE IF NOT EXISTS mission_events (
    mission_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('decision','transition')),
    from_revision INTEGER NOT NULL,
    to_revision INTEGER NOT NULL,
    from_state_sha256 TEXT NOT NULL,
    to_state_sha256 TEXT NOT NULL,
    from_state_json TEXT NOT NULL,
    to_state_json TEXT NOT NULL,
    action_certificate_json TEXT NOT NULL,
    action_certificate_sha256 TEXT NOT NULL,
    outcome_json TEXT NOT NULL,
    outcome_sha256 TEXT NOT NULL,
    previous_event_sha256 TEXT NOT NULL,
    event_sha256 TEXT NOT NULL UNIQUE,
    PRIMARY KEY(mission_id,sequence)
);
CREATE TRIGGER IF NOT EXISTS mission_events_no_update BEFORE UPDATE ON mission_events
BEGIN SELECT RAISE(ABORT,'mission events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS mission_events_no_delete BEFORE DELETE ON mission_events
BEGIN SELECT RAISE(ABORT,'mission events are append-only'); END;
"""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(value: Any) -> str:
    payload = value if isinstance(value, bytes) else canonical_json(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_state(state: Any) -> tuple[str, int, str]:
    if not isinstance(state, dict) or state.get("schema_version") != "newera-rag7-governed-model-mission-state-v1":
        raise ValueError("unsupported mission state")
    mission_id = state.get("mission_id")
    revision = state.get("revision")
    if not isinstance(mission_id, str) or not mission_id:
        raise ValueError("mission state requires a stable mission ID")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise ValueError("mission revision must be a nonnegative integer")
    return mission_id, revision, sha256(state)


def make_synthetic_outcome(
    *, action: str, state: dict[str, Any], next_state: dict[str, Any], details: dict[str, Any],
) -> dict[str, Any]:
    """Build an explicitly synthetic observation record for a fixture transition."""
    _, _, from_digest = _validate_state(state)
    _, _, to_digest = _validate_state(next_state)
    body = {
        "schema_version": OUTCOME_SCHEMA_VERSION,
        "action": action,
        "evidence_class": "synthetic_fixture_observation",
        "state_sha256": from_digest,
        "next_state_sha256": to_digest,
        "external_side_effects_performed": False,
        "details": details,
    }
    return {**body, "outcome_sha256": sha256(body)}


def validate_outcome(
    action: str, state: dict[str, Any], next_state: dict[str, Any], outcome: dict[str, Any],
) -> None:
    mission_id, revision, state_digest = _validate_state(state)
    next_mission_id, next_revision, next_digest = _validate_state(next_state)
    if next_mission_id != mission_id or next_revision != revision + 1:
        raise ValueError("mission transitions must advance exactly one revision within one mission")
    if not isinstance(outcome, dict) or outcome.get("schema_version") != OUTCOME_SCHEMA_VERSION:
        raise ValueError("transition requires a versioned outcome observation")
    body = {key: value for key, value in outcome.items() if key != "outcome_sha256"}
    if outcome.get("outcome_sha256") != sha256(body):
        raise ValueError("outcome observation digest mismatch")
    if (outcome.get("action") != action
            or outcome.get("evidence_class") != "synthetic_fixture_observation"
            or outcome.get("external_side_effects_performed") is not False
            or outcome.get("state_sha256") != state_digest
            or outcome.get("next_state_sha256") != next_digest
            or not isinstance(outcome.get("details"), dict)):
        raise ValueError("outcome observation is detached from its action or state transition")
    details = outcome["details"]
    if action == "retrieve_authorized_data":
        retrieval = next_state["retrieval"]
        if (retrieval.get("status") != "complete"
                or not isinstance(retrieval.get("authorized_candidate_count"), int)
                or retrieval["authorized_candidate_count"] < 1
                or not isinstance(retrieval.get("pool_sha256"), str)
                or not _SHA256.fullmatch(retrieval["pool_sha256"])
                or details.get("pool_sha256") != retrieval["pool_sha256"]):
            raise ValueError("retrieval transition lacks a positive digest-bound train candidate pool")
    elif action == "compile_governed_course":
        course = next_state["course"]
        if (course.get("status") != "current"
                or not isinstance(course.get("plan_id"), str) or not course["plan_id"]
                or course.get("store_generation") != next_state["governance"].get("store_generation")
                or details.get("plan_id") != course.get("plan_id")):
            raise ValueError("course transition lacks a current generation-bound plan")
    elif action == "execute_next_batch":
        training = next_state["training"]
        checkpoint = next_state["bindings"].get("checkpoint_sha256")
        if (training.get("commit_state") != "committed"
                or training.get("checkpoint_status") != "saved"
                or not isinstance(checkpoint, str) or not _SHA256.fullmatch(checkpoint)
                or details.get("checkpoint_sha256") != checkpoint
                or not isinstance(details.get("synthetic_receipt_count"), int)
                or details["synthetic_receipt_count"] < 1):
            raise ValueError("batch outcome must bind a saved checkpoint and explicit fixture receipts")
    elif action == "evaluate_checkpoint":
        evaluation = next_state["evaluation"]
        checkpoint = next_state["bindings"].get("checkpoint_sha256")
        evaluation_event_id = next_state["bindings"].get("evaluation_event_id")
        if (evaluation.get("status") != "current"
                or evaluation.get("independence_status") != "independently_verified"
                or evaluation.get("checkpoint_sha256") != checkpoint
                or not isinstance(evaluation_event_id, str)
                or details.get("evaluation_event_id") != evaluation_event_id):
            raise ValueError("evaluation outcome is not current, independent, and checkpoint-bound")
    elif action == "propose_capability_graph_update":
        if (next_state["bindings"].get("graph_version") != state["bindings"].get("graph_version")
                or next_state["objective"].get("graph_proposal_eligible") is not False
                or not isinstance(details.get("proposal_id"), str) or not details["proposal_id"]
                or details.get("write_performed") is not False):
            raise ValueError("graph transition must record a reviewable proposal without mutating KGraph")
    else:
        raise ValueError(f"no transition reducer is registered for action {action!r}")


class MissionLedger:
    """Transactional append-only ledger for mission proposals and fixture transitions."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(DDL)

    def close(self) -> None:
        self.connection.close()
        self.path.chmod(0o600)

    def __enter__(self) -> "MissionLedger":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _head(self, mission_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM mission_heads WHERE mission_id=?", (mission_id,),
        ).fetchone()

    def _append(
        self, *, state: dict[str, Any], certificate: dict[str, Any], next_state: dict[str, Any],
        outcome: dict[str, Any], kind: str, terminal: bool,
    ) -> str:
        mission_id, revision, from_hash = _validate_state(state)
        next_id, next_revision, next_hash = _validate_state(next_state)
        if next_id != mission_id:
            raise ValueError("mission ID cannot change during a ledger event")
        if (not verify_action_certificate(state, certificate)
                or certificate != compile_mission_action(state)):
            raise PermissionError("mission decision certificate is invalid or detached from its state")
        certificate_text = canonical_json(certificate)
        certificate_hash = sha256(certificate_text.encode("utf-8"))
        state_text = canonical_json(state)
        next_text = canonical_json(next_state)
        outcome_text = canonical_json(outcome)
        outcome_hash = sha256(outcome_text.encode("utf-8"))
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            head = self._head(mission_id)
            if kind == "decision":
                if next_revision != revision or next_hash != from_hash:
                    raise ValueError("decision events cannot alter mission state")
                if head is None:
                    if revision != 0:
                        raise ValueError("a new mission must begin at revision zero")
                    sequence, previous_hash = 0, _ZERO_HASH
                    connection.execute(
                        "INSERT INTO mission_heads VALUES(?,?,?,?,?,?,0)",
                        (mission_id, -1, revision, from_hash, state_text, _ZERO_HASH),
                    )
                    head = self._head(mission_id)
                if head["state_revision"] != revision or head["state_sha256"] != from_hash:
                    raise PermissionError("decision is stale against the durable mission head")
                last = connection.execute(
                    "SELECT * FROM mission_events WHERE mission_id=? AND sequence=?",
                    (mission_id, head["sequence"]),
                ).fetchone() if head["sequence"] >= 0 else None
                if (last is not None and last["kind"] == "decision"
                        and last["from_state_sha256"] == from_hash
                        and last["action_certificate_sha256"] == certificate_hash):
                    connection.commit()
                    return last["event_sha256"]
                if head["terminal"]:
                    raise PermissionError("cannot append a decision to a terminal mission")
                sequence, previous_hash = head["sequence"] + 1, head["last_event_sha256"]
            else:
                if head is None or head["terminal"]:
                    raise PermissionError("transition requires a nonterminal durable mission head")
                if head["state_revision"] != revision or head["state_sha256"] != from_hash:
                    existing = connection.execute(
                        "SELECT event_sha256,to_state_sha256,outcome_sha256 FROM mission_events "
                        "WHERE mission_id=? AND kind='transition' AND from_state_sha256=? "
                        "AND action_certificate_sha256=?",
                        (mission_id, from_hash, certificate_hash),
                    ).fetchone()
                    if (existing is not None and existing["to_state_sha256"] == next_hash
                            and existing["outcome_sha256"] == outcome_hash):
                        connection.commit()
                        return existing["event_sha256"]
                    raise PermissionError("transition is stale or conflicting against the durable mission head")
                last = connection.execute(
                    "SELECT * FROM mission_events WHERE mission_id=? AND sequence=?",
                    (mission_id, head["sequence"]),
                ).fetchone()
                if (last is None or last["kind"] != "decision"
                        or last["from_state_sha256"] != from_hash
                        or last["action_certificate_sha256"] != certificate_hash):
                    raise PermissionError("transition has no immediately preceding matching action decision")
                sequence, previous_hash = head["sequence"] + 1, head["last_event_sha256"]

            body = {
                "schema_version": EVENT_SCHEMA_VERSION,
                "mission_id": mission_id,
                "sequence": sequence,
                "kind": kind,
                "from_revision": revision,
                "to_revision": next_revision,
                "from_state_sha256": from_hash,
                "to_state_sha256": next_hash,
                "action_certificate_sha256": certificate_hash,
                "outcome_sha256": outcome_hash,
                "previous_event_sha256": previous_hash,
            }
            event_hash = sha256(body)
            connection.execute(
                "INSERT INTO mission_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (mission_id, sequence, kind, revision, next_revision, from_hash, next_hash,
                 state_text, next_text, certificate_text, certificate_hash, outcome_text,
                 outcome_hash, previous_hash, event_hash),
            )
            connection.execute(
                "UPDATE mission_heads SET sequence=?,state_revision=?,state_sha256=?,state_json=?,"
                "last_event_sha256=?,terminal=? WHERE mission_id=?",
                (sequence, next_revision, next_hash, next_text, event_hash, int(terminal), mission_id),
            )
            connection.commit()
            return event_hash
        except BaseException:
            connection.rollback()
            raise

    def append_decision(self, state: dict[str, Any], certificate: dict[str, Any]) -> str:
        _validate_state(state)
        outcome = {
            "schema_version": "newera-rag7-mission-decision-observation-v1",
            "decision_only": True,
            "authorization_effect": "none",
            "side_effects_executed": False,
        }
        terminal = certificate.get("action") == "complete_mission"
        return self._append(
            state=state, certificate=certificate, next_state=state,
            outcome=outcome, kind="decision", terminal=terminal,
        )

    def append_transition(
        self, state: dict[str, Any], certificate: dict[str, Any], next_state: dict[str, Any],
        outcome: dict[str, Any],
    ) -> str:
        if (not verify_action_certificate(state, certificate)
                or certificate != compile_mission_action(state)):
            raise PermissionError("transition decision certificate is invalid")
        validate_outcome(certificate["action"], state, next_state, outcome)
        return self._append(
            state=state, certificate=certificate, next_state=next_state,
            outcome=outcome, kind="transition", terminal=False,
        )

    def integrity_check(self) -> str:
        row = self.connection.execute("PRAGMA integrity_check").fetchone()
        return str(row[0])
