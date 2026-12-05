"""Append-only delivery ledger and SQLite fencing around GPU update/checkpoint commits."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator
from datetime import UTC, datetime

from .contracts import canonical_json, make_update_receipt, sha256
from .contracts import validate_evidence_bundle, validate_training_plan
from ..rag7.core.events import RAG7Event, RAG7EventLedger
from ..runtime.context import current_runtime_context

RAG5_DDL = """
CREATE TABLE IF NOT EXISTS rag5_objects (
  object_id TEXT PRIMARY KEY, object_kind TEXT NOT NULL, payload_json TEXT NOT NULL,
  payload_sha256 TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'current', created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rag5_object_dependencies (
  object_id TEXT NOT NULL REFERENCES rag5_objects(object_id), dependency_key TEXT NOT NULL,
  dependency_version TEXT NOT NULL, PRIMARY KEY(object_id,dependency_key));
CREATE INDEX IF NOT EXISTS rag5_dependencies_by_key ON rag5_object_dependencies(dependency_key);
CREATE TABLE IF NOT EXISTS rag5_dependency_versions (
  dependency_key TEXT PRIMARY KEY, version TEXT NOT NULL, generation INTEGER NOT NULL,
  updated_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rag5_changes (
  event_id TEXT PRIMARY KEY, dependency_key TEXT NOT NULL, prior_version TEXT,
  new_version TEXT NOT NULL, change_kind TEXT NOT NULL, payload_json TEXT NOT NULL,
  created_at_utc TEXT NOT NULL, generation INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS rag5_receipts (
  receipt_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL, batch_id TEXT NOT NULL,
  sequence INTEGER NOT NULL, state TEXT NOT NULL, payload_json TEXT NOT NULL,
  payload_sha256 TEXT NOT NULL, created_at_utc TEXT NOT NULL,
  UNIQUE(plan_id,batch_id,sequence));
CREATE INDEX IF NOT EXISTS rag5_receipts_by_batch ON rag5_receipts(plan_id,batch_id,sequence);
CREATE TABLE IF NOT EXISTS rag5_checkpoint_bindings (
  checkpoint_path TEXT PRIMARY KEY, plan_id TEXT NOT NULL, batch_id TEXT NOT NULL,
  checkpoint_sha256 TEXT NOT NULL, sidecar_sha256 TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rag5_execution_bindings (
  binding_id TEXT PRIMARY KEY, profile_sha256 TEXT NOT NULL UNIQUE,
  payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rag5_execution_attempts (
  binding_id TEXT NOT NULL REFERENCES rag5_execution_bindings(binding_id),
  profile_sha256 TEXT NOT NULL, arm TEXT NOT NULL, plan_id TEXT NOT NULL,
  batch_id TEXT NOT NULL, record_id TEXT NOT NULL, effective_targets INTEGER NOT NULL,
  created_at_utc TEXT NOT NULL, PRIMARY KEY(profile_sha256,arm), UNIQUE(plan_id,batch_id));
CREATE TABLE IF NOT EXISTS rag5_randomized_selection_attempts (
  selection_event_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL UNIQUE,
  plan_id TEXT NOT NULL, batch_id TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS rag5_execution_bindings_no_update BEFORE UPDATE ON rag5_execution_bindings
 BEGIN SELECT RAISE(ABORT,'execution bindings are immutable'); END;
CREATE TRIGGER IF NOT EXISTS rag5_execution_bindings_no_delete BEFORE DELETE ON rag5_execution_bindings
 BEGIN SELECT RAISE(ABORT,'execution bindings are immutable'); END;
CREATE TRIGGER IF NOT EXISTS rag5_execution_attempts_no_update BEFORE UPDATE ON rag5_execution_attempts
 BEGIN SELECT RAISE(ABORT,'execution attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS rag5_execution_attempts_no_delete BEFORE DELETE ON rag5_execution_attempts
 BEGIN SELECT RAISE(ABORT,'execution attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS rag5_randomized_selection_attempts_no_update
 BEFORE UPDATE ON rag5_randomized_selection_attempts
 BEGIN SELECT RAISE(ABORT,'randomized selection attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS rag5_randomized_selection_attempts_no_delete
 BEFORE DELETE ON rag5_randomized_selection_attempts
 BEGIN SELECT RAISE(ABORT,'randomized selection attempts are immutable'); END;
"""

def _workspace_root() -> Path:
    return current_runtime_context().require_project_root()


def delivery_code_sha256() -> str:
    """Bind the complete local NewEra Python tree and both delivery entry points."""
    root = _workspace_root()
    paths = sorted((root / "src/newera").rglob("*.py")) + [
        root / "project/scripts/data/corpus/rag5/state/prepare_real_delivery.py",
        root / "project/scripts/data/corpus/rag5/state/execute_real_delivery.py",
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def validate_execution_binding(binding: dict[str, Any]) -> None:
    """Validate a two-arm, one-attempt-per-arm delivery binding."""
    keys = {"schema_version", "profile_sha256", "protocol_sha256", "preparation_path", "preparation_sha256",
            "governance_snapshot_id", "store_generation", "code_sha256", "arms", "binding_id"}
    if not isinstance(binding, dict) or set(binding) != keys:
        raise ValueError("execution binding has an unsupported field set")
    if binding["schema_version"] != "newera-rag5-real-delivery-binding-v1":
        raise ValueError("unsupported execution binding schema")
    for key in ("profile_sha256", "protocol_sha256", "preparation_sha256", "code_sha256"):
        if not isinstance(binding[key], str) or re.fullmatch(r"[0-9a-f]{64}", binding[key]) is None:
            raise ValueError(f"execution binding has invalid digest: {key}")
    if (not isinstance(binding["governance_snapshot_id"], str) or not binding["governance_snapshot_id"]
            or not isinstance(binding["store_generation"], int) or isinstance(binding["store_generation"], bool)
            or binding["store_generation"] < 0):
        raise ValueError("execution binding lacks a governance snapshot or generation")
    preparation_path = binding["preparation_path"]
    if (not isinstance(preparation_path, str) or not preparation_path.startswith(".data/")
            or Path(preparation_path).is_absolute() or ".." in Path(preparation_path).parts):
        raise ValueError("execution binding preparation path is invalid")
    arms = binding["arms"]
    if not isinstance(arms, list) or len(arms) != 2:
        raise ValueError("execution binding requires exactly two source arms")
    for arm, expected in zip(arms, ("source_code", "engineering_text"), strict=True):
        if (not isinstance(arm, dict) or set(arm) != {"id", "record_id", "content_sha256", "snapshot_id", "snapshot_path",
                                                      "snapshot_sha256", "effective_targets"}
                or arm.get("id") != expected or arm.get("effective_targets") != 510
                or not all(isinstance(arm.get(k), str) and arm[k] for k in ("record_id", "snapshot_id"))
                or not isinstance(arm.get("snapshot_path"), str) or not arm["snapshot_path"].startswith(".data/")
                or ".." in Path(arm["snapshot_path"]).parts
                or any(not isinstance(arm.get(k), str) or re.fullmatch(r"[0-9a-f]{64}", arm[k]) is None
                       for k in ("content_sha256", "snapshot_sha256"))):
            raise ValueError("execution binding has an invalid source arm")
    if arms[0]["record_id"] == arms[1]["record_id"]:
        raise ValueError("execution binding source arms must use distinct records")
    identity = {key: value for key, value in binding.items() if key != "binding_id"}
    if binding["binding_id"] != "urn:newera:rag5:execution:" + sha256(identity):
        raise ValueError("execution binding content digest does not match")

TRANSITIONS = {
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


class RAG5Ledger:
    """Extend the authoritative SQLite event ledger with content-addressed RAG5 objects."""

    def __init__(self, connection: sqlite3.Connection, *,
                 live_batch_authorizer: Callable[[dict[str, Any], dict[str, Any], list[str],
                                                   dict[str, Any] | None], None] | None = None,
                 initialize: bool = True):
        self.connection = connection
        self.live_batch_authorizer = live_batch_authorizer
        if initialize:
            self.connection.executescript(RAG5_DDL)
        else:
            for table in (
                "rag5_objects", "rag5_object_dependencies", "rag5_dependency_versions",
                "rag5_changes", "rag5_receipts", "rag5_checkpoint_bindings",
                "rag5_execution_bindings", "rag5_execution_attempts",
            ):
                self.connection.execute(f"SELECT 1 FROM {table} LIMIT 0")
        self.rag7_events = RAG7EventLedger(connection, initialize=initialize)

    def _record_rag7_event(self, *, event_type: str, subject_id: str, trace_id: str,
                           recorded_at_utc: str, payload: dict[str, Any]) -> str:
        event = RAG7Event(
            event_type=event_type,
            subject_id=subject_id,
            trace_id=trace_id,
            actor="rag5-ledger",
            recorded_at_utc=recorded_at_utc,
            payload=payload,
        )
        return self.rag7_events.append(event)

    def register_execution_binding(self, binding: dict[str, Any]) -> None:
        """Freeze one exact delivery binding for a profile without permitting replacement."""
        validate_execution_binding(binding)
        if self.connection.in_transaction:
            raise RuntimeError("execution binding registration requires its own durable transaction")
        encoded = canonical_json(binding).decode("utf-8")
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            existing = self.connection.execute(
                "SELECT binding_id,payload_sha256 FROM rag5_execution_bindings WHERE profile_sha256=?",
                (binding["profile_sha256"],),
            ).fetchone()
            if existing is None:
                self.connection.execute(
                    "INSERT INTO rag5_execution_bindings VALUES(?,?,?,?,?)",
                    (binding["binding_id"], binding["profile_sha256"], encoded, digest,
                     datetime.now(UTC).isoformat(timespec="seconds")),
                )
            elif existing["binding_id"] != binding["binding_id"] or existing["payload_sha256"] != digest:
                raise PermissionError("this local profile already has a different immutable execution binding")
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def _claim_execution_attempt(self, binding_id: str, arm_id: str,
                                 plan: dict[str, Any], batch_id: str) -> dict[str, Any]:
        """Durably consume one arm's attempt before taking the optimizer fence.

        A crash or failed recheck consumes the attempt. This avoids reusing a budget
        after an optimizer step whose durable outcome is unknown.
        """
        if self.connection.in_transaction:
            raise RuntimeError("execution attempt must be claimed in a separate durable transaction")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT payload_json,payload_sha256 FROM rag5_execution_bindings WHERE binding_id=?",
                (binding_id,),
            ).fetchone()
            if row is None or hashlib.sha256(row["payload_json"].encode("utf-8")).hexdigest() != row["payload_sha256"]:
                raise PermissionError("execution binding is missing or corrupted")
            binding = json.loads(row["payload_json"])
            validate_execution_binding(binding)
            arm = next((item for item in binding["arms"] if item["id"] == arm_id), None)
            current_plan, _bundle = self.load_plan(plan["plan_id"])
            receipt = self.last_receipt(plan["plan_id"], batch_id)
            if (arm is None or current_plan != plan or plan["snapshot_id"] != arm["snapshot_id"]
                    or plan["record_ids"] != [arm["record_id"]] or plan["max_tokens"] != 510
                    or receipt is None or receipt["state"] != "read"
                    or receipt["record_ids"] != [arm["record_id"]] or receipt["effective_targets"] != 510
                    or binding["store_generation"] != self._generation()
                    or binding["code_sha256"] != delivery_code_sha256()):
                raise PermissionError("execution attempt differs from the frozen source, code or budget")
            self.connection.execute(
                "INSERT INTO rag5_execution_attempts VALUES(?,?,?,?,?,?,?,?)",
                (binding_id, binding["profile_sha256"], arm_id, plan["plan_id"], batch_id,
                 arm["record_id"], 510, datetime.now(UTC).isoformat(timespec="seconds")),
            )
            self.connection.commit()
            return {"binding_id": binding_id, "profile_sha256": binding["profile_sha256"],
                    "protocol_sha256": binding["protocol_sha256"], "arm": arm_id,
                    "plan_id": plan["plan_id"], "batch_id": batch_id, "record_id": arm["record_id"],
                    "effective_targets": 510, "binding": binding}
        except sqlite3.IntegrityError as error:
            self.connection.rollback()
            raise PermissionError("execution arm or batch has already consumed its one allowed attempt") from error
        except BaseException:
            self.connection.rollback()
            raise

    def _claim_randomized_selection(self, event_id: str, assignment_ledger_path: Path,
                                    plan: dict[str, Any],
                                    batch_id: str) -> dict[str, Any]:
        """Consume an exact randomized selection before entering the optimizer fence."""
        from ..rag7.research.ablation.randomized_training import (
            randomized_training_implementation_sha256,
            verify_assignment_reference,
        )

        if self.connection.in_transaction:
            raise RuntimeError("randomized selection attempt must be claimed in its own durable transaction")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,valid_until_utc,"
                "payload_json,payload_sha256 FROM rag7_events WHERE event_id=?", (event_id,),
            ).fetchone()
            if row is None or row["event_type"] != "randomized_batch_selected":
                raise PermissionError("optimizer fence references no persisted randomized selection")
            payload = json.loads(row["payload_json"])
            if hashlib.sha256(canonical_json(payload)).hexdigest() != row["payload_sha256"]:
                raise PermissionError("randomized selection event payload hash is invalid")
            event = RAG7Event(
                event_type=row["event_type"], subject_id=row["subject_id"], trace_id=row["trace_id"],
                actor=row["actor"], recorded_at_utc=row["recorded_at_utc"], payload=payload,
                valid_from_utc=row["valid_from_utc"], valid_until_utc=row["valid_until_utc"],
            )
            if (event.event_id != event_id or payload["plan_id"] != plan["plan_id"]
                    or payload["plan_sha256"] != sha256(plan) or payload["batch_id"] != batch_id
                    or payload["route"] != plan["route"] or payload["split"] != "train"
                    or payload["selection_implementation_sha256"]
                    != randomized_training_implementation_sha256()):
                raise PermissionError("randomized selection differs from the frozen plan or current adapter")
            verify_assignment_reference(
                assignment_ledger_path, payload["assignment_id"], payload["assignment_event_sha256"],
            )
            current_plan, bundle = self.load_plan(plan["plan_id"])
            batch = next((item for item in current_plan["batches"] if item["batch_id"] == batch_id), None)
            receipt = self.last_receipt(plan["plan_id"], batch_id)
            selected_ids = [item["record_id"] for item in payload["selected_record_bindings"]]
            if (current_plan != plan or batch is None or selected_ids != batch["record_ids"]
                    or bundle.get("split") != "train" or receipt is None or receipt["state"] != "read"
                    or receipt["record_ids"] != selected_ids
                    or receipt["effective_targets"] != payload["effective_tokens"]):
                raise PermissionError("randomized selection does not match the exact reserved and read batch")
            self.connection.execute(
                "INSERT INTO rag5_randomized_selection_attempts VALUES(?,?,?,?,?)",
                (event_id, payload["assignment_id"], plan["plan_id"], batch_id,
                 datetime.now(UTC).isoformat(timespec="seconds")),
            )
            self.connection.commit()
            return payload
        except sqlite3.IntegrityError as error:
            self.connection.rollback()
            raise PermissionError("randomized assignment or training batch already consumed its optimizer attempt") from error
        except BaseException:
            self.connection.rollback()
            raise

    def _randomized_selection_exists(self, plan_id: str, batch_id: str) -> bool:
        rows = self.connection.execute(
            "SELECT payload_json FROM rag7_events WHERE event_type='randomized_batch_selected'"
        ).fetchall()
        return any((payload := json.loads(row[0])).get("plan_id") == plan_id
                   and payload.get("batch_id") == batch_id for row in rows)

    def put_object(self, object_id: str, kind: str, payload: dict[str, Any],
                   dependencies: dict[str, str]) -> None:
        if not object_id or not kind or not isinstance(payload, dict) or not dependencies:
            raise ValueError("RAG5 object needs identity, kind, payload, and dependencies")
        encoded = canonical_json(payload).decode("utf-8")
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        created = payload.get("created_at_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        existing = self.connection.execute(
            "SELECT object_kind,payload_sha256 FROM rag5_objects WHERE object_id=?", (object_id,),
        ).fetchone()
        if existing is not None:
            if existing["object_kind"] != kind or existing["payload_sha256"] != digest:
                raise ValueError("immutable RAG5 object identity collision")
            return
        self.check_versions(dependencies)
        self.connection.execute(
            "INSERT INTO rag5_objects(object_id,object_kind,payload_json,payload_sha256,status,created_at_utc) "
            "VALUES(?,?,?,?,?,?)", (object_id, kind, encoded, digest, "current", created),
        )
        self.connection.executemany(
            "INSERT INTO rag5_object_dependencies VALUES(?,?,?)",
            [(object_id, key, version) for key, version in sorted(dependencies.items())],
        )
        self.connection.execute(
            "INSERT INTO rag5_dependency_versions VALUES(?,?,?,?) "
            "ON CONFLICT(dependency_key) DO UPDATE SET version=excluded.version,"
            "generation=excluded.generation,updated_at_utc=excluded.updated_at_utc",
            ("object:" + object_id, digest, self._generation(),
             time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        )
        event_type = {
            "evidence_bundle": "retrieval_published",
            "training_plan": "plan_compiled",
        }.get(kind)
        if event_type is not None:
            referenced_ids: set[str] = set()
            for key in ("record_ids", "source_record_ids"):
                values = payload.get(key, [])
                if isinstance(values, (list, tuple, set)):
                    referenced_ids.update(value for value in values if isinstance(value, str))
            self._record_rag7_event(
                event_type=event_type,
                subject_id=object_id,
                trace_id=str(payload.get("trace_id") or object_id),
                recorded_at_utc=created,
                payload={
                    "object_kind": kind,
                    "object_sha256": digest,
                    "dependency_keys": sorted(dependencies),
                    "referenced_ids": sorted(referenced_ids),
                },
            )

    def register_delivery(self, bundle: dict[str, Any], plan: dict[str, Any]) -> None:
        """Persist an immutable bundle/plan pair in the existing authoritative store."""
        validate_evidence_bundle(bundle)
        validate_training_plan(plan, bundle)
        outer_transaction = self.connection.in_transaction
        self.connection.execute("SAVEPOINT rag5_register_delivery")
        try:
            self.put_object(bundle["bundle_id"], "evidence_bundle", bundle, bundle["dependencies"])
            self.put_object(plan["plan_id"], "training_plan", plan, plan["dependencies"])
            self.connection.execute("RELEASE rag5_register_delivery")
            if not outer_transaction:
                self.connection.commit()
        except BaseException:
            self.connection.execute("ROLLBACK TO rag5_register_delivery")
            self.connection.execute("RELEASE rag5_register_delivery")
            if not outer_transaction:
                self.connection.rollback()
            raise

    def load_plan(self, plan_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        plan_row = self.connection.execute(
            "SELECT payload_json,status FROM rag5_objects WHERE object_id=? AND object_kind='training_plan'",
            (plan_id,),
        ).fetchone()
        if plan_row is None:
            raise PermissionError("training plan is absent from the governance ledger")
        plan = json.loads(plan_row["payload_json"])
        bundle_row = self.connection.execute(
            "SELECT payload_json,status FROM rag5_objects WHERE object_id=? AND object_kind='evidence_bundle'",
            (plan["bundle_id"],),
        ).fetchone()
        if bundle_row is None:
            raise PermissionError("training plan evidence bundle is absent")
        bundle = json.loads(bundle_row["payload_json"])
        validate_training_plan(plan, bundle)
        if plan_row["status"] != "current" or bundle_row["status"] != "current":
            raise PermissionError("training plan or evidence bundle has been invalidated")
        self.check_versions(plan["dependencies"])
        return plan, bundle

    def reserve_batch(self, plan: dict[str, Any], batch_id: str) -> dict[str, Any]:
        current_plan, _bundle = self.load_plan(plan["plan_id"])
        batch = next((row for row in current_plan["batches"] if row["batch_id"] == batch_id), None)
        if batch is None:
            raise PermissionError("batch is outside the frozen training plan")
        return self.append_receipt(current_plan, batch_id=batch_id, state="reserved",
                                   record_ids=batch["record_ids"], effective_targets=0)

    def recover_uncommitted_read(self, plan: dict[str, Any], batch_id: str) -> dict[str, Any] | None:
        """Release a read whose optimizer/checkpoint transaction did not commit."""
        current = self.last_receipt(plan["plan_id"], batch_id)
        if current is None or current["state"] not in {"reserved", "read"}:
            return None
        return self.append_receipt(
            plan, batch_id=batch_id, state="released", record_ids=current["record_ids"],
            effective_targets=current["effective_targets"],
        )

    def mark_batch_read(self, plan: dict[str, Any], batch_id: str, *,
                        effective_targets: int) -> dict[str, Any]:
        current_plan, _bundle = self.load_plan(plan["plan_id"])
        batch = next((row for row in current_plan["batches"] if row["batch_id"] == batch_id), None)
        if batch is None:
            raise PermissionError("batch is outside the frozen training plan")
        return self.append_receipt(current_plan, batch_id=batch_id, state="read",
                                   record_ids=batch["record_ids"], effective_targets=effective_targets)

    def _source_revision_bindings(self, record_ids: list[str]) -> list[dict[str, Any]] | None:
        """Capture exact record revisions when the authoritative governance table is present."""
        if not record_ids:
            return None
        table = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'"
        ).fetchone()
        if table is None:
            return None
        bindings = []
        for record_id in sorted(record_ids):
            row = self.connection.execute(
                "SELECT id,dataset_id,upstream_revision,split,content_sha256,revoked "
                "FROM records WHERE id=?", (record_id,),
            ).fetchone()
            if row is None or row[5]:
                raise PermissionError(
                    "training receipt source is missing or revoked in the authoritative records table"
                )
            identity = {
                "record_id": row[0],
                "dataset_id": row[1],
                "upstream_revision": row[2],
                "split": row[3],
                "content_sha256": row[4],
            }
            if (not all(isinstance(identity[key], str) and identity[key]
                        for key in ("record_id", "dataset_id", "upstream_revision", "split"))
                    or not isinstance(identity["content_sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", identity["content_sha256"]) is None):
                raise ValueError("training receipt source has incomplete or malformed revision metadata")
            bindings.append({
                **identity,
                "source_revision_id": "urn:newera:rag7:source-revision:" + sha256(identity),
            })
        return bindings if len(bindings) == len(set(record_ids)) else None

    def capture_record_versions(self, record_ids: list[str], *, purpose: str,
                                model_revision: str | None = None) -> dict[str, str]:
        """Snapshot current source/use/quality versions without opening source text."""
        if not record_ids or len(record_ids) != len(set(record_ids)):
            raise ValueError("dependency capture requires unique record IDs")
        outer_transaction = self.connection.in_transaction
        versions: dict[str, str] = {}
        for record_id in sorted(record_ids):
            row = self.connection.execute(
                "SELECT id,dataset_id,content_sha256,metadata_json,revoked FROM records WHERE id=?",
                (record_id,),
            ).fetchone()
            if row is None:
                raise PermissionError(f"dependency capture references an absent record: {record_id}")
            content_key = "record_content:" + record_id
            use_key = f"record_use:{purpose}:{record_id}"
            quality_key = "record_quality:" + record_id
            content_version = self._record_content_version(record_id)
            use_version = self._record_use_version(record_id, purpose=purpose)
            quality_version = self._record_quality_version(record_id)
            versions.update({content_key: content_version, use_key: use_version,
                             quality_key: quality_version})
            for key, version in ((content_key, content_version), (use_key, use_version),
                                 (quality_key, quality_version)):
                self.connection.execute(
                    "INSERT OR IGNORE INTO rag5_dependency_versions VALUES(?,?,?,?)",
                    (key, version, self._generation(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                )
        if model_revision:
            key = "embedding_index:" + model_revision
            row = self.connection.execute(
                "SELECT version FROM rag5_dependency_versions WHERE dependency_key=?", (key,),
            ).fetchone()
            if row is None:
                count = self.connection.execute(
                    "SELECT count(*) FROM chunk_embeddings WHERE model_revision=?", (model_revision,),
                ).fetchone()[0]
                version = sha256({"model_revision": model_revision, "indexed_chunk_count": count,
                                  "seed_generation": self._generation()})
                self.connection.execute(
                    "INSERT INTO rag5_dependency_versions VALUES(?,?,?,?)",
                    (key, version, self._generation(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                )
            else:
                version = row["version"]
            versions[key] = version
        if not outer_transaction:
            self.connection.commit()
        return dict(sorted(versions.items()))

    @staticmethod
    def external_file_dependency(relative_path: str) -> tuple[str, str]:
        root = _workspace_root()
        path = Path(relative_path)
        if path.is_absolute() or not (root / path).resolve().is_relative_to(root):
            raise ValueError("external dependency paths must remain within the repository")
        target = (root / path).resolve(strict=True)
        if not target.is_file() or target.is_symlink():
            raise ValueError("external file dependency must be a regular repository file")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return "external_file:" + path.as_posix(), digest

    def _generation(self) -> int:
        try:
            row = self.connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        except sqlite3.OperationalError:
            return 0
        return 0 if row is None else int(row["value"])

    def _record_content_version(self, record_id: str) -> str:
        row = self.connection.execute(
            "SELECT content_sha256,revoked FROM records WHERE id=?", (record_id,),
        ).fetchone()
        if row is None:
            return sha256({"record_id": record_id, "state": "absent"})
        chunk_state = self.connection.execute(
            "SELECT count(*) AS chunks,coalesce(sum(length(content)),0) AS chars "
            "FROM chunks WHERE record_stable_id=? AND revoked=0", (record_id,),
        ).fetchone()
        return sha256({"content_sha256": row["content_sha256"], "revoked": bool(row["revoked"]),
                       "active_chunk_count": int(chunk_state["chunks"]),
                       "active_chunk_characters": int(chunk_state["chars"])})

    def _record_use_version(self, record_id: str, *, purpose: str) -> str:
        row = self.connection.execute(
            "SELECT r.dataset_id,r.revoked,r.metadata_json FROM records r WHERE r.id=?", (record_id,),
        ).fetchone()
        if row is None:
            return sha256({"record_id": record_id, "state": "absent", "purpose": purpose})
        grants = self.connection.execute(
            "SELECT g.id,g.route,g.purpose,g.valid_until,g.approval_sha256,a.authorization_kind,"
            "a.authorization_sha256 FROM route_use_grant_records gr "
            "JOIN route_use_grants g ON g.id=gr.grant_id "
            "JOIN route_use_grant_authorizations a ON a.grant_id=g.id "
            "WHERE gr.record_id=? AND g.purpose=? ORDER BY g.id",
            (record_id, purpose),
        ).fetchall()
        revoked = {item["grant_id"] for item in self.connection.execute(
            "SELECT grant_id FROM route_use_grant_revocations WHERE grant_id IN "
            "(SELECT grant_id FROM route_use_grant_records WHERE record_id=?)", (record_id,),
        )}
        return sha256({"dataset_id": row["dataset_id"], "record_revoked": bool(row["revoked"]),
                       "row_allowed_uses": json.loads(row["metadata_json"]).get("allowed_uses", []),
                       "purpose": purpose,
                       "grants": [{"id": item["id"], "route": item["route"], "purpose": item["purpose"],
                                   "valid_until": item["valid_until"], "approval_sha256": item["approval_sha256"],
                                   "authorization_kind": item["authorization_kind"],
                                   "authorization_sha256": item["authorization_sha256"],
                                   "revoked": item["id"] in revoked} for item in grants]})

    def _record_quality_version(self, record_id: str) -> str:
        row = self.connection.execute(
            "SELECT measurement_sha256 FROM quality_measurements WHERE record_stable_id=? "
            "ORDER BY generation DESC,id DESC LIMIT 1", (record_id,),
        ).fetchone()
        return "none" if row is None else row["measurement_sha256"]

    def version_after_store_change(self, dependency_key: str) -> str:
        """Derive the semantic dependency version after a store mutation."""
        prefix, _, subject = dependency_key.partition(":")
        if prefix == "record_content":
            return self._record_content_version(subject)
        if prefix == "record_quality":
            return self._record_quality_version(subject)
        if prefix == "record_use":
            purpose, separator, record_id = subject.partition(":")
            if not separator or not purpose or not record_id:
                raise ValueError("record-use dependency key must include purpose and record ID")
            return self._record_use_version(record_id, purpose=purpose)
        if prefix == "embedding_index":
            return sha256({"model_revision": subject, "store_generation": self._generation()})
        return sha256({"dependency_key": dependency_key, "store_generation": self._generation()})

    def current_versions(self, dependency_keys: list[str] | tuple[str, ...]) -> dict[str, str]:
        if len(dependency_keys) != len(set(dependency_keys)):
            raise ValueError("dependency keys must be unique")
        if not dependency_keys:
            return {}
        marks = ",".join("?" for _ in dependency_keys)
        rows = self.connection.execute(
            f"SELECT dependency_key,version FROM rag5_dependency_versions "
            f"WHERE dependency_key IN ({marks})", dependency_keys,
        )
        result = {row["dependency_key"]: row["version"] for row in rows}
        for key in dependency_keys:
            prefix, _, subject = key.partition(":")
            if prefix == "record_content":
                result[key] = self._record_content_version(subject)
            elif prefix == "record_quality":
                result[key] = self._record_quality_version(subject)
            elif prefix == "record_use":
                purpose, separator, record_id = subject.partition(":")
                if not separator or not purpose or not record_id:
                    raise PermissionError("malformed record-use dependency key")
                result[key] = self._record_use_version(record_id, purpose=purpose)
            elif prefix == "object":
                object_row = self.connection.execute(
                    "SELECT payload_sha256 FROM rag5_objects WHERE object_id=?", (subject,),
                ).fetchone()
                if object_row is None:
                    raise PermissionError("object dependency is absent: " + subject)
                result[key] = object_row["payload_sha256"]
            elif prefix == "external_file":
                _dependency_key, digest = self.external_file_dependency(subject)
                result[key] = digest
            elif key == "policy:access":
                from ..policy.contract import _policy_version

                result[key] = _policy_version()
        missing = set(dependency_keys) - result.keys()
        for key in sorted(missing):
            prefix, _, subject = key.partition(":")
            if prefix in {"record_content", "record_use", "record_quality"}:
                if prefix == "record_content":
                    value = self._record_content_version(subject)
                elif prefix == "record_quality":
                    value = self._record_quality_version(subject)
                else:
                    purpose, separator, record_id = subject.partition(":")
                    if not separator or not purpose or not record_id:
                        raise PermissionError("malformed record-use dependency key")
                    value = self._record_use_version(record_id, purpose=purpose)
                result[key] = value
                self.connection.execute(
                    "INSERT OR IGNORE INTO rag5_dependency_versions VALUES(?,?,?,?)",
                    (key, value, self._generation(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                )
            elif prefix == "embedding_index":
                count = self.connection.execute(
                    "SELECT count(*) FROM chunk_embeddings WHERE model_revision=?", (subject,),
                ).fetchone()[0]
                value = sha256({"model_revision": subject, "indexed_chunk_count": count,
                                "seed_generation": self._generation()})
                result[key] = value
                self.connection.execute(
                    "INSERT OR IGNORE INTO rag5_dependency_versions VALUES(?,?,?,?)",
                    (key, value, self._generation(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                )
            elif prefix == "object":
                row = self.connection.execute(
                    "SELECT payload_sha256 FROM rag5_objects WHERE object_id=?", (subject,),
                ).fetchone()
                if row is None:
                    raise PermissionError("object dependency is absent: " + subject)
                result[key] = row["payload_sha256"]
            elif prefix == "external_file":
                _dependency_key, value = self.external_file_dependency(subject)
                result[key] = value
            elif key == "policy:access":
                from ..policy.contract import _policy_version

                result[key] = _policy_version()
            else:
                raise PermissionError("dependency version is unknown: " + key)
        return result

    def check_versions(self, expected: dict[str, str]) -> None:
        actual = self.current_versions(tuple(expected))
        changed = sorted(key for key in expected if actual[key] != expected[key])
        if changed:
            stale_objects = self.dependency_impact(changed)
            if stale_objects:
                self.connection.executemany("UPDATE rag5_objects SET status='stale' WHERE object_id=?",
                                            [(item,) for item in stale_objects])
                if not self.connection.in_transaction:
                    self.connection.commit()
            raise PermissionError("delivery dependency versions changed: " + ",".join(changed))

    def record_change(self, *, dependency_key: str, new_version: str, change_kind: str,
                      event_id: str, payload: dict[str, Any], created_at_utc: str,
                      generation: int, in_transaction: bool = False) -> list[str]:
        if not all((dependency_key, new_version, change_kind, event_id)):
            raise ValueError("dependency change requires stable IDs and a version")
        connection = self.connection
        if not in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        try:
            prior = connection.execute(
                "SELECT version FROM rag5_dependency_versions WHERE dependency_key=?",
                (dependency_key,),
            ).fetchone()
            if prior is not None and prior["version"] == new_version:
                if not in_transaction:
                    connection.commit()
                return []
            prior_version = None if prior is None else prior["version"]
            connection.execute(
                "INSERT INTO rag5_dependency_versions VALUES(?,?,?,?) "
                "ON CONFLICT(dependency_key) DO UPDATE SET version=excluded.version,"
                "generation=excluded.generation,updated_at_utc=excluded.updated_at_utc",
                (dependency_key, new_version, generation, created_at_utc),
            )
            connection.execute(
                "INSERT OR IGNORE INTO rag5_changes VALUES(?,?,?,?,?,?,?,?)",
                (event_id, dependency_key, prior_version, new_version, change_kind,
                 canonical_json(payload).decode("utf-8"), created_at_utc, generation),
            )
            affected = self.dependency_impact([dependency_key])
            if affected:
                object_rows = connection.execute(
                    "SELECT object_id,object_kind,payload_sha256 FROM rag5_objects "
                    "WHERE object_id IN (" + ",".join("?" for _ in affected) + ")",
                    affected,
                ).fetchall()
                connection.executemany("UPDATE rag5_objects SET status='stale' WHERE object_id=?",
                                       [(item,) for item in affected])
                for row in object_rows:
                    self._record_rag7_event(
                        event_type="derived_artifact_invalidated",
                        subject_id=row["object_id"],
                        trace_id=event_id,
                        recorded_at_utc=created_at_utc,
                        payload={
                            "object_kind": row["object_kind"],
                            "object_sha256": row["payload_sha256"],
                            "dependency_key": dependency_key,
                            "change_event_id": event_id,
                            "change_kind": change_kind,
                        },
                    )
            event_type = {
                "quality_measurements_appended": "quality_measurement_observed",
                "route_use_granted": "grant_issued",
                "local_route_use_granted": "grant_issued",
                "route_use_grant_revoked": "grant_revoked",
                "revoked": "source_revision_observed",
                "record_ingested": "source_revision_observed",
                "revoked_content_purged": "source_revision_observed",
                "embeddings_updated": "derived_artifact_invalidated",
            }.get(change_kind, "derived_artifact_invalidated")
            self._record_rag7_event(
                event_type=event_type,
                subject_id=dependency_key,
                trace_id=event_id,
                recorded_at_utc=created_at_utc,
                payload={
                    "dependency_key": dependency_key,
                    "prior_version_sha256": prior_version,
                    "new_version_sha256": new_version,
                    "change_kind": change_kind,
                    "store_generation": generation,
                    "affected_object_ids": affected,
                    "source_event_id": event_id,
                },
            )
            if not in_transaction:
                connection.commit()
            return affected
        except BaseException:
            if not in_transaction:
                connection.rollback()
            raise

    def append_receipt(self, plan: dict[str, Any], *, batch_id: str, state: str,
                       record_ids: list[str], effective_targets: int,
                       actual_device: str = "cpu-control-only", model_sha256: str | None = None,
                       optimizer_sha256: str | None = None, rng_sha256: str | None = None,
                       checkpoint_sha256: str | None = None, step: int | None = None,
                       parent_checkpoint_sha256: str | None = None,
                       created_at_utc: str | None = None, commit: bool = True) -> dict[str, Any]:
        rows = self.connection.execute(
            "SELECT sequence,state FROM rag5_receipts WHERE plan_id=? AND batch_id=? "
            "ORDER BY sequence DESC LIMIT 1", (plan["plan_id"], batch_id),
        ).fetchone()
        previous = None if rows is None else rows["state"]
        if state not in TRANSITIONS.get(previous, set()):
            raise PermissionError(f"invalid RAG5 receipt transition: {previous!r} -> {state!r}")
        sequence = 1 if rows is None else rows["sequence"] + 1
        receipt = make_update_receipt(
            plan=plan, batch_id=batch_id, state=state, record_ids=record_ids,
            effective_targets=effective_targets, actual_device=actual_device,
            model_sha256=model_sha256, optimizer_sha256=optimizer_sha256,
            rng_sha256=rng_sha256, checkpoint_sha256=checkpoint_sha256,
            step=step, parent_checkpoint_sha256=parent_checkpoint_sha256,
            created_at_utc=created_at_utc,
        )
        source_revision_bindings = self._source_revision_bindings(record_ids)
        receipt["sequence"] = sequence
        receipt["receipt_id"] = "urn:newera:rag5:receipt:" + sha256(receipt)
        encoded = canonical_json(receipt).decode("utf-8")
        self.connection.execute(
            "INSERT INTO rag5_receipts VALUES(?,?,?,?,?,?,?,?)",
            (receipt["receipt_id"], plan["plan_id"], batch_id, sequence, state, encoded,
             hashlib.sha256(encoded.encode("utf-8")).hexdigest(), receipt["created_at_utc"]),
        )
        receipt_event_type = {
            "reserved": "batch_reserved",
            "read": "batch_read",
            "update_started": "optimizer_update_started",
            "update_committed": "optimizer_update_committed",
            "checkpoint_saved": "checkpoint_saved",
            "released": "recovery_action_recorded",
            "uncertain": "recovery_action_recorded",
            "recovered": "recovery_action_recorded",
        }[state]
        if state in {"update_started", "update_committed"}:
            subject_id = "urn:newera:rag7:optimizer-update:" + sha256(
                {"plan_id": plan["plan_id"], "batch_id": batch_id}
            )
        elif state == "checkpoint_saved" and checkpoint_sha256:
            subject_id = "urn:newera:rag7:checkpoint:" + checkpoint_sha256
        elif state in {"released", "uncertain", "recovered"}:
            subject_id = "urn:newera:rag7:recovery-action:" + sha256({"receipt_id": receipt["receipt_id"]})
        else:
            subject_id = batch_id
        event_payload = {
            "receipt_id": receipt["receipt_id"],
            "receipt_sequence": sequence,
            "state": state,
            "plan_id": plan["plan_id"],
            "batch_id": batch_id,
            "record_ids": sorted(record_ids),
            "effective_targets": effective_targets,
            "actual_device": actual_device,
            "model_sha256": model_sha256,
            "optimizer_sha256": optimizer_sha256,
            "rng_sha256": rng_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "step": step,
        }
        if source_revision_bindings is not None:
            event_payload["source_revision_bindings"] = source_revision_bindings
        if parent_checkpoint_sha256 is not None:
            event_payload["parent_checkpoint_sha256"] = parent_checkpoint_sha256
        self._record_rag7_event(
            event_type=receipt_event_type,
            subject_id=subject_id,
            trace_id=plan["plan_id"],
            recorded_at_utc=receipt["created_at_utc"],
            payload=event_payload,
        )
        if commit:
            self.connection.commit()
        return receipt

    def last_receipt(self, plan_id: str, batch_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT payload_json FROM rag5_receipts WHERE plan_id=? AND batch_id=? "
            "ORDER BY sequence DESC LIMIT 1", (plan_id, batch_id),
        ).fetchone()
        return None if row is None else json.loads(row["payload_json"])

    @contextmanager
    def optimizer_fence(self, plan: dict[str, Any], *, batch_id: str,
                        expected_versions: dict[str, str], execution_binding_id: str | None = None,
                        execution_arm: str | None = None,
                        randomized_selection_event_id: str | None = None,
                        randomized_assignment_ledger_path: Path | None = None) -> Iterator["OptimizerFence"]:
        """Hold SQLite's single-writer lock from final authorization check through durable update.

        A concurrent revocation serializes before this boundary (and denies) or after its commit.
        The GPU step must synchronize before ``commit_update``. The checkpoint is fsynced and
        renamed before the ledger transaction commits; an unbound file is quarantined on recovery.
        """
        if (execution_binding_id is None) != (execution_arm is None):
            raise ValueError("execution binding and arm must be specified together")
        if execution_binding_id is not None and randomized_selection_event_id is not None:
            raise ValueError("fixed delivery bindings and randomized selection bindings are separate protocols")
        if (randomized_selection_event_id is None) != (randomized_assignment_ledger_path is None):
            raise ValueError("randomized selection event and assignment ledger path must be specified together")
        if randomized_selection_event_id is None and self._randomized_selection_exists(plan["plan_id"], batch_id):
            raise PermissionError("a randomized batch must present its persisted selection at the optimizer fence")
        claim = (self._claim_execution_attempt(execution_binding_id, execution_arm, plan, batch_id)
                 if execution_binding_id is not None and execution_arm is not None else None)
        if randomized_selection_event_id is not None:
            assert randomized_assignment_ledger_path is not None
            claim = self._claim_randomized_selection(
                randomized_selection_event_id, randomized_assignment_ledger_path, plan, batch_id,
            )
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            if randomized_selection_event_id is None and self._randomized_selection_exists(plan["plan_id"], batch_id):
                raise PermissionError("a randomized batch must present its persisted selection at the optimizer fence")
            expiry = datetime.fromisoformat(plan["valid_until_utc"].replace("Z", "+00:00"))
            if expiry.tzinfo is None or expiry.astimezone(UTC) <= datetime.now(UTC):
                raise PermissionError("training plan expired before optimizer update")
            plan_state = self.connection.execute(
                "SELECT status,payload_sha256 FROM rag5_objects WHERE object_id=? AND object_kind='training_plan'",
                (plan["plan_id"],),
            ).fetchone()
            if (plan_state is None or plan_state["status"] != "current"
                    or plan_state["payload_sha256"] != sha256(plan)):
                raise PermissionError("training plan was invalidated before optimizer update")
            if expected_versions != plan["dependencies"]:
                raise PermissionError("optimizer fence must revalidate the complete frozen plan dependency vector")
            self.check_versions(plan["dependencies"])
            has_records = self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'"
            ).fetchone() is not None
            if has_records:
                batch = next((item for item in plan["batches"] if item["batch_id"] == batch_id), None)
                if batch is None or self.live_batch_authorizer is None:
                    raise PermissionError("real-record fence requires a live batch authorizer")
                for record_id in plan["record_ids"]:
                    required = {f"record_content:{record_id}", f"record_use:{plan['route']}:{record_id}",
                                f"record_quality:{record_id}"}
                    if not required <= plan["dependencies"].keys():
                        raise PermissionError("real-record plan lacks complete content/use/quality dependencies")
                current_plan, bundle = self.load_plan(plan["plan_id"])
                if current_plan != plan:
                    raise PermissionError("real-record plan differs from the authoritative ledger")
                self.live_batch_authorizer(plan, bundle, batch["record_ids"], claim)
            latest = self.last_receipt(plan["plan_id"], batch_id)
            if latest is None or latest["state"] != "read":
                raise PermissionError("optimizer fence requires a committed read receipt")
            self.append_receipt(
                plan, batch_id=batch_id, state="update_started", record_ids=latest["record_ids"],
                effective_targets=latest["effective_targets"], commit=False,
            )
            fence = OptimizerFence(self, plan, batch_id, latest)
            yield fence
            if not fence.committed:
                raise RuntimeError("optimizer fence exited without a durable update commit")
        except BaseException:
            self.connection.rollback()
            raise

    def dependency_impact(self, dependency_keys: list[str]) -> list[str]:
        """Return direct dependent objects; transitive edges use object:<id> dependency keys."""
        stale: set[str] = set()
        frontier = list(dependency_keys)
        while frontier:
            marks = ",".join("?" for _ in frontier)
            rows = self.connection.execute(
                f"SELECT object_id FROM rag5_object_dependencies WHERE dependency_key IN ({marks})",
                frontier,
            ).fetchall()
            new_ids = {row["object_id"] for row in rows} - stale
            stale.update(new_ids)
            frontier = ["object:" + object_id for object_id in sorted(new_ids)]
        return sorted(stale)


class OptimizerFence:
    def __init__(self, ledger: RAG5Ledger, plan: dict[str, Any], batch_id: str,
                 read_receipt: dict[str, Any]):
        self.ledger = ledger
        self.plan = plan
        self.batch_id = batch_id
        self.read_receipt = read_receipt
        self.committed = False

    def commit_update(self, *, actual_device: str, model_sha256: str,
                      optimizer_sha256: str, rng_sha256: str,
                      checkpoint_path: Path, checkpoint_bytes: bytes,
                      step: int, parent_checkpoint_sha256: str | None = None,
                      fsync: bool = True,
                      fault_hook: Callable[[str], None] | None = None) -> dict[str, Any]:
        if self.committed:
            raise ValueError("optimizer fence was already committed")
        if actual_device != "cuda:0":
            raise RuntimeError("RAG5 optimizer commits require ROCm cuda:0; CPU fallback is forbidden")
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            raise ValueError("durable GPU update requires a positive integer step")
        for label, digest in (("model", model_sha256), ("optimizer", optimizer_sha256), ("RNG", rng_sha256)):
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"durable GPU update requires a lowercase SHA-256 {label} digest")
        if not checkpoint_bytes:
            raise ValueError("durable update requires a nonempty checkpoint payload")
        if step > 1 and parent_checkpoint_sha256 is None:
            raise ValueError("multi-step checkpoint receipt requires its parent checkpoint SHA-256")
        if parent_checkpoint_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", parent_checkpoint_sha256) is None:
            raise ValueError("parent checkpoint digest must be a lowercase SHA-256")
        checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
        if parent_checkpoint_sha256 == checkpoint_hash:
            raise ValueError("checkpoint cannot be its own parent")
        if parent_checkpoint_sha256 is not None:
            parent_rows = self.ledger.connection.execute(
                "SELECT payload_json,payload_sha256,status FROM rag5_objects "
                "WHERE object_kind='checkpoint' AND status='current'"
            ).fetchall()
            parent_payload = None
            for row in parent_rows:
                candidate = json.loads(row["payload_json"])
                if (hashlib.sha256(canonical_json(candidate)).hexdigest() == row["payload_sha256"]
                        and candidate.get("checkpoint_sha256") == parent_checkpoint_sha256):
                    parent_payload = candidate
                    break
            if parent_payload is None:
                raise PermissionError("parent checkpoint must be a current, content-verified RAG5 object")
            parent_step = parent_payload.get("step")
            if (not isinstance(parent_step, int) or isinstance(parent_step, bool)
                    or parent_step != step - 1):
                raise PermissionError("parent checkpoint must be the immediately preceding training step")
            bindings = self.ledger.connection.execute(
                "SELECT checkpoint_path FROM rag5_checkpoint_bindings WHERE checkpoint_sha256=?",
                (parent_checkpoint_sha256,),
            ).fetchall()
            recoverable = any(
                (status := checkpoint_recovery_status(
                    self.ledger.connection, Path(binding["checkpoint_path"]), quarantine=False,
                ))["status"] == "committed"
                and status.get("checkpoint_sha256") == parent_checkpoint_sha256
                for binding in bindings
            )
            if not recoverable:
                raise PermissionError("parent checkpoint has no recoverable file and sidecar binding")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_name(checkpoint_path.name + ".rag5-tmp")
        sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".rag5.json")
        sidecar_tmp = sidecar.with_name(sidecar.name + ".tmp")
        try:
            with temporary.open("wb") as stream:
                stream.write(checkpoint_bytes)
                stream.flush()
                if fsync:
                    os.fsync(stream.fileno())
            if fault_hook is not None:
                fault_hook("checkpoint_temp_fsynced")
            sidecar_payload = {
                "schema_version": "newera-rag5-checkpoint-sidecar-v2"
                if parent_checkpoint_sha256 else "newera-rag5-checkpoint-sidecar-v1",
                "plan_id": self.plan["plan_id"], "batch_id": self.batch_id,
                "checkpoint_sha256": checkpoint_hash,
                "model_sha256": model_sha256, "optimizer_sha256": optimizer_sha256,
                "rng_sha256": rng_sha256, "step": step,
            }
            if parent_checkpoint_sha256 is not None:
                sidecar_payload["parent_checkpoint_sha256"] = parent_checkpoint_sha256
            sidecar_bytes = canonical_json(sidecar_payload)
            sidecar_hash = hashlib.sha256(sidecar_bytes).hexdigest()
            with sidecar_tmp.open("wb") as stream:
                stream.write(sidecar_bytes)
                stream.flush()
                if fsync:
                    os.fsync(stream.fileno())
            if fault_hook is not None:
                fault_hook("sidecar_temp_fsynced")
            os.replace(temporary, checkpoint_path)
            if fault_hook is not None:
                fault_hook("checkpoint_renamed")
            os.replace(sidecar_tmp, sidecar)
            if fault_hook is not None:
                fault_hook("sidecar_renamed")
            if fsync:
                descriptor = os.open(checkpoint_path.parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            checkpoint_object_id = "urn:newera:rag5:checkpoint:" + sha256({
                "plan_id": self.plan["plan_id"], "batch_id": self.batch_id,
                "checkpoint_sha256": checkpoint_hash,
            })
            checkpoint_dependencies = dict(self.plan["dependencies"])
            checkpoint_dependencies["object:" + self.plan["plan_id"]] = sha256(self.plan)
            self.ledger.put_object(
                checkpoint_object_id, "checkpoint",
                {
                    "schema_version": "newera-rag5-checkpoint-object-v2",
                    "plan_id": self.plan["plan_id"], "batch_id": self.batch_id,
                    "checkpoint_sha256": checkpoint_hash, "sidecar_sha256": sidecar_hash,
                    "checkpoint_path_sha256": sha256(checkpoint_path.as_posix()),
                    "step": step, "actual_device": actual_device,
                    "model_sha256": model_sha256,
                    "optimizer_sha256": optimizer_sha256,
                    "rng_sha256": rng_sha256,
                    **({"parent_checkpoint_sha256": parent_checkpoint_sha256}
                       if parent_checkpoint_sha256 is not None else {}),
                },
                checkpoint_dependencies,
            )
            receipt = self.ledger.append_receipt(
                self.plan, batch_id=self.batch_id, state="update_committed",
                record_ids=self.read_receipt["record_ids"],
                effective_targets=self.read_receipt["effective_targets"],
                actual_device=actual_device, model_sha256=model_sha256,
                optimizer_sha256=optimizer_sha256, rng_sha256=rng_sha256,
                checkpoint_sha256=checkpoint_hash, step=step,
                parent_checkpoint_sha256=parent_checkpoint_sha256, commit=False,
            )
            self.ledger.connection.execute(
                "INSERT INTO rag5_checkpoint_bindings VALUES(?,?,?,?,?,?)",
                (checkpoint_path.as_posix(), self.plan["plan_id"], self.batch_id,
                 checkpoint_hash, hashlib.sha256(sidecar_bytes).hexdigest(),
                 receipt["created_at_utc"]),
            )
            saved = self.ledger.append_receipt(
                self.plan, batch_id=self.batch_id, state="checkpoint_saved",
                record_ids=self.read_receipt["record_ids"],
                effective_targets=self.read_receipt["effective_targets"],
                actual_device=actual_device, model_sha256=model_sha256,
                optimizer_sha256=optimizer_sha256, rng_sha256=rng_sha256,
                checkpoint_sha256=checkpoint_hash, step=step,
                parent_checkpoint_sha256=parent_checkpoint_sha256, commit=False,
            )
            if fault_hook is not None:
                fault_hook("before_ledger_commit")
            self.ledger.connection.commit()
            self.committed = True
            if fault_hook is not None:
                fault_hook("after_ledger_commit")
            return saved
        except BaseException:
            self.ledger.connection.rollback()
            raise


def checkpoint_recovery_status(connection: sqlite3.Connection, checkpoint_path: Path,
                               *, quarantine: bool = True) -> dict[str, Any]:
    """Classify committed versus orphan checkpoint files and optionally quarantine orphans."""
    path = checkpoint_path
    sidecar = path.with_suffix(path.suffix + ".rag5.json")
    def quarantine_path(candidate: Path) -> None:
        if candidate.exists() and quarantine:
            os.replace(candidate, candidate.with_name(candidate.name + ".orphan"))

    if not path.exists():
        for temporary in (path.with_name(path.name + ".rag5-tmp"),
                          sidecar.with_name(sidecar.name + ".tmp")):
            quarantine_path(temporary)
        quarantine_path(sidecar)
        return {"status": "checkpoint_missing", "committed": False}
    if not sidecar.is_file():
        status = "unbound_checkpoint"
        if quarantine:
            target = path.with_name(path.name + ".orphan")
            os.replace(path, target)
            path = target
        quarantine_path(sidecar.with_name(sidecar.name + ".tmp"))
        return {"status": status, "committed": False, "path": path.as_posix()}
    sidecar_bytes = sidecar.read_bytes()
    metadata = json.loads(sidecar_bytes)
    checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("checkpoint_sha256") != checkpoint_hash:
        quarantine_path(path)
        quarantine_path(sidecar)
        return {"status": "checkpoint_hash_mismatch", "committed": False}
    binding = connection.execute(
        "SELECT checkpoint_sha256,sidecar_sha256 FROM rag5_checkpoint_bindings WHERE checkpoint_path=?",
        (checkpoint_path.as_posix(),),
    ).fetchone()
    checkpoint_objects = connection.execute(
        "SELECT object_id,payload_json,status FROM rag5_objects WHERE object_kind='checkpoint'",
    ).fetchall()
    matching_object = None
    for row in checkpoint_objects:
        payload = json.loads(row["payload_json"])
        if (payload.get("plan_id") == metadata.get("plan_id")
                and payload.get("batch_id") == metadata.get("batch_id")
                and payload.get("checkpoint_sha256") == checkpoint_hash):
            matching_object = row
            break
    if matching_object is not None:
        object_payload = json.loads(matching_object["payload_json"])
        metadata_parent = metadata.get("parent_checkpoint_sha256")
        object_parent = object_payload.get("parent_checkpoint_sha256")
        if metadata_parent != object_parent:
            quarantine_path(path)
            quarantine_path(sidecar)
            return {"status": "checkpoint_parent_binding_mismatch", "committed": False,
                    "checkpoint_sha256": checkpoint_hash}
        if metadata_parent is not None and (
                metadata.get("schema_version") != "newera-rag5-checkpoint-sidecar-v2"
                or object_payload.get("schema_version") != "newera-rag5-checkpoint-object-v2"
                or not isinstance(metadata_parent, str)
                or re.fullmatch(r"[0-9a-f]{64}", metadata_parent) is None
                or metadata_parent == checkpoint_hash):
            quarantine_path(path)
            quarantine_path(sidecar)
            return {"status": "checkpoint_parent_binding_invalid", "committed": False,
                    "checkpoint_sha256": checkpoint_hash}
        if metadata_parent is not None:
            receipt_row = connection.execute(
                "SELECT payload_json,payload_sha256 FROM rag5_receipts "
                "WHERE plan_id=? AND batch_id=? AND state='checkpoint_saved' "
                "ORDER BY sequence DESC LIMIT 1",
                (metadata.get("plan_id"), metadata.get("batch_id")),
            ).fetchone()
            if receipt_row is None:
                quarantine_path(path)
                quarantine_path(sidecar)
                return {"status": "checkpoint_receipt_missing", "committed": False,
                        "checkpoint_sha256": checkpoint_hash}
            receipt = json.loads(receipt_row["payload_json"])
            if hashlib.sha256(canonical_json(receipt)).hexdigest() != receipt_row["payload_sha256"]:
                quarantine_path(path)
                quarantine_path(sidecar)
                return {"status": "checkpoint_receipt_hash_mismatch", "committed": False,
                        "checkpoint_sha256": checkpoint_hash}
            if (receipt.get("schema_version") != "newera-rag5-update-receipt-v2"
                    or receipt.get("checkpoint_sha256") != checkpoint_hash
                    or receipt.get("parent_checkpoint_sha256") != metadata_parent
                    or receipt.get("step") != metadata.get("step")):
                quarantine_path(path)
                quarantine_path(sidecar)
                return {"status": "checkpoint_receipt_binding_mismatch", "committed": False,
                        "checkpoint_sha256": checkpoint_hash}
    binding_matches = bool(
        binding and binding["checkpoint_sha256"] == checkpoint_hash
        and binding["sidecar_sha256"] == hashlib.sha256(sidecar_bytes).hexdigest()
    )
    committed = bool(binding_matches and matching_object is not None
                     and matching_object["status"] == "current")
    if binding_matches and matching_object is not None and matching_object["status"] != "current":
        return {"status": "stale_checkpoint_binding", "committed": False,
                "checkpoint_sha256": checkpoint_hash, "path": path.as_posix(),
                "checkpoint_object_id": matching_object["object_id"]}
    if not committed and quarantine:
        target = path.with_name(path.name + ".orphan")
        os.replace(path, target)
        path = target
        quarantine_path(sidecar)
    return {"status": "committed" if committed else "orphan_checkpoint",
            "committed": committed, "checkpoint_sha256": checkpoint_hash,
            "path": path.as_posix()}
