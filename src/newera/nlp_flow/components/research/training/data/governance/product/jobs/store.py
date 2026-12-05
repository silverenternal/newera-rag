"""Durable local job state; process disappearance never implies success."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

from .errors import public_job_error

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
JOB_JOURNAL_SCHEMA_VERSION = 1
_JOB_JOURNAL_REQUIRED_COLUMNS = {
    "run_id", "command_sha256", "device", "budget_json", "artifact_root", "state",
    "owner_token_sha256", "pid", "boot_id", "start_ticks", "created_at", "heartbeat_at",
    "finished_at", "exit_code", "result_json", "reason",
}


def _require_job_journal_file(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("job journal must be an existing regular non-symlink file")
    resolved = path.resolve(strict=True)
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 256 * 1024 * 1024:
        raise ValueError("job journal must be a regular file no larger than 256 MiB")
    return resolved


def _sqlite_snapshot_sha256(connection: sqlite3.Connection) -> str:
    """Hash a consistent SQLite backup without exposing journal payloads."""
    with tempfile.TemporaryDirectory(prefix="newera-job-journal-") as temporary:
        target_path = Path(temporary) / "snapshot.sqlite"
        target = sqlite3.connect(target_path)
        try:
            connection.backup(target, pages=256, sleep=0.01)
            target.commit()
        finally:
            target.close()
        digest = hashlib.sha256()
        with target_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


def _job_journal_migration_checkpoint(phase: str) -> None:
    """Internal no-op checkpoint that permits deterministic process-crash injection."""


def inspect_job_journal(path: Path) -> dict[str, Any]:
    """Read-only schema and quiescence preflight for an explicit journal migration."""
    resolved = _require_job_journal_file(path)
    connection = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=2)
    try:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        counts: dict[str, int] = {}
        active = 0
        columns: set[str] = set()
        if "jobs" in tables:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
            rows = connection.execute("SELECT state,count(*) FROM jobs GROUP BY state").fetchall()
            counts = {str(name): int(count) for name, count in rows}
            active = counts.get("queued", 0) + counts.get("running", 0)
        integrity = connection.execute("PRAGMA quick_check(1)").fetchone()[0]
        if integrity != "ok":
            state = "integrity_failure"
        elif version > JOB_JOURNAL_SCHEMA_VERSION:
            state = "unsupported_future_schema"
        elif "jobs" in tables and not _JOB_JOURNAL_REQUIRED_COLUMNS.issubset(columns):
            state = "unsupported_legacy_schema"
        elif version == JOB_JOURNAL_SCHEMA_VERSION:
            state = "current"
        else:
            state = "legacy_unversioned" if tables else "empty_unversioned"
        snapshot_sha256 = _sqlite_snapshot_sha256(connection)
        return {
            "schema": "newera-job-journal-inspection-v1",
            "path_sha256": hashlib.sha256(str(resolved).encode()).hexdigest(),
            "schema_version": version,
            "supported_schema_version": JOB_JOURNAL_SCHEMA_VERSION,
            "state": state,
            "tables": sorted(tables),
            "tables_sha256": hashlib.sha256(json.dumps(sorted(tables), separators=(",", ":")).encode()).hexdigest(),
            "job_state_counts": counts,
            "active_job_count": active,
            "sqlite_quick_check": integrity,
            "logical_snapshot_sha256": snapshot_sha256,
            "raw_payloads_included": False,
        }
    finally:
        connection.close()


def migrate_job_journal(path: Path, *, expected_snapshot_sha256: str, backup_path: Path) -> dict[str, Any]:
    """Explicitly version a known legacy journal after a verified no-overwrite backup.

    The version stamp and immutable migration receipt commit in one SQLite
    transaction. A crash before commit leaves the journal legacy and the backup
    intact; a crash after commit leaves a versioned journal with the receipt.
    """
    resolved = _require_job_journal_file(path)
    if not isinstance(expected_snapshot_sha256, str) or not _SHA256.fullmatch(expected_snapshot_sha256):
        raise ValueError("expected logical snapshot SHA-256 is required")
    preflight = inspect_job_journal(resolved)
    if preflight["state"] == "current":
        return {"state": "already_current", "schema_version": JOB_JOURNAL_SCHEMA_VERSION,
                "logical_snapshot_sha256": preflight["logical_snapshot_sha256"]}
    backup_path = Path(backup_path)
    if backup_path.is_symlink() or backup_path.exists() or not backup_path.parent.is_dir():
        raise FileExistsError("backup path must be new in an existing directory")
    backup_path = backup_path.parent.resolve(strict=True) / backup_path.name
    if backup_path == resolved:
        raise ValueError("journal backup must be a separate path")
    if preflight["logical_snapshot_sha256"] != expected_snapshot_sha256:
        raise PermissionError("job journal changed after migration preflight")
    if preflight["state"] not in {"legacy_unversioned", "empty_unversioned"}:
        raise PermissionError("job journal is not eligible for this migration")
    if preflight["active_job_count"]:
        raise PermissionError("queued or running jobs must be reconciled before migration")

    temp_fd, temp_name = tempfile.mkstemp(prefix=f".{backup_path.name}.", suffix=".tmp",
                                          dir=backup_path.parent)
    os.fchmod(temp_fd, 0o600)
    os.close(temp_fd)
    temp_path = Path(temp_name)
    connection = sqlite3.connect(resolved.as_uri() + "?mode=rw", uri=True, timeout=5, isolation_level=None)
    try:
        connection.execute("BEGIN IMMEDIATE")
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        rows = connection.execute("SELECT state,count(*) FROM jobs GROUP BY state").fetchall() if preflight["tables"] and "jobs" in preflight["tables"] else []
        active = sum(int(count) for state, count in rows if state in {"queued", "running"})
        if version != preflight["schema_version"] or active:
            raise PermissionError("job journal version or activity changed during migration")
        # sqlite3.Connection.backup() from the connection holding BEGIN IMMEDIATE
        # can wait on its own write transaction. A second read-only connection
        # sees the locked, stable pre-migration state while the writer excludes
        # competing writers.
        readonly = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            _snapshot_hash = _sqlite_snapshot_sha256(readonly)
        finally:
            readonly.close()
        if _snapshot_hash != expected_snapshot_sha256:
            raise PermissionError("job journal changed after migration preflight")
        target = sqlite3.connect(temp_path)
        try:
            readonly = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=5)
            try:
                readonly.backup(target, pages=256, sleep=0.01)
            finally:
                readonly.close()
            target.commit()
        finally:
            target.close()
        backup_digest = hashlib.sha256()
        with temp_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                backup_digest.update(block)
        backup_sha256 = backup_digest.hexdigest()
        if backup_sha256 != expected_snapshot_sha256:
            raise RuntimeError("SQLite backup differs from the approved logical journal snapshot")
        os.link(temp_path, backup_path, follow_symlinks=False)
        temp_path.unlink()
        directory_fd = os.open(backup_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        connection.execute("""CREATE TABLE job_journal_migrations(
            id INTEGER PRIMARY KEY CHECK(id=1), from_version INTEGER NOT NULL, to_version INTEGER NOT NULL,
            source_snapshot_sha256 TEXT NOT NULL, backup_sha256 TEXT NOT NULL, backup_name TEXT NOT NULL,
            migrated_at REAL NOT NULL)""")
        connection.execute("""CREATE TRIGGER job_journal_migrations_no_update BEFORE UPDATE ON job_journal_migrations
            BEGIN SELECT RAISE(ABORT,'job journal migration evidence is immutable'); END""")
        connection.execute("""CREATE TRIGGER job_journal_migrations_no_delete BEFORE DELETE ON job_journal_migrations
            BEGIN SELECT RAISE(ABORT,'job journal migration evidence is immutable'); END""")
        connection.execute("INSERT INTO job_journal_migrations VALUES(1,?,?,?,?,?,?)", (
            version, JOB_JOURNAL_SCHEMA_VERSION, expected_snapshot_sha256, backup_sha256,
            backup_path.name, time.time(),
        ))
        connection.execute(f"PRAGMA user_version={JOB_JOURNAL_SCHEMA_VERSION}")
        _job_journal_migration_checkpoint("before_commit")
        connection.commit()
        return {"state": "migrated", "schema_version": JOB_JOURNAL_SCHEMA_VERSION,
                "source_snapshot_sha256": expected_snapshot_sha256, "backup_sha256": backup_sha256,
                "backup_path": str(backup_path)}
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()
        if temp_path.exists():
            temp_path.unlink()


def process_identity(pid: int, *, proc_root: Path = Path("/proc")) -> dict[str, Any]:
    """Return Linux PID, boot ID, start ticks and kernel state; raise if unavailable."""
    boot = (proc_root / "sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    stat = (proc_root / str(pid) / "stat").read_text(encoding="utf-8")
    end = stat.rfind(")")
    if end < 0:
        raise ValueError("invalid proc stat")
    fields = stat[end + 2:].split()
    if not boot or len(fields) < 20:
        raise ValueError("incomplete process identity")
    return {"pid": pid, "boot_id": boot, "start_ticks": int(fields[19]), "state": fields[0]}


class QueuedContractMismatch(PermissionError):
    """A queued job cannot be adopted under the current execution contract."""


def read_index_publication_intent(journal_path: Path, run_id: str) -> tuple[dict[str, Any], str]:
    """Read an immutable publication intent and bind its journal path and complete row."""
    path = Path(journal_path)
    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or path.is_symlink() or not path.is_file()):
        raise ValueError("invalid publication intent reference")
    absolute = path.resolve(strict=True)
    connection = sqlite3.connect(absolute.as_uri() + "?mode=ro", uri=True, timeout=1)
    connection.row_factory = sqlite3.Row
    try:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name IN "
            "('index_publication_intents_no_update','index_publication_intents_no_delete')")}
        if names != {"index_publication_intents_no_update", "index_publication_intents_no_delete"}:
            raise PermissionError("publication intent immutability guards are missing")
        row = connection.execute("SELECT * FROM index_publication_intents WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise FileNotFoundError("publication intent does not exist")
        intent = dict(row)
        payload = json.dumps({"schema": "newera-index-publication-intent-v1", "journal_path": str(absolute),
                              "intent": intent}, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        return intent, hashlib.sha256(payload).hexdigest()
    finally:
        connection.close()


def verify_index_publication_worker(*, journal_path: Path, run_id: str, intent_sha256: str,
                                    snapshot_path: Path, output_path: Path, snapshot_sha256: str) -> dict[str, str]:
    """Recheck intent, registered worker and live supervisor before an index commit."""
    intent, digest = read_index_publication_intent(journal_path, run_id)
    if (digest != intent_sha256 or intent["snapshot_sha256"] != snapshot_sha256
            or intent["snapshot_path"] != str(snapshot_path) or str(Path(intent["artifact_root"]) / intent["output_name"]) != str(output_path)
            or intent["cwd"] != str(Path.cwd())):
        raise PermissionError("publication worker differs from immutable intent")
    conn = sqlite3.connect(Path(journal_path).resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=1)
    conn.row_factory = sqlite3.Row
    try:
        job = conn.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        worker = conn.execute("SELECT * FROM job_workers WHERE run_id=?", (run_id,)).fetchone()
        group = conn.execute("SELECT process_group_id FROM job_worker_groups WHERE run_id=?", (run_id,)).fetchone()
        namespace = conn.execute("SELECT pid_namespace_inode FROM job_worker_namespaces WHERE run_id=?", (run_id,)).fetchone()
        gate = conn.execute("SELECT state FROM job_startup_gates WHERE run_id=?", (run_id,)).fetchone()
        preflight = conn.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,)).fetchone()
        data = json.loads(preflight[0]) if preflight else {}
        if (job is None or worker is None or group is None or namespace is None or gate is None
                or job["state"] != "running" or job["device"] != "cuda:0"
                or job["artifact_root"] != intent["artifact_root"] or json.loads(job["budget_json"]) != json.loads(intent["budget_json"])
                or worker["pid"] != os.getpid() or group[0] != os.getpgrp() or group[0] != os.getpid()
                or namespace[0] != os.stat('/proc/self/ns/pid').st_ino or gate[0] != 'release_started'
                or not isinstance(data, dict) or data.get("operation") != "index_publish_bound_v2"
                or data.get("startup_barrier") != "worker_registered_v1" or not isinstance(data.get("gpu"), dict)
                or data.get("publish_intent_sha256") != digest or data.get("publish_job_id") != run_id
                or data.get("publish_journal") != str(journal_path) or data.get("publish_snapshot_sha256") != snapshot_sha256
                or data.get("publish_snapshot_path") != str(snapshot_path) or data.get("publish_output_path") != str(output_path)
                or data.get("publish_expected_gpu_name") != intent["expected_gpu_name"] or data.get("publish_cwd") != intent["cwd"]):
            raise PermissionError("publication worker registration or supervisor preflight is invalid")
        identity = process_identity(os.getpid())
        supervisor = process_identity(job["pid"])
        if ((identity["boot_id"], identity["start_ticks"]) != (worker["boot_id"], worker["start_ticks"])
                or (supervisor["boot_id"], supervisor["start_ticks"]) != (job["boot_id"], job["start_ticks"])
                or supervisor["state"] in {"Z", "X"}):
            raise PermissionError("publication worker or supervisor identity changed")
        return {"run_id": run_id, "intent_sha256": digest, "snapshot_sha256": snapshot_sha256}
    finally:
        conn.close()


class JobStore:
    """Standalone SQLite journal for local worker ownership, not a task executor."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=2, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        initial_version = int(self.db.execute("PRAGMA user_version").fetchone()[0])
        if initial_version > JOB_JOURNAL_SCHEMA_VERSION:
            self.db.close()
            raise RuntimeError("job journal schema is newer than this implementation")
        initial_tables = {row[0] for row in self.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if initial_version == 0 and initial_tables:
            self.db.close()
            raise RuntimeError("unversioned job journal requires explicit digest-confirmed migration")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS jobs(
            run_id TEXT PRIMARY KEY, command_sha256 TEXT NOT NULL, device TEXT NOT NULL,
            budget_json TEXT NOT NULL, artifact_root TEXT NOT NULL, state TEXT NOT NULL,
            owner_token_sha256 TEXT, pid INTEGER, boot_id TEXT, start_ticks INTEGER,
            created_at REAL NOT NULL, heartbeat_at REAL, finished_at REAL, exit_code INTEGER,
            result_json TEXT, reason TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS job_gpu_faults(
            run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, observed_at REAL NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS job_import_replays(
            source_run_id TEXT PRIMARY KEY, replay_run_id TEXT NOT NULL UNIQUE, created_at REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS job_import_replays_no_update BEFORE UPDATE ON job_import_replays
            BEGIN SELECT RAISE(ABORT,'import replay reservation is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS job_import_replays_no_delete BEFORE DELETE ON job_import_replays
            BEGIN SELECT RAISE(ABORT,'import replay reservation is immutable'); END""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS http_query_intents(
            run_id TEXT PRIMARY KEY, artifact_root TEXT NOT NULL, request_sha256 TEXT NOT NULL,
            snapshot_path TEXT NOT NULL, snapshot_sha256 TEXT NOT NULL, snapshot_run_id TEXT, created_at REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS http_query_intents_no_update BEFORE UPDATE ON http_query_intents
            BEGIN SELECT RAISE(ABORT,'query intent is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS http_query_intents_no_delete BEFORE DELETE ON http_query_intents
            BEGIN SELECT RAISE(ABORT,'query intent is immutable'); END""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS job_queued_recoveries(
            run_id TEXT PRIMARY KEY, command_sha256 TEXT NOT NULL, recovered_at REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS job_queued_recoveries_no_update BEFORE UPDATE ON job_queued_recoveries
            BEGIN SELECT RAISE(ABORT,'queued recovery evidence is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS job_queued_recoveries_no_delete BEFORE DELETE ON job_queued_recoveries
            BEGIN SELECT RAISE(ABORT,'queued recovery evidence is immutable'); END""")
        if initial_version == 0 and not initial_tables:
            self.db.execute(f"PRAGMA user_version={JOB_JOURNAL_SCHEMA_VERSION}")

    def close(self) -> None:
        self.db.close()

    def reserve_index_publication(self, run_id: str, *, artifact_root: Path, snapshot_path: Path,
                                  snapshot_sha256: str, output_name: str, expected_gpu_name: str,
                                  budget: dict[str, Any], cwd: Path) -> None:
        """Durably bind a new publication ID before any GPU admission or worker launch."""
        if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
                or not isinstance(snapshot_sha256, str) or not _SHA256.fullmatch(snapshot_sha256)
                or not isinstance(output_name, str) or Path(output_name).name != output_name
                or output_name in {"", ".", "..", f"{run_id}.stdout.log", f"{run_id}.stderr.log"}
                or not isinstance(expected_gpu_name, str) or not expected_gpu_name
                or not isinstance(budget, dict) or isinstance(budget.get("wall_seconds"), bool)
                or not isinstance(budget.get("wall_seconds"), (int, float))
                or not math.isfinite(budget["wall_seconds"]) or not 0 < budget["wall_seconds"] <= 600
                or budget.get("max_vram_bytes") != 2 * 1024**3 or budget.get("max_artifact_bytes") != 8 * 1024**2
                or set(budget) != {"wall_seconds", "max_vram_bytes", "max_artifact_bytes"}):
            raise ValueError("invalid index publication intent")
        root = artifact_root.resolve(strict=True)
        workdir = cwd.resolve(strict=True)
        snapshot = Path(snapshot_path)
        if not root.is_dir() or not workdir.is_dir() or not snapshot.is_absolute():
            raise ValueError("publication intent requires absolute local paths")
        if (root / output_name).exists() or (root / output_name).is_symlink():
            raise FileExistsError("publication output already exists")
        self.db.execute("""CREATE TABLE IF NOT EXISTS index_publication_intents(
            run_id TEXT PRIMARY KEY, artifact_root TEXT NOT NULL, snapshot_path TEXT NOT NULL,
            snapshot_sha256 TEXT NOT NULL, output_name TEXT NOT NULL, expected_gpu_name TEXT NOT NULL,
            budget_json TEXT NOT NULL, cwd TEXT NOT NULL, created_at REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_intents_no_update BEFORE UPDATE ON index_publication_intents
            BEGIN SELECT RAISE(ABORT,'index publication intent is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_intents_no_delete BEFORE DELETE ON index_publication_intents
            BEGIN SELECT RAISE(ABORT,'index publication intent is immutable'); END""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS index_publication_intent_owners(
            run_id TEXT PRIMARY KEY, pid INTEGER NOT NULL, boot_id TEXT NOT NULL,
            start_ticks INTEGER NOT NULL, pid_namespace_inode INTEGER NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_owners_no_update BEFORE UPDATE ON index_publication_intent_owners
            BEGIN SELECT RAISE(ABORT,'publication intent owner is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_owners_no_delete BEFORE DELETE ON index_publication_intent_owners
            BEGIN SELECT RAISE(ABORT,'publication intent owner is immutable'); END""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS index_publication_unstarted_closures(
            run_id TEXT PRIMARY KEY, created_at REAL NOT NULL)""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_closures_no_update BEFORE UPDATE ON index_publication_unstarted_closures
            BEGIN SELECT RAISE(ABORT,'publication intent closure is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_closures_no_delete BEFORE DELETE ON index_publication_unstarted_closures
            BEGIN SELECT RAISE(ABORT,'publication intent closure is immutable'); END""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS index_publication_closed_job_guard BEFORE INSERT ON jobs
            WHEN EXISTS (SELECT 1 FROM index_publication_unstarted_closures WHERE run_id=new.run_id)
            BEGIN SELECT RAISE(ABORT,'closed publication intent cannot start'); END""")
        owner = process_identity(os.getpid())
        namespace = os.stat('/proc/self/ns/pid').st_ino
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (run_id,)).fetchone():
                raise FileExistsError("publication job ID already exists")
            try:
                self.db.execute("INSERT INTO index_publication_intents VALUES(?,?,?,?,?,?,?,?,?)",
                    (run_id, str(root), str(snapshot), snapshot_sha256, output_name, expected_gpu_name,
                     json.dumps(budget, sort_keys=True, allow_nan=False), str(workdir), time.time()))
                self.db.execute("INSERT INTO index_publication_intent_owners VALUES(?,?,?,?,?)",
                                (run_id, owner["pid"], owner["boot_id"], owner["start_ticks"], namespace))
            except sqlite3.IntegrityError as exc:
                raise FileExistsError("publication intent already exists") from exc
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def close_unstarted_index_publication(self, run_id: str) -> bool:
        """Record that this submitter returned before any job could be registered."""
        identity = process_identity(os.getpid())
        namespace = os.stat('/proc/self/ns/pid').st_ino
        self.db.execute("BEGIN IMMEDIATE")
        try:
            owner = self.db.execute("SELECT pid,boot_id,start_ticks,pid_namespace_inode FROM index_publication_intent_owners "
                                    "WHERE run_id=?", (run_id,)).fetchone()
            if (owner is None or tuple(owner) != (identity["pid"], identity["boot_id"], identity["start_ticks"], namespace)
                    or self.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (run_id,)).fetchone()):
                self.db.rollback()
                return False
            self.db.execute("INSERT INTO index_publication_unstarted_closures VALUES(?,?)", (run_id, time.time()))
            self.db.commit()
            return True
        except BaseException:
            self.db.rollback()
            raise

    def owns_index_publication_intent(self, run_id: str) -> bool:
        """Check that only the process which reserved an intent can launch it."""
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                               "AND name='index_publication_intent_owners'").fetchone():
            return False
        row = self.db.execute("SELECT pid,boot_id,start_ticks,pid_namespace_inode FROM index_publication_intent_owners "
                              "WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return False
        identity = process_identity(os.getpid())
        return tuple(row) == (identity["pid"], identity["boot_id"], identity["start_ticks"],
                              os.stat('/proc/self/ns/pid').st_ino)

    def create(self, run_id: str, *, command_sha256: str, device: str,
               budget: dict[str, Any], artifact_root: Path) -> None:
        if (not isinstance(run_id, str) or not 1 <= len(run_id) <= 128
                or not isinstance(command_sha256, str) or not _SHA256.fullmatch(command_sha256)):
            raise ValueError("run ID and command SHA-256 are required")
        if device not in {"none", "cuda:0"}:
            raise ValueError("supported devices are none and ROCm cuda:0")
        if (not isinstance(budget, dict) or isinstance(budget.get("wall_seconds"), bool)
                or not isinstance(budget.get("wall_seconds"), (int, float)) or not 0 < budget["wall_seconds"] <= 86400
                or isinstance(budget.get("max_artifact_bytes"), bool)
                or not isinstance(budget.get("max_artifact_bytes"), int) or not 0 < budget["max_artifact_bytes"] <= 2**30
                or (device == "cuda:0" and (isinstance(budget.get("max_vram_bytes"), bool)
                    or not isinstance(budget.get("max_vram_bytes"), int) or budget["max_vram_bytes"] <= 0))):
            raise ValueError("bounded wall, artifact and GPU memory budgets are required")
        root = artifact_root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("artifact root must be an existing directory")
        self.db.execute("INSERT INTO jobs(run_id,command_sha256,device,budget_json,artifact_root,state,created_at) "
                        "VALUES(?,?,?,?,?,'queued',?)",
                        (run_id, command_sha256, device, json.dumps(budget, sort_keys=True, allow_nan=False),
                         str(root), time.time()))

    def claim(self, run_id: str) -> str:
        """Atomically claim a queued run for this exact worker process."""
        identity = process_identity(os.getpid())
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        updated = self.db.execute(
            "UPDATE jobs SET state='running',owner_token_sha256=?,pid=?,boot_id=?,start_ticks=?,heartbeat_at=? "
            "WHERE run_id=? AND state='queued'",
            (token_hash, identity["pid"], identity["boot_id"], identity["start_ticks"], time.time(), run_id),
        ).rowcount
        if updated != 1:
            raise RuntimeError("job is not queued or has already been claimed")
        return token

    def is_pristine_queued(self, run_id: str, *, artifact_root: Path) -> bool:
        """Check that a queued row has no ownership or evidence of a prior launch."""
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if (row is None or row["state"] != "queued" or row["device"] != "cuda:0"
                or row["artifact_root"] != str(artifact_root.resolve(strict=True))
                or any(row[key] is not None for key in ("owner_token_sha256", "pid", "boot_id", "start_ticks",
                    "heartbeat_at", "finished_at", "exit_code", "result_json", "reason"))):
            return False
        tables = {item[0] for item in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("job_preflights", "job_workers", "job_worker_groups", "job_worker_namespaces",
                      "job_gpu_faults", "job_startup_gates", "job_queued_recoveries"):
            if table in tables and self.db.execute(f"SELECT 1 FROM {table} WHERE run_id=?", (run_id,)).fetchone():
                return False
        return True

    def claim_exact_queued(self, run_id: str, *, command_sha256: str, device: str,
                           budget: dict[str, Any], artifact_root: Path) -> str:
        """Claim a pristine queued row only when its full execution contract still matches."""
        if self.db.in_transaction:
            raise RuntimeError("queued recovery requires a clean transaction")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT command_sha256,device,budget_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            if (not self.is_pristine_queued(run_id, artifact_root=artifact_root) or row is None
                    or row["command_sha256"] != command_sha256 or row["device"] != device
                    or json.loads(row["budget_json"]) != budget):
                raise QueuedContractMismatch("queued job execution contract or ownership changed")
            token = self.claim(run_id)
            self.db.execute("INSERT INTO job_queued_recoveries VALUES(?,?,?)", (run_id, command_sha256, time.time()))
            self.db.commit()
            return token
        except BaseException:
            self.db.rollback()
            raise

    def _owned(self, run_id: str, token: str, *, allow_unknown: bool = False) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        digest = hashlib.sha256(token.encode()).hexdigest() if isinstance(token, str) else ""
        allowed_states = {"running", "unknown"} if allow_unknown else {"running"}
        if (row is None or row["state"] not in allowed_states or not row["owner_token_sha256"]
                or not hmac.compare_digest(digest, row["owner_token_sha256"])):
            raise PermissionError("job is not running under this ownership token")
        return row

    def heartbeat(self, run_id: str, token: str) -> None:
        row = self._owned(run_id, token)
        identity = process_identity(os.getpid())
        if (identity["pid"], identity["boot_id"], identity["start_ticks"]) != (
            row["pid"], row["boot_id"], row["start_ticks"]
        ):
            raise PermissionError("only the claimed worker can heartbeat")
        changed = self.db.execute("UPDATE jobs SET heartbeat_at=? WHERE run_id=? AND state='running' "
                                  "AND owner_token_sha256=?", (time.time(), run_id, row["owner_token_sha256"])).rowcount
        if changed != 1:
            raise PermissionError("job ownership changed during heartbeat")

    def _verify_receipt(self, row: sqlite3.Row, receipt: dict[str, Any], *, expected_exit: int = 0) -> None:
        if (not isinstance(receipt, dict) or receipt.get("run_id") != row["run_id"]
                or receipt.get("command_sha256") != row["command_sha256"]
                or type(receipt.get("exit_code")) is not int or receipt["exit_code"] != expected_exit):
            raise ValueError("completion receipt does not bind this run and exit code")
        artifacts = receipt.get("artifacts")
        if not isinstance(artifacts, list) or not 1 <= len(artifacts) <= 32:
            raise ValueError("completion receipt requires 1-32 artifacts")
        root = Path(row["artifact_root"])
        limit = json.loads(row["budget_json"])["max_artifact_bytes"]
        deadline = time.monotonic() + 5.0
        total = 0
        seen = set()
        for item in artifacts:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
                raise ValueError("invalid artifact receipt")
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts or item["path"] in seen or not _SHA256.fullmatch(item["sha256"]):
                raise ValueError("artifact path or hash is invalid")
            seen.add(item["path"])
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("artifact escapes its root or is not a file")
            before = path.stat()
            total += before.st_size
            if total > limit:
                raise ValueError("artifact verification exceeds budget")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("artifact verification exceeded its time budget")
                    digest.update(block)
            after = path.stat()
            if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                    != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                    or digest.hexdigest() != item["sha256"]):
                raise ValueError("artifact changed or its digest does not match")

    def finish(self, run_id: str, token: str, *, exit_code: int,
               receipt: dict[str, Any] | None = None, interrupted: bool = False,
               interruption_reason: str | None = None, failure_reason: str | None = None) -> str:
        """Record supervisor-reported exit; zero requires a verified artifact receipt."""
        if (isinstance(exit_code, bool) or not isinstance(exit_code, int) or not isinstance(interrupted, bool)
                or (not interrupted and interruption_reason is not None)
                or (interruption_reason is not None and (not isinstance(interruption_reason, str)
                                                         or not re.fullmatch(r"[a-z0-9_]{1,64}", interruption_reason)))
                or (failure_reason is not None and (failure_reason != "artifact_storage_exhausted"
                                                     or exit_code <= 0 or interrupted))):
            raise ValueError("invalid job completion or interruption reason")
        row = self._owned(run_id, token, allow_unknown=True)
        state = "interrupted" if interrupted or exit_code < 0 else "failed" if exit_code else "unknown"
        reason = ((interruption_reason or "supervisor_interrupted") if interrupted else failure_reason
                  if failure_reason is not None else "signal_exit" if exit_code < 0 else
                  "nonzero_exit" if exit_code else "missing_completion_receipt")
        if not interrupted and exit_code == 0 and receipt is not None:
            if isinstance(receipt, dict) and receipt.get("kind") in ("failed_output_v1", "index_busy_output_v1"):
                raise ValueError("failed output receipt cannot prove success")
            self._verify_receipt(row, receipt)
            state, reason = "succeeded", None
        elif receipt is not None:
            valid_kind = (isinstance(receipt, dict) and
                          ((row["device"] == "none" and receipt.get("kind") == "failed_output_v1")
                           or (row["device"] == "cuda:0" and receipt.get("kind") == "index_busy_output_v1")))
            if interrupted or exit_code != 1 or not valid_kind:
                raise ValueError("failure receipt requires a matching uninterrupted job with exit code one")
            self._verify_receipt(row, receipt, expected_exit=exit_code)
        if self.db.in_transaction:
            raise RuntimeError("job completion requires a clean transaction")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            current = self._owned(run_id, token, allow_unknown=True)
            fault = self.pending_gpu_fault(run_id)
            if fault is not None:
                state, reason = "interrupted", "gpu_" + fault
            changed = self.db.execute(
                "UPDATE jobs SET state=?,reason=?,finished_at=?,exit_code=?,result_json=? "
                "WHERE run_id=? AND state=? AND owner_token_sha256=?",
                (state, reason, time.time(), exit_code,
                 json.dumps(receipt, sort_keys=True) if receipt is not None else None,
                 run_id, current["state"], current["owner_token_sha256"]),
            ).rowcount
            if changed != 1:
                raise PermissionError("job ownership changed during completion")
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        return state

    def record_gpu_fault(self, run_id: str, kind: str) -> None:
        """Persist one trusted monitor signal for a currently running GPU job."""
        if kind not in {"device_lost", "pcie_link_down", "hip_unavailable", "identity_changed", "monitor_unavailable"}:
            raise ValueError("unrecognized GPU fault")
        inserted = self.db.execute(
            "INSERT OR IGNORE INTO job_gpu_faults(run_id,kind,observed_at) "
            "SELECT run_id,?,? FROM jobs WHERE run_id=? AND state='running' AND device='cuda:0'",
            (kind, time.time(), run_id),
        ).rowcount
        if inserted != 1:
            existing = self.db.execute(
                "SELECT f.kind FROM job_gpu_faults f JOIN jobs j ON j.run_id=f.run_id "
                "WHERE f.run_id=? AND j.state='running' AND j.device='cuda:0'", (run_id,),
            ).fetchone()
            if existing is not None and existing["kind"] == kind:
                return
            raise RuntimeError("GPU fault could not be recorded for an active GPU job")

    def pending_gpu_fault(self, run_id: str) -> str | None:
        row = self.db.execute("SELECT kind FROM job_gpu_faults WHERE run_id=?", (run_id,)).fetchone()
        return str(row["kind"]) if row is not None else None

    def mark_unknown(self, run_id: str, token: str, reason: str) -> None:
        """Record an unresolved supervisor outcome without asserting worker exit."""
        row = self._owned(run_id, token)
        if not isinstance(reason, str) or not reason or len(reason) > 128:
            raise ValueError("unknown outcome requires a bounded reason")
        changed = self.db.execute("UPDATE jobs SET state='unknown',reason=? WHERE run_id=? "
                                  "AND state='running' AND owner_token_sha256=?",
                                  (reason, run_id, row["owner_token_sha256"])).rowcount
        if changed != 1:
            raise PermissionError("job ownership changed during unknown transition")

    def _observe_worker(self, run_id: str) -> dict[str, Any] | None:
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_workers'").fetchone():
            return None
        row = self.db.execute("SELECT * FROM job_workers WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        try:
            candidate = process_identity(row["pid"])
            if ((candidate["boot_id"], candidate["start_ticks"]) == (row["boot_id"], row["start_ticks"])
                    and candidate["state"] not in {"Z", "X"}):
                return {"pid": candidate["pid"], "kernel_state": candidate["state"]}
        except (OSError, ValueError, IndexError):
            pass
        return None

    def _worker_termination_confirmed(self, run_id: str) -> bool:
        """Confirm the registered worker and its process group exited in the original PID namespace."""
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_workers'").fetchone():
            return False
        row = self.db.execute("SELECT * FROM job_workers WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return False
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_worker_groups'").fetchone():
            return False
        group = self.db.execute("SELECT process_group_id FROM job_worker_groups WHERE run_id=?", (run_id,)).fetchone()
        if group is None or group[0] != row["pid"]:
            return False
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_worker_namespaces'").fetchone():
            return False
        namespace = self.db.execute("SELECT pid_namespace_inode FROM job_worker_namespaces WHERE run_id=?",
                                    (run_id,)).fetchone()
        try:
            if namespace is None or namespace[0] != os.stat("/proc/self/ns/pid").st_ino:
                return False
        except OSError:
            return False
        try:
            candidate = process_identity(row["pid"])
        except FileNotFoundError:
            # process_identity reads boot_id first; recheck it so an unavailable
            # proc mount is not mistaken for evidence that the PID disappeared.
            try:
                boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            except (OSError, UnicodeError):
                return False
            if not boot:
                return False
            try:
                os.kill(row["pid"], 0)
            except ProcessLookupError:
                terminated = True
            except OSError:
                return False
            else:
                return False
        except (OSError, ValueError, IndexError):
            return False
        else:
            terminated = ((candidate["boot_id"], candidate["start_ticks"]) != (row["boot_id"], row["start_ticks"])
                          or candidate["state"] in {"Z", "X"})
        if not terminated:
            return False
        try:
            os.killpg(group[0], 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False

    def _inspect_unreceipted_artifacts(self, row: sqlite3.Row) -> dict[str, Any]:
        """Hash only declared, bounded outputs after worker termination; never confer trust."""
        run_id = str(row["run_id"])
        if row["state"] not in {"failed", "interrupted", "unknown"} or row["result_json"] is not None:
            return {"state": "not_applicable", "receipt_verified": False, "artifacts": []}
        if not self._worker_termination_confirmed(run_id):
            return {"state": "outcome_unresolved", "receipt_verified": False, "artifacts": []}
        try:
            tables = {row[0] for row in self.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='job_preflights'",
            )}
            if "job_preflights" not in tables:
                return {"state": "inspection_unavailable", "reason": "preflight_table_missing",
                        "receipt_verified": False, "artifacts": []}
            preflight = self.db.execute(
                "SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,),
            ).fetchone()
            if preflight is None:
                return {"state": "inspection_unavailable", "reason": "preflight_missing",
                        "receipt_verified": False, "artifacts": []}
            payload = json.loads(preflight[0])
            paths = payload.get("expected_output_paths")
            limit = payload.get("max_artifact_bytes")
            row_limit = json.loads(row["budget_json"]).get("max_artifact_bytes")
            if (not isinstance(paths, list) or not 1 <= len(paths) <= 32
                    or any(not isinstance(path, str) or not path or "\x00" in path for path in paths)
                    or len(set(paths)) != len(paths) or type(limit) is not int or limit != row_limit
                    or not 0 < limit <= 2**30):
                raise ValueError("invalid immutable output binding")
            root = Path(row["artifact_root"]).resolve(strict=True)
            if not root.is_dir():
                raise ValueError("artifact root is not a directory")
            root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {"state": "inspection_unavailable", "reason": "invalid_or_missing_binding",
                    "receipt_verified": False, "artifacts": []}

        artifacts: list[dict[str, Any]] = []
        total = 0
        deadline = time.monotonic() + 5.0
        try:
            for name in paths:
                relative = Path(name)
                if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                        or relative.as_posix() != name or any(part in {"", "."} for part in relative.parts)):
                    raise ValueError("unsafe output path")
                current_fd = os.dup(root_fd)
                try:
                    missing_parent = False
                    for part in relative.parts[:-1]:
                        try:
                            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                              dir_fd=current_fd)
                        except FileNotFoundError:
                            artifacts.append({"path": name, "state": "missing"})
                            missing_parent = True
                            break
                        os.close(current_fd)
                        current_fd = next_fd
                    if missing_parent:
                        continue
                    try:
                        file_fd = os.open(relative.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                          dir_fd=current_fd)
                    except FileNotFoundError:
                        artifacts.append({"path": name, "state": "missing"})
                        continue
                    try:
                        before = os.fstat(file_fd)
                        if not stat.S_ISREG(before.st_mode):
                            raise ValueError("declared output is not a regular file")
                        total += before.st_size
                        if total > limit:
                            raise ValueError("artifact inspection exceeds byte budget")
                        digest = hashlib.sha256()
                        bytes_read = 0
                        while True:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("artifact inspection exceeded its time budget")
                            block = os.read(file_fd, min(1024 * 1024, before.st_size - bytes_read + 1))
                            if not block:
                                break
                            bytes_read += len(block)
                            if bytes_read > before.st_size:
                                raise ValueError("artifact grew during inspection")
                            digest.update(block)
                        after = os.fstat(file_fd)
                        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
                            raise ValueError("artifact changed during inspection")
                        artifacts.append({"path": name, "state": "present_untrusted", "size_bytes": before.st_size,
                                          "sha256": digest.hexdigest()})
                    finally:
                        os.close(file_fd)
                finally:
                    os.close(current_fd)
        except (OSError, ValueError, TimeoutError):
            return {"state": "inspection_unavailable", "reason": "artifact_unreadable_or_over_budget",
                    "receipt_verified": False, "artifacts": []}
        finally:
            os.close(root_fd)
        present = any(item["state"] == "present_untrusted" for item in artifacts)
        return {"state": "partial_untrusted" if present else "no_partial_artifacts",
                "receipt_verified": False, "total_size_bytes": total, "artifacts": artifacts}

    def inspect_inventory_result(self, run_id: str) -> dict[str, Any]:
        """Read a bounded inventory summary only if it matches the job's recorded receipt."""
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        if row["state"] != "succeeded" or not row["result_json"]:
            return {"artifact_status": "not_verified"}
        try:
            receipt = json.loads(row["result_json"])
            artifacts = receipt["artifacts"]
            if (receipt.get("run_id") != run_id or receipt.get("command_sha256") != row["command_sha256"]
                    or receipt.get("exit_code") != 0 or not isinstance(artifacts, list) or len(artifacts) != 1):
                raise ValueError("invalid receipt")
            item = artifacts[0]
            relative = Path(item["path"])
            root = Path(row["artifact_root"])
            if relative.is_absolute() or ".." in relative.parts or not _SHA256.fullmatch(item["sha256"]):
                raise ValueError("invalid artifact identity")
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("artifact escapes root")
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if before.st_size > 16 * 1024 * 1024:
                    return {"artifact_status": "too_large_to_inspect"}
                content = stream.read(16 * 1024 * 1024 + 1)
                after = os.fstat(stream.fileno())
            current = path.stat()
            if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) !=
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                    or (after.st_dev, after.st_ino) != (current.st_dev, current.st_ino)
                    or len(content) != before.st_size
                    or not hmac.compare_digest(hashlib.sha256(content).hexdigest(), item["sha256"])):
                raise ValueError("artifact changed")
            payload = json.loads(content)
            if isinstance(payload, dict) and payload.get("schema") == "newera-authorized-coverage-auto-plan-v1":
                from ..catalog.batch import plan_coverage_shards

                plan = payload.get("plan")
                if (payload.get("status") != "complete" or payload.get("replay_verified") is not True
                        or payload.get("training_eligibility") != "not_evaluated"
                        or not isinstance(payload.get("dataset_id"), str)
                        or type(payload.get("authorized_records")) is not int or payload["authorized_records"] < 0
                        or type(payload.get("pages")) is not int or not 1 <= payload["pages"] <= 1024
                        or (plan is not None and (not isinstance(plan, dict)
                            or plan != plan_coverage_shards(payload["dataset_id"], plan.get("boundaries"))))):
                    raise ValueError("invalid authorized coverage plan")
                return {"artifact_status": "verified", "coverage_plan_status": "complete",
                        "dataset_id": payload["dataset_id"], "authorized_records": payload["authorized_records"],
                        "pages": payload["pages"], "shards": len(plan["shards"]) if plan else 1,
                        "generation": payload.get("governance_generation"),
                        "current_authorization": "not_rechecked", "eligibility": "not_evaluated"}
            if (isinstance(payload, dict) and payload.get("schema") in {"newera-authorized-source-coverage-scan-v1",
                                                                        "newera-authorized-coverage-shard-merge-v1"}
                    and payload.get("status") in {"complete", "partial"}
                    and payload.get("training_eligibility") == "not_evaluated"):
                groups = payload.get("groups")
                total = payload.get("authorized_records")
                if (not isinstance(groups, list) or len(groups) > 25600 or type(total) is not int or total < 0
                        or any(not isinstance(group, dict) or any(type(group.get(key)) is not int or group[key] < 0
                               for key in ("records", "active_pair_model_unchecked", "missing_or_stale_pair"))
                               or group["records"] != group["active_pair_model_unchecked"] + group["missing_or_stale_pair"]
                               for group in groups)
                        or sum(group["records"] for group in groups) != total):
                    raise ValueError("invalid authorized coverage aggregate")
                return {"artifact_status": "verified", "coverage_status": payload["status"],
                        "coverage_scope": ("merged" if payload["schema"] == "newera-authorized-coverage-shard-merge-v1"
                                           else "shard" if payload.get("id_after") is not None
                                           or payload.get("id_through") is not None else "dataset"),
                        "pages": payload.get("pages"), "authorized_records": total,
                        "reason": payload.get("reason"),
                        "active_pairs": sum(group["active_pair_model_unchecked"] for group in groups),
                        "missing_or_stale_pairs": sum(group["missing_or_stale_pair"] for group in groups),
                        "dataset_id": payload.get("dataset_id"), "generation": payload.get("governance_generation"),
                        "index_snapshot_sha256": payload.get("index_snapshot_sha256"),
                        "current_authorization": "not_rechecked", "eligibility": "not_evaluated"}
            if (not isinstance(payload, dict) or payload.get("schema") != "newera-catalog-inventory-v1"
                    or payload.get("status") not in {"complete", "partial", "stale", "failed"}
                    or payload.get("eligibility") != "not_evaluated"):
                raise ValueError("invalid inventory result")
            return {"artifact_status": "verified", "inventory_status": payload["status"],
                    "generation": payload.get("generation"), "pages": payload.get("pages"),
                    "eligibility": payload["eligibility"], "reason": payload.get("reason")}
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return {"artifact_status": "invalid_or_missing"}

    def inspect_import_progress(self, run_id: str) -> dict[str, Any]:
        """Count preview IDs in the bound database without reading source or record content.

        This point-in-time metadata observation neither verifies the content nor
        authorizes replay. Job and worker state must be checked separately.
        """
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id):
            return {"inspection": "invalid_or_missing_binding"}
        try:
            preflight = self.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,)).fetchone()
            payload = json.loads(preflight[0])
            binding = payload["import_binding"]
            intent_sha, preview_sha = binding["intent_sha256"], binding["preview_sha256"]
            if (payload.get("entry_point") != "audit_import_commit" or not isinstance(intent_sha, str)
                    or not _SHA256.fullmatch(intent_sha) or not isinstance(preview_sha, str)
                    or not _SHA256.fullmatch(preview_sha)):
                raise ValueError("invalid import binding")
            root = Path(row["artifact_root"]).resolve(strict=True)
            intent_path = (root / (run_id + ".intent.json")).resolve(strict=True)
            if not intent_path.is_relative_to(root):
                raise ValueError("intent outside artifact root")
            with intent_path.open("rb") as stream:
                intent_bytes = stream.read(1024 * 1024 + 1)
            if len(intent_bytes) > 1024 * 1024 or hashlib.sha256(intent_bytes).hexdigest() != intent_sha:
                raise ValueError("intent digest mismatch")
            intent = json.loads(intent_bytes)
            if (intent.get("schema") != "newera-audit-import-intent-v1" or intent.get("run_id") != run_id
                    or intent.get("preview_sha256") != preview_sha):
                raise ValueError("intent binding mismatch")
            preview_path = Path(intent["preview_path"])
            if not preview_path.is_absolute():
                raise ValueError("preview path must be absolute")
            with preview_path.open("rb") as stream:
                preview_bytes = stream.read(1024 * 1024 + 1)
            if len(preview_bytes) > 1024 * 1024 or hashlib.sha256(preview_bytes).hexdigest() != preview_sha:
                raise ValueError("preview digest mismatch")
            preview = json.loads(preview_bytes)
            ids = preview.get("record_ids")
            if (preview.get("schema") != "newera-audit-import-preview-v1" or preview.get("status") != "validated"
                    or preview.get("dataset_id") != intent.get("dataset_id") or preview.get("split") != "train"
                    or not isinstance(ids, list) or not 1 <= len(ids) <= 1000 or preview.get("record_count") != len(ids)
                    or any(not isinstance(item, str) or not item or len(item) > 256 for item in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("invalid preview scope")
            database = Path(intent["database"])
            if not database.is_absolute():
                raise ValueError("database path must be absolute")
            before = database.stat()
            if intent.get("database_identity") != {"device": before.st_dev, "inode": before.st_ino}:
                raise ValueError("database identity changed")
            conn = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1, isolation_level=None)
            try:
                deadline = time.monotonic() + 2.0
                conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                conn.execute("PRAGMA query_only=ON")
                conn.execute("BEGIN")
                generation = conn.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()[0]
                found = {}
                for offset in range(0, len(ids), 200):
                    subset = ids[offset:offset + 200]
                    marks = ",".join("?" for _ in subset)
                    for record_id, dataset_id, split, revoked in conn.execute(
                        f"SELECT id,dataset_id,split,revoked FROM records WHERE id IN ({marks})", subset
                    ):
                        found[record_id] = (dataset_id, split, revoked)
                if time.monotonic() >= deadline:
                    raise TimeoutError("import progress inspection exceeded its budget")
            finally:
                conn.close()
            after = database.stat()
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                raise ValueError("database identity changed during inspection")
            counts = {"present_unverified": 0, "missing": 0, "revoked": 0, "scope_mismatch": 0}
            for record_id in ids:
                actual = found.get(record_id)
                if actual is None:
                    counts["missing"] += 1
                elif actual[:2] != (intent["dataset_id"], "train"):
                    counts["scope_mismatch"] += 1
                elif actual[2]:
                    counts["revoked"] += 1
                else:
                    counts["present_unverified"] += 1
            return {"inspection": "metadata_observed", "generation": str(generation), "counts": counts,
                    "content_integrity": "not_evaluated", "authorization": "not_evaluated",
                    "replay_safety": "not_evaluated"}
        except TimeoutError:
            return {"inspection": "unavailable", "reason": "time_budget_exceeded"}
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error).lower():
                return {"inspection": "unavailable", "reason": "time_budget_exceeded"}
            return {"inspection": "unavailable", "reason": "database_error"}
        except (OSError, ValueError, TypeError, KeyError, IndexError, sqlite3.Error):
            return {"inspection": "invalid_or_missing_binding"}

    def reserve_import_replay(self, source_run_id: str, replay_run_id: str) -> dict[str, Any]:
        """Reserve one replay of a terminal failed import, returning its verified intent.

        Unknown or running workers are never replayed. The worker revalidates all
        source authorization before writing; this reservation is not authorization.
        """
        if (not isinstance(source_run_id, str) or not isinstance(replay_run_id, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", source_run_id)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", replay_run_id) or source_run_id == replay_run_id):
            raise ValueError("replay requires two distinct valid run IDs")
        observed = self.inspect_import_progress(source_run_id)
        if (observed.get("inspection") != "metadata_observed"
                or observed["counts"]["revoked"] or observed["counts"]["scope_mismatch"]):
            raise PermissionError("import progress is unavailable, revoked, or has a scope mismatch")
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (source_run_id,)).fetchone()
        preflight = self.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (source_run_id,)).fetchone()
        binding = json.loads(preflight[0])["import_binding"]
        root = Path(row["artifact_root"]).resolve(strict=True)
        intent_path = (root / (source_run_id + ".intent.json")).resolve(strict=True)
        if not intent_path.is_relative_to(root):
            raise PermissionError("source import intent escapes the artifact root")
        with intent_path.open("rb") as stream:
            intent_bytes = stream.read(1024 * 1024 + 1)
        if len(intent_bytes) > 1024 * 1024 or hashlib.sha256(intent_bytes).hexdigest() != binding["intent_sha256"]:
            raise PermissionError("source import intent changed")
        intent = json.loads(intent_bytes)
        if self.db.in_transaction:
            raise RuntimeError("replay reservation requires a clean transaction")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            current = self.db.execute("SELECT state,exit_code FROM jobs WHERE run_id=?", (source_run_id,)).fetchone()
            if (current is None or current["state"] not in {"failed", "interrupted"}
                    or current["exit_code"] is None or not self._worker_termination_confirmed(source_run_id)):
                raise PermissionError("source import is not confirmed terminated and unsuccessful")
            if self.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (replay_run_id,)).fetchone():
                raise ValueError("replay run ID already exists")
            existing = self.db.execute("SELECT replay_run_id FROM job_import_replays WHERE source_run_id=?",
                                       (source_run_id,)).fetchone()
            if existing is None:
                self.db.execute("INSERT INTO job_import_replays VALUES(?,?,?)", (source_run_id, replay_run_id, time.time()))
            elif existing[0] != replay_run_id:
                raise PermissionError("source import already has a reserved replay")
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        return {"intent": intent, "artifact_root": str(root), "source_run_id": source_run_id,
                "replay_run_id": replay_run_id, "progress": observed}

    def recover(self, run_id: str, *, stale_seconds: float = 60) -> dict[str, Any]:
        """Observe worker identity without killing, restarting or inferring success."""
        if (isinstance(stale_seconds, bool) or not isinstance(stale_seconds, (int, float))
                or not 0 < stale_seconds <= 86400):
            raise ValueError("stale_seconds must be in (0,86400]")
        row = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        if row["state"] != "running":
            result = {"state": row["state"], "observation": "not_running"}
            if row["reason"]:
                result["reason"] = row["reason"]
            error = public_job_error(row["state"], row["reason"])
            if error is not None:
                result["error"] = error
            fault = self.pending_gpu_fault(run_id)
            if fault is not None:
                result["gpu_fault"] = fault
            if row["state"] in {"failed", "interrupted"} and row["result_json"] is None:
                result["artifact_inspection"] = self._inspect_unreceipted_artifacts(row)
            worker = self._observe_worker(run_id) if row["state"] == "unknown" else None
            if worker is not None:
                result["worker"] = worker
                result["worker_observation"] = "io_wait" if worker["kernel_state"] == "D" else "live"
            elif row["state"] == "unknown" and self._worker_termination_confirmed(run_id):
                result["observation"] = "result_pending_verification"
                result["artifact_inspection"] = self._inspect_unreceipted_artifacts(row)
            return result
        try:
            identity = process_identity(row["pid"])
        except (OSError, ValueError, IndexError):
            identity = None
        same = identity is not None and (identity["boot_id"], identity["start_ticks"]) == (
            row["boot_id"], row["start_ticks"])
        if not same or identity["state"] in {"Z", "X"}:
            worker = self._observe_worker(run_id)
            changed = self.db.execute("UPDATE jobs SET state='unknown',reason='worker_identity_unavailable' "
                                      "WHERE run_id=? AND state='running' AND owner_token_sha256=?",
                                      (run_id, row["owner_token_sha256"])).rowcount
            if not changed:
                return self.recover(run_id, stale_seconds=stale_seconds)
            result = {"state": "unknown", "observation": "worker_identity_unavailable"}
            result["error"] = public_job_error("unknown", "worker_identity_unavailable")
            fault = self.pending_gpu_fault(run_id)
            if fault is not None:
                result["gpu_fault"] = fault
            if worker is not None:
                result["worker"] = worker
                result["worker_observation"] = "io_wait" if worker["kernel_state"] == "D" else "live"
            elif self._worker_termination_confirmed(run_id):
                result["observation"] = "result_pending_verification"
                terminal = self.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
                result["artifact_inspection"] = self._inspect_unreceipted_artifacts(terminal)
            return result
        supervisor_observation = "io_wait" if identity["state"] == "D" else (
            "stale_heartbeat" if time.time() - row["heartbeat_at"] > stale_seconds else "live")
        worker = self._observe_worker(run_id)
        worker_observation = ("unavailable" if worker is None else
                              "io_wait" if worker["kernel_state"] == "D" else "live")
        observation = "io_wait" if worker_observation == "io_wait" else supervisor_observation
        result = {"state": "running", "observation": observation, "pid": row["pid"],
                  "kernel_state": identity["state"], "supervisor_observation": supervisor_observation,
                  "worker_observation": worker_observation}
        if worker is not None:
            result["worker"] = worker
        fault = self.pending_gpu_fault(run_id)
        if fault is not None:
            result["gpu_fault"] = fault
        return result
