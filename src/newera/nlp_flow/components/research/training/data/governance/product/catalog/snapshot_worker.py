"""Create an isolated governance snapshot without overwriting published history."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...provenance.identity import canonical_json, stable_id
from ...provenance.snapshot import current_snapshot
from ...runtime.context import current_runtime_context
from ...runtime.store import GovernanceStore
from .scoped_snapshot import build_scoped_snapshot, commit_train_import, preview_train_import


def _workspace_root() -> Path:
    return current_runtime_context().require_project_root()


def _registry_path() -> Path:
    return current_runtime_context().registry_path


def _governance_database_path() -> Path:
    return current_runtime_context().data_root / "training_data_catalog/governance.sqlite"


def _guard_legacy_builder() -> None:
    """Do not let the legacy catalog hash potentially sealed route artifacts."""
    registry = json.loads(_registry_path().read_text(encoding="utf-8"))
    datasets = registry.get("datasets") if isinstance(registry, dict) else None
    if not isinstance(datasets, list):
        raise PermissionError("cannot establish snapshot dataset scope")
    for dataset in datasets:
        if not isinstance(dataset, dict) or not isinstance(dataset.get("routes"), dict):
            raise PermissionError("cannot establish snapshot route scope")
        if any(state in {"approved", "evaluation_only"} for state in dataset["routes"].values()):
            raise PermissionError("legacy snapshot builder may hash protected route artifacts; scoped builder required")


def build_staged_snapshot(
    output: Path, *, database: Path | None = None, kgraph_root: Path | None = None,
    builder: Callable[..., dict[str, Any]] = current_snapshot,
) -> dict[str, Any]:
    """Write a new snapshot after checking DB generation and connection-local data version.

    File dependencies can change during construction: the snapshot is a staged
    candidate and must pass the existing complete freshness check before use.
    """
    database = _governance_database_path() if database is None else database
    if builder is current_snapshot and database.resolve() != _governance_database_path().resolve():
        raise ValueError("snapshot builder is bound to the configured governance database")
    if builder is current_snapshot:
        _guard_legacy_builder()
    if output.exists() or output.is_symlink():
        raise FileExistsError("staged snapshot path already exists")
    uri = database.resolve(strict=True).as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=1, isolation_level=None) as connection:
        initial = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if initial is None:
            raise ValueError("governance database has no generation")
        initial_version = connection.execute("PRAGMA data_version").fetchone()[0]
        payload = builder(kgraph_root=kgraph_root)
        final = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        final_version = connection.execute("PRAGMA data_version").fetchone()[0]
    if (final is None or final[0] != initial[0] or initial_version != final_version
            or payload.get("governance_database", {}).get("generation") != int(initial[0])):
        raise PermissionError("governance database changed during snapshot construction")
    core = {key: value for key, value in payload.items() if key not in {"snapshot_id", "created_at_utc"}}
    if payload.get("schema") != "newera-governance-snapshot-v4" or payload.get("snapshot_id") != stable_id("snapshot", core):
        raise ValueError("snapshot payload identity is invalid")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"status": "staged_unverified", "snapshot_id": payload["snapshot_id"],
            "generation": int(initial[0]), "dependencies": len(payload.get("dependencies", []))}


def _backup_budget(budget_seconds: float, max_bytes: int) -> float:
    if (isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= 3600 or isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int) or not 1 <= max_bytes <= 64 * 1024**3):
        raise ValueError("invalid backup time or size budget")
    return time.monotonic() + budget_seconds


def _private_output_directory(destination: Path) -> Path:
    parent = destination.parent.resolve(strict=True)
    if not destination.name or destination.name in {".", ".."}:
        raise ValueError("invalid destination")
    target = parent / destination.name
    os.mkdir(target, 0o700)
    return target


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _hash_file(path: Path, deadline: float, max_bytes: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("backup input is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                if time.monotonic() >= deadline:
                    raise TimeoutError("backup verification exceeded time budget")
                total += len(block)
                if total > max_bytes:
                    raise ValueError("backup exceeds size budget")
                digest.update(block)
        after = os.fstat(fd)
        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or total != before.st_size):
            raise PermissionError("backup file changed while being read")
        return digest.hexdigest(), total
    finally:
        os.close(fd)


def _check_train_catalog(connection: sqlite3.Connection) -> int:
    """Reject non-train or revoked record payloads before making a catalog copy."""
    for table in ("records", "chunks"):
        if connection.execute(f"SELECT 1 FROM {table} WHERE split IS NULL OR split!='train' "
                              "OR revoked IS NULL OR revoked!=0 LIMIT 1").fetchone():
            raise PermissionError("catalog includes non-train or revoked records or chunks")
    row = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
    if row is None or not str(row[0]).isdigit():
        raise ValueError("catalog generation is missing or invalid")
    return int(row[0])


def _check_generation_fts_source(connection: sqlite3.Connection, name: str) -> None:
    """Reject a generation index that does not match its recorded train owner and chunks.

    The name is validated by the caller before interpolation. This verifies the
    index's content table, not whether the lexical chunks match original input.
    """
    generation = "urn:newera:product-lexical-generation:" + name.removeprefix("product_lexical_fts_g")
    owners = connection.execute(
        "SELECT r.id FROM product_lexical_generations g JOIN records r ON r.id=g.record_id "
        "WHERE g.id=? AND g.dataset_id=r.dataset_id AND r.split='train' AND r.revoked=0 LIMIT 2",
        (generation,),
    ).fetchall()
    if len(owners) != 1:
        raise PermissionError("generation FTS has no unique eligible record owner")
    unexpected = connection.execute(
        f'SELECT 1 FROM "{name}" f LEFT JOIN product_lexical_chunks c '
        "ON c.generation_id=? AND f.rowid=c.ordinal+1 "
        "WHERE c.id IS NULL OR f.content IS NOT c.content LIMIT 1", (generation,),
    ).fetchone()
    missing = connection.execute(
        f'SELECT 1 FROM product_lexical_chunks c LEFT JOIN "{name}" f ON f.rowid=c.ordinal+1 '
        "WHERE c.generation_id=? AND f.rowid IS NULL LIMIT 1", (generation,),
    ).fetchone()
    if unexpected or missing:
        raise PermissionError("generation FTS content does not match its lexical chunks")


def _rebuild_backup_fts(connection: sqlite3.Connection, *, deadline: float,
                        progress: Callable[[dict[str, Any]], None] | None) -> list[str]:
    """Rebuild known FTS5 indexes in the private copy before vacuuming it."""
    rows = connection.execute("SELECT name,sql FROM sqlite_master WHERE type='table' "
                              "AND sql LIKE 'CREATE VIRTUAL TABLE%fts5%' ORDER BY name LIMIT 4097").fetchall()
    if len(rows) > 4096:
        raise ValueError("backup contains too many FTS indexes to rebuild")
    for index, (name, sql) in enumerate(rows, 1):
        canonical = ("CREATE VIRTUAL TABLE chunk_fts USING fts5(content, content='chunks', content_rowid='rowid')"
                     if name == "chunk_fts" else f"CREATE VIRTUAL TABLE {name} USING fts5(content)")
        if (name != "chunk_fts" and not re.fullmatch(r"product_lexical_fts_g[0-9a-f]{64}", name)) or sql != canonical:
            raise ValueError("backup contains an unsupported FTS index")
        if time.monotonic() >= deadline:
            raise TimeoutError("backup FTS rebuild exceeded time budget")
        if name != "chunk_fts":
            _check_generation_fts_source(connection, name)
        connection.execute(f'INSERT INTO "{name}"("{name}") VALUES (?)', ("rebuild",))
        if progress and (index == 1 or index % 32 == 0 or index == len(rows)):
            progress({"phase": "rebuilding_fts", "indexes_done": index, "indexes_total": len(rows)})
    connection.commit()
    return [row[0] for row in rows]


def _verify_backup_fts(connection: sqlite3.Connection, names: list[str]) -> None:
    """Verify FTS5 postings against content after the last VACUUM, without committing checks."""
    connection.execute("SAVEPOINT backup_fts_integrity")
    try:
        for name in names:
            connection.execute(f'INSERT INTO "{name}"("{name}",rank) VALUES (?,?)', ("integrity-check", 1))
    finally:
        connection.execute("ROLLBACK TO backup_fts_integrity")
        connection.execute("RELEASE backup_fts_integrity")


def backup_train_catalog(database: Path, destination: Path, *, budget_seconds: float = 300,
                         max_bytes: int = 8 * 1024**3,
                         progress: Callable[[dict[str, Any]], None] | None = None,
                         expected_source_identity: tuple[int, int] | None = None) -> dict[str, Any]:
    """Create a private SQLite backup; a complete manifest is written last.

    The database copy includes every catalog table, including historical metadata.
    This is not a grant to train and does not back up external dependencies.
    """
    deadline = _backup_budget(budget_seconds, max_bytes)
    if (expected_source_identity is not None and (not isinstance(expected_source_identity, tuple)
            or len(expected_source_identity) != 2 or any(type(value) is not int or value < 0 for value in expected_source_identity))):
        raise ValueError("invalid expected catalog source identity")
    source = Path(database).resolve(strict=True)
    initial = source.stat()
    if expected_source_identity is not None and (initial.st_dev, initial.st_ino) != expected_source_identity:
        raise PermissionError("catalog source identity changed before worker start")
    fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        pinned = os.fstat(fd)
        if (not stat.S_ISREG(pinned.st_mode) or
                (initial.st_dev, initial.st_ino) != (pinned.st_dev, pinned.st_ino)):
            raise PermissionError("catalog source identity changed before backup")
        def recheck_source() -> None:
            try:
                current = os.stat(source, follow_symlinks=False)
            except OSError as error:
                raise PermissionError("catalog source identity changed during backup") from error
            if (not stat.S_ISREG(current.st_mode)
                    or (current.st_dev, current.st_ino) != (pinned.st_dev, pinned.st_ino)):
                raise PermissionError("catalog source identity changed during backup")
        recheck_source()
        return _backup_train_catalog_pinned(source, Path(destination), deadline=deadline, max_bytes=max_bytes,
                                            progress=progress, recheck_source=recheck_source)
    finally:
        os.close(fd)


def _backup_train_catalog_pinned(source: Path, destination: Path, *, deadline: float, max_bytes: int,
                                 progress: Callable[[dict[str, Any]], None] | None,
                                 recheck_source: Callable[[], None]) -> dict[str, Any]:
    """Copy with a pinned source descriptor, preserving SQLite's online read transaction."""
    target = _private_output_directory(Path(destination))
    _sync_directory(target.parent)
    if progress:
        progress({"phase": "opening_catalog"})
    recheck_source()
    backup = target / "catalog.sqlite"
    fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=5, isolation_level=None) as src:
        src.execute("BEGIN")
        recheck_source()
        generation = _check_train_catalog(src)
        size = int(src.execute("PRAGMA page_count").fetchone()[0]) * int(src.execute("PRAGMA page_size").fetchone()[0])
        if size > max_bytes:
            raise ValueError("catalog exceeds backup size budget")
        with sqlite3.connect(backup) as dst:
            last_report = 0.0
            def backup_progress(status: int, remaining: int, total: int) -> None:
                nonlocal last_report
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError("catalog backup exceeded time budget")
                if progress and (not remaining or now - last_report >= 5):
                    progress({"phase": "copying", "pages_copied": total - remaining, "pages_total": total})
                    last_report = now
            src.backup(dst, pages=256, progress=backup_progress, sleep=0.05)
            src.rollback()
            recheck_source()
            if progress:
                progress({"phase": "compacting_copy"})
            dst.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            try:
                dst.execute("PRAGMA secure_delete=ON")
                dst.execute("VACUUM")
                rebuilt_fts = _rebuild_backup_fts(dst, deadline=deadline, progress=progress)
                dst.execute("VACUUM")
                if progress:
                    progress({"phase": "checking_sqlite"})
                _verify_backup_fts(dst, rebuilt_fts)
                if dst.execute("PRAGMA quick_check").fetchall() != [("ok",)] or _check_train_catalog(dst) != generation:
                    raise ValueError("backup catalog failed verification")
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                    raise TimeoutError("backup compaction or verification exceeded time budget") from error
                raise
            finally:
                dst.set_progress_handler(None, 0)
        # sqlite3.Connection's context manager commits or rolls back; it does not close.
        # Close before hashing so the manifest binds the final on-disk checkpointed file.
        dst.close()
    recheck_source()
    with backup.open("rb") as stream:
        os.fsync(stream.fileno())
    if progress:
        progress({"phase": "hashing_backup"})
    digest, size = _hash_file(backup, deadline, max_bytes)
    recheck_source()
    manifest = {"schema": "newera-train-catalog-backup-v1", "status": "complete", "file": "catalog.sqlite",
                "sha256": digest, "bytes": size, "generation": generation,
                "scope": "catalog_tables_only", "current_authorization": "not_evaluated",
                "physical_cleanup": "rebuilt_known_fts_and_vacuumed_copy_not_forensic_guarantee",
                "rebuilt_fts_indexes": len(rebuilt_fts)}
    raw = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(target / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(target)
    return {"status": "complete", "manifest_sha256": hashlib.sha256(raw).hexdigest(), **manifest}


def _capture_revocation_watermark(database: Path, *, deadline: float,
                                 expected_source_identity: tuple[int, int] | None = None) -> tuple[dict[str, Any], str]:
    source = Path(database).resolve(strict=True)
    before = source.stat()
    if not stat.S_ISREG(before.st_mode) or (expected_source_identity is not None
            and (before.st_dev, before.st_ino) != expected_source_identity):
        raise PermissionError("revocation source identity changed")
    uri = source.as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=5, isolation_level=None) as connection:
        connection.row_factory = sqlite3.Row
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        version = int(connection.execute("PRAGMA data_version").fetchone()[0])
        connection.execute("BEGIN")
        generation_row = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if generation_row is None or not str(generation_row[0]).isdigit():
            raise ValueError("revocation source generation is missing")
        events = [dict(row) for row in connection.execute(
            "SELECT id,subject_id,reason,event_id,created_at_utc FROM revocations "
            "ORDER BY created_at_utc,event_id,subject_id,id")]
        if any(any(not isinstance(row[key], str) or not row[key] for key in
                   ("id", "subject_id", "reason", "event_id", "created_at_utc")) for row in events):
            raise ValueError("revocation source contains malformed events")
        generation = int(generation_row[0])
        connection.commit()
        if version != int(connection.execute("PRAGMA data_version").fetchone()[0]):
            raise PermissionError("revocation source changed while watermark was captured")
    after = source.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise PermissionError("revocation source identity changed while watermark was captured")
    watermark = {"schema": "newera-revocation-watermark-v1",
                 "source_device": before.st_dev, "source_inode": before.st_ino,
                 "source_generation": generation, "events": events}
    raw = canonical_json(watermark) + b"\n"
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("revocation watermark exceeds 16 MiB")
    return watermark, hashlib.sha256(raw).hexdigest()


def _write_revocation_watermark(directory: Path, watermark: dict[str, Any], expected_sha256: str) -> None:
    raw = canonical_json(watermark) + b"\n"
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PermissionError("revocation watermark digest changed before publication")
    path = directory / "revocation-watermark.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(directory)


def _replay_revocation_watermark(database: Path, watermark: dict[str, Any], *, deadline: float,
                                progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    events = watermark["events"]
    applied = 0
    with GovernanceStore(Path(database)) as store:
        generation_before = store.generation()
        for event in events:
            if time.monotonic() >= deadline:
                raise TimeoutError("revocation watermark replay exceeded time budget")
            store.revoke(event["subject_id"], event["reason"], event["event_id"], event["created_at_utc"])
            applied += 1
            if progress:
                progress({"phase": "revocation_event_replayed", "events_replayed": applied,
                          "event_count": len(events)})
        generation_after = store.generation()
        mismatches = []
        for event in events:
            row = store.connection.execute(
                "SELECT reason,created_at_utc FROM revocations WHERE subject_id=? AND event_id=?",
                (event["subject_id"], event["event_id"])).fetchone()
            if row is None or (row["reason"], row["created_at_utc"]) != (event["reason"], event["created_at_utc"]):
                mismatches.append(event["id"])
        if mismatches:
            raise PermissionError("quarantine revocation replay did not preserve every event")
    return {"source_generation": watermark["source_generation"], "generation_before": generation_before,
            "generation_after": generation_after, "source_event_count": len(events),
            "events_replayed_or_already_present": applied, "event_mismatches": 0}


def restore_train_catalog_to_quarantine(bundle: Path, destination: Path, *, expected_manifest_sha256: str,
                                        budget_seconds: float = 300, max_bytes: int = 8 * 1024**3,
                                        progress: Callable[[dict[str, Any]], None] | None = None,
                                        reconcile_database: Path | None = None,
                                        expected_reconcile_identity: tuple[int, int] | None = None) -> dict[str, Any]:
    """Verify and copy a backup to a new quarantine directory; never activate it."""
    deadline = _backup_budget(budget_seconds, max_bytes)
    if (reconcile_database is not None and (not isinstance(expected_reconcile_identity, tuple)
            or len(expected_reconcile_identity) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for value in expected_reconcile_identity))
            or reconcile_database is None and expected_reconcile_identity is not None):
        raise ValueError("revocation reconciliation requires a pinned source identity")
    if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_manifest_sha256)):
        raise ValueError("a lowercase SHA-256 manifest anchor is required")
    bundle = Path(bundle).resolve(strict=True)
    manifest_path = bundle / "manifest.json"
    fd = os.open(manifest_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("backup manifest is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(64 * 1024 + 1)
    finally:
        os.close(fd)
    if len(raw) > 64 * 1024 or hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
        raise PermissionError("backup manifest does not match its anchor")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-train-catalog-backup-v1"
            or manifest.get("status") != "complete" or manifest.get("file") != "catalog.sqlite"
            or not isinstance(manifest.get("sha256"), str) or len(manifest["sha256"]) != 64
            or isinstance(manifest.get("bytes"), bool) or not isinstance(manifest.get("bytes"), int)
            or not 0 < manifest["bytes"] <= max_bytes):
        raise ValueError("invalid backup manifest")
    source = bundle / "catalog.sqlite"
    if progress:
        progress({"phase": "verifying_backup"})
    digest, length = _hash_file(source, deadline, max_bytes)
    if (digest, length) != (manifest["sha256"], manifest["bytes"]):
        raise PermissionError("backup catalog differs from its manifest")
    target = _private_output_directory(Path(destination))
    _sync_directory(target.parent)
    restored = target / "catalog.sqlite"
    source_fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(source_fd, "rb") as input_stream:
        if not stat.S_ISREG(os.fstat(input_stream.fileno()).st_mode):
            raise ValueError("backup input is not a regular file")
        fd = os.open(restored, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            digest = hashlib.sha256()
            length = 0
            last_report = 0.0
            if progress:
                progress({"phase": "copying", "bytes_copied": 0, "bytes_total": manifest["bytes"]})
            for block in iter(lambda: input_stream.read(1024 * 1024), b""):
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError("catalog restore exceeded time budget")
                length += len(block)
                if length > max_bytes:
                    raise ValueError("restored catalog exceeds size budget")
                digest.update(block)
                output.write(block)
                if progress and now - last_report >= 5:
                    progress({"phase": "copying", "bytes_copied": length, "bytes_total": manifest["bytes"]})
                    last_report = now
            output.flush()
            os.fsync(output.fileno())
    if (digest.hexdigest(), length) != (manifest["sha256"], manifest["bytes"]):
        raise PermissionError("backup catalog changed during restore")
    if progress:
        progress({"phase": "checking_sqlite"})
    with sqlite3.connect(restored.as_uri() + "?mode=ro", uri=True) as check:
        check.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        if check.execute("PRAGMA quick_check").fetchall() != [("ok",)] or _check_train_catalog(check) != manifest.get("generation"):
            raise ValueError("restored catalog failed verification")
    if progress:
        progress({"phase": "base_catalog_verified", "generation": manifest["generation"]})
    watermark_result = None
    if reconcile_database is not None:
        if progress:
            progress({"phase": "capturing_revocation_watermark"})
        watermark, watermark_sha256 = _capture_revocation_watermark(
            reconcile_database, deadline=deadline, expected_source_identity=expected_reconcile_identity)
        _write_revocation_watermark(target, watermark, watermark_sha256)
        if progress:
            progress({"phase": "revocation_watermark_published", "event_count": len(watermark["events"])})
            progress({"phase": "replaying_revocations", "event_count": len(watermark["events"])})
        watermark_result = _replay_revocation_watermark(restored, watermark, deadline=deadline, progress=progress)
        if progress:
            progress({"phase": "revocations_replayed",
                      "event_count": watermark_result["events_replayed_or_already_present"],
                      "generation": watermark_result["generation_after"]})
        watermark_result["sha256"] = watermark_sha256
        watermark_result["sidecar"] = "revocation-watermark.json"
        check = sqlite3.connect(restored, timeout=5)
        try:
            check.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            if progress:
                progress({"phase": "checkpointing_wal"})
            checkpoint = check.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if checkpoint is None or checkpoint[0] != 0 or checkpoint[1] != checkpoint[2]:
                raise PermissionError("quarantine WAL checkpoint did not complete")
            if progress:
                progress({"phase": "wal_checkpointed", "frames": checkpoint[1], "checkpointed_frames": checkpoint[2]})
            if check.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("quarantine failed SQLite verification after revocation replay")
        finally:
            check.close()
        wal_path = restored.with_name(restored.name + "-wal")
        if wal_path.exists() and wal_path.stat().st_size != 0:
            raise PermissionError("quarantine WAL remains nonempty after checkpoint")
    if progress:
        progress({"phase": "hashing_quarantine"})
    restored_sha256, restored_bytes = _hash_file(restored, deadline, max_bytes)
    marker = {"schema": "newera-catalog-quarantine-v1", "status": "quarantined",
              "backup_manifest_sha256": expected_manifest_sha256, "catalog_sha256": manifest["sha256"],
              "backup_catalog_sha256": manifest["sha256"], "restored_catalog_sha256": restored_sha256,
              "restored_catalog_bytes": restored_bytes,
              "current_authorization": "not_evaluated", "activation": "not_performed",
              **({"revocation_watermark": watermark_result} if watermark_result is not None else {})}
    if progress:
        progress({"phase": "publishing_quarantine_marker"})
    marker_path = target / "quarantine.json"
    marker_staging = target / ".quarantine.json.tmp"
    fd = os.open(marker_staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(marker, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        marker_staging.unlink(missing_ok=True)
        raise
    if progress:
        progress({"phase": "quarantine_marker_file_synced"})
    try:
        os.replace(marker_staging, marker_path)
    except BaseException:
        marker_staging.unlink(missing_ok=True)
        raise
    try:
        _sync_directory(target)
    except BaseException:
        # A failed directory sync must not leave a completion receipt that this
        # running process could mistake for a fully published restore.
        marker_path.unlink(missing_ok=True)
        try:
            _sync_directory(target)
        except OSError:
            pass
        raise
    if progress:
        progress({"phase": "quarantine_marker_published"})
    return marker


def _verify_quarantine_watermark(directory: Path, restored: Path, marker: dict[str, Any], *,
                                reference_database: Path, deadline: float) -> dict[str, Any] | None:
    summary = marker.get("revocation_watermark")
    if summary is None:
        return None
    if (not isinstance(summary, dict) or summary.get("sidecar") != "revocation-watermark.json"
            or not isinstance(summary.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", summary["sha256"])):
        raise PermissionError("quarantine revocation watermark anchor is invalid")
    path = directory / "revocation-watermark.json"
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 16 * 1024 * 1024:
            raise ValueError("quarantine revocation watermark is not a bounded regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        st_after = os.fstat(fd)
    finally:
        os.close(fd)
    if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (
            st_after.st_dev, st_after.st_ino, st_after.st_size, st_after.st_mtime_ns):
        raise PermissionError("quarantine revocation watermark changed while being read")
    if hashlib.sha256(raw).hexdigest() != summary["sha256"]:
        raise PermissionError("quarantine revocation watermark digest mismatch")
    watermark = json.loads(raw)
    events = watermark.get("events") if isinstance(watermark, dict) else None
    if (not isinstance(watermark, dict) or watermark.get("schema") != "newera-revocation-watermark-v1"
            or not isinstance(events, list)
            or isinstance(watermark.get("source_generation"), bool)
            or not isinstance(watermark.get("source_generation"), int)
            or isinstance(watermark.get("source_device"), bool)
            or not isinstance(watermark.get("source_device"), int)
            or isinstance(watermark.get("source_inode"), bool)
            or not isinstance(watermark.get("source_inode"), int)
            or any(not isinstance(event, dict) or any(not isinstance(event.get(key), str) or not event[key]
                   for key in ("id", "subject_id", "reason", "event_id", "created_at_utc")) for event in events)
            or watermark.get("source_generation") != summary.get("source_generation")
            or len(events) != summary.get("source_event_count")
            or summary.get("events_replayed_or_already_present") != len(events)
            or summary.get("event_mismatches") != 0
            or len({event.get("id") for event in events if isinstance(event, dict)}) != len(events)):
        raise ValueError("quarantine revocation watermark contents do not match its receipt")
    reference = Path(reference_database).resolve(strict=True)
    reference_stat = reference.stat()
    if ((reference_stat.st_dev, reference_stat.st_ino)
            != (watermark.get("source_device"), watermark.get("source_inode"))):
        raise PermissionError("revocation reference catalog identity differs from the watermark source")
    with sqlite3.connect(reference.as_uri() + "?mode=ro", uri=True, timeout=5,
                         isolation_level=None) as reference_connection:
        reference_connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        reference_version = int(reference_connection.execute("PRAGMA data_version").fetchone()[0])
        reference_connection.execute("BEGIN")
        generation_row = reference_connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if (generation_row is None or not str(generation_row[0]).isdigit()
                or int(generation_row[0]) < watermark["source_generation"]):
            raise PermissionError("revocation reference generation predates the watermark")
        for event in events:
            matching = reference_connection.execute(
                "SELECT id,subject_id,reason,event_id,created_at_utc FROM revocations WHERE id=?",
                (event["id"],)).fetchone()
            if matching is None or tuple(matching) != tuple(event[key] for key in
                    ("id", "subject_id", "reason", "event_id", "created_at_utc")):
                raise PermissionError("watermark event is absent from the current revocation reference")
        reference_connection.commit()
        if reference_version != int(reference_connection.execute("PRAGMA data_version").fetchone()[0]):
            raise PermissionError("revocation reference changed during watermark verification")
    reference_after = reference.stat()
    if (reference_stat.st_dev, reference_stat.st_ino) != (reference_after.st_dev, reference_after.st_ino):
        raise PermissionError("revocation reference file changed during watermark verification")
    with sqlite3.connect(Path(restored).resolve(strict=True).as_uri() + "?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        generation_row = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if (generation_row is None or not str(generation_row[0]).isdigit()
                or int(generation_row[0]) != summary.get("generation_after")):
            raise PermissionError("quarantine changed after its revocation watermark was applied")
        for event in events:
            if time.monotonic() >= deadline:
                raise TimeoutError("quarantine revocation watermark verification exceeded time budget")
            row = connection.execute(
                "SELECT reason,created_at_utc FROM revocations WHERE subject_id=? AND event_id=?",
                (event["subject_id"], event["event_id"])).fetchone()
            if row is None or (row[0], row[1]) != (event["reason"], event["created_at_utc"]):
                raise PermissionError("quarantine is missing a watermark revocation event")
            affected = [item[0] for item in connection.execute(
                "SELECT id FROM records WHERE id=? OR dataset_id=?", (event["subject_id"], event["subject_id"]))]
            for record_id in affected:
                revoked = connection.execute("SELECT revoked FROM records WHERE id=?", (record_id,)).fetchone()
                live_chunks = connection.execute(
                    "SELECT count(*) FROM chunks WHERE record_stable_id=? AND revoked=0", (record_id,)).fetchone()[0]
                lexical = connection.execute("SELECT count(*) FROM product_lexical_active WHERE record_id=?",
                                             (record_id,)).fetchone()[0]
                dense = connection.execute("SELECT count(*) FROM product_dense_active WHERE record_id=?",
                                           (record_id,)).fetchone()[0]
                if revoked is None or revoked[0] != 1 or live_chunks or lexical or dense:
                    raise PermissionError("quarantine watermark record remains active or indexed")
    return {"status": "verified", "event_count": len(events), "sha256": summary["sha256"],
            "source_generation": watermark["source_generation"],
            "reference_generation": int(generation_row[0]), "reference_identity_verified": True}


def inspect_quarantined_catalog(database: Path, quarantine: Path, *, expected_manifest_sha256: str,
                                budget_seconds: float = 30) -> dict[str, Any]:
    """Compare catalog metadata without reading corpus text or activating a restore.

    This is a bounded comparison, not a verification of current grants, external
    dependencies, file digests, or suitability to replace the live database.
    """
    deadline = _backup_budget(budget_seconds, 1)
    if (not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_manifest_sha256)):
        raise ValueError("a lowercase SHA-256 manifest anchor is required")
    directory = Path(quarantine).resolve(strict=True)
    marker_path = directory / "quarantine.json"
    marker_fd = os.open(marker_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        marker_before = os.fstat(marker_fd)
        if not stat.S_ISREG(marker_before.st_mode):
            raise ValueError("quarantine marker is not a regular file")
        with os.fdopen(marker_fd, "rb", closefd=False) as stream:
            marker_raw = stream.read(64 * 1024 + 1)
        marker_after = os.fstat(marker_fd)
    finally:
        os.close(marker_fd)
    if ((marker_before.st_dev, marker_before.st_ino, marker_before.st_size, marker_before.st_mtime_ns)
            != (marker_after.st_dev, marker_after.st_ino, marker_after.st_size, marker_after.st_mtime_ns)):
        raise PermissionError("quarantine marker changed during comparison")
    if len(marker_raw) > 64 * 1024:
        raise ValueError("quarantine marker exceeds size limit")
    marker = json.loads(marker_raw)
    if (not isinstance(marker, dict) or marker.get("schema") != "newera-catalog-quarantine-v1"
            or marker.get("status") != "quarantined" or marker.get("activation") != "not_performed"
            or marker.get("backup_manifest_sha256") != expected_manifest_sha256):
        raise PermissionError("quarantine marker does not match the backup anchor")
    live = Path(database).resolve(strict=True)
    restored = directory / "catalog.sqlite"
    restored_stat = restored.lstat()
    live_stat = live.stat()
    if (not stat.S_ISREG(live_stat.st_mode) or not stat.S_ISREG(restored_stat.st_mode)
            or (live_stat.st_dev, live_stat.st_ino) == (restored_stat.st_dev, restored_stat.st_ino)):
        raise ValueError("live and quarantined catalogs must be different regular files")
    wal_path = restored.with_name(restored.name + "-wal")
    if wal_path.exists() and wal_path.stat().st_size != 0:
        raise PermissionError("quarantine WAL must be fully checkpointed before comparison")
    restored_integrity = "not_rechecked"
    expected_restored_sha256 = marker.get("restored_catalog_sha256")
    if expected_restored_sha256 is not None:
        if not isinstance(expected_restored_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_restored_sha256):
            raise ValueError("quarantine restored catalog hash is malformed")
        actual_restored_sha256, actual_restored_bytes = _hash_file(restored, deadline, 8 * 1024**3)
        if (actual_restored_sha256 != expected_restored_sha256
                or actual_restored_bytes != marker.get("restored_catalog_bytes")):
            raise PermissionError("quarantine catalog differs from its restore receipt")
        restored_integrity = "verified"
    with sqlite3.connect(live.as_uri() + "?mode=ro", uri=True, timeout=5, isolation_level=None) as connection:
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            connection.execute("ATTACH DATABASE ? AS restored", (restored.as_uri() + "?mode=ro",))
            versions = (connection.execute("PRAGMA main.data_version").fetchone()[0],
                        connection.execute("PRAGMA restored.data_version").fetchone()[0])
            connection.execute("BEGIN")
            generations = []
            for schema in ("main", "restored"):
                row = connection.execute(f"SELECT value FROM {schema}.store_meta WHERE key='generation'").fetchone()
                if row is None or not str(row[0]).isdigit():
                    raise ValueError("catalog generation is missing or invalid")
                generations.append(int(row[0]))
            invalid = connection.execute("""SELECT count(*) FROM restored.records q
                WHERE q.split IS NOT 'train' OR (q.revoked IS NOT 0 AND NOT EXISTS (
                  SELECT 1 FROM main.records l WHERE l.id=q.id AND l.dataset_id=q.dataset_id
                    AND l.content_sha256=q.content_sha256 AND l.split='train' AND l.revoked=1
                    AND EXISTS (SELECT 1 FROM main.revocations e WHERE e.subject_id IN (q.id,q.dataset_id))))""").fetchone()[0]
            row = connection.execute("""SELECT
                count(*),
                coalesce(sum(CASE WHEN l.id IS NULL THEN 1 ELSE 0 END),0),
                coalesce(sum(CASE WHEN l.id IS NOT NULL AND (l.split IS NOT 'train' OR l.revoked IS NOT 0)
                                  THEN 1 ELSE 0 END),0),
                coalesce(sum(CASE WHEN l.id IS NOT NULL AND l.split='train' AND l.revoked=0 AND
                    (l.dataset_id IS NOT q.dataset_id OR l.content_sha256 IS NOT q.content_sha256)
                    THEN 1 ELSE 0 END),0)
                FROM restored.records q LEFT JOIN main.records l ON l.id=q.id
                WHERE q.split='train' AND q.revoked=0""").fetchone()
            additions = connection.execute("SELECT count(*) FROM main.records l LEFT JOIN restored.records q ON q.id=l.id "
                "WHERE l.split='train' AND l.revoked=0 AND q.id IS NULL").fetchone()[0]
            differences = {}
            for table in ("product_lexical_active", "product_dense_active"):
                differences[table] = {
                    "only_restored": connection.execute(f"SELECT count(*) FROM (SELECT record_id,generation_id FROM restored.{table} "
                        f"EXCEPT SELECT record_id,generation_id FROM main.{table})").fetchone()[0],
                    "only_live": connection.execute(f"SELECT count(*) FROM (SELECT record_id,generation_id FROM main.{table} "
                        f"EXCEPT SELECT record_id,generation_id FROM restored.{table})").fetchone()[0],
                }
            connection.rollback()
            current_versions = (connection.execute("PRAGMA main.data_version").fetchone()[0],
                                connection.execute("PRAGMA restored.data_version").fetchone()[0])
            if versions != current_versions:
                raise PermissionError("a catalog changed during quarantine comparison")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("quarantine comparison exceeded time budget") from exc
            raise
        finally:
            connection.set_progress_handler(None, 0)
    end_live, end_restored = live.stat(), restored.lstat()
    marker_final_digest, marker_final_size = _hash_file(marker_path, deadline, 64 * 1024)
    if ((live_stat.st_dev, live_stat.st_ino) != (end_live.st_dev, end_live.st_ino)
            or (restored_stat.st_dev, restored_stat.st_ino) != (end_restored.st_dev, end_restored.st_ino)
            or marker_final_digest != hashlib.sha256(marker_raw).hexdigest() or marker_final_size != len(marker_raw)):
        raise PermissionError("catalog identity or quarantine marker changed during comparison")
    watermark_verification = _verify_quarantine_watermark(directory, restored, marker, reference_database=live,
                                                           deadline=deadline)
    marker_after_verify_sha256, marker_after_verify_size = _hash_file(marker_path, deadline, 64 * 1024)
    if (marker_after_verify_sha256 != hashlib.sha256(marker_raw).hexdigest()
            or marker_after_verify_size != len(marker_raw)):
        raise PermissionError("quarantine marker changed during watermark verification")
    needs_reconciliation = (invalid or any(row[1:]) or additions or generations[0] != generations[1]
                            or any(any(item.values()) for item in differences.values()))
    return {"schema": "newera-catalog-quarantine-comparison-v1",
            "status": "needs_reconciliation" if needs_reconciliation else "record_index_metadata_equal",
            "live_generation": generations[0], "restored_generation": generations[1],
            "restored_train_records": row[0], "restored_nontrain_or_revoked_records": invalid,
            "missing_live_records": row[1], "live_revoked_or_nontrain_records": row[2],
            "changed_live_record_identity": row[3], "new_live_train_records": additions,
            "active_index_differences": differences, "current_authorization": "not_evaluated",
            "revocation_watermark": watermark_verification or {"status": "not_present"},
            "catalog_file_integrity": restored_integrity, "chunk_inventory": "not_evaluated",
            "external_dependencies": "not_evaluated",
            "activation": "not_performed"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kgraph", type=Path, default=Path("kgraph"))
    parser.add_argument("--scope-file", type=Path, help="JSON with explicit train dataset_ids and record_ids")
    parser.add_argument("--snapshot-check-run", help="receipted snapshot run to inspect")
    parser.add_argument("--snapshot-check-id", help="identity for the supervised check")
    parser.add_argument("--index-preflight-run", help="receipted snapshot run for index preflight")
    parser.add_argument("--index-preflight-id", help="identity for the supervised index preflight")
    parser.add_argument("--preview-dataset", help="preview a registry-bound local audit source")
    parser.add_argument("--preview-source", help="repository-relative JSONL source path")
    parser.add_argument("--preview-expected-manifest-sha256", help="expected live manifest digest for preview")
    parser.add_argument("--reviewer-id", help="authenticated local reviewer for an import preview")
    parser.add_argument("--project-root", type=Path, default=_workspace_root(), help="repository root for import operations")
    parser.add_argument("--commit-preview", type=Path, help="frozen preview JSON for a controlled import")
    parser.add_argument("--preview-sha256", help="SHA-256 of the frozen preview JSON")
    parser.add_argument("--intent", type=Path, help="immutable import intent")
    parser.add_argument("--intent-sha256", help="SHA-256 of the import intent")
    parser.add_argument("--database", type=Path, help="existing governance database for an import commit")
    parser.add_argument("--catalog-backup", type=Path, help="backup this train-only catalog")
    parser.add_argument("--catalog-restore", type=Path, help="restore this backup to quarantine")
    parser.add_argument("--catalog-source-identity", help="expected backup source device:inode")
    parser.add_argument("--catalog-reconcile-database", type=Path,
                        help="read-only source of current revocation events for a quarantine restore")
    parser.add_argument("--catalog-reconcile-identity", help="expected revocation source device:inode")
    parser.add_argument("--manifest-anchor", help="expected backup manifest SHA-256 for restore")
    parser.add_argument("--catalog-budget-seconds", type=float, default=300)
    parser.add_argument("--catalog-max-bytes", type=int, default=8 * 1024**3)
    args = parser.parse_args()
    if args.catalog_source_identity is not None and (args.catalog_backup is None
            or not re.fullmatch(r"[0-9]{1,20}:[0-9]{1,20}", args.catalog_source_identity)):
        parser.error("catalog source identity requires a backup and valid device:inode")
    if ((args.catalog_reconcile_database is not None and (args.catalog_reconcile_identity is None
            or args.catalog_restore is None))
            or args.catalog_reconcile_identity is not None and (args.catalog_reconcile_database is None
            or not re.fullmatch(r"[0-9]{1,20}:[0-9]{1,20}", args.catalog_reconcile_identity))
            ):
        parser.error("revocation source identity requires a catalog restore")
    if args.index_preflight_run is not None or args.index_preflight_id is not None:
        from ..index.dense_check import preflight_scoped_build
        from ..jobs.supervisor import _read_regular_input
        from ..search.service import _verify_staged_snapshot_scope_inline

        root = args.output.parent.resolve(strict=True)
        if (not isinstance(args.index_preflight_run, str) or not re.fullmatch(r"[0-9a-f]{32}", args.index_preflight_run)
                or not isinstance(args.index_preflight_id, str) or not re.fullmatch(r"[0-9a-f]{32}", args.index_preflight_id)
                or args.output.name != f"{args.index_preflight_id}.index-preflight.json"
                or any(value is not None for value in (
                    args.scope_file, args.snapshot_check_run, args.snapshot_check_id, args.preview_dataset,
                    args.preview_source, args.preview_expected_manifest_sha256, args.reviewer_id, args.commit_preview,
                    args.preview_sha256, args.intent, args.intent_sha256, args.database, args.catalog_backup,
                    args.catalog_restore, args.manifest_anchor, args.catalog_reconcile_database))):
            parser.error("index preflight requires a check ID and a snapshot run in the artifact directory")
        snapshot = root / f"{args.index_preflight_run}.snapshot.json"
        before = _verify_staged_snapshot_scope_inline(journal_path=root / "snapshot-jobs.sqlite",
                                                       run_id=args.index_preflight_run, artifact_dir=root)
        digest = hashlib.sha256(_read_regular_input(snapshot, 4 * 1024 * 1024)).hexdigest()
        report = preflight_scoped_build(snapshot)
        after = _verify_staged_snapshot_scope_inline(journal_path=root / "snapshot-jobs.sqlite",
                                                      run_id=args.index_preflight_run, artifact_dir=root)
        if (before["snapshot_id"] != report["snapshot_id"] or before != after
                or report["snapshot_sha256"] != digest
                or hashlib.sha256(_read_regular_input(snapshot, 4 * 1024 * 1024)).hexdigest() != digest):
            raise PermissionError("snapshot scope changed during index preflight")
        result = {"check_id": args.index_preflight_id, "run_id": args.index_preflight_run, "report": report}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return 0
    if args.preview_expected_manifest_sha256 is not None and (
        not re.fullmatch(r"[0-9a-f]{64}", args.preview_expected_manifest_sha256)
        or not args.preview_dataset or not args.preview_source or not args.reviewer_id or args.commit_preview
        or args.scope_file is not None or args.snapshot_check_run is not None or args.snapshot_check_id is not None
        or args.catalog_backup is not None or args.catalog_restore is not None
        or args.catalog_reconcile_database is not None
    ):
        parser.error("expected manifest digest requires a standalone import preview")
    if args.snapshot_check_run is not None or args.snapshot_check_id is not None:
        from ..search.service import _verify_staged_snapshot_scope_inline

        root = args.output.parent.resolve(strict=True)
        if (not isinstance(args.snapshot_check_run, str) or not re.fullmatch(r"[0-9a-f]{32}", args.snapshot_check_run)
                or not isinstance(args.snapshot_check_id, str) or not re.fullmatch(r"[0-9a-f]{32}", args.snapshot_check_id)
                or args.output.name != f"{args.snapshot_check_id}.check.json"
                or args.scope_file is not None or any(value is not None for value in (
                    args.preview_dataset, args.preview_source, args.reviewer_id, args.commit_preview,
                    args.preview_sha256, args.intent, args.intent_sha256, args.database, args.catalog_backup,
                    args.catalog_restore, args.manifest_anchor, args.catalog_reconcile_database))):
            parser.error("snapshot check requires a check ID and a snapshot run in the artifact directory")
        result = _verify_staged_snapshot_scope_inline(journal_path=root / "snapshot-jobs.sqlite",
                                                      run_id=args.snapshot_check_run, artifact_dir=root)
        result["check_id"] = args.snapshot_check_id
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return 0
    if args.catalog_backup is not None or args.catalog_restore is not None:
        if ((args.catalog_backup is None) == (args.catalog_restore is None) or args.scope_file is not None
                or any(value is not None for value in (args.preview_dataset, args.preview_source, args.reviewer_id,
                    args.commit_preview, args.database, args.preview_sha256, args.intent, args.intent_sha256))
                or (args.catalog_backup is not None and (args.manifest_anchor is not None or args.output.name != "manifest.json"))
                or (args.catalog_restore is not None and (not args.manifest_anchor or args.output.name != "quarantine.json"))
                or (args.catalog_backup is not None and args.catalog_reconcile_database is not None)):
            parser.error("catalog operation requires a single valid backup or restore configuration")
        def emit(event: dict[str, Any]) -> None:
            print(json.dumps({"schema": "newera-catalog-operation-progress-v1", **event}), flush=True)
        if args.catalog_backup is not None:
            identity = (tuple(map(int, args.catalog_source_identity.split(':')))
                        if args.catalog_source_identity is not None else None)
            result = backup_train_catalog(args.catalog_backup, args.output.parent, budget_seconds=args.catalog_budget_seconds,
                                          max_bytes=args.catalog_max_bytes, progress=emit, expected_source_identity=identity)
        else:
            identity = (tuple(map(int, args.catalog_reconcile_identity.split(':')))
                        if args.catalog_reconcile_identity is not None else None)
            result = restore_train_catalog_to_quarantine(args.catalog_restore, args.output.parent,
                expected_manifest_sha256=args.manifest_anchor, budget_seconds=args.catalog_budget_seconds,
                max_bytes=args.catalog_max_bytes, progress=emit,
                reconcile_database=args.catalog_reconcile_database,
                expected_reconcile_identity=identity)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    if args.manifest_anchor is not None:
        parser.error("manifest anchor requires catalog restore")
    preview = (args.preview_dataset, args.preview_source, args.reviewer_id)
    if args.commit_preview and (not all(preview) or args.scope_file is not None or not args.database
                                or not args.database.is_file() or not args.preview_sha256
                                or not args.intent or not args.intent_sha256):
        parser.error("import commit requires preview scope, database, preview digest and bound intent")
    if not args.commit_preview and (args.database or args.preview_sha256 or args.intent or args.intent_sha256):
        parser.error("database, preview digest and intent require --commit-preview")
    if any(value is not None for value in preview):
        if not all(preview) or args.scope_file is not None:
            parser.error("import preview requires dataset, source, reviewer and no snapshot scope")
        if args.commit_preview:
            with args.intent.open("rb") as stream:
                intent_bytes = stream.read(1024 * 1024 + 1)
            if len(intent_bytes) > 1024 * 1024 or hashlib.sha256(intent_bytes).hexdigest() != args.intent_sha256:
                raise PermissionError("import intent does not match the declared digest")
            intent = json.loads(intent_bytes)
            db_stat = args.database.stat()
            if (not isinstance(intent, dict) or intent.get("schema") != "newera-audit-import-intent-v1"
                    or intent.get("project_root") != str(args.project_root.resolve(strict=True))
                    or intent.get("database") != str(args.database.resolve(strict=True))
                    or intent.get("dataset_id") != args.preview_dataset or intent.get("source") != args.preview_source
                    or intent.get("reviewer_id") != args.reviewer_id or intent.get("output_name") != args.output.name
                    or intent.get("preview_path") != str(args.commit_preview.resolve(strict=True))
                    or intent.get("preview_sha256") != args.preview_sha256
                    or intent.get("database_identity") != {"device": db_stat.st_dev, "inode": db_stat.st_ino}):
                raise PermissionError("import intent does not bind the requested operation")
            with args.commit_preview.open("rb") as stream:
                preview_bytes = stream.read(1024 * 1024 + 1)
            if len(preview_bytes) > 1024 * 1024 or hashlib.sha256(preview_bytes).hexdigest() != args.preview_sha256:
                raise PermissionError("frozen preview bytes do not match the declared digest")
            expected = json.loads(preview_bytes)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump({"status": "started_unconfirmed", "preview_sha256": args.preview_sha256,
                           "intent_sha256": args.intent_sha256}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                result = commit_train_import(args.project_root, args.database, dataset_id=args.preview_dataset,
                                             source_path=args.preview_source, reviewer_id=args.reviewer_id,
                                             expected_preview=expected, expected_database_identity=intent["database_identity"])
                result["preview_sha256"] = args.preview_sha256
                result["intent_sha256"] = args.intent_sha256
                stream.seek(0)
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
        else:
            result = preview_train_import(args.project_root, dataset_id=args.preview_dataset, source_path=args.preview_source,
                reviewer_id=args.reviewer_id, expected_manifest_sha256=args.preview_expected_manifest_sha256)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
    elif args.scope_file is None:
        kgraph = args.kgraph if (args.kgraph / "epsilongraph").is_dir() else None
        result = build_staged_snapshot(args.output, kgraph_root=kgraph)
    else:
        with args.scope_file.open("rb") as stream:
            scope_bytes = stream.read(1024 * 1024 + 1)
        if len(scope_bytes) > 1024 * 1024:
            raise ValueError("snapshot scope exceeds 1 MiB")
        scope = json.loads(scope_bytes)
        if not isinstance(scope, dict):
            raise ValueError("scope file must be an object")
        payload = build_scoped_snapshot(_workspace_root(), _governance_database_path(), dataset_ids=scope.get("dataset_ids"),
                                        record_ids=scope.get("record_ids"))
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        result = {"status": "staged_unverified", "snapshot_id": payload["snapshot_id"],
                  "generation": payload["governance_database"]["generation"],
                  "dependencies": len(payload["dependencies"]), "scope": "train_audit_only"}
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get("status") in {"partial_or_uncertain", "busy_not_started"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
