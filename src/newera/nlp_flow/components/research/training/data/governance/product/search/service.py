"""Authorized record-level hybrid search using the existing governance store."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import wraps
import json
import hashlib
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time
from threading import Lock
from typing import Any
from weakref import WeakKeyDictionary

from ...policy.access import search_content
from ...policy.contract import AccessDecision, Purpose
from ...runtime.context import current_runtime_context
from ...runtime.gpu import require_model_on_rocm_cuda0
from ...runtime.retrieval import Embedder, LocalE5Embedder
from ...runtime.store import GovernanceStore
from .fusion import RetrievalPolicy, fuse_record_candidates, interpret_retrieval_receipt
from .symbol import definition_candidates, extract_symbol, search_symbol

_REQUEST_LOCKS: WeakKeyDictionary[GovernanceStore, Any] = WeakKeyDictionary()
_REQUEST_LOCKS_GUARD = Lock()


class SearchDecisionReceipt(list[AccessDecision]):
    """Access decisions with a query-level, payload-free retrieval receipt.

    The list preserves the historical three-value return contract of
    ``search_records`` while making the effective policy auditable even when a
    query returns no records. Callers that persist search results should persist
    ``retrieval_receipt`` beside the decision and publication receipts.
    """

    def __init__(self, decisions: list[AccessDecision], retrieval_receipt: dict[str, Any]):
        super().__init__(decisions)
        self.retrieval_receipt = retrieval_receipt


class QueryJobNotFound(FileNotFoundError):
    """The query job itself is absent, distinct from a missing result artifact."""


class ImportAlreadyReserved(PermissionError):
    """An authorized preview already has a different bound import operation."""

    def __init__(self, commit_id: str):
        super().__init__("preview already has a different import reservation")
        self.commit_id = commit_id


def _workspace_root(explicit: Path | None = None) -> Path:
    """Resolve a workspace only through an explicit argument or runtime context."""
    if explicit is not None:
        root = Path(explicit).resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        return root
    return current_runtime_context().require_project_root()


def _governance_database_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve(strict=False)
    return current_runtime_context().data_root / "training_data_catalog/governance.sqlite"


def _ensure_private_import_database(path: Path) -> os.stat_result:
    """Create the initial empty catalog only when an authorized import is committed."""
    target = Path(path).expanduser()
    if not target.is_absolute():
        raise PermissionError("import database path must be absolute")
    if any(parent.is_symlink() for parent in reversed(target.parents)) or target.is_symlink():
        raise PermissionError("import database path cannot traverse symlinks")
    if not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    parent_info = target.parent.lstat()
    if (not stat.S_ISDIR(parent_info.st_mode) or stat.S_ISLNK(parent_info.st_mode)
            or parent_info.st_uid != os.getuid() or parent_info.st_mode & 0o077):
        raise PermissionError("import database directory must be private and owned by the current user")
    try:
        descriptor = os.open(target, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except FileExistsError:
        info = target.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or info.st_uid != os.getuid()):
            raise PermissionError("existing import database must be a regular file owned by the current user")
        return info
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("new import database is not a private regular file")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return target.lstat()


def discover_scoped_audit_records(dataset_id: str, *, limit: int = 16, cursor: str | None = None,
                                  active_only: bool = False, new_only: bool = False,
                                  source_family: str | None = None, language: str | None = None) -> dict[str, Any]:
    """Page metadata for currently authorized local train/audit records."""
    from ..catalog.scoped_snapshot import suggest_audit_scope

    repo = _workspace_root()
    return suggest_audit_scope(repo, _governance_database_path(), dataset_id=dataset_id,
                               limit=limit, cursor=cursor, active_only=active_only, new_only=new_only,
                               source_family=source_family, language=language)


def summarize_audit_source_coverage(dataset_id: str, *, cursor: str | None = None,
                                    limit: int = 100, id_after: str | None = None,
                                    id_through: str | None = None) -> dict[str, Any]:
    """Summarize one authorized metadata page with index-consistent pagination."""
    from ..catalog.scoped_snapshot import suggest_audit_scope

    repo = _workspace_root()
    range_args = {"id_after": id_after, "id_through": id_through} if id_after is not None or id_through is not None else {}
    page = suggest_audit_scope(repo, _governance_database_path(), dataset_id=dataset_id,
                               limit=limit, cursor=cursor, index_consistent=True, **range_args)
    groups: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for row in page["records"]:
        def bounded(value: Any) -> str | None:
            return value if isinstance(value, str) and 1 <= len(value) <= 128 and all(ord(c) >= 32 for c in value) else None
        family, language = bounded(row.get("source_family")), bounded(row.get("language"))
        entry = groups.setdefault((family, language), {"source_family": family, "language": language,
                                                       "records": 0, "active_pair_model_unchecked": 0,
                                                       "missing_or_stale_pair": 0})
        state = row["index_state"]
        if state not in {"active_pair_model_unchecked", "missing_or_stale_pair"}:
            raise ValueError("unknown index coverage state")
        entry["records"] += 1
        entry[state] += 1
    result = {"schema": "newera-audit-source-coverage-page-v1", "dataset_id": dataset_id,
            "groups": [groups[key] for key in sorted(groups, key=lambda item: (item[0] or "", item[1] or ""))],
            "authorized_records": len(page["records"]), "scanned_records": page["scanned_records"],
            "next_cursor": page["next_cursor"], "last_page": page["next_cursor"] is None,
            "governance_generation": page["governance_generation"], "index_snapshot_sha256": page["index_snapshot_sha256"],
            "purpose": page["purpose"],
            "split": page["split"], "scope": "authorized_records_in_this_page_only",
            "model_compatibility": "not_evaluated", "training_eligibility": "not_evaluated"}
    if id_after is not None or id_through is not None:
        result.update(id_after=id_after, id_through=id_through,
                      authorization_scope_sha256=page["authorization_scope_sha256"])
    return result


def inspect_import_sources(dataset_id: str, *, limit: int = 16, cursor: int = 0,
                           expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Inspect registry-bound audit import declarations without reading source content."""
    from ...policy.contract import local_reviewer_id
    from ..catalog.scoped_snapshot import inspect_import_source_declarations

    repo = _workspace_root()
    return inspect_import_source_declarations(repo, dataset_id=dataset_id, reviewer_id=local_reviewer_id(),
        limit=limit, cursor=cursor, expected_manifest_sha256=expected_manifest_sha256)


def _resolve_import_source(repo: Path, dataset_id: str, source_ref: str, manifest_sha256: str,
                           reviewer: str) -> dict[str, str]:
    from ..catalog.scoped_snapshot import inspect_import_source_declarations

    cursor, matches = 0, []
    while True:
        page = inspect_import_source_declarations(repo, dataset_id=dataset_id, reviewer_id=reviewer, limit=50,
            cursor=cursor, expected_manifest_sha256=manifest_sha256)
        matches.extend(item for item in page["sources"] if item["source_ref"] == source_ref)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if len(matches) != 1:
        raise PermissionError("source reference is missing or ambiguous in the current manifest")
    return matches[0]


def submit_import_preview(*, artifact_dir: Path, preview_id: str, dataset_id: str, source_ref: str,
                          manifest_sha256: str, budget_seconds: float = 60,
                          project_root: Path | None = None) -> dict[str, Any]:
    """Resolve a manifest-bound source reference and supervise a read-only preview."""
    from ...policy.contract import local_reviewer_id
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job

    if (not isinstance(preview_id, str) or not re.fullmatch(r"[0-9a-f]{32}", preview_id)
            or not isinstance(source_ref, str) or not re.fullmatch(r"[0-9a-f]{64}", source_ref)
            or not isinstance(manifest_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 60):
        raise ValueError("invalid supervised import preview")
    root = Path(artifact_dir).resolve(strict=True)
    repo = _workspace_root(Path(project_root) if project_root is not None else None)
    reviewer = local_reviewer_id()
    source = _resolve_import_source(repo, dataset_id, source_ref, manifest_sha256, reviewer)
    journal_path = root / "import-preview-jobs.sqlite"
    if journal_path.is_symlink():
        raise PermissionError("preview journal must not be a symbolic link")
    name = f"{preview_id}.preview.json"
    module = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
    argv = [sys.executable, "-m", module, "--output", str(root / name), "--project-root", str(repo),
            "--preview-dataset", dataset_id, "--preview-source", source["source_path"],
            "--reviewer-id", reviewer, "--preview-expected-manifest-sha256", manifest_sha256]
    journal = JobStore(journal_path)
    try:
        result = run_job(journal, preview_id, argv=argv, cwd=root, artifact_root=root, output_paths=[name],
                         device="none", workload_kind="control",
                         budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 1024 * 1024})
    finally:
        journal.close()
    return {"preview_id": preview_id, "state": result["state"]}


def inspect_import_preview(*, artifact_dir: Path, preview_id: str, project_root: Path | None = None) -> dict[str, Any]:
    """Recover a preview and revalidate its receipt and current audit authorization."""
    from ...policy.contract import local_reviewer_id
    from ..catalog.scoped_snapshot import _bounded_bytes, _load_audit_import_grant, inspect_import_source_declarations
    from ..jobs.store import JobStore

    if not isinstance(preview_id, str) or not re.fullmatch(r"[0-9a-f]{32}", preview_id):
        raise ValueError("invalid import preview identity")
    root = Path(artifact_dir).resolve(strict=True)
    repo = _workspace_root(Path(project_root) if project_root is not None else None)
    journal_path = root / "import-preview-jobs.sqlite"
    if journal_path.is_symlink() or not journal_path.is_file():
        raise FileNotFoundError("preview journal does not exist")
    journal = JobStore(journal_path)
    try:
        try:
            status = journal.recover(preview_id)
        except KeyError as exc:
            raise FileNotFoundError("preview job does not exist") from exc
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation", "worker",
                                               "artifact_inspection")
                  if key in status}
        result["preview_id"] = preview_id
        if result["state"] != "succeeded":
            return result
        row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (preview_id,)).fetchone()
        receipt = json.loads(row[1]) if row and row[1] else {}
        artifacts = receipt.get("artifacts")
        name = f"{preview_id}.preview.json"
        if (not row or Path(row[0]) != root or not isinstance(artifacts, list) or len(artifacts) != 1
                or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
            raise PermissionError("preview receipt does not bind its artifact")
        fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise PermissionError("preview is not a regular file")
            raw = stream.read(1024 * 1024 + 1)
            after = os.fstat(stream.fileno())
        if (len(raw) > 1024 * 1024 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                or hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256")):
            raise PermissionError("preview differs from its receipt")
        payload = json.loads(raw)
        if (not isinstance(payload, dict) or payload.get("schema") != "newera-audit-import-preview-v1"
                or payload.get("status") != "validated" or payload.get("split") != "train"
                or payload.get("purpose") != "audit_content_review" or payload.get("committed") is not False
                or payload.get("training_eligibility") != "not_evaluated"
                or not isinstance(payload.get("dataset_id"), str)
                or not isinstance(payload.get("manifest_sha256"), str)):
            raise PermissionError("invalid preview payload")
        reviewer = local_reviewer_id()
        declaration = inspect_import_source_declarations(repo, dataset_id=payload["dataset_id"], reviewer_id=reviewer,
            limit=1, expected_manifest_sha256=payload["manifest_sha256"])
        registry_path, registry_bytes, grant_path, grant_bytes, grant_digest, _, _ = _load_audit_import_grant(
            repo, payload["dataset_id"], reviewer)
        final_declaration = inspect_import_source_declarations(repo, dataset_id=payload["dataset_id"], reviewer_id=reviewer,
            limit=1, expected_manifest_sha256=payload["manifest_sha256"])
        if (declaration["status"] != "manifest_bound" or payload.get("grant_sha256") != grant_digest
                or final_declaration["status"] != "manifest_bound"
                or payload.get("registry_sha256") != hashlib.sha256(registry_bytes).hexdigest()
                or _bounded_bytes(registry_path, 8 * 1024 * 1024) != registry_bytes
                or _bounded_bytes(grant_path, 1024 * 1024) != grant_bytes):
            raise PermissionError("preview authorization changed")
        return {**result, "preview": payload, "preview_sha256": hashlib.sha256(raw).hexdigest(),
                "source_freshness": "not_rechecked"}
    finally:
        journal.close()


def _ensure_import_commit_bindings(journal: Any) -> None:
    journal.db.execute("CREATE TABLE IF NOT EXISTS import_preview_commits (preview_id TEXT PRIMARY KEY, "
                       "commit_id TEXT NOT NULL UNIQUE, binding_sha256 TEXT NOT NULL, created_at REAL NOT NULL)")
    journal.db.execute("CREATE TRIGGER IF NOT EXISTS import_preview_commits_no_update BEFORE UPDATE ON "
                       "import_preview_commits BEGIN SELECT RAISE(ABORT,'import binding is immutable'); END")
    journal.db.execute("CREATE TRIGGER IF NOT EXISTS import_preview_commits_no_delete BEFORE DELETE ON "
                       "import_preview_commits BEGIN SELECT RAISE(ABORT,'import binding is immutable'); END")


def submit_reviewed_import(*, artifact_dir: Path, preview_id: str, commit_id: str, budget_seconds: float = 60,
                           project_root: Path | None = None, database: Path | None = None) -> dict[str, Any]:
    """Reserve one commit for an authorized preview and supervise the existing importer."""
    from ...policy.contract import local_reviewer_id
    from ...provenance.identity import canonical_json
    from ..jobs.cli import submit_import_commit
    from ..jobs.store import JobStore

    if (not isinstance(preview_id, str) or not re.fullmatch(r"[0-9a-f]{32}", preview_id)
            or not isinstance(commit_id, str) or not re.fullmatch(r"[0-9a-f]{32}", commit_id)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 60):
        raise ValueError("invalid reviewed import request")
    root = Path(artifact_dir).resolve(strict=True)
    repo = _workspace_root(Path(project_root) if project_root is not None else None)
    db_path = _governance_database_path(Path(database) if database is not None else None)
    _ensure_private_import_database(db_path)
    db_path = db_path.resolve(strict=True)
    observed = inspect_import_preview(artifact_dir=root, preview_id=preview_id, project_root=repo)
    if observed.get("state") != "succeeded" or not isinstance(observed.get("preview"), dict):
        raise PermissionError("a confirmed authorized preview is required")
    preview = observed["preview"]
    source_ref, manifest = preview.get("source_ref"), preview.get("manifest_sha256")
    if (not isinstance(source_ref, str) or not re.fullmatch(r"[0-9a-f]{64}", source_ref)
            or not isinstance(manifest, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest)):
        raise PermissionError("preview lacks a bound source reference; create a new preview")
    reviewer = local_reviewer_id()
    source = _resolve_import_source(repo, preview["dataset_id"], source_ref, manifest, reviewer)
    if source["sha256"] != preview.get("source_sha256"):
        raise PermissionError("source declaration differs from the preview")
    db_stat = db_path.stat()
    output_name = f"{commit_id}.import.json"
    binding = hashlib.sha256(canonical_json({"preview_id": preview_id, "preview_sha256": observed["preview_sha256"],
        "commit_id": commit_id, "dataset_id": preview["dataset_id"], "source_ref": source_ref,
        "manifest_sha256": manifest, "database": str(db_path), "database_identity": [db_stat.st_dev, db_stat.st_ino],
        "budget_seconds": budget_seconds, "output_name": output_name})).hexdigest()
    journal_path = root / "import-commit-jobs.sqlite"
    if journal_path.is_symlink():
        raise PermissionError("import journal must not be a symbolic link")
    journal = JobStore(journal_path)
    try:
        _ensure_import_commit_bindings(journal)
        if journal.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (commit_id,)).fetchone():
            raise ValueError("import job already exists; inspect its status")
        if any((root / name).exists() or (root / name).is_symlink() for name in
               (output_name, f"{commit_id}.stdout.log", f"{commit_id}.stderr.log")):
            raise PermissionError("import output or worker logs already exist")
        journal.db.execute("BEGIN IMMEDIATE")
        try:
            old = journal.db.execute("SELECT commit_id,binding_sha256 FROM import_preview_commits WHERE preview_id=?",
                                     (preview_id,)).fetchone()
            reused = old is not None
            if old is not None and tuple(old) != (commit_id, binding):
                raise ImportAlreadyReserved(old[0])
            if journal.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (commit_id,)).fetchone():
                raise ValueError("import job already exists; inspect its status")
            if old is None:
                if journal.db.execute("SELECT 1 FROM import_preview_commits WHERE commit_id=?", (commit_id,)).fetchone():
                    raise ValueError("import identity already belongs to another preview")
                if (root / f"{commit_id}.intent.json").exists() or (root / f"{commit_id}.intent.json").is_symlink():
                    raise PermissionError("unbound import intent already exists")
                journal.db.execute("INSERT INTO import_preview_commits VALUES(?,?,?,?)",
                                   (preview_id, commit_id, binding, time.time()))
            journal.db.commit()
        except BaseException:
            journal.db.rollback()
            raise
        if any((root / name).exists() or (root / name).is_symlink() for name in
               (output_name, f"{commit_id}.stdout.log", f"{commit_id}.stderr.log")):
            raise PermissionError("import output or worker logs already exist")
        result = submit_import_commit(journal=journal, run_id=commit_id, artifact_dir=root, output_name=output_name,
            project_root=repo, database=db_path, preview=root / f"{preview_id}.preview.json",
            dataset_id=preview["dataset_id"], source=source["source_path"], reviewer_id=reviewer,
            budget_seconds=budget_seconds, expected_preview_sha256=observed["preview_sha256"],
            allow_existing_intent=reused, expected_database_identity={"device": db_stat.st_dev, "inode": db_stat.st_ino})
        return {"commit_id": commit_id, "preview_id": preview_id, "state": result["state"]}
    finally:
        journal.close()


def _preview_for_import(journal: Any, commit_id: str, *, max_replays: int = 32) -> tuple[str, str | None]:
    """Follow a bounded replay reservation chain back to its initial preview."""
    current, seen, parent = commit_id, set(), None
    for _ in range(max_replays + 1):
        if current in seen:
            raise PermissionError("import replay chain contains a cycle")
        seen.add(current)
        row = journal.db.execute("SELECT preview_id FROM import_preview_commits WHERE commit_id=?", (current,)).fetchone()
        if row is not None:
            return row[0], parent
        row = journal.db.execute("SELECT source_run_id FROM job_import_replays WHERE replay_run_id=?", (current,)).fetchone()
        if row is None or not isinstance(row[0], str) or not re.fullmatch(r"[0-9a-f]{32}", row[0]):
            raise FileNotFoundError("import reservation does not exist")
        if parent is None:
            parent = row[0]
        current = row[0]
    raise PermissionError("import replay chain exceeds its bound")


def inspect_reviewed_import(*, artifact_dir: Path, commit_id: str, project_root: Path | None = None) -> dict[str, Any]:
    """Observe a bound import and its point-in-time metadata without exposing source text."""
    from ..jobs.store import JobStore

    if not isinstance(commit_id, str) or not re.fullmatch(r"[0-9a-f]{32}", commit_id):
        raise ValueError("invalid import identity")
    root = Path(artifact_dir).resolve(strict=True)
    path = root / "import-commit-jobs.sqlite"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("import journal does not exist")
    journal = JobStore(path)
    try:
        _ensure_import_commit_bindings(journal)
        preview_id, replay_of = _preview_for_import(journal, commit_id)
        preview_observation = inspect_import_preview(artifact_dir=root, preview_id=preview_id, project_root=project_root)
        if preview_observation.get("state") != "succeeded" or not isinstance(preview_observation.get("preview"), dict):
            raise PermissionError("bound preview is unavailable")
        try:
            status = journal.recover(commit_id)
        except KeyError:
            return {"commit_id": commit_id, "preview_id": preview_id, "replay_of": replay_of,
                    "state": "not_started", "progress": "not_checked"}
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation", "worker",
                                               "artifact_inspection")
                  if key in status}
        result.update(commit_id=commit_id, preview_id=preview_id, replay_of=replay_of,
                      progress=journal.inspect_import_progress(commit_id))
        if result["state"] == "failed" and result["progress"].get("inspection") == "metadata_observed":
            row = journal.db.execute("SELECT * FROM jobs WHERE run_id=?", (commit_id,)).fetchone()
            try:
                receipt = json.loads(row["result_json"]) if row and row["result_json"] else None
            except (ValueError, TypeError) as error:
                raise PermissionError("failed import receipt is invalid") from error
            if isinstance(receipt, dict) and receipt.get("kind") == "failed_output_v1":
                artifacts = receipt.get("artifacts")
                name = f"{commit_id}.import.json"
                if (Path(row["artifact_root"]) != root or row["exit_code"] != 1 or not isinstance(artifacts, list)
                        or len(artifacts) != 1 or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
                    raise PermissionError("failed import receipt does not bind its artifact")
                try:
                    journal._verify_receipt(row, receipt, expected_exit=1)
                    fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    with os.fdopen(fd, "rb") as stream:
                        before = os.fstat(stream.fileno())
                        if not stat.S_ISREG(before.st_mode):
                            raise ValueError("failed import output is not a regular file")
                        raw = stream.read(1024 * 1024 + 1)
                        after = os.fstat(stream.fileno())
                    if (len(raw) > 1024 * 1024 or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                            or hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256")):
                        raise ValueError("failed import output changed")
                    payload = json.loads(raw)
                    preflight = journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (commit_id,)).fetchone()
                    binding = json.loads(preflight[0])["import_binding"]
                    preview = preview_observation["preview"]
                    if (not isinstance(payload, dict) or payload.get("schema") != "newera-audit-import-commit-v1"
                            or payload.get("dataset_id") != preview.get("dataset_id")
                            or payload.get("record_count") != preview.get("record_count")
                            or payload.get("source_sha256") != preview.get("source_sha256")
                            or payload.get("preview_sha256") != binding["preview_sha256"]
                            or payload.get("preview_sha256") != preview_observation.get("preview_sha256")
                            or payload.get("intent_sha256") != binding["intent_sha256"]
                            or payload.get("training_eligibility") != "not_evaluated"):
                        raise ValueError("failed import output does not match its binding")
                    if payload.get("status") == "busy_not_started" and payload.get("processed_record_ids") == []:
                        current_preview = inspect_import_preview(artifact_dir=root, preview_id=preview_id, project_root=project_root)
                        if current_preview.get("preview_sha256") != preview_observation.get("preview_sha256"):
                            raise ValueError("import preview changed")
                        result["failure_observation"] = {"status": "busy_not_started", "evidence": "receipted_worker_report",
                            "database_effect": "worker_report_only", "lock_currently_held": "not_checked"}
                except (OSError, ValueError, TypeError, KeyError, IndexError, TimeoutError) as error:
                    raise PermissionError("failed import output cannot be verified") from error
        if result["state"] == "succeeded":
            if result["progress"].get("inspection") != "metadata_observed":
                result["import_status"] = "not_verified"
                return result
            row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (commit_id,)).fetchone()
            receipt = json.loads(row[1]) if row and row[1] else {}
            artifacts = receipt.get("artifacts")
            name = f"{commit_id}.import.json"
            if (not row or Path(row[0]) != root or not isinstance(artifacts, list) or len(artifacts) != 1
                    or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
                raise PermissionError("import receipt does not bind its artifact")
            fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise PermissionError("import result is not a regular file")
                raw = stream.read(1024 * 1024 + 1)
                after = os.fstat(stream.fileno())
            if (len(raw) > 1024 * 1024 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                    or hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256")):
                raise PermissionError("import result differs from its receipt")
            payload = json.loads(raw)
            preview = preview_observation["preview"]
            if (not isinstance(payload, dict) or payload.get("schema") != "newera-audit-import-commit-v1"
                    or payload.get("status") != "committed" or payload.get("dataset_id") != preview.get("dataset_id")
                    or payload.get("record_count") != preview.get("record_count")
                    or payload.get("source_sha256") != preview.get("source_sha256")
                    or payload.get("preview_sha256") != preview_observation.get("preview_sha256")
                    or payload.get("training_eligibility") != "not_evaluated"):
                raise PermissionError("invalid import result")
            result["import"] = {key: payload.get(key) for key in
                                ("status", "dataset_id", "record_count", "generation", "training_eligibility")}
        return result
    finally:
        journal.close()


def replay_reviewed_import(*, artifact_dir: Path, previous_commit_id: str, commit_id: str,
                           project_root: Path | None = None, database: Path | None = None) -> dict[str, Any]:
    """Replay one confirmed failed or interrupted web import under the same frozen scope."""
    from ...policy.contract import local_reviewer_id
    from ..jobs.cli import submit_import_commit
    from ..jobs.store import JobStore
    from ..jobs.supervisor import _read_regular_input

    if (not isinstance(previous_commit_id, str) or not re.fullmatch(r"[0-9a-f]{32}", previous_commit_id)
            or not isinstance(commit_id, str) or not re.fullmatch(r"[0-9a-f]{32}", commit_id)
            or previous_commit_id == commit_id):
        raise ValueError("invalid import replay identity")
    root = Path(artifact_dir).resolve(strict=True)
    repo = _workspace_root(Path(project_root) if project_root is not None else None)
    db_path = _governance_database_path(Path(database) if database is not None else None)
    if db_path.is_symlink() or not db_path.is_file():
        raise PermissionError("import database must be an existing regular file")
    db_path = db_path.resolve(strict=True)
    journal_path = root / "import-commit-jobs.sqlite"
    if journal_path.is_symlink() or not journal_path.is_file():
        raise FileNotFoundError("import journal does not exist")
    journal = JobStore(journal_path)
    try:
        _ensure_import_commit_bindings(journal)
        preview_id, _ = _preview_for_import(journal, previous_commit_id, max_replays=31)
        preview_observation = inspect_import_preview(artifact_dir=root, preview_id=preview_id, project_root=repo)
        if preview_observation.get("state") != "succeeded" or not isinstance(preview_observation.get("preview"), dict):
            raise PermissionError("bound preview is unavailable")
        preview = preview_observation["preview"]
        source_ref, manifest = preview.get("source_ref"), preview.get("manifest_sha256")
        if (not isinstance(source_ref, str) or not re.fullmatch(r"[0-9a-f]{64}", source_ref)
                or not isinstance(manifest, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest)):
            raise PermissionError("preview lacks a bound source reference")
        reviewer = local_reviewer_id()
        source = _resolve_import_source(repo, preview["dataset_id"], source_ref, manifest, reviewer)
        row = journal.db.execute("SELECT artifact_root,device,budget_json FROM jobs WHERE run_id=?",
                                 (previous_commit_id,)).fetchone()
        preflight = journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?",
                                       (previous_commit_id,)).fetchone()
        if not row or Path(row["artifact_root"]) != root or row["device"] != "none" or not preflight:
            raise PermissionError("previous import has no matching control job")
        metadata = json.loads(preflight[0])
        binding = metadata.get("import_binding") if isinstance(metadata, dict) else None
        intent_bytes = _read_regular_input(root / f"{previous_commit_id}.intent.json", 1024 * 1024)
        if (not isinstance(binding, dict) or metadata.get("entry_point") != "audit_import_commit"
                or binding.get("intent_sha256") != hashlib.sha256(intent_bytes).hexdigest()
                or binding.get("preview_sha256") != preview_observation["preview_sha256"]):
            raise PermissionError("previous import binding changed")
        intent, budget = json.loads(intent_bytes), json.loads(row["budget_json"])
        db_stat = db_path.stat()
        identity = {"device": db_stat.st_dev, "inode": db_stat.st_ino}
        if (not isinstance(intent, dict) or intent.get("schema") != "newera-audit-import-intent-v1"
                or intent.get("run_id") != previous_commit_id or intent.get("project_root") != str(repo)
                or intent.get("database") != str(db_path) or intent.get("database_identity") != identity
                or intent.get("preview_path") != str(root / f"{preview_id}.preview.json")
                or intent.get("preview_sha256") != preview_observation["preview_sha256"]
                or intent.get("dataset_id") != preview["dataset_id"] or intent.get("source") != source["source_path"]
                or intent.get("reviewer_id") != reviewer or source["sha256"] != preview.get("source_sha256")
                or not isinstance(budget, dict) or isinstance(budget.get("wall_seconds"), bool)
                or not isinstance(budget.get("wall_seconds"), (int, float))
                or not math.isfinite(budget["wall_seconds"]) or not 0 < budget["wall_seconds"] <= 60
                or budget.get("max_artifact_bytes") != 1024 * 1024):
            raise PermissionError("previous import scope or execution contract changed")
        output_name = f"{commit_id}.import.json"
        if any((root / name).exists() or (root / name).is_symlink() for name in
               (output_name, f"{commit_id}.stdout.log", f"{commit_id}.stderr.log")):
            raise PermissionError("replay output or worker logs already exist")
        existing = journal.db.execute("SELECT replay_run_id FROM job_import_replays WHERE source_run_id=?",
                                      (previous_commit_id,)).fetchone()
        if existing is not None and existing[0] != commit_id:
            raise ImportAlreadyReserved(existing[0])
        reservation = journal.reserve_import_replay(previous_commit_id, commit_id)
        if reservation["intent"] != intent or reservation["artifact_root"] != str(root):
            raise PermissionError("reserved import intent changed")
        result = submit_import_commit(journal=journal, run_id=commit_id, artifact_dir=root, output_name=output_name,
            project_root=repo, database=db_path, preview=root / f"{preview_id}.preview.json",
            dataset_id=preview["dataset_id"], source=source["source_path"], reviewer_id=reviewer,
            budget_seconds=budget["wall_seconds"], replay_of=previous_commit_id, prior_intent=intent,
            expected_preview_sha256=preview_observation["preview_sha256"], expected_database_identity=identity)
        return {"commit_id": commit_id, "preview_id": preview_id, "replay_of": previous_commit_id,
                "state": result["state"]}
    finally:
        journal.close()


def stage_scoped_snapshot(*, journal_path: Path, run_id: str, artifact_dir: Path, output_name: str,
                          scope_path: Path, budget_seconds: float = 60,
                          kgraph_path: Path = Path("kgraph")) -> dict[str, Any]:
    """Supervise a new audit snapshot; query use performs a separate freshness check."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job

    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or not isinstance(output_name, str) or Path(output_name).name != output_name
            or output_name in {"", ".", ".."} or isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float)) or not math.isfinite(budget_seconds)
            or not 0 < budget_seconds <= 600):
        raise ValueError("snapshot requires valid run ID, output name and finite budget")
    root = Path(artifact_dir).resolve(strict=True)
    scope = Path(scope_path).resolve(strict=True)
    if not root.is_dir() or not scope.is_file():
        raise ValueError("snapshot artifact directory and scope file must exist")
    module = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
    argv = [sys.executable, "-m", module, "--output", str(root / output_name),
            "--kgraph", str(kgraph_path), "--scope-file", str(scope)]
    journal = JobStore(Path(journal_path))
    try:
        result = run_job(journal, run_id, argv=argv, cwd=root, artifact_root=root,
                         output_paths=[output_name], device="none", workload_kind="control",
                         budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 16 * 1024**2})
        if result["state"] == "succeeded":
            result["snapshot_status"] = "staged_unverified"
        return result
    finally:
        journal.close()


def inspect_staged_snapshot_job(*, journal_path: Path, run_id: str, artifact_dir: Path) -> dict[str, Any]:
    """Recover a snapshot job and verify its receipt; freshness is checked separately on use."""
    from ..jobs.store import JobStore
    from ...provenance.identity import stable_id

    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid snapshot job identity")
    root = Path(artifact_dir).resolve(strict=True)
    journal_path = Path(journal_path)
    if journal_path.is_symlink() or not journal_path.is_file():
        raise FileNotFoundError("snapshot journal does not exist")
    journal = JobStore(journal_path)
    try:
        try:
            status = journal.recover(run_id)
        except KeyError as exc:
            raise FileNotFoundError("snapshot job does not exist") from exc
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation") if key in status}
        if result.get("state") == "succeeded":
            row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            receipt = json.loads(row[1]) if row and row[1] else {}
            artifacts = receipt.get("artifacts")
            name = f"{run_id}.snapshot.json"
            if (not row or Path(row[0]) != root or not isinstance(artifacts, list) or len(artifacts) != 1
                    or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
                raise PermissionError("snapshot job receipt does not bind its artifact")
            fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise PermissionError("snapshot artifact is not a regular file")
                raw = stream.read(16 * 1024**2 + 1)
                after = os.fstat(stream.fileno())
            if (len(raw) > 16 * 1024**2 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                    or hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256")):
                raise PermissionError("snapshot artifact digest differs from its receipt")
            snapshot = json.loads(raw)
            if not isinstance(snapshot, dict):
                raise ValueError("snapshot artifact is invalid")
            core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
            if snapshot.get("schema") != "newera-scoped-audit-snapshot-v1" or snapshot.get("snapshot_id") != stable_id("snapshot", core):
                raise PermissionError("snapshot identity does not match its artifact")
            result.update({"snapshot_status": "staged_unverified", "snapshot_id": snapshot["snapshot_id"]})
        return result
    finally:
        journal.close()


def _verify_staged_snapshot_scope_inline(*, journal_path: Path, run_id: str, artifact_dir: Path) -> dict[str, Any]:
    """Check a receipted snapshot against current audit authorization and dependencies, without GPU inference."""
    from ...provenance.identity import stable_id
    from ..index.symbol_eval import _scope

    status = inspect_staged_snapshot_job(journal_path=journal_path, run_id=run_id, artifact_dir=artifact_dir)
    if status.get("state") != "succeeded" or status.get("snapshot_status") != "staged_unverified":
        raise PermissionError("snapshot job has no successful receipt")
    path = Path(artifact_dir).resolve(strict=True) / f"{run_id}.snapshot.json"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise PermissionError("snapshot artifact is not a regular file")
        raw = stream.read(4 * 1024 * 1024 + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > 4 * 1024 * 1024 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PermissionError("snapshot artifact changed during verification")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict):
        raise ValueError("invalid snapshot artifact")
    core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
    if snapshot.get("snapshot_id") != status["snapshot_id"] or stable_id("snapshot", core) != status["snapshot_id"]:
        raise PermissionError("snapshot identity changed during verification")
    repo = _workspace_root()
    database = _governance_database_path()
    with open_request_store(database) as store:
        _, records = _scope(repo, database, snapshot, store)
    return {"run_id": run_id, "snapshot_id": status["snapshot_id"], "record_count": len(records),
            "scope_status": "current_at_check", "query_readiness": "not_checked"}


def inspect_snapshot_check(*, artifact_dir: Path, check_id: str) -> dict[str, Any]:
    """Recover a check job, verifying its exact result against the supervisor receipt."""
    from ..jobs.store import JobStore

    if not isinstance(check_id, str) or not re.fullmatch(r"[0-9a-f]{32}", check_id):
        raise ValueError("invalid snapshot check identity")
    root = Path(artifact_dir).resolve(strict=True)
    journal_path = root / "snapshot-check-jobs.sqlite"
    if journal_path.is_symlink() or not journal_path.is_file():
        raise FileNotFoundError("snapshot check journal does not exist")
    journal = JobStore(journal_path)
    try:
        try:
            status = journal.recover(check_id)
        except KeyError as exc:
            raise FileNotFoundError("snapshot check job does not exist") from exc
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation", "worker") if key in status}
        result["check_id"] = check_id
        if result["state"] == "succeeded":
            row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (check_id,)).fetchone()
            receipt = json.loads(row[1]) if row and row[1] else {}
            name = f"{check_id}.check.json"
            artifacts = receipt.get("artifacts")
            if (not row or Path(row[0]) != root or not isinstance(artifacts, list) or len(artifacts) != 1
                    or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
                raise PermissionError("snapshot check receipt does not bind its artifact")
            fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise PermissionError("snapshot check output is not a regular file")
                raw = stream.read(65537)
                after = os.fstat(stream.fileno())
            if (len(raw) > 65536 or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                    or hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256")):
                raise PermissionError("snapshot check output differs from its receipt")
            payload = json.loads(raw)
            if (not isinstance(payload, dict) or payload.get("check_id") != check_id
                    or not isinstance(payload.get("run_id"), str) or not re.fullmatch(r"[0-9a-f]{32}", payload["run_id"])
                    or payload.get("scope_status") != "current_at_check"):
                raise PermissionError("invalid snapshot check output")
            result.update(payload)
        return result
    finally:
        journal.close()


def inspect_snapshot_check_admission(*, artifact_dir: Path,
                                     journal_name: str = "snapshot-check-jobs.sqlite") -> dict[str, Any]:
    """Inspect unresolved control workers while the caller holds the relevant lock."""
    from ..jobs.store import JobStore, process_identity

    root = Path(artifact_dir).resolve(strict=True)
    if journal_name not in {"snapshot-check-jobs.sqlite", "import-preview-jobs.sqlite", "import-commit-jobs.sqlite",
                            "index-preflight-jobs.sqlite", "index-publication-jobs.sqlite", "source-coverage-jobs.sqlite"}:
        raise ValueError("unsupported control admission journal")
    path = root / journal_name
    if path.is_symlink():
        raise PermissionError("snapshot check journal must not be a symbolic link")
    if not path.exists():
        return {"status": "ready"}
    journal = JobStore(path)
    try:
        if journal_name == "index-publication-jobs.sqlite" and journal.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='index_publication_intents'").fetchone():
            tables = {row[0] for row in journal.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name IN "
                "('index_publication_intent_owners','index_publication_unstarted_closures')")}
            deadline = time.monotonic() + 5.0
            cursor: tuple[float, str] | None = None
            while True:
                if time.monotonic() >= deadline:
                    return {"status": "recovery_required", "reason": "intent_scan_timeout"}
                rows = journal.db.execute(
                    "SELECT i.run_id,i.created_at FROM index_publication_intents i WHERE i.artifact_root=? "
                    "AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.run_id=i.run_id) "
                    "AND (? IS NULL OR (i.created_at,i.run_id)>(?,?)) ORDER BY i.created_at,i.run_id LIMIT 128",
                    (str(root), None if cursor is None else cursor[0], None if cursor is None else cursor[0],
                     None if cursor is None else cursor[1])).fetchall()
                if not rows:
                    break
                for orphan in rows:
                    if time.monotonic() >= deadline:
                        return {"status": "recovery_required", "reason": "intent_scan_timeout"}
                    if "index_publication_unstarted_closures" in tables and journal.db.execute(
                            "SELECT 1 FROM index_publication_unstarted_closures WHERE run_id=?", (orphan["run_id"],)).fetchone():
                        continue
                    owner = (journal.db.execute("SELECT pid,boot_id,start_ticks,pid_namespace_inode "
                             "FROM index_publication_intent_owners WHERE run_id=?", (orphan["run_id"],)).fetchone()
                             if "index_publication_intent_owners" in tables else None)
                    gone = False
                    if owner is not None:
                        try:
                            boot = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
                            if boot and boot != owner["boot_id"]:
                                gone = True
                            elif boot and os.stat('/proc/self/ns/pid').st_ino == owner["pid_namespace_inode"]:
                                try:
                                    live = process_identity(owner["pid"])
                                    gone = ((live["boot_id"], live["start_ticks"]) != (owner["boot_id"], owner["start_ticks"])
                                            or live["state"] in {'Z', 'X'})
                                except FileNotFoundError:
                                    try:
                                        os.kill(owner["pid"], 0)
                                    except ProcessLookupError:
                                        gone = True
                        except (OSError, ValueError, IndexError, UnicodeError):
                            gone = False
                    if not gone:
                        return {"status": "recovery_required", "check_id": orphan["run_id"], "reason": "intent_without_job"}
                cursor = (rows[-1]["created_at"], rows[-1]["run_id"])
        def unreleased_barrier(run_id: str) -> bool:
            tables = {row[0] for row in journal.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
                "('job_preflights','job_startup_gates')")}
            if tables != {"job_preflights", "job_startup_gates"}:
                return False
            row = journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,)).fetchone()
            try:
                preflight = json.loads(row[0]) if row else {}
            except (ValueError, TypeError):
                return False
            if (not isinstance(preflight, dict) or preflight.get("startup_barrier") != "worker_registered_v1"
                    or not (preflight.get("workload_kind") == "control" or
                            (journal_name == "index-publication-jobs.sqlite"
                             and preflight.get("workload_kind") == "neural"
                             and preflight.get("operation") == "index_publish_bound_v2"))):
                return False
            gate = journal.db.execute("SELECT state FROM job_startup_gates WHERE run_id=?", (run_id,)).fetchone()
            return gate is not None and gate[0] == "armed"

        try:
            current_boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            current_boot = ""
        deadline = time.monotonic() + 5.0
        cursor: tuple[float, str] | None = None
        while True:
            if time.monotonic() >= deadline:
                return {"status": "recovery_required", "reason": "admission_scan_timeout"}
            rows = journal.db.execute(
                "SELECT run_id,artifact_root,boot_id,created_at FROM jobs WHERE state IN ('running','unknown') "
                "AND (? IS NULL OR (created_at,run_id)>(?,?)) ORDER BY created_at,run_id LIMIT 128",
                (None if cursor is None else cursor[0], None if cursor is None else cursor[0],
                 None if cursor is None else cursor[1])).fetchall()
            if not rows:
                return {"status": "ready"}
            for row in rows:
                if time.monotonic() >= deadline:
                    return {"status": "recovery_required", "reason": "admission_scan_timeout"}
                if Path(row["artifact_root"]) != root:
                    return {"status": "recovery_required", "reason": "journal_root_mismatch"}
                observed = journal.recover(row["run_id"])
                if observed["state"] == "running":
                    return {"status": "busy", "check_id": row["run_id"]}
                rebooted = bool(current_boot and row["boot_id"] and current_boot != row["boot_id"])
                if (observed["state"] == "unknown" and not rebooted and not unreleased_barrier(row["run_id"])
                        and not journal._worker_termination_confirmed(row["run_id"])):
                    return {"status": "recovery_required", "check_id": row["run_id"]}
            cursor = (rows[-1]["created_at"], rows[-1]["run_id"])
    finally:
        journal.close()


def verify_staged_snapshot_scope(*, journal_path: Path, run_id: str, artifact_dir: Path,
                                 check_id: str, budget_seconds: float = 30) -> dict[str, Any]:
    """Run freshness inspection as a supervised control job with recoverable output."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job

    if (not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or not isinstance(check_id, str) or not re.fullmatch(r"[0-9a-f]{32}", check_id)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 60):
        raise ValueError("invalid snapshot check request")
    root = Path(artifact_dir).resolve(strict=True)
    if Path(journal_path) != root / "snapshot-jobs.sqlite":
        raise ValueError("snapshot check requires the local snapshot journal")
    check_journal = root / "snapshot-check-jobs.sqlite"
    if check_journal.is_symlink():
        raise PermissionError("snapshot check journal must not be a symbolic link")
    output = f"{check_id}.check.json"
    module = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
    argv = [sys.executable, "-m", module, "--output", str(root / output), "--snapshot-check-run", run_id,
            "--snapshot-check-id", check_id]
    journal = JobStore(check_journal)
    try:
        outcome = run_job(journal, check_id, argv=argv, cwd=root, artifact_root=root, output_paths=[output],
                          device="none", workload_kind="control",
                          budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 65536})
    finally:
        journal.close()
    if outcome["state"] == "succeeded":
        return inspect_snapshot_check(artifact_dir=root, check_id=check_id)
    return {"check_id": check_id, "run_id": run_id, "state": outcome["state"]}


def inspect_index_preflight(*, artifact_dir: Path, check_id: str) -> dict[str, Any]:
    """Recover a receipted preflight and recheck its currently authorized snapshot."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import _read_regular_input

    if not isinstance(check_id, str) or not re.fullmatch(r"[0-9a-f]{32}", check_id):
        raise ValueError("invalid index preflight identity")
    root = Path(artifact_dir).resolve(strict=True)
    journal_path = root / "index-preflight-jobs.sqlite"
    if journal_path.is_symlink() or not journal_path.is_file():
        raise FileNotFoundError("index preflight journal does not exist")
    journal = JobStore(journal_path)
    try:
        try:
            status = journal.recover(check_id)
        except KeyError as exc:
            raise FileNotFoundError("index preflight does not exist") from exc
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation", "worker") if key in status}
        result["check_id"] = check_id
        if result["state"] != "succeeded":
            return result
        row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (check_id,)).fetchone()
        receipt = json.loads(row[1]) if row and row[1] else {}
        name = f"{check_id}.index-preflight.json"
        artifacts = receipt.get("artifacts")
        if (not row or Path(row[0]) != root or not isinstance(artifacts, list) or len(artifacts) != 1
                or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != name):
            raise PermissionError("index preflight receipt does not bind its artifact")
        raw = _read_regular_input(root / name, 65536)
        if hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256"):
            raise PermissionError("index preflight output differs from receipt")
        payload = json.loads(raw)
        report = payload.get("report") if isinstance(payload, dict) else None
        run_id = payload.get("run_id") if isinstance(payload, dict) else None
        if (not isinstance(payload, dict) or payload.get("check_id") != check_id
                or not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
                or not isinstance(report, dict) or report.get("schema") != "newera-index-build-preflight-v1"):
            raise PermissionError("invalid index preflight output")
        current = _verify_staged_snapshot_scope_inline(journal_path=root / "snapshot-jobs.sqlite",
                                                        run_id=run_id, artifact_dir=root)
        snapshot_raw = _read_regular_input(root / f"{run_id}.snapshot.json", 4 * 1024 * 1024)
        if (current["snapshot_id"] != report.get("snapshot_id")
                or hashlib.sha256(snapshot_raw).hexdigest() != report.get("snapshot_sha256")):
            raise PermissionError("index preflight snapshot changed")
        result.update(payload)
        return result
    finally:
        journal.close()


def plan_index_preflight_batches(*, artifact_dir: Path, check_id: str) -> dict[str, Any]:
    """Split a receipted current preflight into bounded, explicitly staged publication scopes."""
    from ..index.dense_check import _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD, _PERSISTENT_BUILD_MAX_CHUNKS_TOTAL
    from ..jobs.supervisor import _read_regular_input
    from ...provenance.identity import stable_id

    root = Path(artifact_dir).resolve(strict=True)
    observed = inspect_index_preflight(artifact_dir=root, check_id=check_id)
    if observed.get('state') != 'succeeded':
        raise PermissionError('batch planning requires a successful current preflight')
    run = observed.get('run_id')
    report = observed.get('report')
    if (not isinstance(run, str) or not re.fullmatch(r'[0-9a-f]{32}', run)
            or not isinstance(report, dict) or report.get('schema') != 'newera-index-build-preflight-v1'):
        raise ValueError('invalid preflight report')
    report_before = json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    path = root / f'{run}.snapshot.json'
    raw = _read_regular_input(path, 4 * 1024 * 1024)
    snapshot = json.loads(raw)
    scope = snapshot.get('scope') if isinstance(snapshot, dict) else None
    ids = scope.get('record_ids') if isinstance(scope, dict) else None
    datasets = scope.get('dataset_ids') if isinstance(scope, dict) else None
    rows = report.get('records')
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 16
            or any(not isinstance(rid, str) or not rid for rid in ids) or len(set(ids)) != len(ids)
            or not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], str)
            or not datasets[0] or report.get('snapshot_id') != snapshot.get('snapshot_id')
            or report.get('snapshot_sha256') != hashlib.sha256(raw).hexdigest()
            or report.get('max_chunks_per_record') != _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD
            or report.get('max_chunks_total') != _PERSISTENT_BUILD_MAX_CHUNKS_TOTAL
            or not isinstance(rows, list) or len(rows) != len(ids)
            or any(not isinstance(row, dict) or not isinstance(row.get('record_id'), str) for row in rows)
            or len({row['record_id'] for row in rows}) != len(ids)
            or {row['record_id'] for row in rows} != set(ids)):
        raise ValueError('preflight records or scope do not match the snapshot')
    by_id = {row['record_id']: row for row in rows}
    batches: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for rid in ids:
        row, status = by_id[rid], by_id[rid].get('status')
        if status not in {'ready_for_build', 'unsupported_language', 'record_validation_failed', 'chunk_limit_or_empty'}:
            raise ValueError('preflight record has an unknown status')
        if status != 'ready_for_build':
            skipped.append({'record_id': rid, 'status': status})
            continue
        count = row.get('chunk_count')
        if type(count) is not int or not 1 <= count <= _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD:
            raise ValueError('preflight ready record exceeds per-record budget')
        if not batches or batches[-1]['chunk_count'] + count > _PERSISTENT_BUILD_MAX_CHUNKS_TOTAL:
            batches.append({'record_ids': [], 'chunk_count': 0})
        batches[-1]['record_ids'].append(rid)
        batches[-1]['chunk_count'] += count
    fresh = inspect_index_preflight(artifact_dir=root, check_id=check_id)
    if (fresh.get('state') != 'succeeded' or fresh.get('run_id') != run
            or json.dumps(fresh.get('report'), sort_keys=True, ensure_ascii=False, separators=(',', ':')) != report_before
            or _read_regular_input(path, 4 * 1024 * 1024) != raw):
        raise PermissionError('preflight or snapshot changed during batch planning')
    core = {'schema': 'newera-index-preflight-batches-v1', 'check_id': check_id, 'run_id': run,
            'snapshot_id': snapshot['snapshot_id'], 'snapshot_sha256': report['snapshot_sha256'],
            'dataset_id': datasets[0], 'batches': batches, 'skipped': skipped,
            'authorization': 'rechecked', 'training_eligibility': 'not_evaluated'}
    return {**core, 'plan_id': stable_id('index-preflight-batches', core)}


def _reauthorize_index_plan_batch(dataset_id: str, record_ids: list[str]) -> str:
    """Recheck one saved batch against the current audit scope and index pointers."""
    from ..catalog.scoped_snapshot import build_scoped_snapshot
    from ..index.symbol_eval import _scope

    repo = _workspace_root()
    database = _governance_database_path()
    snapshot = build_scoped_snapshot(repo, database, dataset_ids=[dataset_id], record_ids=record_ids)
    with GovernanceStore(database, read_only=True) as store:
        _scope(repo, database, snapshot, store)
    return snapshot['snapshot_id']


def _index_batch_plan_path(root: Path, plan_id: str) -> Path:
    match = re.fullmatch(r'urn:newera:index-preflight-batches:([0-9a-f]{64})', plan_id) if isinstance(plan_id, str) else None
    if match is None:
        raise ValueError('invalid index batch plan identity')
    return root / f'index-batch-plan-{match.group(1)}.json'


def list_index_batch_plans(*, artifact_dir: Path, after: str | None = None, limit: int = 16) -> dict[str, Any]:
    """List unverified local plan names, without reading their scope or granting access."""
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError('invalid index batch plan page size')
    if after is not None:
        _index_batch_plan_path(Path('.'), after)
    root = Path(artifact_dir).resolve(strict=True)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError('index batch plan directory must be private')
    prefix = 'urn:newera:index-preflight-batches:'
    names = []
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries, 1):
            if count > 10000:
                raise ValueError('index batch plan directory exceeds discovery budget')
            match = re.fullmatch(r'index-batch-plan-([0-9a-f]{64})\.json', entry.name)
            if match and entry.is_file(follow_symlinks=False):
                plan_id = prefix + match.group(1)
                if after is None or plan_id > after:
                    names.append(plan_id)
    names.sort()
    page = names[:limit]
    return {'schema': 'newera-index-batch-plan-catalog-v1', 'plan_ids': page,
            'next_after': page[-1] if len(names) > limit else None, 'contents': 'not_checked'}


def _write_immutable_index_artifact(root: Path, path: Path, raw: bytes) -> None:
    """Atomically create a private immutable-by-convention artifact or verify identical bytes."""
    import tempfile
    from ..jobs.supervisor import _read_regular_input

    if len(raw) > 65536:
        raise ValueError('index batch artifact exceeds storage budget')
    fd, temporary_name = tempfile.mkstemp(prefix='.index-batch-plan-', dir=root)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError:
            if _read_regular_input(path, 65536) != raw:
                raise PermissionError('stored batch plan differs from its identity')
        directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def save_index_batch_plan(*, artifact_dir: Path, check_id: str) -> dict[str, Any]:
    """Persist an immutable, content-addressed preflight plan without starting any jobs."""
    from ...provenance.identity import canonical_json

    root = Path(artifact_dir).resolve(strict=True)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError('index batch plan directory must be private')
    plan = plan_index_preflight_batches(artifact_dir=root, check_id=check_id)
    path = _index_batch_plan_path(root, plan['plan_id'])
    _write_immutable_index_artifact(root, path, canonical_json(plan))
    return restore_index_batch_plan(artifact_dir=root, plan_id=plan['plan_id'])


def _index_batch_link_path(root: Path, plan_id: str, batch_index: int) -> Path:
    plan_path = _index_batch_plan_path(root, plan_id)
    if type(batch_index) is not int or not 0 <= batch_index < 16:
        raise ValueError('invalid index batch number')
    return root / f'{plan_path.stem}-publication-{batch_index:02d}.json'


def _verify_index_batch_publication(*, artifact_dir: Path, run_id: str,
                                    dataset_id: str, record_ids: list[str]) -> str:
    """Require a finished, receipted GPU publication for exactly this current batch."""
    from ..jobs.supervisor import _read_regular_input

    root = Path(artifact_dir).resolve(strict=True)
    if not isinstance(run_id, str) or re.fullmatch(r'[0-9a-f]{32}', run_id) is None:
        raise ValueError('invalid publication job identity')
    journal = root / 'index-publication-jobs.sqlite'
    def check() -> tuple[dict[str, Any], dict[str, Any], Path, bytes]:
        status = inspect_index_publication_job(journal_path=journal, artifact_dir=root, run_id=run_id)
        if (status.get('job_state') != 'succeeded' or status.get('worker_termination') != 'confirmed'
                or status.get('receipt_observation') != 'job_binding_matched'):
            raise PermissionError('publication job is not finished and bound')
        scope, snapshot_path, snapshot_raw = _published_index_scope_from_observation(root, run_id, status)
        if (scope.get('dataset_id') != dataset_id or not isinstance(scope.get('record_ids'), list)
                or len(scope['record_ids']) != len(record_ids) or set(scope['record_ids']) != set(record_ids)):
            raise PermissionError('publication scope differs from planned batch')
        return status, scope, snapshot_path, snapshot_raw
    initial_status, initial_scope, initial_path, initial_snapshot = check()
    if journal.is_symlink() or not journal.is_file():
        raise PermissionError('publication journal is not a regular file')
    def read_job_receipt() -> tuple[Any, ...] | None:
        if journal.is_symlink() or not journal.is_file():
            raise PermissionError('publication journal is not a regular file')
        with closing(sqlite3.connect(journal.resolve(strict=True).as_uri() + '?mode=ro', uri=True, timeout=1)) as db:
            return db.execute('SELECT artifact_root,state,exit_code,result_json FROM jobs WHERE run_id=?', (run_id,)).fetchone()
    row = read_job_receipt()
    if not row or row[0] != str(root) or row[1] != 'succeeded' or row[2] != 0 or not row[3]:
        raise PermissionError('publication job receipt is unavailable')
    receipt = json.loads(row[3])
    name = f'{run_id}.index-publication.json'
    artifacts = receipt.get('artifacts') if isinstance(receipt, dict) else None
    if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
            or artifacts[0].get('path') != name):
        raise PermissionError('publication artifact receipt does not match')
    raw = _read_regular_input(root / name, 8 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != artifacts[0].get('sha256'):
        raise PermissionError('publication artifact digest differs from receipt')
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get('schema') != 'newera-scoped-index-publication-v1'
            or payload.get('status') != 'pass' or payload.get('committed') is not True
            or payload.get('publication_id') != initial_scope.get('publication_id')
            or payload.get('source_snapshot_id') != initial_status.get('scope_publication_observation', {}).get('source_snapshot_id')
            or not isinstance(payload.get('telemetry'), dict)
            or payload.get('telemetry', {}).get('actual_model_device') != 'cuda:0'):
        raise PermissionError('publication output does not prove the planned GPU operation')
    final_status, final_scope, final_path, final_snapshot = check()
    if (final_scope != initial_scope or final_status != initial_status
            or read_job_receipt() != row
            or final_path != initial_path or final_snapshot != initial_snapshot
            or _read_regular_input(initial_path, 4 * 1024 * 1024) != initial_snapshot
            or _read_regular_input(root / name, 8 * 1024 * 1024) != raw):
        raise PermissionError('publication changed during verification')
    return initial_scope['publication_id']


def link_index_batch_publication(*, artifact_dir: Path, plan_id: str, batch_index: int,
                                 run_id: str) -> dict[str, Any]:
    """Attach one verified publication to its planned batch without overwriting history."""
    from ...provenance.identity import canonical_json

    root = Path(artifact_dir).resolve(strict=True)
    link_path = _index_batch_link_path(root, plan_id, batch_index)
    plan = restore_index_batch_plan(artifact_dir=root, plan_id=plan_id)
    if batch_index >= len(plan['batches']):
        raise ValueError('index batch does not exist')
    batch = plan['batches'][batch_index]
    if batch['availability'] != 'current_audit_authorized':
        raise PermissionError('index batch is not currently authorized')
    _verify_index_batch_publication(artifact_dir=root, run_id=run_id, dataset_id=plan['dataset_id'],
                                    record_ids=batch['record_ids'])
    binding = {'schema': 'newera-index-batch-publication-link-v1', 'plan_id': plan_id,
               'batch_index': batch_index, 'run_id': run_id}
    _write_immutable_index_artifact(root, link_path, canonical_json(binding))
    result = restore_index_batch_plan(artifact_dir=root, plan_id=plan_id)
    if result['batches'][batch_index].get('publication_status') != 'verified_current':
        raise PermissionError('index batch publication changed during linking')
    return result


def restore_index_batch_plan(*, artifact_dir: Path, plan_id: str) -> dict[str, Any]:
    """Restore saved batch scopes only after individually rechecking current authorization."""
    from ...provenance.identity import stable_id
    from ..jobs.supervisor import _read_regular_input

    root = Path(artifact_dir).resolve(strict=True)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError('index batch plan directory must be private')
    path = _index_batch_plan_path(root, plan_id)
    raw = _read_regular_input(path, 65536)
    plan = json.loads(raw)
    if not isinstance(plan, dict) or plan.get('plan_id') != plan_id:
        raise ValueError('stored batch plan identity differs')
    core = {key: value for key, value in plan.items() if key != 'plan_id'}
    if stable_id('index-preflight-batches', core) != plan_id:
        raise PermissionError('stored batch plan digest differs')
    dataset, batches, skipped = plan.get('dataset_id'), plan.get('batches'), plan.get('skipped')
    if (plan.get('schema') != 'newera-index-preflight-batches-v1' or not isinstance(dataset, str) or not dataset
            or len(dataset) > 512 or not isinstance(batches, list) or len(batches) > 16
            or not isinstance(skipped, list) or len(skipped) > 16):
        raise ValueError('stored batch plan has invalid scope')
    ids = []
    for batch in batches:
        if (not isinstance(batch, dict) or set(batch) != {'record_ids', 'chunk_count'}
                or not isinstance(batch['record_ids'], list) or not 1 <= len(batch['record_ids']) <= 16
                or type(batch['chunk_count']) is not int or not 1 <= batch['chunk_count'] <= 1024):
            raise ValueError('stored batch has invalid bounds')
        ids.extend(batch['record_ids'])
    if (len(ids) > 16 or any(not isinstance(rid, str) or not rid or len(rid) > 512 for rid in ids)
            or len(set(ids)) != len(ids) or len(ids) + len(skipped) > 16):
        raise ValueError('stored batch has invalid record identities')
    authorized: list[tuple[int, str]] = []
    result = [{'batch_index': index, 'availability': 'unavailable'} for index in range(len(batches))]
    for index, batch in enumerate(batches):
        try:
            current_id = _reauthorize_index_plan_batch(dataset, batch['record_ids'])
        except PermissionError:
            continue
        authorized.append((index, current_id))
    for index, current_id in authorized:
        batch = batches[index]
        try:
            again = _reauthorize_index_plan_batch(dataset, batch['record_ids'])
        except PermissionError:
            continue
        if again == current_id:
            result[index] = {'batch_index': index, 'availability': 'current_audit_authorized',
                             'record_ids': batch['record_ids'], 'chunk_count': batch['chunk_count'],
                             'current_snapshot_id': current_id}
    links: list[tuple[Path, bytes]] = []
    for item in result:
        if item['availability'] != 'current_audit_authorized':
            continue
        link_path = _index_batch_link_path(root, plan_id, item['batch_index'])
        try:
            link_path.lstat()
        except FileNotFoundError:
            item['publication_status'] = 'not_linked'
            continue
        link_raw = _read_regular_input(link_path, 65536)
        link = json.loads(link_raw)
        if (not isinstance(link, dict) or set(link) != {'schema', 'plan_id', 'batch_index', 'run_id'}
                or link.get('schema') != 'newera-index-batch-publication-link-v1'
                or link.get('plan_id') != plan_id or link.get('batch_index') != item['batch_index']
                or not isinstance(link.get('run_id'), str) or re.fullmatch(r'[0-9a-f]{32}', link['run_id']) is None):
            raise PermissionError('stored batch publication link is invalid')
        links.append((link_path, link_raw))
        try:
            publication_id = _verify_index_batch_publication(artifact_dir=root, run_id=link['run_id'],
                dataset_id=dataset, record_ids=item['record_ids'])
        except (PermissionError, FileNotFoundError, ValueError):
            item['publication_status'] = 'not_current'
        else:
            item.update(publication_status='verified_current', publication_run_id=link['run_id'],
                        publication_id=publication_id)
    if _read_regular_input(path, 65536) != raw:
        raise PermissionError('stored batch plan changed during authorization')
    if any(_read_regular_input(link_path, 65536) != link_raw for link_path, link_raw in links):
        raise PermissionError('stored batch publication link changed during inspection')
    return {'schema': 'newera-restored-index-batches-v1', 'plan_id': plan_id, 'dataset_id': dataset,
            'batches': result, 'skipped_count': len(skipped), 'authorization': 'rechecked_per_batch',
            'training_eligibility': 'not_evaluated'}


def list_index_preflights(*, artifact_dir: Path, before: str | None = None, limit: int = 16) -> dict[str, Any]:
    """Page local job IDs and stored states without reading preflight results or source metadata."""
    return _list_private_control_jobs(artifact_dir=artifact_dir, before=before, limit=limit,
                                      journal_name="index-preflight-jobs.sqlite")


def _list_private_control_jobs(*, artifact_dir: Path, journal_name: str,
                               before: str | None = None, limit: int = 16) -> dict[str, Any]:
    if journal_name not in {"index-preflight-jobs.sqlite", "source-coverage-jobs.sqlite"}:
        raise ValueError("unsupported control journal")
    root = Path(artifact_dir).resolve(strict=True)
    if (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 32
            or (before is not None and (not isinstance(before, str) or not re.fullmatch(r"[0-9a-f]{32}", before)))):
        raise ValueError("invalid control job page")
    journal = root / journal_name
    if journal.is_symlink():
        raise PermissionError("control journal must not be a symbolic link")
    if not journal.exists():
        if before is not None:
            raise ValueError("control job cursor no longer exists")
        return {"jobs": [], "next_cursor": None, "authorization": "not_rechecked"}
    if not journal.is_file():
        raise PermissionError("control journal must be a regular file")
    deadline = time.monotonic() + 5.0
    connection = sqlite3.connect(journal.resolve(strict=True).as_uri() + "?mode=ro", uri=True,
                                 timeout=1, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        connection.execute("BEGIN")
        anchor = None
        if before is not None:
            anchor = connection.execute("SELECT created_at,run_id FROM jobs WHERE run_id=? AND artifact_root=? AND device='none'",
                                        (before, str(root))).fetchone()
            if anchor is None:
                raise ValueError("control job cursor no longer exists")
        rows = connection.execute(
            "SELECT run_id,state,created_at FROM jobs WHERE artifact_root=? AND device='none' "
            "AND length(run_id)=32 AND run_id NOT GLOB '*[^0-9a-f]*' "
            "AND (? IS NULL OR (created_at,run_id)<(?,?)) ORDER BY created_at DESC,run_id DESC LIMIT ?",
            (str(root), None if anchor is None else anchor[0], None if anchor is None else anchor[0],
             None if anchor is None else anchor[1], limit + 1)).fetchall()
        jobs = []
        for row in rows[:limit]:
            if not isinstance(row["created_at"], (int, float)) or not math.isfinite(row["created_at"]):
                raise ValueError("control job timestamp is invalid")
            jobs.append({"check_id": row["run_id"], "state": row["state"], "created_at": row["created_at"]})
        if time.monotonic() >= deadline:
            raise TimeoutError("control job discovery exceeded its budget")
        return {"jobs": jobs, "next_cursor": rows[limit - 1]["run_id"] if len(rows) > limit else None,
                "authorization": "not_rechecked"}
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("control job discovery exceeded its budget") from exc
        raise
    finally:
        connection.close()



def inspect_source_coverage_job(*, artifact_dir: Path, run_id: str) -> dict[str, Any]:
    """Read a receipted coverage job summary; historical authorization is not rechecked."""
    from ..jobs.store import JobStore

    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid coverage job ID")
    root = Path(artifact_dir).resolve(strict=True)
    path = root / "source-coverage-jobs.sqlite"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("coverage journal does not exist")
    journal = JobStore(path)
    try:
        row = journal.db.execute("SELECT artifact_root,device FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise FileNotFoundError("coverage job does not exist")
        if Path(row["artifact_root"]) != root or row["device"] != "none":
            raise PermissionError("coverage job belongs to another scope")
        status = journal.recover(run_id)
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation") if key in status}
        result.update(run_id=run_id, current_authorization="not_rechecked", training_eligibility="not_evaluated")
        if result["state"] == "succeeded":
            summary = journal.inspect_inventory_result(run_id)
            if (summary.get("artifact_status") != "verified"
                    or (summary.get("coverage_status") not in {"partial", "complete"}
                        and summary.get("coverage_plan_status") != "complete")):
                raise PermissionError("coverage result is not a verified receipt")
            receipt_row = journal.db.execute("SELECT result_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            receipt = json.loads(receipt_row[0])
            artifacts = receipt.get("artifacts")
            if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                    or artifacts[0].get("path") != f"{run_id}.coverage.json"):
                raise PermissionError("coverage artifact name does not match job")
            result["coverage_plan" if summary.get("coverage_plan_status") == "complete" else "coverage"] = summary
        elif result["state"] == "running":
            # Progress is observational; parse only bounded, known control events.
            log = root / f"{run_id}.stdout.log"
            try:
                fd = os.open(log, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                        raise ValueError("invalid coverage progress log")
                    lines = stream.read(65537).splitlines()
                for line in reversed(lines):
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if (isinstance(event, dict) and set(event) == {"phase", "pages"}
                            and event["phase"] in {"resume_replay", "scan", "final_replay", "plan_scan", "plan_replay"}
                            and type(event["pages"]) is int and 1 <= event["pages"] <= 1024):
                        result["progress"] = event
                        break
                    if (isinstance(event, dict) and set(event) == {"phase", "shard", "shards"}
                            and event["phase"] == "shard_replay" and type(event["shard"]) is int
                            and type(event["shards"]) is int and 1 <= event["shard"] <= event["shards"] <= 64):
                        result["progress"] = event
                        break
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        return result
    finally:
        journal.close()


def submit_source_coverage_job(*, artifact_dir: Path, dataset_id: str, run_id: str,
                               resume_run_id: str | None = None, max_pages: int = 100,
                               budget_seconds: float = 60, id_after: str | None = None,
                               id_through: str | None = None) -> dict[str, Any]:
    """Supervise coverage using fixed product-owned artifact names."""
    from ..jobs.cli import submit_source_coverage_job as submit

    if (not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or (resume_run_id is not None and (not isinstance(resume_run_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", resume_run_id)))):
        raise ValueError("invalid coverage job ID")
    root = Path(artifact_dir).resolve(strict=True)
    journal = root / "source-coverage-jobs.sqlite"
    if journal.is_symlink():
        raise PermissionError("coverage journal must not be a symbolic link")
    resume = root / f"{resume_run_id}.coverage.json" if resume_run_id else None
    outcome = submit(dataset_id=dataset_id, journal_path=journal, run_id=run_id, artifact_dir=root,
                     output_name=f"{run_id}.coverage.json", page_size=100, max_pages=max_pages,
                     budget_seconds=budget_seconds, resume=resume, resume_run_id=resume_run_id,
                     id_after=id_after, id_through=id_through)
    if outcome["state"] == "succeeded":
        return inspect_source_coverage_job(artifact_dir=root, run_id=run_id)
    return {"run_id": run_id, "state": outcome["state"], "current_authorization": "not_rechecked",
            "training_eligibility": "not_evaluated"}


def submit_source_coverage_merge(*, artifact_dir: Path, dataset_id: str, run_id: str,
                                 boundaries: list[str], shard_run_ids: list[str],
                                 budget_seconds: float = 60) -> dict[str, Any]:
    """Supervise a receipt-bound merge using fixed product-owned artifact names."""
    from ..jobs.cli import submit_source_coverage_merge_job

    if (not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or not isinstance(shard_run_ids, list)
            or any(not isinstance(item, str) or not re.fullmatch(r"[0-9a-f]{32}", item) for item in shard_run_ids)):
        raise ValueError("invalid coverage merge job IDs")
    root = Path(artifact_dir).resolve(strict=True)
    journal = root / "source-coverage-jobs.sqlite"
    if journal.is_symlink():
        raise PermissionError("coverage journal must not be a symbolic link")
    outcome = submit_source_coverage_merge_job(dataset_id=dataset_id, boundaries=boundaries,
        shard_run_ids=shard_run_ids, journal_path=journal, run_id=run_id, artifact_dir=root,
        output_name=f"{run_id}.coverage.json", budget_seconds=budget_seconds)
    if outcome["state"] == "succeeded":
        return inspect_source_coverage_job(artifact_dir=root, run_id=run_id)
    return {"run_id": run_id, "state": outcome["state"], "current_authorization": "not_rechecked",
            "training_eligibility": "not_evaluated"}


def submit_source_coverage_plan(*, artifact_dir: Path, dataset_id: str, run_id: str,
                                target_records: int = 5000, max_pages: int = 256,
                                budget_seconds: float = 60) -> dict[str, Any]:
    from ..jobs.cli import submit_source_coverage_plan_job

    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid coverage plan job ID")
    root = Path(artifact_dir).resolve(strict=True)
    journal = root / "source-coverage-jobs.sqlite"
    if journal.is_symlink():
        raise PermissionError("coverage journal must not be a symbolic link")
    outcome = submit_source_coverage_plan_job(dataset_id=dataset_id, journal_path=journal, run_id=run_id,
        artifact_dir=root, output_name=f"{run_id}.coverage.json", target_records=target_records,
        max_pages=max_pages, budget_seconds=budget_seconds)
    if outcome["state"] == "succeeded":
        return inspect_source_coverage_job(artifact_dir=root, run_id=run_id)
    return {"run_id": run_id, "state": outcome["state"], "current_authorization": "not_rechecked",
            "training_eligibility": "not_evaluated"}


def read_source_coverage_plan(*, artifact_dir: Path, run_id: str) -> dict[str, Any]:
    """Return historical boundaries only after fresh scope and receipt checks."""
    from ..catalog.scoped_snapshot import reauthorize_audit_record_ids
    from ..jobs.supervisor import _read_regular_input

    status = inspect_source_coverage_job(artifact_dir=artifact_dir, run_id=run_id)
    if status.get("state") != "succeeded" or status.get("coverage_plan", {}).get("coverage_plan_status") != "complete":
        raise PermissionError("coverage plan requires a verified successful receipt")
    root = Path(artifact_dir).resolve(strict=True)
    path = root / f"{run_id}.coverage.json"
    raw = _read_regular_input(path, 8 * 1024 * 1024)
    result = json.loads(raw)
    dataset = result["dataset_id"]
    first = summarize_audit_source_coverage(dataset, limit=1)
    if (first["governance_generation"] != result["governance_generation"]
            or first["index_snapshot_sha256"] != result["index_snapshot_sha256"]):
        raise PermissionError("coverage plan is stale")
    boundaries = result["plan"]["boundaries"] if result["plan"] is not None else []
    repo = _workspace_root()
    reauthorize_audit_record_ids(repo, _governance_database_path(),
                                 dataset_id=dataset, record_ids=boundaries,
                                 expected_generation=result["governance_generation"])
    final = summarize_audit_source_coverage(dataset, limit=1)
    if (final["governance_generation"] != first["governance_generation"]
            or final["index_snapshot_sha256"] != first["index_snapshot_sha256"]
            or _read_regular_input(path, 8 * 1024 * 1024) != raw
            or inspect_source_coverage_job(artifact_dir=root, run_id=run_id) != status):
        raise PermissionError("coverage plan changed during authorization recheck")
    return {"run_id": run_id, "dataset_id": dataset, "boundaries": boundaries,
            "authorized_records_at_planning": result["authorized_records"], "current_authorization": "rechecked",
            "governance_generation": result["governance_generation"], "index_snapshot_sha256": result["index_snapshot_sha256"],
            "training_eligibility": "not_evaluated", "scope": "historical_plan_current_boundaries_reauthorized"}


def restore_source_coverage_prefix(*, artifact_dir: Path, plan_run_id: str, shard_run_ids: list[str]) -> dict[str, Any]:
    """Revalidate a completed shard prefix without claiming current per-record authorization."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import _read_regular_input

    if (not isinstance(plan_run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", plan_run_id)
            or not isinstance(shard_run_ids, list) or not 1 <= len(shard_run_ids) <= 64
            or any(not isinstance(item, str) or not re.fullmatch(r"[0-9a-f]{32}", item) for item in shard_run_ids)
            or len(set(shard_run_ids)) != len(shard_run_ids) or plan_run_id in shard_run_ids):
        raise ValueError("invalid coverage restore job IDs")
    root = Path(artifact_dir).resolve(strict=True)
    plan = read_source_coverage_plan(artifact_dir=root, run_id=plan_run_id)
    boundaries = plan["boundaries"]
    if not boundaries or len(shard_run_ids) > len(boundaries) + 1:
        raise ValueError("coverage restore prefix exceeds planned ranges")
    statuses = []
    raw_inputs = []
    scope = None
    total = 0
    journal = JobStore(root / "source-coverage-jobs.sqlite")
    try:
        for index, shard_id in enumerate(shard_run_ids):
            status = inspect_source_coverage_job(artifact_dir=root, run_id=shard_id)
            summary = status.get("coverage", {})
            if (status.get("state") != "succeeded" or summary.get("artifact_status") != "verified"
                    or summary.get("coverage_scope") != "shard" or summary.get("coverage_status") != "complete"):
                raise PermissionError("coverage restore requires complete verified shard receipts")
            path = root / f"{shard_id}.coverage.json"
            raw = _read_regular_input(path, 8 * 1024 * 1024)
            total += len(raw)
            row = journal.db.execute("SELECT result_json FROM jobs WHERE run_id=?", (shard_id,)).fetchone()
            artifacts = json.loads(row[0]).get("artifacts") if row else None
            if (total > 32 * 1024 * 1024 or not isinstance(artifacts, list) or len(artifacts) != 1
                    or not isinstance(artifacts[0], dict) or artifacts[0].get("path") != path.name
                    or artifacts[0].get("sha256") != hashlib.sha256(raw).hexdigest()):
                raise PermissionError("coverage restore shard receipt changed")
            report = json.loads(raw)
            lower = None if index == 0 else boundaries[index - 1]
            upper = None if index == len(boundaries) else boundaries[index]
            if (not isinstance(report, dict) or report.get("schema") != "newera-authorized-source-coverage-scan-v1"
                    or report.get("dataset_id") != plan["dataset_id"] or report.get("status") != "complete"
                    or report.get("end_seen") is not True or report.get("replay_verified") is not True
                    or report.get("id_after") != lower or report.get("id_through") != upper
                    or report.get("governance_generation") != plan["governance_generation"]
                    or report.get("index_snapshot_sha256") != plan["index_snapshot_sha256"]):
                raise PermissionError("coverage restore shard does not match the planned range and snapshot")
            current = report.get("authorization_scope_sha256")
            if (not isinstance(current, str) or not re.fullmatch(r"[0-9a-f]{64}", current)
                    or (scope is not None and scope != current)):
                raise PermissionError("coverage restore shard authorization scopes differ")
            scope = current
            statuses.append(status)
            raw_inputs.append(raw)
        if (read_source_coverage_plan(artifact_dir=root, run_id=plan_run_id) != plan
                or any(_read_regular_input(root / f"{shard_id}.coverage.json", 8 * 1024 * 1024) != raw
                       or inspect_source_coverage_job(artifact_dir=root, run_id=shard_id) != status
                       for shard_id, raw, status in zip(shard_run_ids, raw_inputs, statuses, strict=True))):
            raise PermissionError("coverage restore inputs changed during validation")
    finally:
        journal.close()
    return {"plan_run_id": plan_run_id, "dataset_id": plan["dataset_id"], "shard_run_ids": shard_run_ids,
            "completed_shards": len(shard_run_ids), "total_shards": len(boundaries) + 1,
            "plan_authorization": "rechecked", "shard_authorization": "historical_not_rechecked",
            "training_eligibility": "not_evaluated"}


def discover_source_coverage_candidates(*, artifact_dir: Path, plan_run_id: str,
                                        before: str | None = None, limit: int = 16) -> dict[str, Any]:
    """Find a bounded page of historical matching shard receipts; never select one automatically."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import _read_regular_input

    root = Path(artifact_dir).resolve(strict=True)
    plan = read_source_coverage_plan(artifact_dir=root, run_id=plan_run_id)
    boundaries = plan["boundaries"]
    if not boundaries:
        raise ValueError("coverage plan does not require shards")
    page = list_source_coverage_jobs(artifact_dir=root, before=before, limit=limit)
    edges = [None, *boundaries, None]
    ranges = {(lower, upper): index for index, (lower, upper) in enumerate(zip(edges, edges[1:]))}
    deadline = time.monotonic() + 20
    candidates = []
    checked = []
    input_bytes = 0
    processed = 0
    unverifiable = 0
    journal = JobStore(root / "source-coverage-jobs.sqlite")
    try:
        for job in page["jobs"]:
            if time.monotonic() >= deadline:
                break
            job_id = job["check_id"]
            if job["state"] != "succeeded" or job_id == plan_run_id:
                processed += 1
                continue
            try:
                status = inspect_source_coverage_job(artifact_dir=root, run_id=job_id)
                summary = status.get("coverage", {})
                if (summary.get("coverage_scope") != "shard" or summary.get("coverage_status") != "complete"
                        or summary.get("dataset_id") != plan["dataset_id"]
                        or summary.get("generation") != plan["governance_generation"]
                        or summary.get("index_snapshot_sha256") != plan["index_snapshot_sha256"]):
                    processed += 1
                    continue
                path = root / f"{job_id}.coverage.json"
                raw = _read_regular_input(path, 8 * 1024 * 1024)
                if input_bytes + len(raw) > 32 * 1024 * 1024:
                    break
                input_bytes += len(raw)
                row = journal.db.execute("SELECT result_json FROM jobs WHERE run_id=?", (job_id,)).fetchone()
                artifacts = json.loads(row[0]).get("artifacts") if row else None
                if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                        or artifacts[0].get("path") != path.name
                        or artifacts[0].get("sha256") != hashlib.sha256(raw).hexdigest()):
                    raise PermissionError("candidate receipt changed")
                report = json.loads(raw)
                if (not isinstance(report, dict) or report.get("schema") != "newera-authorized-source-coverage-scan-v1"
                        or report.get("status") != "complete" or report.get("end_seen") is not True
                        or report.get("replay_verified") is not True or report.get("dataset_id") != plan["dataset_id"]
                        or report.get("governance_generation") != plan["governance_generation"]
                        or report.get("index_snapshot_sha256") != plan["index_snapshot_sha256"]
                        or not isinstance(report.get("authorization_scope_sha256"), str)
                        or not re.fullmatch(r"[0-9a-f]{64}", report["authorization_scope_sha256"])):
                    raise PermissionError("candidate result is invalid")
                pair = (report.get("id_after"), report.get("id_through"))
                if pair in ranges:
                    candidates.append({"shard_index": ranges[pair], "run_id": job_id})
                    checked.append((job_id, raw, status))
            except (OSError, ValueError, TypeError, KeyError, PermissionError):
                unverifiable += 1
            processed += 1
        if not processed and page["jobs"]:
            raise TimeoutError("coverage candidate discovery exceeded its budget")
        if (read_source_coverage_plan(artifact_dir=root, run_id=plan_run_id) != plan
                or any(_read_regular_input(root / f"{job_id}.coverage.json", 8 * 1024 * 1024) != raw
                       or inspect_source_coverage_job(artifact_dir=root, run_id=job_id) != status
                       for job_id, raw, status in checked)):
            raise PermissionError("coverage candidate inputs changed during validation")
    finally:
        journal.close()
    next_cursor = page["jobs"][processed - 1]["check_id"] if processed < len(page["jobs"]) else page["next_cursor"]
    return {"plan_run_id": plan_run_id, "dataset_id": plan["dataset_id"], "total_shards": len(boundaries) + 1,
            "candidates": candidates, "next_cursor": next_cursor, "examined_jobs": processed,
            "unverifiable_jobs": unverifiable, "plan_authorization": "rechecked",
            "shard_authorization": "historical_not_rechecked", "training_eligibility": "not_evaluated"}


def list_source_coverage_jobs(*, artifact_dir: Path, before: str | None = None, limit: int = 16) -> dict[str, Any]:
    """List bounded historical coverage job identities without reading results."""
    return _list_private_control_jobs(artifact_dir=artifact_dir, before=before, limit=limit,
                                      journal_name="source-coverage-jobs.sqlite")


def submit_index_preflight(*, artifact_dir: Path, run_id: str, check_id: str,
                           budget_seconds: float = 60) -> dict[str, Any]:
    """Supervise a read-only, bounded preflight with a recoverable receipt."""
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job

    if (not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or not isinstance(check_id, str) or not re.fullmatch(r"[0-9a-f]{32}", check_id)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 60):
        raise ValueError("invalid index preflight request")
    root = Path(artifact_dir).resolve(strict=True)
    journal_path = root / "index-preflight-jobs.sqlite"
    if journal_path.is_symlink():
        raise PermissionError("index preflight journal must not be a symbolic link")
    output = f"{check_id}.index-preflight.json"
    module = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
    argv = [sys.executable, "-m", module, "--output", str(root / output), "--index-preflight-run", run_id,
            "--index-preflight-id", check_id]
    journal = JobStore(journal_path)
    try:
        outcome = run_job(journal, check_id, argv=argv, cwd=root, artifact_root=root, output_paths=[output],
                          device="none", workload_kind="control",
                          budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 65536})
    finally:
        journal.close()
    if outcome["state"] == "succeeded":
        return inspect_index_preflight(artifact_dir=root, check_id=check_id)
    return {"check_id": check_id, "run_id": run_id, "state": outcome["state"]}


def backup_audit_catalog(database: Path, destination: Path, *, budget_seconds: float = 300,
                         max_bytes: int = 8 * 1024**3) -> dict[str, Any]:
    """Copy a train-only, non-revoked catalog to a new private backup bundle."""
    from ..catalog.snapshot_worker import backup_train_catalog

    return backup_train_catalog(Path(database), Path(destination), budget_seconds=budget_seconds, max_bytes=max_bytes)


def restore_audit_catalog_quarantine(bundle: Path, destination: Path, *, expected_manifest_sha256: str,
                                     budget_seconds: float = 300, max_bytes: int = 8 * 1024**3) -> dict[str, Any]:
    """Restore a verified catalog copy to an inactive quarantine directory."""
    from ..catalog.snapshot_worker import restore_train_catalog_to_quarantine

    return restore_train_catalog_to_quarantine(Path(bundle), Path(destination),
        expected_manifest_sha256=expected_manifest_sha256, budget_seconds=budget_seconds, max_bytes=max_bytes)


def inspect_audit_catalog_quarantine(database: Path, quarantine: Path, *, expected_manifest_sha256: str,
                                     budget_seconds: float = 30) -> dict[str, Any]:
    """Compare live and quarantined record/index metadata without activating the copy."""
    from ..catalog.snapshot_worker import inspect_quarantined_catalog

    return inspect_quarantined_catalog(Path(database), Path(quarantine),
        expected_manifest_sha256=expected_manifest_sha256, budget_seconds=budget_seconds)


def verify_quarantined_records_for_audit(database: Path, quarantine: Path, record_ids: list[str], *,
                                         expected_manifest_sha256: str, budget_seconds: float = 60) -> dict[str, Any]:
    """Recheck current local audit authorization for selected restored record metadata."""
    from ..catalog.scoped_snapshot import verify_quarantined_audit_scope

    repo = _workspace_root()
    return verify_quarantined_audit_scope(repo, Path(database), Path(quarantine), record_ids,
        expected_manifest_sha256=expected_manifest_sha256, budget_seconds=budget_seconds)


def verify_quarantined_audit_content(database: Path, quarantine: Path, record_ids: list[str], *,
                                     expected_manifest_sha256: str, budget_seconds: float = 60) -> dict[str, Any]:
    """Check selected restored source and index bytes under a current local audit fence."""
    from ..catalog.scoped_snapshot import verify_quarantined_audit_content as verify

    repo = _workspace_root()
    return verify(repo, Path(database), Path(quarantine), record_ids,
                  expected_manifest_sha256=expected_manifest_sha256, budget_seconds=budget_seconds)


def _submit_catalog_operation(*, journal_path: Path, run_id: str, artifact_dir: Path, destination_name: str,
                              source_path: Path, restore_anchor: str | None, budget_seconds: float,
                              max_bytes: int, reconcile_database: Path | None = None) -> dict[str, Any]:
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job

    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or not isinstance(destination_name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", destination_name)
            or destination_name in {".", ".."} or isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float)) or not math.isfinite(budget_seconds)
            or not 0 < budget_seconds <= 3600 or isinstance(max_bytes, bool) or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= 64 * 1024**3
            or (restore_anchor is not None and (not isinstance(restore_anchor, str)
                or not re.fullmatch(r"[0-9a-f]{64}", restore_anchor)))):
        raise ValueError("invalid catalog operation name, anchor or budget")
    root = Path(artifact_dir).resolve(strict=True)
    source = Path(source_path).resolve(strict=True)
    if not root.is_dir() or (restore_anchor is None and not source.is_file()) or (
            restore_anchor is not None and not source.is_dir()):
        raise ValueError("catalog source and artifact directory must exist")
    reconcile_source = None
    if reconcile_database is not None:
        reconcile_source = Path(reconcile_database).resolve(strict=True)
        if restore_anchor is None or not reconcile_source.is_file():
            raise ValueError("revocation reconciliation requires a catalog restore and a readable database")
    filename = "manifest.json" if restore_anchor is None else "quarantine.json"
    relative = str(Path(destination_name) / filename)
    module = "newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker"
    argv = [sys.executable, "-m", module, "--output", str(root / relative),
            "--catalog-backup" if restore_anchor is None else "--catalog-restore", str(source),
            "--catalog-budget-seconds", str(budget_seconds), "--catalog-max-bytes", str(max_bytes)]
    if restore_anchor is None:
        source_stat = source.stat()
        argv.extend(("--catalog-source-identity", f"{source_stat.st_dev}:{source_stat.st_ino}"))
    else:
        argv.extend(("--manifest-anchor", restore_anchor))
        if reconcile_source is not None:
            source_stat = reconcile_source.stat()
            argv.extend(("--catalog-reconcile-database", str(reconcile_source),
                         "--catalog-reconcile-identity", f"{source_stat.st_dev}:{source_stat.st_ino}"))
    journal = JobStore(Path(journal_path))
    try:
        result = run_job(journal, run_id, argv=argv, cwd=root, artifact_root=root, output_paths=[relative],
                         device="none", workload_kind="control",
                         budget={"wall_seconds": budget_seconds, "max_artifact_bytes": 1024 * 1024})
        result["output_relative_path"] = relative
        if result["state"] == "succeeded":
            row = journal.db.execute("SELECT result_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            receipt = json.loads(row[0]) if row and row[0] else {}
            artifacts = receipt.get("artifacts", [])
            if len(artifacts) != 1 or artifacts[0].get("path") != relative:
                raise RuntimeError("catalog job has no matching artifact receipt")
            result["output_sha256"] = artifacts[0]["sha256"]
        return result
    finally:
        journal.close()


def submit_catalog_backup(*, journal_path: Path, run_id: str, artifact_dir: Path, destination_name: str,
                          database: Path, budget_seconds: float = 300, max_bytes: int = 8 * 1024**3) -> dict[str, Any]:
    """Supervise a bounded catalog backup; preserve the returned manifest hash separately."""
    return _submit_catalog_operation(journal_path=journal_path, run_id=run_id, artifact_dir=artifact_dir,
        destination_name=destination_name, source_path=database, restore_anchor=None,
        budget_seconds=budget_seconds, max_bytes=max_bytes)


def submit_catalog_restore(*, journal_path: Path, run_id: str, artifact_dir: Path, destination_name: str,
                           bundle: Path, expected_manifest_sha256: str, budget_seconds: float = 300,
                           max_bytes: int = 8 * 1024**3,
                           reconcile_database: Path | None = None) -> dict[str, Any]:
    """Supervise a bounded restore, optionally replaying its current revocation watermark."""
    if not isinstance(expected_manifest_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
        raise ValueError("a lowercase SHA-256 manifest anchor is required")
    return _submit_catalog_operation(journal_path=journal_path, run_id=run_id, artifact_dir=artifact_dir,
        destination_name=destination_name, source_path=bundle, restore_anchor=expected_manifest_sha256,
        budget_seconds=budget_seconds, max_bytes=max_bytes, reconcile_database=reconcile_database)


def submit_scoped_query(*, journal_path: Path, run_id: str, artifact_dir: Path, output_name: str,
                        snapshot_path: Path, request_path: Path, expected_gpu_name: str,
                        budget_seconds: float = 90, input_digests: str | None = None,
                        adopt_queued: bool = False) -> dict[str, Any]:
    """Run a local audit query under the product supervisor and recheck its receipt.

    This synchronous entry point returns status and a publication ID, never source
    content. Read the result through ``read_scoped_query`` to recheck authorization.
    It is a single-host API, not a network or multi-tenant security boundary.
    """
    from ..jobs.store import JobStore
    from ..jobs.supervisor import run_job
    from ..index.dense_check import reconcile_scoped_query_result

    if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id)
            or not isinstance(output_name, str) or Path(output_name).name != output_name
            or output_name in {"", ".", ".."} or not isinstance(expected_gpu_name, str) or not expected_gpu_name
            or (input_digests is not None and (not isinstance(input_digests, str)
                or not re.fullmatch(r"[0-9a-f]{64}:[0-9a-f]{64}", input_digests)))
            or not isinstance(adopt_queued, bool) or (adopt_queued and input_digests is None)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 600):
        raise ValueError("query requires valid run ID, output name, GPU identity and finite budget")
    root = Path(artifact_dir).resolve(strict=True)
    snapshot = Path(snapshot_path).absolute() if input_digests is not None else Path(snapshot_path).resolve(strict=True)
    request = Path(request_path).absolute() if input_digests is not None else Path(request_path).resolve(strict=True)
    if not root.is_dir() or not snapshot.is_file() or not request.is_file():
        raise ValueError("query artifact directory, snapshot and request must exist")
    repo = _workspace_root()
    module = "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"
    argv = [sys.executable, "-m", module, "--generation-output", str(root / output_name),
            "--scoped-snapshot", str(snapshot), "--query-scoped", str(request)]
    if input_digests is not None:
        argv.extend(("--input-sha256", input_digests))
    journal = JobStore(Path(journal_path))
    try:
        result = run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root, output_paths=[output_name],
                         device="cuda:0", workload_kind="neural", expected_gpu_name=expected_gpu_name,
                         adopt_queued=adopt_queued,
                         budget={"wall_seconds": budget_seconds, "max_vram_bytes": 2 * 1024**3,
                                 "max_artifact_bytes": 8 * 1024**2})
        summary = {key: result.get(key) for key in ("state", "pid", "exit_code", "gpu_fault")}
        if result["state"] == "succeeded":
            try:
                receipt = reconcile_scoped_query_result(root / output_name)
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                receipt = {"state": "uncertain"}
            summary["publication_state"] = receipt["state"]
            summary["publication_id"] = receipt.get("publication_id")
        return summary
    finally:
        journal.close()


def read_scoped_query(output_path: Path, *, publication_id: str) -> bytes:
    """Return exact published bytes after a fresh authorization and digest check."""
    from ..index.dense_check import consume_scoped_query_result

    return consume_scoped_query_result(Path(output_path), publication_id=publication_id)


def resolve_scoped_query_output(publication_id: str, *, artifact_root: Path) -> Path:
    """Resolve a published result only through its journal-bound publication ID."""
    from ..index.dense_check import resolve_scoped_query_output_path

    return resolve_scoped_query_output_path(publication_id, artifact_root=Path(artifact_root))


def read_scoped_query_by_publication(publication_id: str, *, artifact_root: Path) -> bytes:
    """Resolve and consume a result using the journal row as the path authority."""
    output = resolve_scoped_query_output(publication_id, artifact_root=artifact_root)
    return read_scoped_query(output, publication_id=publication_id)


def read_scoped_fts_job(*, journal_path: Path, run_id: str, root: Path | None = None,
                        database: Path | None = None) -> bytes:
    """Read a completed FTS job only after checking its binding and current audit scope.

    The local journal is a trusted same-user record, not a signed receipt. This
    check cannot make a later client read atomic with external revocation.
    """
    from ..catalog.scoped_snapshot import build_scoped_snapshot, validate_scoped_request
    from ..index.symbol_eval import _scope
    from ..jobs.supervisor import _read_regular_input

    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id) is None:
        raise ValueError("invalid FTS job ID")
    repo = _workspace_root(Path(root) if root is not None else None)
    db = _governance_database_path(Path(database) if database is not None else None).resolve(strict=True)
    journal = Path(journal_path)
    if journal.is_symlink() or not journal.is_file():
        raise PermissionError("FTS journal must be a regular local file")
    connection = sqlite3.connect(journal.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        version = connection.execute("PRAGMA data_version").fetchone()[0]
        row = connection.execute("SELECT j.state,j.exit_code,j.device,j.artifact_root,j.result_json,p.payload_json,"
                                 "j.command_sha256 "
                                 "FROM jobs j JOIN job_preflights p ON p.run_id=j.run_id WHERE j.run_id=?",
                                 (run_id,)).fetchone()
        if row is None or row[:3] != ("succeeded", 0, "none"):
            raise PermissionError("FTS job has no successful control receipt")
        receipt, preflight = json.loads(row[4]), json.loads(row[5])
        if (not isinstance(receipt, dict) or receipt.get("run_id") != run_id
                or receipt.get("command_sha256") != row[6] or type(receipt.get("exit_code")) is not int
                or receipt["exit_code"] != 0):
            raise PermissionError("FTS receipt does not bind this successful job")
        binding = preflight.get("fts_binding")
        fields = {"request_path", "request_sha256", "snapshot_path", "snapshot_sha256", "output_path"}
        if (preflight.get("entry_point") != "scoped_fts_query" or preflight.get("workload_kind") != "control"
                or not isinstance(binding, dict) or set(binding) not in (fields, fields | {"retry_of"})
                or ("retry_of" in binding and (not isinstance(binding["retry_of"], str)
                    or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", binding["retry_of"]) is None))):
            raise PermissionError("FTS job has no input binding")
        request_path, snapshot_path, output_path = (Path(binding[key]) for key in
                                                     ("request_path", "snapshot_path", "output_path"))
        artifact_root = Path(row[3]).resolve(strict=True)
        artifacts = receipt.get("artifacts")
        if (not output_path.is_absolute() or output_path.parent.resolve(strict=True) != artifact_root
                or not isinstance(artifacts, list) or len(artifacts) != 1
                or artifacts[0].get("path") != output_path.name):
            raise PermissionError("FTS result is outside its recorded artifact root")
        request_raw = _read_regular_input(request_path, 1024 * 1024)
        snapshot_raw = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
        output_raw = _read_regular_input(output_path, 8 * 1024 * 1024)
        if (hashlib.sha256(request_raw).hexdigest() != binding["request_sha256"]
                or hashlib.sha256(snapshot_raw).hexdigest() != binding["snapshot_sha256"]
                or hashlib.sha256(output_raw).hexdigest() != artifacts[0].get("sha256")):
            raise PermissionError("FTS input or output differs from its receipt")
        request, snapshot, result = (json.loads(raw) for raw in (request_raw, snapshot_raw, output_raw))
        if (not isinstance(request, dict) or request.get("retrieval") != "fts"
                or not isinstance(snapshot, dict) or not isinstance(result, dict)
                or result.get("retrieval") != "fts" or result.get("snapshot_id") != snapshot.get("snapshot_id")
                or not isinstance(result.get("hits"), list)):
            raise PermissionError("FTS result binding is invalid")
        validate_scoped_request(snapshot, request, model_path=repo / snapshot.get("model_path", ""),
                                root=repo, max_records=100)
        scope = snapshot["scope"]
        with GovernanceStore(db, read_only=True) as store:
            store_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
            decisions, ids = _scope(repo, db, snapshot, store)
            allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
            _verify_live_evidence(store, [{"evidence_hits": result["hits"]}], decisions,
                                  Purpose.AUDIT_CONTENT_REVIEW)
            if any(hit.get("record_stable_id") not in request["record_ids"] for hit in result["hits"]):
                raise PermissionError("FTS result exceeds its requested scope")
            if (store.generation() != snapshot["governance_database"]["generation"]
                    or store.connection.execute("PRAGMA data_version").fetchone()[0] != store_version
                    or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed):
                raise PermissionError("FTS authorization changed while reading")
            current = build_scoped_snapshot(repo, db, dataset_ids=scope["dataset_ids"], record_ids=ids)
            if current["snapshot_id"] != snapshot["snapshot_id"]:
                raise PermissionError("FTS snapshot changed while reading")
            if (connection.execute("PRAGMA data_version").fetchone()[0] != version
                    or _read_regular_input(request_path, 1024 * 1024) != request_raw
                    or _read_regular_input(snapshot_path, 4 * 1024 * 1024) != snapshot_raw
                    or _read_regular_input(output_path, 8 * 1024 * 1024) != output_raw):
                raise PermissionError("FTS job or files changed while reading")
            if (store.connection.execute("PRAGMA data_version").fetchone()[0] != store_version
                    or store.generation() != snapshot["governance_database"]["generation"]
                    or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed):
                raise PermissionError("FTS authorization changed while reading")
            return output_raw
    finally:
        connection.close()


def inspect_scoped_fts_job(*, journal_path: Path, run_id: str, root: Path | None = None,
                           database: Path | None = None) -> dict[str, Any]:
    """Observe an FTS job without treating an unreceipted file as a result."""
    from ..jobs.store import JobStore

    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id) is None:
        raise ValueError("invalid FTS job ID")
    path = Path(journal_path)
    if path.is_symlink() or not path.is_file():
        raise PermissionError("FTS journal must be a regular local file")
    journal = JobStore(path)
    try:
        row = journal.db.execute("SELECT artifact_root FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise QueryJobNotFound(run_id)
        has_preflight = journal.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                          "AND name='job_preflights'").fetchone()
        preflight = (journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,)).fetchone()
                     if has_preflight else None)
        if preflight is None:
            observation = journal.recover(run_id)
            return {"run_id": run_id, "state": observation["state"], "observation": observation["observation"],
                    "job_type": "unverified", "candidate": "binding_not_recorded", "automatic_retry": False}
        metadata = json.loads(preflight[0])
        binding = metadata.get("fts_binding")
        if (metadata.get("workload_kind") != "control" or metadata.get("entry_point") != "scoped_fts_query"
                or not isinstance(binding, dict) or not isinstance(binding.get("output_path"), str)):
            raise PermissionError("job is not a bound FTS query")
        observation = journal.recover(run_id)
        state = observation["state"]
        result: dict[str, Any] = {"run_id": run_id, "state": state, "observation": observation["observation"],
                                  "automatic_retry": False, "candidate": "not_inspected"}
        if isinstance(binding.get("retry_of"), str):
            result["retry_of"] = binding["retry_of"]
        if state == "succeeded":
            try:
                read_scoped_fts_job(journal_path=path, run_id=run_id, root=root, database=database)
            except (PermissionError, FileNotFoundError):
                result["candidate"] = "authorization_or_receipt_unavailable"
            else:
                result["candidate"] = "authorized_receipted_result"
        elif state == "unknown":
            if not journal._worker_termination_confirmed(run_id):
                result["candidate"] = "worker_termination_unconfirmed"
            else:
                output = Path(binding["output_path"])
                try:
                    artifact_root = Path(row[0]).resolve(strict=True)
                    if not output.is_absolute() or output.parent.resolve(strict=True) != artifact_root:
                        raise PermissionError("FTS output escapes its recorded root")
                    info = output.lstat()
                except FileNotFoundError:
                    result["candidate"] = "no_output_observed"
                else:
                    result["candidate"] = ("unreceipted_untrusted_output" if stat.S_ISREG(info.st_mode)
                                           else "invalid_output_type")
        return result
    finally:
        journal.close()


def _bounded_file_sha256(path: Path, *, limit: int, private: bool = False) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or (private and (before.st_uid != os.getuid() or before.st_mode & 0o077))):
            raise PermissionError("intent input is not an eligible regular file")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    if (len(raw) > limit or len(raw) != before.st_size or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
        raise PermissionError("intent input changed or exceeds its limit")
    return hashlib.sha256(raw).hexdigest()


def list_index_publication_jobs(*, artifact_dir: Path, before: str | None = None, limit: int = 16) -> dict[str, Any]:
    """List local immutable intents, including those without a registered job, without reading source content."""
    root = Path(artifact_dir).resolve(strict=True)
    if (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 32
            or (before is not None and (not isinstance(before, str) or not re.fullmatch(r"[0-9a-f]{32}", before)))):
        raise ValueError("invalid index publication job page")
    path = root / "index-publication-jobs.sqlite"
    if path.is_symlink():
        raise PermissionError("publication journal must not be a symbolic link")
    if not path.exists():
        if before is not None:
            raise ValueError("publication cursor no longer exists")
        return {"jobs": [], "next_cursor": None, "authorization": "not_rechecked"}
    if not path.is_file():
        raise PermissionError("publication journal must be a regular file")
    deadline = time.monotonic() + 5.0
    connection = sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=1, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        connection.execute("BEGIN")
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='index_publication_intents'").fetchone():
            if before is not None:
                raise ValueError("publication cursor no longer exists")
            return {"jobs": [], "next_cursor": None, "authorization": "not_rechecked"}
        anchor = None
        if before is not None:
            anchor = connection.execute("SELECT created_at,run_id FROM index_publication_intents WHERE run_id=? AND artifact_root=?",
                                        (before, str(root))).fetchone()
            if anchor is None:
                raise ValueError("publication cursor no longer exists")
        has_closures = bool(connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                               "AND name='index_publication_unstarted_closures'").fetchone())
        closure_sql = ("EXISTS(SELECT 1 FROM index_publication_unstarted_closures c WHERE c.run_id=i.run_id)"
                       if has_closures else "0")
        rows = connection.execute(
            "SELECT i.run_id,i.created_at,j.state,j.artifact_root AS job_root," + closure_sql + " AS closed "
            "FROM index_publication_intents i "
            "LEFT JOIN jobs j ON j.run_id=i.run_id WHERE i.artifact_root=? "
            "AND length(i.run_id)=32 AND i.run_id NOT GLOB '*[^0-9a-f]*' "
            "AND (? IS NULL OR (i.created_at,i.run_id)<(?,?)) ORDER BY i.created_at DESC,i.run_id DESC LIMIT ?",
            (str(root), None if anchor is None else anchor[0], None if anchor is None else anchor[0],
             None if anchor is None else anchor[1], limit + 1)).fetchall()
        jobs = []
        for row in rows[:limit]:
            if (not isinstance(row["created_at"], (int, float)) or not math.isfinite(row["created_at"])
                    or (row["job_root"] is not None and row["job_root"] != str(root))):
                raise PermissionError("publication job history is inconsistent")
            jobs.append({"run_id": row["run_id"], "state": row["state"] or (
                            "unstarted_closed" if row["closed"] else "registration_not_observed"),
                         "created_at": row["created_at"]})
        if time.monotonic() >= deadline:
            raise TimeoutError("publication job discovery exceeded its budget")
        return {"jobs": jobs, "next_cursor": rows[limit - 1]["run_id"] if len(rows) > limit else None,
                "authorization": "not_rechecked"}
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("publication job discovery exceeded its budget") from exc
        raise
    finally:
        connection.close()


def inspect_index_publication_job(*, journal_path: Path, artifact_dir: Path, run_id: str) -> dict[str, Any]:
    """Observe a bound publication job without restarting it or guessing that a worker exited."""
    from ..index.dense_check import inspect_scoped_index_publications
    from ..jobs.store import JobStore, read_index_publication_intent
    from ..jobs.supervisor import _read_regular_input

    root = Path(artifact_dir).resolve(strict=True)
    path = Path(journal_path)
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", run_id):
        raise ValueError("invalid index publication job ID")
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("publication journal does not exist")
    # Do not initialize or migrate historical journals merely to report an unbound job.
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=1)) as probe:
        has_intents = probe.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='index_publication_intents'").fetchone()
        intent_root = (probe.execute("SELECT artifact_root FROM index_publication_intents WHERE run_id=?", (run_id,)).fetchone()
                       if has_intents else None)
        if intent_root is None:
            job = probe.execute("SELECT artifact_root FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            if job is None or job[0] != str(root):
                raise FileNotFoundError("publication job does not exist")
            return {"run_id": run_id, "intent": "unbound_job", "receipt_observation": "not_checked",
                    "worker_termination": "not_checked", "retry_allowed": False}
    journal = JobStore(path)
    try:
        intent = journal.db.execute("SELECT * FROM index_publication_intents WHERE run_id=?", (run_id,)).fetchone()
        job = journal.db.execute("SELECT * FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if intent is None:
            if job is None or job["artifact_root"] != str(root):
                raise FileNotFoundError("publication job does not exist")
            return {"run_id": run_id, "intent": "unbound_job", "receipt_observation": "not_checked",
                    "worker_termination": "not_checked", "retry_allowed": False}
        if intent["artifact_root"] != str(root):
            raise FileNotFoundError("publication job does not exist")
        result: dict[str, Any] = {"run_id": run_id, "intent": "recorded", "snapshot_sha256": intent["snapshot_sha256"],
                                  "receipt_observation": "not_checked", "worker_termination": "not_confirmed",
                                  "retry_allowed": False}
        try:
            digest = _bounded_file_sha256(Path(intent["snapshot_path"]), limit=4 * 1024 * 1024)
        except (OSError, ValueError, PermissionError):
            digest = None
        result["snapshot_input"] = "matches" if digest == intent["snapshot_sha256"] else "unavailable_or_changed"
        if job is None:
            has_closures = journal.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                               "AND name='index_publication_unstarted_closures'").fetchone()
            closed = (journal.db.execute("SELECT 1 FROM index_publication_unstarted_closures WHERE run_id=?", (run_id,)).fetchone()
                      if has_closures else None)
            result["job_state"] = "unstarted_closed" if closed else "registration_not_observed"
            return result
        if (job["artifact_root"] != str(root) or job["device"] != "cuda:0"
                or json.loads(job["budget_json"]) != json.loads(intent["budget_json"])):
            raise PermissionError("publication job differs from recorded intent")
        observed = journal.recover(run_id)
        result["job_state"] = observed["state"]
        result["job_observation"] = observed.get("observation")
        if "worker_observation" in observed:
            result["worker_observation"] = observed["worker_observation"]
        if journal._worker_termination_confirmed(run_id):
            result["worker_termination"] = "confirmed"
        preflight_table = journal.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_preflights'").fetchone()
        preflight = journal.db.execute("SELECT payload_json FROM job_preflights WHERE run_id=?", (run_id,)).fetchone() if preflight_table else None
        binding = json.loads(preflight[0]) if preflight else None
        bound = (isinstance(binding, dict) and binding.get("operation") in {"index_publish_bound_v1", "index_publish_bound_v2"}
                 and binding.get("workload_kind") == "neural" and binding.get("publish_snapshot_sha256") == intent["snapshot_sha256"]
                 and binding.get("publish_snapshot_path") == intent["snapshot_path"]
                 and binding.get("publish_output_path") == str(root / intent["output_name"])
                 and binding.get("publish_expected_gpu_name") == intent["expected_gpu_name"]
                 and binding.get("publish_cwd") == intent["cwd"])
        if bound and binding.get("operation") == "index_publish_bound_v2":
            _, intent_digest = read_index_publication_intent(path, run_id)
            bound = (binding.get("publish_intent_sha256") == intent_digest and binding.get("publish_job_id") == run_id
                     and binding.get("publish_journal") == str(path.resolve(strict=True))
                     and binding.get("startup_barrier") == "worker_registered_v1")
        result["launch_binding"] = "recorded" if bound else "not_verified"
        if bound and result["snapshot_input"] == "matches":
            if binding.get("operation") == "index_publish_bound_v2":
                expected = {"run_id": run_id, "intent_sha256": intent_digest, "snapshot_sha256": intent["snapshot_sha256"]}
                observation = inspect_scoped_index_publications(Path(intent["snapshot_path"]), expected_job_binding=expected)
                result["receipt_observation"] = ("job_binding_matched" if any(
                    item.get("job_binding") == "matched" for item in observation["publications"]) else "no_job_binding_observed")
            else:
                observation = inspect_scoped_index_publications(Path(intent["snapshot_path"]))
                result["receipt_observation"] = "scope_checked_not_attributed_to_job"
            result["scope_publication_observation"] = observation
        if (bound and binding.get("operation") == "index_publish_bound_v2" and result["snapshot_input"] == "matches"
                and result["job_state"] == "failed" and job["state"] == "failed" and job["exit_code"] == 1
                and journal.pending_gpu_fault(run_id) is None
                and job["result_json"]):
            try:
                failure_receipt = json.loads(job["result_json"])
                if isinstance(failure_receipt, dict) and failure_receipt.get("kind") == "index_busy_output_v1":
                    artifacts = failure_receipt.get("artifacts")
                    if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                            or artifacts[0].get("path") != intent["output_name"]):
                        raise ValueError("failure receipt path differs from the intent")
                    journal._verify_receipt(job, failure_receipt, expected_exit=1)
                    raw = _read_regular_input(root / intent["output_name"], 8 * 1024 * 1024)
                    if hashlib.sha256(raw).hexdigest() != artifacts[0].get("sha256"):
                        raise ValueError("failure output changed")
                    payload = json.loads(raw)
                    if (not isinstance(payload, dict) or payload.get("schema") != "newera-scoped-index-publication-v1"
                            or payload.get("status") != "busy_not_started" or payload.get("committed") is not False
                            or payload.get("training_eligibility") != "not_evaluated"
                            or payload.get("job_binding") != {"run_id": run_id, "intent_sha256": intent_digest,
                                                              "snapshot_sha256": intent["snapshot_sha256"]}):
                        raise ValueError("failure output does not match the bound publication")
                    if (_bounded_file_sha256(Path(intent["snapshot_path"]), limit=4 * 1024 * 1024)
                            != intent["snapshot_sha256"] or journal.pending_gpu_fault(run_id) is not None):
                        raise ValueError("publication inputs or GPU fault state changed")
                    result["failure_observation"] = {"status": "busy_not_started", "evidence": "receipted_worker_report",
                        "database_effect": "worker_report_only", "lock_currently_held": "not_checked"}
            except (OSError, ValueError, TypeError, KeyError, IndexError, TimeoutError) as error:
                raise PermissionError("failed publication output cannot be verified") from error
        return result
    finally:
        journal.close()


def _published_index_scope_from_observation(root: Path, run_id: str, status: dict[str, Any]) -> tuple[dict[str, Any], Path, bytes]:
    """Validate a fresh publication observation and its immutable staged source."""
    from ..jobs.store import read_index_publication_intent
    from ..jobs.supervisor import _read_regular_input

    journal = root / "index-publication-jobs.sqlite"
    if status.get("receipt_observation") != "job_binding_matched":
        raise PermissionError("publication is not bound to this job")
    observation = status.get("scope_publication_observation", {})
    matches = [item for item in observation.get("publications", [])
               if item.get("job_binding") == "matched" and item.get("active_status") == "all_match"]
    if len(matches) != 1 or not isinstance(observation.get("source_snapshot_id"), str):
        raise PermissionError("publication is no longer fully active")
    publication_id = matches[0]["publication_id"]
    intent, _ = read_index_publication_intent(journal, run_id)
    path = Path(intent["snapshot_path"])
    if intent["artifact_root"] != str(root) or path.parent != root or not re.fullmatch(r"[0-9a-f]{32}\.snapshot\.json", path.name):
        raise PermissionError("publication snapshot is not a staged local artifact")
    raw = _read_regular_input(path, 4 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != intent["snapshot_sha256"]:
        raise PermissionError("publication source snapshot changed")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("scope"), dict):
        raise PermissionError("publication source snapshot is invalid")
    scope = snapshot["scope"]
    datasets, records = scope.get("dataset_ids"), scope.get("record_ids")
    if (snapshot.get("snapshot_id") != status["scope_publication_observation"]["source_snapshot_id"]
            or scope.get("purpose") != "audit_content_review" or scope.get("split") != "train"
            or not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], str)
            or not 1 <= len(datasets[0]) <= 512
            or not isinstance(records, list) or not 1 <= len(records) <= 16
            or any(not isinstance(record, str) or not re.fullmatch(r"urn:newera:record:[0-9a-f]{64}", record) for record in records)
            or len(set(records)) != len(records)):
        raise PermissionError("publication scope is invalid")
    result = {"schema": "newera-published-index-scope-v1", "run_id": run_id, "publication_id": publication_id,
              "dataset_id": datasets[0], "record_ids": records, "status": "active_at_check",
              "training_eligibility": "not_evaluated"}
    return result, path, raw


def published_index_scope(*, artifact_dir: Path, run_id: str) -> dict[str, Any]:
    """Recover a currently authorized scope for a committed, still-active publication."""
    from ..jobs.supervisor import _read_regular_input

    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid index publication ID")
    root = Path(artifact_dir).resolve(strict=True)
    journal = root / "index-publication-jobs.sqlite"
    initial = inspect_index_publication_job(journal_path=journal, artifact_dir=root, run_id=run_id)
    scope, path, raw = _published_index_scope_from_observation(root, run_id, initial)
    final = inspect_index_publication_job(journal_path=journal, artifact_dir=root, run_id=run_id)
    final_scope, final_path, final_raw = _published_index_scope_from_observation(root, run_id, final)
    if final_scope != scope or final_path != path or final_raw != raw or _read_regular_input(path, 4 * 1024 * 1024) != raw:
        raise PermissionError("publication changed while resolving its scope")
    return scope


def submit_index_publication(*, artifact_dir: Path, snapshot_run_id: str, preflight_id: str,
                             run_id: str, expected_gpu_name: str, budget_seconds: float = 180) -> dict[str, Any]:
    """Publish an explicitly preflighted staged scope under a digest-bound GPU supervisor."""
    from ..index.dense_check import _require_build_preflight
    from ..jobs.store import JobStore, read_index_publication_intent
    from ..jobs.supervisor import _read_regular_input, run_job

    if (any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value)
            for value in (snapshot_run_id, preflight_id, run_id))
            or not isinstance(expected_gpu_name, str) or not expected_gpu_name
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 600):
        raise ValueError("invalid index publication request")
    root = Path(artifact_dir).resolve(strict=True)
    repo = _workspace_root()
    snapshot_path = root / f"{snapshot_run_id}.snapshot.json"
    staged = inspect_staged_snapshot_job(journal_path=root / "snapshot-jobs.sqlite", run_id=snapshot_run_id,
                                         artifact_dir=root)
    if staged.get("state") != "succeeded" or staged.get("snapshot_status") != "staged_unverified":
        raise PermissionError("publication requires a receipted staged snapshot")
    preflight = inspect_index_preflight(artifact_dir=root, check_id=preflight_id)
    if preflight.get("state") != "succeeded" or preflight.get("run_id") != snapshot_run_id:
        raise PermissionError("publication requires the matching successful preflight")
    raw = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = json.loads(raw)
    if snapshot.get("snapshot_id") != staged["snapshot_id"]:
        raise PermissionError("publication snapshot identity changed")
    _require_build_preflight(preflight.get("report"), snapshot.get("scope", {}).get("record_ids", []), digest)
    journal_path = root / "index-publication-jobs.sqlite"
    if journal_path.is_symlink():
        raise PermissionError("publication journal must not be a symbolic link")
    output_name = f"{run_id}.index-publication.json"
    job_budget = {"wall_seconds": budget_seconds, "max_vram_bytes": 2 * 1024**3, "max_artifact_bytes": 8 * 1024**2}
    journal = JobStore(journal_path)
    reserved = False
    try:
        journal.reserve_index_publication(run_id, artifact_root=root, snapshot_path=snapshot_path,
            snapshot_sha256=digest, output_name=output_name, expected_gpu_name=expected_gpu_name,
            budget=job_budget, cwd=repo)
        reserved = True
        _, intent_digest = read_index_publication_intent(journal_path, run_id)
        module = "newera.nlp_flow.components.research.training.data.governance.product.index.dense_check"
        argv = [sys.executable, "-m", module, "--generation-output", str(root / output_name),
                "--scoped-snapshot", str(snapshot_path), "--publish-scoped", "--publish-input-sha256", digest,
                "--publish-job-id", run_id, "--publish-intent-sha256", intent_digest,
                "--publish-journal", str(journal_path)]
        outcome = run_job(journal, run_id, argv=argv, cwd=repo, artifact_root=root, output_paths=[output_name],
                          device="cuda:0", workload_kind="neural", expected_gpu_name=expected_gpu_name, budget=job_budget)
    except BaseException:
        if reserved:
            try:
                journal.close_unstarted_index_publication(run_id)
            except (OSError, ValueError, IndexError, sqlite3.Error):
                pass  # An unresolved intent remains blocked for later inspection.
        raise
    finally:
        journal.close()
    return {"run_id": run_id, "state": outcome["state"], "status_url_required": True}


def reserve_query_intent(*, journal_path: Path, artifact_dir: Path, run_id: str, request_bytes: bytes,
                         snapshot_path: Path, snapshot_run_id: str | None) -> str:
    """Persist immutable input digests before creating the query request file."""
    from ..jobs.store import JobStore

    root = Path(artifact_dir).resolve(strict=True)
    snapshot = Path(snapshot_path)
    if (not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or not isinstance(request_bytes, bytes) or not 1 <= len(request_bytes) <= 16384
            or not snapshot.is_absolute() or (snapshot_run_id is not None and (
                not isinstance(snapshot_run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", snapshot_run_id)))
            or Path(journal_path).is_symlink()):
        raise ValueError("invalid query intent")
    digest = _bounded_file_sha256(snapshot, limit=4 * 1024 * 1024)
    journal = JobStore(Path(journal_path))
    try:
        if journal.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (run_id,)).fetchone():
            raise FileExistsError("query job already exists")
        try:
            journal.db.execute("INSERT INTO http_query_intents VALUES(?,?,?,?,?,?,?)",
                (run_id, str(root), hashlib.sha256(request_bytes).hexdigest(), str(snapshot), digest,
                 snapshot_run_id, time.time()))
        except sqlite3.IntegrityError as exc:
            raise FileExistsError("query intent already exists") from exc
        return hashlib.sha256(request_bytes).hexdigest() + ":" + digest
    finally:
        journal.close()


def inspect_orphan_query_intent(*, journal_path: Path, artifact_dir: Path, run_id: str) -> dict[str, Any]:
    """Report an unstarted intent without disclosing request contents or assuming retry safety."""
    from ..jobs.store import JobStore

    root = Path(artifact_dir).resolve(strict=True)
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid query intent identity")
    path = Path(journal_path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("query intent journal does not exist")
    journal = JobStore(path)
    try:
        row = journal.db.execute("SELECT artifact_root,request_sha256 FROM http_query_intents WHERE run_id=?",
                                 (run_id,)).fetchone()
        if row is None or row["artifact_root"] != str(root):
            raise FileNotFoundError("query intent does not exist")
        job = journal.db.execute("SELECT state FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        if job is not None and not journal.is_pristine_queued(run_id, artifact_root=root):
            raise FileExistsError("query is already registered")
        state = "queued" if job is not None else "not_started"
        try:
            digest = _bounded_file_sha256(root / f"{run_id}.request.json", limit=16384, private=True)
        except FileNotFoundError:
            return {"state": state, "request_state": "missing", "resume_candidate": False}
        except PermissionError:
            return {"state": state, "request_state": "unavailable", "resume_candidate": False}
        matches = digest == row["request_sha256"]
        return {"state": state, "request_state": "recorded" if matches else "changed",
                "resume_candidate": matches}
    finally:
        journal.close()


def verify_orphan_query_resume(*, journal_path: Path, artifact_dir: Path, run_id: str,
                               startup_snapshot: Path) -> tuple[Path, Path, str, bool]:
    """Under the shared query lock, validate exact unstarted inputs before explicit resubmission."""
    from ..jobs.store import JobStore

    root = Path(artifact_dir).resolve(strict=True)
    info = inspect_orphan_query_intent(journal_path=journal_path, artifact_dir=root, run_id=run_id)
    if not info["resume_candidate"]:
        raise PermissionError("unstarted query request cannot be verified")
    journal = JobStore(Path(journal_path))
    try:
        row = journal.db.execute("SELECT * FROM http_query_intents WHERE run_id=?", (run_id,)).fetchone()
        job = journal.db.execute("SELECT 1 FROM jobs WHERE run_id=?", (run_id,)).fetchone()
        adopt_queued = job is not None
        if row is None or (adopt_queued and not journal.is_pristine_queued(run_id, artifact_root=root)):
            raise PermissionError("query already has a registered job")
        output = root / f"{run_id}.result.json"
        if output.exists() or output.is_symlink():
            raise PermissionError("unstarted query has an existing result artifact")
        selected_run = row["snapshot_run_id"]
        snapshot = Path(row["snapshot_path"])
        if selected_run is None:
            if snapshot != Path(startup_snapshot):
                raise PermissionError("startup snapshot changed after the query was recorded")
        else:
            if not re.fullmatch(r"[0-9a-f]{32}", selected_run) or snapshot != root / f"{selected_run}.snapshot.json":
                raise PermissionError("query intent snapshot path is invalid")
            checked = inspect_staged_snapshot_job(journal_path=root / "snapshot-jobs.sqlite", run_id=selected_run,
                                                  artifact_dir=root)
            if checked.get("state") != "succeeded" or checked.get("snapshot_status") != "staged_unverified":
                raise PermissionError("query intent snapshot receipt is unavailable")
        if _bounded_file_sha256(snapshot, limit=4 * 1024 * 1024) != row["snapshot_sha256"]:
            raise PermissionError("query intent snapshot changed")
        request = root / f"{run_id}.request.json"
        if _bounded_file_sha256(request, limit=16384, private=True) != row["request_sha256"]:
            raise PermissionError("query intent request changed")
        return snapshot, request, row["request_sha256"] + ":" + row["snapshot_sha256"], adopt_queued
    finally:
        journal.close()


def list_local_query_jobs(*, journal_path: Path, artifact_dir: Path, before: str | None = None,
                          limit: int = 16) -> dict[str, Any]:
    """Page local query-job metadata; result content remains behind the publication reader."""
    root = Path(artifact_dir).resolve(strict=True)
    journal_path = Path(journal_path)
    if (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 32
            or (before is not None and (not isinstance(before, str) or not re.fullmatch(r"[0-9a-f]{32}", before)))):
        raise ValueError("invalid query job page")
    if journal_path.is_symlink():
        raise PermissionError("query journal must not be a symbolic link")
    if not journal_path.exists():
        return {"jobs": [], "next_cursor": None, "authorization": "not_rechecked"}
    if not journal_path.is_file():
        raise PermissionError("query journal must be a regular file")
    deadline = time.monotonic() + 5.0
    connection = sqlite3.connect(journal_path.resolve(strict=True).as_uri() + "?mode=ro", uri=True,
                                 timeout=1, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        connection.execute("BEGIN")
        has_intents = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='http_query_intents'").fetchone()
        history_sql = ("SELECT run_id,state,created_at,0 AS intent_only FROM jobs "
                       "WHERE artifact_root=? AND device='cuda:0' ")
        parameters: list[Any] = [str(root)]
        if has_intents:
            history_sql += ("UNION ALL SELECT i.run_id,'not_started' AS state,i.created_at,1 AS intent_only "
                            "FROM http_query_intents i WHERE i.artifact_root=? "
                            "AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.run_id=i.run_id)")
            parameters.append(str(root))
        prefix = "WITH history AS (" + history_sql + ") "
        anchor = None
        if before is not None:
            anchor = connection.execute(prefix + "SELECT created_at,run_id FROM history WHERE run_id=?",
                                        (*parameters, before)).fetchone()
            if anchor is None:
                raise ValueError("query job cursor no longer exists")
        rows = connection.execute(prefix + "SELECT run_id,state,created_at,intent_only FROM history "
            "WHERE length(run_id)=32 AND run_id NOT GLOB '*[^0-9a-f]*' "
            "AND (? IS NULL OR (created_at,run_id)<(?,?)) ORDER BY created_at DESC,run_id DESC LIMIT ?",
            (*parameters, None if anchor is None else anchor[0], None if anchor is None else anchor[0],
             None if anchor is None else anchor[1], limit + 1)).fetchall()
        jobs = []
        for row in rows[:limit]:
            if not row["intent_only"]:
                try:
                    info = (root / f"{row['run_id']}.request.json").lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    continue
            if not isinstance(row["created_at"], (int, float)) or not math.isfinite(row["created_at"]):
                raise ValueError("query job timestamp is invalid")
            jobs.append({"request_id": row["run_id"], "state": row["state"], "created_at": row["created_at"]})
        if time.monotonic() >= deadline:
            raise TimeoutError("query job discovery exceeded its budget")
        return {"jobs": jobs, "next_cursor": rows[limit - 1]["run_id"] if len(rows) > limit else None,
                "authorization": "not_rechecked"}
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("query job discovery exceeded its budget") from exc
        raise
    finally:
        connection.close()


def inspect_scoped_query_job(*, journal_path: Path, run_id: str, output_path: Path) -> dict[str, Any]:
    """Recover a supervised query's state and recheck any completed publication."""
    from ..jobs.store import JobStore
    from ..index.dense_check import reconcile_scoped_query_result

    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("invalid query job identity")
    journal_path = Path(journal_path)
    if not journal_path.is_file():
        raise QueryJobNotFound("query journal does not exist")
    journal = JobStore(journal_path)
    try:
        try:
            status = journal.recover(run_id)
        except KeyError as exc:
            raise QueryJobNotFound("query job does not exist") from exc
        result = {key: status[key] for key in ("state", "observation", "reason", "error", "worker_observation", "worker",
                                               "artifact_inspection")
                  if key in status}
        if journal.db.execute("SELECT 1 FROM job_queued_recoveries WHERE run_id=?", (run_id,)).fetchone():
            result["queued_recovered"] = True
        if result.get("state") == "succeeded":
            row = journal.db.execute("SELECT artifact_root,result_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            receipt_data = json.loads(row[1]) if row and row[1] else {}
            artifacts = receipt_data.get("artifacts", [])
            if (not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], dict)
                    or not isinstance(artifacts[0].get("path"), str)
                    or Path(output_path).resolve(strict=True) !=
                    (Path(row[0]) / artifacts[0]["path"]).resolve(strict=True)):
                raise PermissionError("query job output does not match its recorded artifact")
            receipt = reconcile_scoped_query_result(Path(output_path))
            result["publication_state"] = receipt["state"]
            result["publication_id"] = receipt.get("publication_id")
        return result
    finally:
        journal.close()


def inspect_query_admission(*, journal_path: Path, artifact_dir: Path) -> dict[str, Any]:
    """Check unresolved same-directory GPU jobs before admitting a new HTTP query.

    Callers must hold the directory's cross-process query lock throughout this
    check and job submission. Unknown outcomes remain unknown even after worker
    termination is independently confirmed.
    """
    from ..jobs.store import JobStore

    journal_path, root = Path(journal_path), Path(artifact_dir).resolve(strict=True)
    if journal_path.is_symlink():
        raise PermissionError("query journal must not be a symbolic link")
    if not journal_path.exists():
        return {"status": "ready", "checked_jobs": 0}
    if not journal_path.is_file():
        raise PermissionError("query journal must be a regular local file")
    journal = JobStore(journal_path)
    try:
        try:
            current_boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            current_boot = ""
        deadline = time.monotonic() + 5.0
        cursor: tuple[float, str] | None = None
        checked = 0
        while True:
            if time.monotonic() >= deadline:
                return {"status": "recovery_required", "reason": "admission_scan_timeout", "checked_jobs": checked}
            rows = journal.db.execute("SELECT run_id,boot_id,created_at FROM jobs WHERE artifact_root=? AND device='cuda:0' "
                "AND state IN ('running','unknown') AND (? IS NULL OR (created_at,run_id)>(?,?)) "
                "ORDER BY created_at,run_id LIMIT 128", (str(root), None if cursor is None else cursor[0],
                                                         None if cursor is None else cursor[0],
                                                         None if cursor is None else cursor[1])).fetchall()
            if not rows:
                return {"status": "ready", "checked_jobs": checked}
            for row in rows:
                if time.monotonic() >= deadline:
                    return {"status": "recovery_required", "reason": "admission_scan_timeout", "checked_jobs": checked}
                observation = journal.recover(row["run_id"])
                checked += 1
                if observation["state"] == "running":
                    return {"status": "busy", "run_id": row["run_id"], "observation": observation["observation"]}
                if observation["state"] == "unknown":
                    prior_boot = row["boot_id"]
                    rebooted = bool(current_boot and prior_boot and current_boot != prior_boot)
                    if not rebooted and not journal._worker_termination_confirmed(row["run_id"]):
                        return {"status": "recovery_required", "run_id": row["run_id"],
                                "observation": observation.get("worker_observation", observation["observation"])}
            cursor = (rows[-1]["created_at"], rows[-1]["run_id"])
    finally:
        journal.close()


def prepare_scoped_query_focus(output_path: Path, request_path: Path, record_ids: list[str], *,
                               publication_id: str) -> dict[str, Any]:
    """Prepare a same-snapshot follow-up limited to records returned by a live publication."""
    from ..index.dense_check import prepare_scoped_focus_request

    return prepare_scoped_focus_request(Path(output_path), Path(request_path), record_ids,
                                        publication_id=publication_id)


def prepare_scoped_query_exclusion(output_path: Path, request_path: Path, record_ids: list[str], *,
                                   publication_id: str) -> dict[str, Any]:
    """Prepare a same-snapshot follow-up excluding records returned by a live publication."""
    from ..index.dense_check import prepare_scoped_exclusion_request

    return prepare_scoped_exclusion_request(Path(output_path), Path(request_path), record_ids,
                                            publication_id=publication_id)


def verify_scoped_query_evidence(output_path: Path, spans: list[dict[str, Any]], *,
                                 publication_id: str) -> dict[str, Any]:
    """Verify exact returned spans against the live receipt and reconstructed stored records."""
    from ..index.dense_check import verify_scoped_evidence_chain

    return verify_scoped_evidence_chain(Path(output_path), spans, publication_id=publication_id)


def inspect_scoped_query_dossier(output_path: Path, *, publication_id: str,
                                  include_history: bool = False) -> dict[str, Any]:
    """Inspect returned-record evidence, source declarations and recorded quality observations."""
    from ..index.dense_check import inspect_query_dossier

    return inspect_query_dossier(Path(output_path), publication_id=publication_id, include_history=include_history)


def build_scoped_query_evidence_bundle(
    output_path: Path,
    *,
    publication_id: str,
    claims: list[dict[str, Any]],
    span_requests: list[dict[str, Any]],
    syntactic_relation_requests: list[dict[str, str]] | None = None,
    capability_metric_links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a typed bundle from live publication-bound evidence and recheck at commit."""
    from ..graph.evidence import compile_evidence_bundle

    path = Path(output_path)
    chain = verify_scoped_query_evidence(path, span_requests, publication_id=publication_id)
    dossier_before = inspect_scoped_query_dossier(path, publication_id=publication_id)
    relation_requests = syntactic_relation_requests or []
    if not isinstance(relation_requests, list) or len(relation_requests) > 50:
        raise ValueError("evidence bundle accepts at most 50 syntactic relation requests")
    relations = []
    for request in relation_requests:
        if (not isinstance(request, dict) or set(request) != {
                "source_record_id", "target_record_id", "source_symbol", "target_symbol"}
                or any(not isinstance(value, str) or not value for value in request.values())):
            raise ValueError("syntactic relation requests require exact record and symbol bindings")
        relations.append(inspect_scoped_query_python_relation(
            path, request["source_record_id"], request["target_record_id"], publication_id=publication_id,
            source_symbol=request["source_symbol"], target_symbol=request["target_symbol"],
            allow_scoped_target=False,
        ))
    dossier_after = inspect_scoped_query_dossier(path, publication_id=publication_id)
    return compile_evidence_bundle(
        chain, dossier_before, claims, syntactic_relations=relations,
        capability_metric_links=capability_metric_links, final_revalidation=dossier_after,
    )


def build_scoped_query_candidates(output_path: Path, *, publication_id: str) -> dict[str, Any]:
    """Build current metadata-only audit candidates from a published query."""
    from ..index.dense_check import create_query_candidates

    return create_query_candidates(Path(output_path), publication_id=publication_id)


def publish_scoped_query_candidates(output_path: Path, manifest_path: Path, *, publication_id: str) -> dict[str, Any]:
    """Publish a private audit candidate manifest with a recoverable receipt."""
    from ..index.dense_check import publish_query_candidates

    return publish_query_candidates(Path(output_path), Path(manifest_path), publication_id=publication_id)


def reconcile_scoped_query_candidates(manifest_path: Path, *, receipt_id: str) -> dict[str, Any]:
    """Recheck a candidate publication and its current underlying authorization."""
    from ..index.dense_check import reconcile_query_candidates

    return reconcile_query_candidates(Path(manifest_path), receipt_id=receipt_id)


def read_scoped_query_candidates(manifest_path: Path, *, receipt_id: str) -> bytes:
    """Read a candidate publication after current authorization and integrity checks."""
    from ..index.dense_check import consume_query_candidates

    return consume_query_candidates(Path(manifest_path), receipt_id=receipt_id)


def verify_scoped_query_candidate_artifact_current(
    manifest_path: Path, *, receipt_id: str, expected_bytes: bytes,
) -> bytes:
    """Recheck candidate receipt, exact bytes, and its current query authorization."""
    from ..index.dense_check import verify_query_candidate_artifact_current

    return verify_query_candidate_artifact_current(
        Path(manifest_path), receipt_id=receipt_id, expected_bytes=expected_bytes,
    )


def inspect_scoped_candidate_training_preflight(
    manifest_path: Path, *, receipt_id: str, route_id: str,
) -> dict[str, Any]:
    """Compare a live audit-candidate receipt with the current training-data route catalog.

    This is a read-only dataset-route preflight. It never changes grants or route
    states, and it deliberately does not claim record-level training eligibility.
    """
    if (not isinstance(receipt_id, str) or re.fullmatch(r"[0-9a-f]{32}", receipt_id) is None
            or not isinstance(route_id, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", route_id) is None
            or route_id in {"evaluation_only", "tokenizer_fitting"}):
        raise ValueError("invalid candidate training preflight reference")
    raw = read_scoped_query_candidates(Path(manifest_path), receipt_id=receipt_id)
    if not isinstance(raw, bytes) or len(raw) > 1024 * 1024:
        raise ValueError("candidate manifest exceeds its preflight size budget")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-audit-candidate-manifest-v1"
            or manifest.get("purpose") != "audit_content_review" or manifest.get("split") != "train"
            or manifest.get("training_eligibility") != "not_evaluated"
            or not isinstance(manifest.get("manifest_id"), str)
            or not re.fullmatch(r"urn:newera:audit-candidate-manifest:[0-9a-f]{64}", manifest["manifest_id"])):
        raise PermissionError("candidate manifest is not a current content-free audit candidate")
    candidates = manifest.get("candidates")
    if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 100
            or any(not isinstance(item, dict) or item.get("split") != "train"
                   or not isinstance(item.get("dataset_id"), str) or not item["dataset_id"]
                   or len(item["dataset_id"]) > 512 for item in candidates)):
        raise ValueError("candidate manifest has no bounded train-split dataset scope")
    dataset_ids = sorted({item["dataset_id"] for item in candidates})

    context = current_runtime_context()
    project_root = context.require_project_root()
    from ...routing.catalog_route_guard import _catalog_manager

    manager = _catalog_manager(project_root)
    registry_path = context.registry_path
    registry = manager.read_json(registry_path)
    route_policies = registry.get("routes") if isinstance(registry, dict) else None
    if not isinstance(route_policies, dict) or route_id not in route_policies:
        raise ValueError("requested training route is not registered")
    registry_sha256 = manager.sha256_file(registry_path)

    # Audit-only sources intentionally have no training manifest.  Their
    # candidate preflight can be decided from the current registry and grant;
    # sending them through the model-training catalog builder would turn this
    # expected policy block into a KeyError for the absent manifest.
    registry_datasets = registry.get("datasets") if isinstance(registry, dict) else None
    audit_only_checks = []
    for dataset_id in dataset_ids:
        matches = ([item for item in registry_datasets if isinstance(item, dict) and item.get("id") == dataset_id]
                   if isinstance(registry_datasets, list) else [])
        if len(matches) != 1:
            audit_only_checks = []
            break
        dataset = matches[0]
        grant_ref = dataset.get("local_review_grant")
        if (dataset.get("content_access") != "local_review_only" or not isinstance(grant_ref, dict)
                or not isinstance(grant_ref.get("path"), str)
                or not isinstance(grant_ref.get("sha256"), str)):
            audit_only_checks = []
            break
        grant_path = context.resolve_project_path(grant_ref["path"], field="local review grant")
        grant = manager.read_json(grant_path)
        grant_sha256 = manager.sha256_file(grant_path)
        purposes = grant.get("allowed_purposes") if isinstance(grant, dict) else None
        if (not isinstance(grant, dict) or grant_sha256 != grant_ref["sha256"]
                or grant.get("dataset_id") != dataset_id
                or grant.get("content_access") != "local_review_only"
                or grant.get("training_use_granted") is not False
                or not isinstance(purposes, list) or "audit_content_review" not in purposes
                or "training" in purposes):
            audit_only_checks = []
            break
        routes = dataset.get("routes", {})
        if not isinstance(routes, dict):
            audit_only_checks = []
            break
        route_state = routes.get(route_id, "excluded")
        reasons = ["source grant permits local audit review only; training use is not granted"]
        if route_state != "excluded":
            reasons.append(f"registry route state is {route_state}, not an approved trainable route")
        audit_only_checks.append({
            "dataset_id": dataset_id, "status": "blocked", "registry_route_state": route_state,
            "blocking_reasons": reasons, "content_access": "local_review_only",
            "training_use_granted": False, "grant_sha256": grant_sha256,
        })
    if len(audit_only_checks) == len(dataset_ids) and audit_only_checks:
        if manager.sha256_file(registry_path) != registry_sha256:
            raise PermissionError("training registry changed during route preflight")
        current = verify_scoped_query_candidate_artifact_current(
            Path(manifest_path), receipt_id=receipt_id, expected_bytes=raw,
        )
        if current != raw:
            raise PermissionError("candidate authorization or receipt changed during route preflight")
        route_evidence = {"schema": "newera-audit-only-training-route-block-v1", "route_id": route_id,
                          "registry_sha256": registry_sha256, "dataset_checks": audit_only_checks}
        route_sha256 = hashlib.sha256(json.dumps(route_evidence, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        return {
            "schema": "newera-candidate-training-route-preflight-v1", "status": "blocked",
            "candidate_manifest_id": manifest["manifest_id"], "candidate_manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "candidate_receipt_id": receipt_id, "candidate_count": len(candidates),
            "candidate_dataset_count": len(audit_only_checks), "route_id": route_id,
            "route_catalog_status": "not_applicable_audit_only", "route_status": "no_eligible_datasets",
            "registry_sha256": registry_sha256, "route_audit_sha256": route_sha256,
            "dataset_checks": audit_only_checks, "audit_errors": [],
            "record_membership_in_training_payload": "not_checked", "training_eligibility": "not_evaluated",
            "training_started": False,
            "next_action": "该候选来源仅获本地审查用途且训练权未授予。请改用具有独立训练授权与合格训练清单的数据；此预检不会升级授权或启动训练。",
        }
    _inventory, current_routes, audit_errors = manager.build_catalog(registry_path, verify_hashes=False)
    if manager.sha256_file(registry_path) != registry_sha256:
        raise PermissionError("training registry changed during route preflight")
    current = verify_scoped_query_candidate_artifact_current(
        Path(manifest_path), receipt_id=receipt_id, expected_bytes=raw,
    )
    if current != raw:
        raise PermissionError("candidate authorization or receipt changed during route preflight")
    route = current_routes.get(route_id)
    if not isinstance(route, dict):
        raise RuntimeError("current training route audit did not produce the requested route")
    eligible_ids = set(route.get("eligible_dataset_ids", []))
    withheld_by_id = {item.get("dataset_id"): item for item in route.get("withheld", [])
                      if isinstance(item, dict) and isinstance(item.get("dataset_id"), str)}
    dataset_checks = []
    for dataset_id in dataset_ids:
        withheld = withheld_by_id.get(dataset_id, {})
        ready = (route.get("catalog_status") == "pass"
                 and route.get("status") in {"ready", "ready_local_only"}
                 and dataset_id in eligible_ids)
        reasons = withheld.get("reasons", [])
        if not isinstance(reasons, list):
            reasons = []
        dataset_checks.append({
            "dataset_id": dataset_id,
            "status": "route_ready" if ready else "blocked",
            "registry_route_state": withheld.get("route_state"),
            "blocking_reasons": [str(reason)[:240] for reason in reasons[:16]],
        })
    all_ready = bool(dataset_checks) and all(item["status"] == "route_ready" for item in dataset_checks)
    relevant_errors = [str(item)[:300] for item in audit_errors
                       if f"[{route_id}]" in str(item)][:16]
    if relevant_errors:
        all_ready = False
    route_sha256 = hashlib.sha256(json.dumps(route, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    return {
        "schema": "newera-candidate-training-route-preflight-v1",
        "status": "route_ready" if all_ready else "blocked",
        "candidate_manifest_id": manifest["manifest_id"],
        "candidate_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate_receipt_id": receipt_id,
        "candidate_count": len(candidates),
        "candidate_dataset_count": len(dataset_checks),
        "route_id": route_id,
        "route_catalog_status": route.get("catalog_status"),
        "route_status": route.get("status"),
        "registry_sha256": registry_sha256,
        "route_audit_sha256": route_sha256,
        "dataset_checks": dataset_checks,
        "audit_errors": relevant_errors,
        "record_membership_in_training_payload": "not_checked",
        "training_eligibility": "not_evaluated",
        "training_started": False,
        "next_action": (
            "路由目录核验通过；仍须由已注册训练入口重新核验候选记录、用途授权、切分、隐私、去重、污染和loader条件。此预检不授予训练权，也不启动训练。"
            if all_ready else
            "按数据集查看阻断项，补齐对应来源授权与路由证据后重跑训练目录审核；审查候选不能直接作为训练输入。"
        ),
    }


def inspect_scoped_query_lineage(output_path: Path, record_id: str, *, publication_id: str,
                                  max_hops: int = 3, max_nodes: int = 100) -> dict[str, Any]:
    """Traverse bounded lineage for a record in a currently authorized query result."""
    from ..index.dense_check import inspect_scoped_query_impact

    return inspect_scoped_query_impact(Path(output_path), record_id, publication_id=publication_id,
                                      max_hops=max_hops, max_nodes=max_nodes)


def inspect_scoped_query_python_relation(output_path: Path, source_record_id: str, target_record_id: str, *,
                                         publication_id: str, source_symbol: str, target_symbol: str,
                                         allow_scoped_target: bool = False) -> dict[str, Any]:
    """Compare a returned source call with a returned target fragment."""
    from ..index.dense_check import inspect_scoped_query_python_relation as inspect

    return inspect(Path(output_path), source_record_id, target_record_id, publication_id=publication_id,
                   source_symbol=source_symbol, target_symbol=target_symbol, allow_scoped_target=allow_scoped_target)


def inspect_scoped_query_python_fragments(output_path: Path, record_id: str, *, publication_id: str,
                                          symbol: str | None = None, limit: int = 50,
                                          allow_scoped_record: bool = False) -> dict[str, Any]:
    """Inspect verified Python fragments in returned or explicitly scoped records."""
    from ..index.dense_check import inspect_scoped_query_python_fragments as inspect

    return inspect(Path(output_path), record_id, publication_id=publication_id, symbol=symbol, limit=limit,
                   allow_scoped_record=allow_scoped_record)


def discover_scoped_query_code_symbols(output_path: Path, record_id: str, *, publication_id: str,
                                       graph_name: str = 'epsilongraph_code.sqlite', prefix: str = '',
                                       limit: int = 50) -> dict[str, Any]:
    """Discover verified definitions in one currently authorized returned record."""
    from ..index.dense_check import discover_scoped_query_code_symbols as discover

    return discover(Path(output_path), record_id, publication_id=publication_id, graph_name=graph_name,
                    prefix=prefix, limit=limit)


def inspect_scoped_query_code_graph(output_path: Path, bindings: list[dict[str, str]], *, publication_id: str,
                                    expected_projection_sha256: str | None = None,
                                    graph_name: str = 'epsilongraph_code.sqlite') -> dict[str, Any]:
    """Inspect code relations for records in a currently authorized publication."""
    from ..index.dense_check import inspect_scoped_query_code_graph as inspect

    return inspect(Path(output_path), bindings, publication_id=publication_id,
                   expected_projection_sha256=expected_projection_sha256, graph_name=graph_name)


def inspect_scoped_query_context(output_path: Path, chunk_id: str, *, publication_id: str,
                                 radius: int = 1, offset: int = 0, assemble: bool = False,
                                 definition_symbol: str | None = None, fit_budget: bool = False) -> dict[str, Any]:
    """Inspect a bounded source-verified page in an authorized result's record."""
    from ..index.dense_check import inspect_scoped_query_context as inspect

    return inspect(Path(output_path), chunk_id, publication_id=publication_id, radius=radius, offset=offset,
                   assemble=assemble, definition_symbol=definition_symbol, fit_budget=fit_budget)


@contextmanager
def open_request_store(database: Path):
    """Own one read-only connection for a request; discard any leftover transaction."""
    store = GovernanceStore(database, read_only=True)
    try:
        yield store
    finally:
        try:
            if store.connection.in_transaction:
                store.connection.rollback()
        finally:
            store.close()


def _exclusive_search(function):
    """Reject overlapping searches on one store rather than sharing its TEMP scope."""
    @wraps(function)
    def guarded(store, *args, **kwargs):
        with _REQUEST_LOCKS_GUARD:
            lock = _REQUEST_LOCKS.setdefault(store, Lock())
        if not lock.acquire(blocking=False):
            raise RuntimeError("overlapping record searches cannot share a store connection")
        try:
            return function(store, *args, **kwargs)
        finally:
            lock.release()
    return guarded


def _verify_live_evidence(
    store: GovernanceStore,
    results: list[dict[str, Any]],
    decisions: list[AccessDecision],
    purpose: Purpose | str,
) -> None:
    """Re-read returned chunks through the live authorization boundary."""
    evidence = [hit for record in results for hit in record["evidence_hits"]]
    if not evidence:
        return
    by_id = {hit["id"]: hit for hit in evidence}
    if len(by_id) != len(evidence):
        raise PermissionError("returned evidence contains duplicate chunk identities")
    chunk_ids = sorted(by_id)
    for offset in range(0, len(chunk_ids), 128):
        batch = chunk_ids[offset:offset + 128]
        rows = store.read_authorized_chunk_batch(batch, decisions=decisions, purpose=purpose, limit=128,
                                                 include_citation=True)
        actual = {row["id"]: row for row in rows}
        if len(rows) != len(batch) or len(actual) != len(batch) or set(actual) != set(batch):
            raise PermissionError("live evidence is missing or duplicated")
        for chunk_id in batch:
            hit, row = by_id[chunk_id], actual[chunk_id]
            citation = hit["citation"]
            fields = ("record_stable_id", "dataset_id", "split", "start_char", "end_char",
                      "content_sha256", "content")
            if (any(hit.get(field) != row.get(field) for field in fields)
                    or citation.get("dataset_id") != row.get("dataset_id")
                    or citation.get("split") != row.get("split")):
                raise PermissionError("retrieved evidence differs from the current authorized chunk")
            current_citation = row.get("citation")
            citation_fields = ("dataset_id", "record_id", "record_stable_id", "source_id", "source_family",
                               "source_url", "upstream_revision", "license", "license_url", "split",
                               "record_sha256", "allowed_uses", "purpose_valid_until", "route_use_grant_ids",
                               "content_access", "access_valid_until", "source_char_range", "chunk_sha256")
            if (not isinstance(current_citation, dict) or
                    any(citation.get(field) != current_citation.get(field) for field in citation_fields)):
                raise PermissionError("retrieved citation differs from the current authorized record")


def _encode_query_on_rocm(embedder: Embedder, query: str) -> Any:
    """Check the runtime before encoding and require a device-resident tensor."""
    if not isinstance(embedder, LocalE5Embedder):
        raise RuntimeError("record retrieval requires the pinned local E5 encoder")
    import torch

    target = require_model_on_rocm_cuda0(torch, embedder._model, name="record retrieval encoder")
    encode = getattr(embedder, "encode_queries_device", None)
    if not callable(encode) or str(getattr(embedder, "device", "")) != str(target):
        raise RuntimeError("record retrieval requires a ROCm cuda:0 query encoder")
    query_vector = encode([query])
    if (not torch.is_tensor(query_vector) or query_vector.device != target
            or query_vector.ndim != 2 or query_vector.shape[0] != 1):
        raise RuntimeError("query encoder must return one tensor on ROCm cuda:0")
    return query_vector[0]


@_exclusive_search
def search_records(
    store: GovernanceStore,
    query: str,
    *,
    datasets: dict[str, dict[str, Any]],
    routes: dict[str, dict[str, Any]],
    purpose: Purpose | str,
    splits: dict[str, str],
    embedder: Embedder | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    row_allowed_uses: dict[str, list[str]] | None = None,
    reviewer_id: str | None = None,
    task_route: str | None = None,
    record_ids: list[str] | None = None,
    candidate_limit: int = 50,
    limit: int = 10,
    rrf_k: int = 60,
    retrieval_policy: RetrievalPolicy | None = None,
    retrieval_profile: str | None = None,
    reranker: Any = None,
    reranker_factory: Callable[[], Any] | None = None,
    query_language: str | None = None,
    lexical_only_reserve: int = 0,
    extra_rerank_candidates: int = 0,
    deep_lateon_depth: int = 0,
    deep_lateon_factory: Callable[[], Any] | None = None,
) -> tuple[list[dict[str, Any]], list[AccessDecision], int]:
    """Return records after rechecking the live scope and store generation.

    Overlapping calls to this entry point on the same store are rejected. The
    caller must not share it with other store operations and must revalidate at
    any later publication boundary. This function does not
    lock external policy files or make network transmission atomic with revocation.
    """
    if retrieval_policy is not None and retrieval_profile is not None:
        raise ValueError("supply retrieval_policy or retrieval_profile, not both")
    if (reranker is not None and reranker_factory is not None) or (
        reranker_factory is not None and not callable(reranker_factory)
    ):
        raise ValueError("supply at most one reranker instance or lazy factory")
    if (reranker is not None or reranker_factory is not None) and query_language != "en":
        raise PermissionError("the selected MS MARCO reranker requires an explicitly declared English query")
    use_reranker = reranker is not None or reranker_factory is not None
    if retrieval_policy is not None:
        if not isinstance(retrieval_policy, RetrievalPolicy):
            raise TypeError("retrieval_policy must be a versioned RetrievalPolicy")
        if retrieval_policy.ranking_granularity != "record":
            raise ValueError("search_records requires a record-granularity retrieval policy")
        candidate_limit = retrieval_policy.candidate_budget
        limit = retrieval_policy.result_limit
        rrf_k = retrieval_policy.rrf_k
    else:
        retrieval_policy = RetrievalPolicy.named_profile(
            retrieval_profile or "code_specialized", candidate_budget=candidate_limit,
            result_limit=limit, rrf_k=rrf_k,
        )
    if (not isinstance(query, str) or not query.strip()
            or isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
            or not 1 <= candidate_limit <= 100
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100
            or isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1):
        raise ValueError("query, candidate_limit, limit or rrf_k is invalid")
    if (embedder is None) == (embedder_factory is None) or (
        embedder_factory is not None and not callable(embedder_factory)
    ):
        raise ValueError("supply exactly one encoder or lazy encoder factory")
    if (type(lexical_only_reserve) is not int or lexical_only_reserve < 0
            or (lexical_only_reserve and (not use_reranker or retrieval_policy.profile_id != "general_text"
                                         or lexical_only_reserve > candidate_limit - limit))):
        raise ValueError("lexical-only reserve needs a general-text reranker and room beyond the result limit")
    if (type(extra_rerank_candidates) is not int or not 0 <= extra_rerank_candidates <= 100 - candidate_limit
            or (extra_rerank_candidates and (not use_reranker or lexical_only_reserve))):
        raise ValueError("candidate expansion requires a reranker, no lexical reserve, and a total budget at most 100")
    if (type(deep_lateon_depth) is not int or not 0 <= deep_lateon_depth <= 1500
            or bool(deep_lateon_depth) != (deep_lateon_factory is not None)):
        raise ValueError("deep LateOn requires a factory and a depth between 1 and 1500")
    if deep_lateon_depth and (not callable(deep_lateon_factory) or use_reranker or query_language != "en"
                              or retrieval_policy.profile_id != "general_text"):
        raise ValueError("deep LateOn requires an English general-text query and exclusive ranking")
    if store.connection.in_transaction:
        raise PermissionError("record retrieval requires a fresh connection without an open transaction")
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    generation = store.generation()
    lexical, decisions = search_content(
        store, query, datasets=datasets, routes=routes, purpose=purpose, splits=splits,
        row_allowed_uses=row_allowed_uses, reviewer_id=reviewer_id, task_route=task_route,
        limit=1 if deep_lateon_depth else candidate_limit, record_ids=record_ids,
    )
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    initial_scope = store._authorized_record_ids(decisions, purpose_value)
    if store.generation() != generation:
        raise PermissionError("governance store changed before hybrid retrieval")
    dense: list[dict[str, Any]] = []
    deep_receipt = None
    symbol_hits: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []
    if initial_scope:
        literal = extract_symbol(query) if retrieval_policy.symbol_search else None
        if literal is not None:
            symbol_hits = search_symbol(store, literal, decisions=decisions, purpose=purpose, limit=candidate_limit)
            definitions = definition_candidates(query, literal, symbol_hits)
        if embedder_factory is not None:
            embedder = embedder_factory()
            if (store.generation() != generation
                    or store._authorized_record_ids(decisions, purpose_value) != initial_scope):
                raise PermissionError("governance access changed during encoder initialization")
        if embedder is None:
            raise RuntimeError("encoder factory did not return an encoder")
        query_vector = _encode_query_on_rocm(embedder, query)
        if deep_lateon_factory is not None:
            from .deep.lateon import select_deep_records

            def fence() -> None:
                if (store.generation() != generation or store.connection.in_transaction
                        or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
                    raise PermissionError("governance state changed during deep retrieval")

            dense, deep_receipt = select_deep_records(
                store, query=query, vector=query_vector, model_revision=embedder.model_revision,
                scope=initial_scope, decisions=decisions, purpose=purpose_value, encoder_factory=deep_lateon_factory,
                depth=deep_lateon_depth, keep=min(limit, candidate_limit), fence=fence,
            )
            lexical = []
        else:
            dense = store.search_embeddings(
                query_vector, decisions=decisions, purpose=purpose,
                model_revision=embedder.model_revision, limit=candidate_limit, device="cuda:0",
            )
    branch_hits = {"lexical": lexical, "dense": dense, "symbol_exact": symbol_hits,
                   "symbol_definition": definitions}
    preferred_branch = (("symbol_definition" if definitions else "symbol_exact" if symbol_hits else None)
                        if retrieval_policy.symbol_priority == "definition_then_exact" else None)
    fused_candidates = fuse_record_candidates(branch_hits,
                                               limit=candidate_limit if use_reranker else limit,
                                               rrf_k=rrf_k,
                                               preferred_branch=preferred_branch,
                                               policy=retrieval_policy,
                                               candidate_limit=candidate_limit if use_reranker else None)
    base_candidate_count = len(fused_candidates)
    if lexical_only_reserve:
        from ..index.reranking.candidate_pool import diversify_reranking_pool

        fused_candidates = diversify_reranking_pool(
            fused_candidates, branch_hits, policy=retrieval_policy, reserve=lexical_only_reserve,
        )
    if extra_rerank_candidates:
        from ..index.reranking.selection import expand_reranking_pool

        fused_candidates = expand_reranking_pool(
            fused_candidates, branch_hits, policy=retrieval_policy,
            extra_candidates=extra_rerank_candidates, preferred_branch=preferred_branch,
        )
    reranker_binding = None
    if reranker_factory is not None and fused_candidates:
        if (store.generation() != generation or store._authorized_record_ids(decisions, purpose_value) != initial_scope
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("governance access changed before reranker initialization")
        reranker = reranker_factory()
        if reranker is None:
            raise RuntimeError("explicit reranker factory returned no model; silent fallback is disabled")
    if reranker is not None and fused_candidates:
        scorer = getattr(reranker, "score_query_candidates", None)
        binding = getattr(reranker, "receipt_binding", None)
        if not callable(scorer) or not isinstance(binding, dict):
            raise TypeError("reranker must expose score_query_candidates and an immutable receipt_binding")
        required_binding = {"model_id", "revision", "model_tree_sha256", "score_semantics",
                            "supported_query_languages"}
        if (set(binding) != required_binding
                or any(not isinstance(binding.get(key), str) or not binding[key]
                       for key in required_binding)
                or re.fullmatch(r"[0-9a-f]{64}", binding["model_tree_sha256"]) is None):
            raise PermissionError("reranker model/revision/tree digest and score semantics must be receipt-bound")
        if binding["supported_query_languages"] != "en":
            raise PermissionError("the selected MS MARCO reranker requires an explicitly declared English query")
        binding = dict(binding)
        _verify_live_evidence(store, fused_candidates, decisions, purpose)
        if (store.generation() != generation or store.connection.in_transaction
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("governance database changed before reranker scoring")
        # Keep the authorized source records separate from the scorer's inputs.
        reranked = scorer(query, deepcopy(fused_candidates), query_language=query_language)
        if not isinstance(reranked, list) or len(reranked) != len(fused_candidates):
            raise PermissionError("reranker must return one result for every authorized candidate")
        original_by_id = {row["record_stable_id"]: row for row in fused_candidates}
        returned_ids = [row.get("record_stable_id") for row in reranked if isinstance(row, dict)]
        if (len(returned_ids) != len(reranked) or set(returned_ids) != set(original_by_id)
                or len(returned_ids) != len(set(returned_ids))):
            raise PermissionError("reranker output must be a permutation of the exact authorized candidate set")
        ordered_scores = []
        for rank, row in enumerate(reranked, 1):
            original = original_by_id[row["record_stable_id"]]
            if any(row.get(key) != value for key, value in original.items()):
                raise PermissionError("reranker cannot modify candidate identity, source, or evidence bindings")
            score = row.get("reranker_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("reranker must return one finite raw score per candidate")
            row_binding = {
                "model_id": row.get("reranker_model_id"),
                "revision": row.get("reranker_revision"),
                "model_tree_sha256": row.get("reranker_model_tree_sha256"),
                "score_semantics": row.get("reranker_score_semantics"),
                "supported_query_languages": row.get("reranker_supported_query_languages"),
            }
            if row_binding != binding:
                raise PermissionError("reranker row binding differs from the model bound to its receipt")
            if type(row.get("reranker_rank")) is not int or row["reranker_rank"] != rank:
                raise ValueError("reranker rank must match its position in the scored result")
            ordered_scores.append((-float(score), row["record_stable_id"]))
        if ordered_scores != sorted(ordered_scores):
            raise ValueError("reranker results must follow descending score and stable record ID")
        reranker_binding = binding
        result = [
            {**original_by_id[row["record_stable_id"]],
             "reranker_score": float(row["reranker_score"]), "reranker_rank": row["reranker_rank"],
             **{"reranker_" + key: value for key, value in binding.items()}}
            for row in reranked[:limit]
        ]
    else:
        result = fused_candidates[:limit]
    _verify_live_evidence(store, result, decisions, purpose)
    current_scope = store._authorized_record_ids(decisions, purpose_value)
    if (store.generation() != generation or current_scope != initial_scope
            or any(current_scope.get(row["record_stable_id"]) != (row["dataset_id"], row["split"])
                   for row in result)):
        raise PermissionError("governance access changed during record retrieval; discard results")
    if store.connection.in_transaction or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version:
        raise PermissionError("governance database changed during record retrieval; discard results")
    def digest(value: Any) -> str:
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

    receipt = {
        "schema": "newera-search-retrieval-receipt-v1",
        "entrypoint": "product.search.search_records",
        "purpose": purpose_value,
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "retrieval_policy": retrieval_policy.to_dict(),
        "retrieval_policy_sha256": retrieval_policy.sha256,
        "governance_generation": generation,
        "authorized_scope_records": len(initial_scope),
        "authorized_scope_sha256": digest(sorted(
            [record_id, dataset_id, split]
            for record_id, (dataset_id, split) in initial_scope.items()
        )),
        "branch_candidate_counts": {name: len(hits) for name, hits in sorted(branch_hits.items())},
        "result_count": len(result),
        "result_ids_sha256": digest([row["record_stable_id"] for row in result]),
        "embedding_model_revision": getattr(embedder, "model_revision", None),
        **({"deep_ranking": deep_receipt} if deep_receipt is not None else {}),
        "reranker": None if reranker_binding is None else {
            **reranker_binding,
            **({"candidate_selection": {
                "schema": "newera-lexical-only-reranking-reserve-v1",
                "lexical_only_reserve": lexical_only_reserve,
                "protected_rrf_prefix": limit,
            }} if lexical_only_reserve else {}),
            **({"candidate_selection": {
                "schema": "newera-branch-union-reranking-pool-v1",
                "branch_depth": candidate_limit,
                "base_candidate_count": base_candidate_count,
                "extra_candidate_limit": extra_rerank_candidates,
                "extra_candidate_count": len(fused_candidates) - base_candidate_count,
            }} if extra_rerank_candidates else {}),
            "candidate_count": len(fused_candidates),
            "ordered_candidate_evidence_sha256": digest([
                [candidate["record_stable_id"], [[hit["id"], hit["content_sha256"]]
                                                 for hit in candidate["evidence_hits"]]]
                for candidate in fused_candidates
            ]),
            "returned_count": len(result),
            "score_direction": "higher_is_better",
        },
    }
    if interpret_retrieval_receipt(receipt)["state"] != "versioned_policy_verified":
        raise RuntimeError("new search receipt failed its versioned retrieval-policy self-check")
    return result, SearchDecisionReceipt(decisions, receipt), generation


def search_records_with_bounded_evidence_followup(
    store: GovernanceStore,
    query: str,
    *,
    failure_signals: list[str],
    evidence_check: Callable[[list[dict[str, Any]], dict[str, Any]], list[str]],
    missing_terms: list[str] | None = None,
    evaluation_split: str = "development",
    search_options: dict[str, Any],
) -> dict[str, Any]:
    """Run up to two repair searches through the authorized product search path.

    ``evidence_check`` must be a deterministic, caller-owned checker over the
    returned candidates; an empty failure list means its typed evidence
    requirements are met. Every search is reauthorized by ``search_records``
    and must preserve the initial train record scope and catalog generation.
    Only a resolved, live round returns follow-up evidence. Unresolved rounds
    retain their typed failure signals and content-free retrieval receipts.
    """
    from .evidence_followup import (
        compile_bounded_evidence_followup,
        execute_bounded_evidence_followup,
    )

    if not callable(evidence_check):
        raise TypeError("evidence_check must be a deterministic typed evidence checker")
    if not isinstance(search_options, dict):
        raise TypeError("search_options must be the explicit search_records argument mapping")
    options = dict(search_options)
    purpose = options.get("purpose")
    if purpose is None:
        raise ValueError("bounded training follow-up requires an explicit purpose")
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    results, decisions, generation = search_records(store, query, **options)
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    scope = store._authorized_record_ids(list(decisions), purpose_value)
    if not scope:
        return {
            "status": "no_authorized_train_scope",
            "initial_results": [],
            "followup_results": [],
            "remaining_failure_signals": [],
            "plan": None,
            "execution": None,
            "governance_generation": generation,
        }
    if any(split != "train" for _, split in scope.values()):
        raise PermissionError("bounded training follow-up cannot search validation or test records")
    scope_ids = sorted(scope)
    if not isinstance(failure_signals, list) or not failure_signals:
        raise ValueError("follow-up requires typed unresolved evidence signals from the initial result")
    initial_remaining = evidence_check(deepcopy(results), {"query": query, "round": 0})
    if not isinstance(initial_remaining, list):
        raise TypeError("evidence_check must return a list of typed unresolved evidence signals")
    # The caller's initial diagnosis is authoritative input, but the checker is
    # still required to confirm that the displayed result has not become stale.
    if set(initial_remaining) != set(failure_signals):
        raise ValueError("initial failure signals disagree with the typed evidence checker")
    snapshot_id = f"generation:{generation}:data_version:{data_version}"
    first_receipt = getattr(decisions, "retrieval_receipt", {})
    policy_binding = first_receipt.get("retrieval_policy", {}) if isinstance(first_receipt, dict) else {}
    effective_candidate_budget = policy_binding.get("candidate_budget", options.get("candidate_limit", 50))
    if isinstance(effective_candidate_budget, bool) or not isinstance(effective_candidate_budget, int):
        raise ValueError("search receipt is missing a valid candidate budget")
    plan = compile_bounded_evidence_followup(
        query=query,
        failure_signals=failure_signals,
        governance_snapshot_id=snapshot_id,
        authorized_record_ids=scope_ids,
        split="train",
        evaluation_split=evaluation_split,
        missing_terms=missing_terms,
        max_additional_searches=2,
        candidate_budget=min(100, effective_candidate_budget),
    )

    followup_round = 0
    resolved_results: list[dict[str, Any]] = []
    result_decisions = decisions

    def rerun(action: dict[str, Any]) -> dict[str, Any]:
        nonlocal followup_round, resolved_results, result_decisions
        followup_round += 1
        if (store.generation() != generation
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("catalog changed between bounded follow-up searches")
        next_options = dict(options)
        # Reuse the original record filter when one was supplied. For an
        # unrestricted query, leave record_ids unset and reauthorize the same
        # dataset/split scope; forcing the full authorized scope into
        # record_ids would exceed search_content's explicit 100-record request
        # limit even though the follow-up plan itself supports larger scopes.
        if options.get("record_ids") is not None:
            next_options["record_ids"] = scope_ids
        else:
            next_options.pop("record_ids", None)
        if isinstance(next_options.get("retrieval_policy"), RetrievalPolicy):
            from dataclasses import replace

            policy = next_options["retrieval_policy"]
            next_options["retrieval_policy"] = replace(
                policy,
                candidate_budget=min(policy.candidate_budget, action["candidate_budget"]),
                result_limit=min(policy.result_limit, action["candidate_budget"]),
            )
        else:
            next_options["candidate_limit"] = action["candidate_budget"]
        next_results, next_decisions, next_generation = search_records(
            store, action["query"], **next_options,
        )
        next_scope = store._authorized_record_ids(list(next_decisions), purpose_value)
        if (next_generation != generation or next_scope != scope
                or store.generation() != generation
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("authorization or catalog snapshot changed during bounded follow-up")
        next_search_receipt = getattr(next_decisions, "retrieval_receipt", {})
        if not isinstance(next_search_receipt, dict):
            raise PermissionError("follow-up product search did not return its retrieval policy receipt")
        remaining = evidence_check(deepcopy(next_results), {"query": action["query"], "round": followup_round,
                                                           "query_view": action["query_view"]})
        candidate_ids = [row.get("record_stable_id") for row in next_results]
        if (not isinstance(remaining, list) or any(not isinstance(item, str) for item in remaining)
                or any(not isinstance(item, str) or not item for item in candidate_ids)):
            raise ValueError("evidence checker or search results violate the typed follow-up contract")
        if not remaining:
            if next_results:
                resolved_results, result_decisions = next_results, next_decisions
            else:
                remaining = ["missing_evidence_record"]
        return {
            "governance_snapshot_id": snapshot_id,
            "authorized_scope_sha256": plan["authorized_scope_sha256"],
            "candidate_record_ids": candidate_ids,
            "evidence_status": remaining,
            "governance_generation": next_generation,
            "retrieval_receipt": {
                "schema": "newera-bounded-evidence-search-receipt-v1",
                "governance_snapshot_id": snapshot_id,
                "authorized_scope_sha256": plan["authorized_scope_sha256"],
                "governance_generation": next_generation,
                "data_version": data_version,
                "retrieval_policy_sha256": next_search_receipt.get("retrieval_policy_sha256"),
                "candidate_count": len(candidate_ids),
                "candidate_record_ids_sha256": hashlib.sha256(
                    json.dumps(sorted(candidate_ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
            },
        }

    execution = execute_bounded_evidence_followup(plan, rerun)
    if (store._authorized_record_ids(list(result_decisions), purpose_value) != scope
            or store.generation() != generation
            or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("authorization or catalog snapshot changed before follow-up evidence delivery")
    events = execution["events"]
    return {
        "status": execution["status"],
        "initial_results": results,
        "followup_results": resolved_results,
        "remaining_failure_signals": (events[-1]["remaining_failure_signals"] if events
                                      else sorted(set(initial_remaining))),
        "plan": plan,
        "execution": execution,
        "governance_generation": generation,
        "retrieval_policy_sha256": first_receipt.get("retrieval_policy_sha256"),
    }
