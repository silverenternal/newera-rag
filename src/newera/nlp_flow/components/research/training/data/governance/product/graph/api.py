"""Local-only HTTP adapter for supervised queries and their governed evidence.

Install the optional governance-web dependencies to use this module. This is a
single-user local interface, not a multi-tenant or remote security boundary.
"""

from __future__ import annotations

import argparse
import fcntl
import hmac
from importlib.util import find_spec
import ipaddress
import json
import os
import re
import secrets
import sqlite3
import stat
from pathlib import Path
from threading import Lock
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from ..search import service
from ..catalog import local_upload
from ...runtime.context import current_runtime_context
from ..jobs.store import QueuedContractMismatch
from .ui import document

_ID = re.compile(r"[0-9a-f]{32}\Z")
_TOKEN = re.compile(r"[0-9a-f]{64}\Z")
_BODY_LIMIT = 16 * 1024
_REQUEST_FIELDS = {"query", "limit", "source_path", "source_family", "include_graph", "domain_query_view", "exclude_record_ids",
                   "exclude_source_ids", "max_chunks_per_record", "include_record_ids", "expected_snapshot_id",
                   "prefer_definition_headers", "prefer_lexical_dense_consensus", "retrieval_alias", "unique_alias_lexical", "han_path_hint", "tantivy_recall"}


def _private_token(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("token must be a private regular file owned by the current user")
        raw = os.read(fd, 257)
        if len(raw) > 256:
            raise ValueError("token file is too large")
        token = raw.decode("ascii").strip()
        if not _TOKEN.fullmatch(token):
            raise ValueError("token file must contain a random 64-character lowercase hexadecimal token")
        return token
    finally:
        os.close(fd)


def _private_directory(path: Path) -> Path:
    root = path.resolve(strict=True)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("artifact directory must be private and owned by the current user")
    return root


async def _body(request: Request, *, max_bytes: int = _BODY_LIMIT) -> dict[str, Any]:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise ValueError("JSON required")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise OverflowError("request too large")
        body.extend(chunk)
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value


def _publication_reference(root: Path, body: dict[str, Any], *, extra: set[str]) -> tuple[str, str, Path]:
    if set(body) - {"request_id", "publication_id", *extra}:
        raise ValueError("unexpected publication request fields")
    request_id, publication_id = body.get("request_id"), body.get("publication_id")
    if (not isinstance(request_id, str) or not _ID.fullmatch(request_id)
            or not isinstance(publication_id, str) or not _ID.fullmatch(publication_id)):
        raise ValueError("invalid publication reference")
    return request_id, publication_id, root / f"{request_id}.result.json"


def _candidate_reference(root: Path, body: dict[str, Any]) -> tuple[str, str, Path]:
    candidate_id, receipt_id = body.get("candidate_id"), body.get("receipt_id")
    if (set(body) != {"candidate_id", "receipt_id"} or not isinstance(candidate_id, str)
            or not _ID.fullmatch(candidate_id) or not isinstance(receipt_id, str) or not _ID.fullmatch(receipt_id)):
        raise ValueError("invalid candidate reference")
    return candidate_id, receipt_id, root / f"{candidate_id}.candidates.json"


def create_app(*, artifact_dir: Path, snapshot_path: Path | None, token: str, expected_gpu_name: str,
               budget_seconds: float = 90, catalog_database: Path | None = None) -> Starlette:
    """Bind a fixed local snapshot and private artifact directory to the API."""
    root = _private_directory(Path(artifact_dir))
    snapshot = Path(snapshot_path).resolve(strict=True) if snapshot_path is not None else None
    if catalog_database is None:
        catalog_database = current_runtime_context().data_root / "training_data_catalog/governance.sqlite"
    catalog = Path(catalog_database).resolve(strict=False)
    if ((snapshot is not None and (not snapshot.is_file() or not expected_gpu_name))
            or not isinstance(token, str) or not _TOKEN.fullmatch(token)
            or not isinstance(expected_gpu_name, str)
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= 600):
        raise ValueError("invalid HTTP configuration")
    query_lock = Lock()
    cpu_preview_lock = Lock()
    benchmark_lock = Lock()
    snapshot_lock = Lock()
    check_lock = Lock()
    index_preflight_lock = Lock()
    coverage_lock = Lock()
    index_publication_lock = Lock()
    preview_lock = Lock()
    commit_lock = Lock()
    local_upload_lock = Lock()
    catalog_lock = Lock()
    candidate_preflight_lock = Lock()

    def catalog_backup_rows() -> list[dict[str, Any]]:
        directory = root
        if not directory.exists():
            return []
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("catalog backup directory must be private")
        rows = []
        for child in sorted(directory.iterdir(), key=lambda item: item.name):
            if not re.fullmatch(r"backup-[0-9a-f]{32}", child.name) or child.is_symlink() or not child.is_dir():
                continue
            manifest_path = child / "manifest.json"
            if manifest_path.is_symlink() or not manifest_path.is_file():
                continue
            raw = manifest_path.read_bytes()
            if len(raw) > 65536:
                continue
            manifest = json.loads(raw)
            if (manifest.get("schema") != "newera-train-catalog-backup-v1" or manifest.get("status") != "complete"
                    or manifest.get("file") != "catalog.sqlite"):
                continue
            rows.append({"backup_id": child.name, "manifest_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                         "bytes": manifest.get("bytes"), "generation": manifest.get("generation"),
                         "scope": manifest.get("scope"), "current_authorization": "not_evaluated"})
        return rows

    async def catalog_backups(request: Request) -> Response:
        return JSONResponse({"schema": "newera-catalog-backup-list-v1", "catalog_configured": catalog.is_file(),
                             "backups": await run_in_threadpool(catalog_backup_rows)})

    async def catalog_backup_start(request: Request) -> Response:
        body = await _body(request)
        run_id = body.get("run_id")
        if set(body) != {"run_id"} or not isinstance(run_id, str) or not _ID.fullmatch(run_id):
            raise ValueError("invalid backup run identity")
        if not catalog_lock.acquire(blocking=False):
            return JSONResponse({"error": "catalog_operation_busy"}, status_code=409)
        try:
            result = await run_in_threadpool(service.submit_catalog_backup, journal_path=root / "catalog-jobs.sqlite",
                run_id=run_id, artifact_dir=root, destination_name="backup-" + run_id, database=catalog,
                budget_seconds=300, max_bytes=8 * 1024**3)
        finally:
            catalog_lock.release()
        return JSONResponse({"schema": "newera-catalog-backup-job-v1", **result})

    async def catalog_restore_start(request: Request) -> Response:
        body = await _body(request)
        backup_id, run_id, anchor = body.get("backup_id"), body.get("run_id"), body.get("manifest_sha256")
        if (set(body) != {"backup_id", "run_id", "manifest_sha256"} or not isinstance(backup_id, str)
                or not re.fullmatch(r"backup-[0-9a-f]{32}", backup_id) or not isinstance(run_id, str)
                or not _ID.fullmatch(run_id) or not isinstance(anchor, str) or not re.fullmatch(r"[0-9a-f]{64}", anchor)):
            raise ValueError("invalid restore reference")
        row = next((item for item in await run_in_threadpool(catalog_backup_rows)
                    if item["backup_id"] == backup_id and item["manifest_sha256"] == anchor), None)
        if row is None:
            raise PermissionError("backup manifest anchor is stale")
        if not catalog_lock.acquire(blocking=False):
            return JSONResponse({"error": "catalog_operation_busy"}, status_code=409)
        try:
            result = await run_in_threadpool(service.submit_catalog_restore, journal_path=root / "catalog-jobs.sqlite",
                run_id=run_id, artifact_dir=root, destination_name="quarantine-" + run_id,
                bundle=root / backup_id, expected_manifest_sha256=anchor,
                budget_seconds=300, max_bytes=8 * 1024**3, reconcile_database=catalog)
        finally:
            catalog_lock.release()
        return JSONResponse({"schema": "newera-catalog-restore-job-v1", "activation": "not_performed",
                             "current_authorization": "rechecked_during_restore", **result})

    async def catalog_restore_compare(request: Request) -> Response:
        body = await _body(request)
        backup_id, quarantine_id, anchor = body.get("backup_id"), body.get("quarantine_id"), body.get("manifest_sha256")
        if (set(body) != {"backup_id", "quarantine_id", "manifest_sha256"}
                or not isinstance(backup_id, str) or not re.fullmatch(r"backup-[0-9a-f]{32}", backup_id)
                or not isinstance(quarantine_id, str) or not re.fullmatch(r"quarantine-[0-9a-f]{32}", quarantine_id)
                or not isinstance(anchor, str) or not re.fullmatch(r"[0-9a-f]{64}", anchor)):
            raise ValueError("invalid quarantine comparison reference")
        row = next((item for item in await run_in_threadpool(catalog_backup_rows)
                    if item["backup_id"] == backup_id and item["manifest_sha256"] == anchor), None)
        if row is None:
            raise PermissionError("backup manifest anchor is stale")
        result = await run_in_threadpool(service.inspect_audit_catalog_quarantine, catalog,
            root / quarantine_id, expected_manifest_sha256=anchor)
        return JSONResponse({"schema": "newera-catalog-quarantine-compare-v1", "activation": "not_performed",
                             **result})

    async def catalog_job_status(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid catalog job identity")
        from ..jobs.store import JobStore
        journal = JobStore(root / "catalog-jobs.sqlite")
        try:
            observation = journal.recover(run_id)
            row = journal.db.execute("SELECT result_json FROM jobs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise FileNotFoundError(run_id)
            receipt = json.loads(row["result_json"]) if row["result_json"] else None
        finally:
            journal.close()
        return JSONResponse({"schema": "newera-catalog-job-status-v1", "run_id": run_id,
                             "observation": observation, "receipt": receipt})

    async def page(request: Request) -> Response:
        html, csp = document()
        return HTMLResponse(html, headers={"Content-Security-Policy": csp, "Referrer-Policy": "no-referrer"})

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "live", "query_readiness": "not_checked"})

    async def observe_admission(lock: Lock, name: str, inspect: Any, **kwargs: Any) -> dict[str, Any]:
        """Observe one admission under its usual locks without reserving work."""
        if not lock.acquire(blocking=False):
            return {"status": "busy"}
        fd = None
        try:
            fd = os.open(root / name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("admission lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"status": "busy"}
            return await run_in_threadpool(inspect, **kwargs)
        finally:
            if fd is not None:
                os.close(fd)
            lock.release()

    async def readiness(request: Request) -> Response:
        query = await observe_admission(query_lock, ".query.lock", service.inspect_query_admission,
                                        journal_path=root / "jobs.sqlite", artifact_dir=root)
        checks = await observe_admission(check_lock, ".snapshot-check.lock", service.inspect_snapshot_check_admission,
                                         artifact_dir=root)
        previews = await observe_admission(preview_lock, ".import-preview.lock", service.inspect_snapshot_check_admission,
                                           artifact_dir=root, journal_name="import-preview-jobs.sqlite")
        commits = await observe_admission(commit_lock, ".import-commit.lock", service.inspect_snapshot_check_admission,
                                          artifact_dir=root, journal_name="import-commit-jobs.sqlite")
        preflights = await observe_admission(index_preflight_lock, ".index-preflight.lock",
                                             service.inspect_snapshot_check_admission, artifact_dir=root,
                                             journal_name="index-preflight-jobs.sqlite")
        publications = await observe_admission(index_publication_lock, ".index-publication.lock",
                                               service.inspect_snapshot_check_admission, artifact_dir=root,
                                               journal_name="index-publication-jobs.sqlite")
        return JSONResponse({"schema": "newera-local-admission-observation-v1", "query": query,
                             "snapshot_checks": checks, "import_previews": previews, "import_commits": commits,
                             "index_preflights": preflights, "index_publications": publications,
                             "snapshot_scope": "not_checked", "gpu": "not_checked",
                             "validity": "point_in_time_not_reserved"})

    async def discover(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"dataset_id", "limit", "cursor", "active_only", "new_only", "source_family", "language"} or not isinstance(body.get("dataset_id"), str):
            raise ValueError("invalid scope request")
        if (not isinstance(body.get("active_only", False), bool)
                or not isinstance(body.get("new_only", False), bool)
                or (body.get("active_only", False) and body.get("new_only", False))):
            raise ValueError("scope modes are mutually exclusive booleans")
        result = await run_in_threadpool(service.discover_scoped_audit_records, body["dataset_id"],
            limit=body.get("limit", 16), cursor=body.get("cursor"), active_only=body.get("active_only", False),
            new_only=body.get("new_only", False), source_family=body.get("source_family"),
            language=body.get("language"))
        return JSONResponse(result)

    async def local_collections(request: Request) -> Response:
        workspace = current_runtime_context().require_project_root()
        return JSONResponse(await run_in_threadpool(local_upload.collections, workspace))

    async def local_extractors(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(local_upload.capabilities))

    async def local_table(request: Request) -> Response:
        from ..search.preview import read_table

        body = await _body(request)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(read_table, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def local_table_rows(request: Request) -> Response:
        from ..search.preview import search_table_rows

        body = await _body(request)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(search_table_rows, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def local_table_evidence(request: Request) -> Response:
        from ..search.table_evidence import build_cells

        body = await _body(request)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(build_cells, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def local_documents(request: Request) -> Response:
        if not local_upload_lock.acquire(blocking=False):
            return JSONResponse({"error": "local_upload_busy"}, status_code=409)
        try:
            body = await _body(request, max_bytes=2 * 1024 * 1024)
            workspace = current_runtime_context().require_project_root()
            command = local_upload.apply if request.url.path.endswith("/apply") else local_upload.review
            return JSONResponse(await run_in_threadpool(command, workspace, catalog, body))
        except local_upload.StaleUpload:
            return JSONResponse({"error": "local_upload_review_changed"}, status_code=409)
        except ValueError as error:
            return JSONResponse({"error": "invalid_local_upload", "detail": str(error)}, status_code=422)
        finally:
            local_upload_lock.release()

    async def source_coverage(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"dataset_id", "limit", "cursor"} or not isinstance(body.get("dataset_id"), str):
            raise ValueError("invalid source coverage request")
        result = await run_in_threadpool(service.summarize_audit_source_coverage, body["dataset_id"],
                                         limit=body.get("limit", 100), cursor=body.get("cursor"))
        return JSONResponse(result)

    async def source_coverage_run(request: Request) -> Response:
        body = await _body(request)
        run_id, dataset = body.get("run_id"), body.get("dataset_id")
        resume = body.get("resume_run_id")
        merging = "boundaries" in body or "shard_run_ids" in body
        planning = "target_records" in body
        if (set(body) - {"run_id", "dataset_id", "resume_run_id", "max_pages", "id_after", "id_through",
                        "boundaries", "shard_run_ids", "target_records"}
                or not isinstance(run_id, str) or not _ID.fullmatch(run_id)
                or not isinstance(dataset, str) or not 1 <= len(dataset) <= 512
                or (resume is not None and (not isinstance(resume, str) or not _ID.fullmatch(resume)))
                or (merging and (set(body) != {"run_id", "dataset_id", "boundaries", "shard_run_ids"}
                    or not isinstance(body["boundaries"], list) or not 1 <= len(body["boundaries"]) <= 63
                    or any(not isinstance(value, str) or not 1 <= len(value) <= 512 for value in body["boundaries"])
                    or not isinstance(body["shard_run_ids"], list)
                    or len(body["shard_run_ids"]) != len(body["boundaries"]) + 1
                    or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in body["shard_run_ids"])))
                or (planning and (set(body) != {"run_id", "dataset_id", "target_records"}
                    or type(body["target_records"]) is not int or not 1 <= body["target_records"] <= 102400))
                or any(value is not None and (not isinstance(value, str) or not 1 <= len(value) <= 512)
                       for value in (body.get("id_after"), body.get("id_through")))):
            raise ValueError("invalid coverage job request")
        if not coverage_lock.acquire(blocking=False):
            return JSONResponse({"error": "coverage_busy"}, status_code=409)
        fd = None
        try:
            fd = os.open(root / ".source-coverage.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("coverage lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "coverage_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission, artifact_dir=root,
                                                 journal_name="source-coverage-jobs.sqlite")
            if admission["status"] != "ready":
                return JSONResponse({"error": "coverage_busy" if admission["status"] == "busy"
                                     else "coverage_recovery_required", "admission": admission}, status_code=409)
            if planning:
                result = await run_in_threadpool(service.submit_source_coverage_plan, artifact_dir=root,
                    dataset_id=dataset, run_id=run_id, target_records=body["target_records"],
                    budget_seconds=min(budget_seconds, 300))
            elif merging:
                result = await run_in_threadpool(service.submit_source_coverage_merge, artifact_dir=root,
                    dataset_id=dataset, run_id=run_id, boundaries=body["boundaries"],
                    shard_run_ids=body["shard_run_ids"], budget_seconds=min(budget_seconds, 300))
            else:
                result = await run_in_threadpool(service.submit_source_coverage_job, artifact_dir=root,
                    dataset_id=dataset, run_id=run_id, resume_run_id=resume, max_pages=body.get("max_pages", 100),
                    id_after=body.get("id_after"), id_through=body.get("id_through"),
                    budget_seconds=min(budget_seconds, 300))
            return JSONResponse(result)
        finally:
            if fd is not None:
                os.close(fd)
            coverage_lock.release()

    async def source_coverage_status(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid coverage job ID")
        return JSONResponse(await run_in_threadpool(service.inspect_source_coverage_job, artifact_dir=root, run_id=run_id))

    async def source_coverage_plan_read(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid coverage plan job ID")
        return JSONResponse(await run_in_threadpool(service.read_source_coverage_plan, artifact_dir=root, run_id=run_id))

    async def source_coverage_restore(request: Request) -> Response:
        body = await _body(request)
        if (set(body) != {"plan_run_id", "shard_run_ids"} or not isinstance(body["plan_run_id"], str)
                or not _ID.fullmatch(body["plan_run_id"]) or not isinstance(body["shard_run_ids"], list)
                or not 1 <= len(body["shard_run_ids"]) <= 64
                or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in body["shard_run_ids"])):
            raise ValueError("invalid coverage restore request")
        return JSONResponse(await run_in_threadpool(service.restore_source_coverage_prefix, artifact_dir=root,
            plan_run_id=body["plan_run_id"], shard_run_ids=body["shard_run_ids"]))

    async def source_coverage_candidates(request: Request) -> Response:
        body = await _body(request)
        before = body.get("before")
        if (set(body) - {"plan_run_id", "before", "limit"} or not isinstance(body.get("plan_run_id"), str)
                or not _ID.fullmatch(body["plan_run_id"])
                or (before is not None and (not isinstance(before, str) or not _ID.fullmatch(before)))):
            raise ValueError("invalid coverage candidate request")
        return JSONResponse(await run_in_threadpool(service.discover_source_coverage_candidates, artifact_dir=root,
            plan_run_id=body["plan_run_id"], before=before, limit=body.get("limit", 16)))

    async def source_coverage_jobs(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"before", "limit"}:
            raise ValueError("invalid coverage job page")
        return JSONResponse(await run_in_threadpool(service.list_source_coverage_jobs, artifact_dir=root,
                                                     before=body.get("before"), limit=body.get("limit", 16)))

    async def import_sources(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"dataset_id", "limit", "cursor", "expected_manifest_sha256"} or not isinstance(body.get("dataset_id"), str):
            raise ValueError("invalid import source request")
        result = await run_in_threadpool(service.inspect_import_sources, body["dataset_id"],
            limit=body.get("limit", 16), cursor=body.get("cursor", 0),
            expected_manifest_sha256=body.get("expected_manifest_sha256"))
        return JSONResponse(result)

    async def import_preview(request: Request) -> Response:
        body = await _body(request)
        preview_id, dataset, source_ref, manifest = (body.get(key) for key in
                                                      ("preview_id", "dataset_id", "source_ref", "manifest_sha256"))
        if (set(body) != {"preview_id", "dataset_id", "source_ref", "manifest_sha256"}
                or not isinstance(preview_id, str) or not _ID.fullmatch(preview_id)
                or not isinstance(dataset, str) or not 1 <= len(dataset) <= 512
                or not isinstance(source_ref, str) or not _TOKEN.fullmatch(source_ref)
                or not isinstance(manifest, str) or not _TOKEN.fullmatch(manifest)):
            raise ValueError("invalid import preview request")
        if not preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "import_preview_busy"}, status_code=409)
        fd = None
        try:
            fd = os.open(root / ".import-preview.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("preview lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "import_preview_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission,
                artifact_dir=root, journal_name="import-preview-jobs.sqlite")
            if admission["status"] != "ready":
                return JSONResponse({"error": "import_preview_busy" if admission["status"] == "busy"
                                     else "import_preview_recovery_required", "admission": admission}, status_code=409)
            result = await run_in_threadpool(service.submit_import_preview, artifact_dir=root, preview_id=preview_id,
                dataset_id=dataset, source_ref=source_ref, manifest_sha256=manifest,
                budget_seconds=min(budget_seconds, 60))
            if result["state"] == "succeeded":
                result = await run_in_threadpool(service.inspect_import_preview, artifact_dir=root, preview_id=preview_id)
            return JSONResponse(result)
        finally:
            if fd is not None:
                os.close(fd)
            preview_lock.release()

    async def import_preview_status(request: Request) -> Response:
        preview_id = request.path_params["preview_id"]
        if not _ID.fullmatch(preview_id):
            raise ValueError("invalid import preview identity")
        result = await run_in_threadpool(service.inspect_import_preview, artifact_dir=root, preview_id=preview_id)
        return JSONResponse(result)

    async def run_import_commit(operation: Any, *, commit_id: str, **kwargs: Any) -> Response:
        if not commit_lock.acquire(blocking=False):
            return JSONResponse({"error": "import_commit_busy"}, status_code=409)
        fd = None
        try:
            fd = os.open(root / ".import-commit.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("import lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "import_commit_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission,
                artifact_dir=root, journal_name="import-commit-jobs.sqlite")
            if admission["status"] != "ready":
                return JSONResponse({"error": "import_commit_busy" if admission["status"] == "busy"
                                     else "import_commit_recovery_required", "admission": admission}, status_code=409)
            result = await run_in_threadpool(operation, artifact_dir=root, commit_id=commit_id, **kwargs)
            if result["state"] == "succeeded":
                result = await run_in_threadpool(service.inspect_reviewed_import, artifact_dir=root, commit_id=commit_id)
            return JSONResponse(result)
        finally:
            if fd is not None:
                os.close(fd)
            commit_lock.release()

    async def import_commit(request: Request) -> Response:
        body = await _body(request)
        preview_id, commit_id = body.get("preview_id"), body.get("commit_id")
        if (set(body) != {"preview_id", "commit_id"} or not isinstance(preview_id, str) or not _ID.fullmatch(preview_id)
                or not isinstance(commit_id, str) or not _ID.fullmatch(commit_id)):
            raise ValueError("invalid reviewed import request")
        return await run_import_commit(service.submit_reviewed_import, preview_id=preview_id, commit_id=commit_id,
                                       budget_seconds=min(budget_seconds, 60))

    async def import_commit_status(request: Request) -> Response:
        commit_id = request.path_params["commit_id"]
        if not _ID.fullmatch(commit_id):
            raise ValueError("invalid import identity")
        result = await run_in_threadpool(service.inspect_reviewed_import, artifact_dir=root, commit_id=commit_id)
        return JSONResponse(result)

    async def import_replay(request: Request) -> Response:
        body = await _body(request)
        previous, commit_id = body.get("previous_commit_id"), body.get("commit_id")
        if (set(body) != {"previous_commit_id", "commit_id"} or not isinstance(previous, str) or not _ID.fullmatch(previous)
                or not isinstance(commit_id, str) or not _ID.fullmatch(commit_id) or previous == commit_id):
            raise ValueError("invalid import replay request")
        return await run_import_commit(service.replay_reviewed_import, previous_commit_id=previous, commit_id=commit_id)

    async def stage_snapshot(request: Request) -> Response:
        body = await _body(request)
        run_id, dataset, records = body.get("run_id"), body.get("dataset_id"), body.get("record_ids")
        if (set(body) != {"run_id", "dataset_id", "record_ids"} or not isinstance(run_id, str)
                or not _ID.fullmatch(run_id) or not isinstance(dataset, str) or not dataset or len(dataset) > 512
                or not isinstance(records, list) or not 1 <= len(records) <= 100
                or any(not isinstance(item, str) or not re.fullmatch(r"urn:newera:record:[0-9a-f]{64}", item)
                       for item in records) or len(set(records)) != len(records)):
            raise ValueError("invalid snapshot scope")
        if not snapshot_lock.acquire(blocking=False):
            return JSONResponse({"error": "snapshot_busy"}, status_code=409)
        lock_fd = None
        try:
            lock_fd = os.open(root / ".snapshot.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("snapshot lock must be private")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "snapshot_busy"}, status_code=409)
            journal = root / "snapshot-jobs.sqlite"
            if journal.is_symlink():
                raise PermissionError("snapshot journal must not be a symbolic link")
            scope_path = root / f"{run_id}.scope.json"
            fd = os.open(scope_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"dataset_ids": [dataset], "record_ids": sorted(records)}, stream, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            result = await run_in_threadpool(service.stage_scoped_snapshot, journal_path=journal, run_id=run_id,
                artifact_dir=root, output_name=f"{run_id}.snapshot.json", scope_path=scope_path,
                budget_seconds=budget_seconds)
            return JSONResponse({"run_id": run_id, "state": result["state"],
                                 "snapshot_status": result.get("snapshot_status")})
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            snapshot_lock.release()

    async def snapshot_status(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid snapshot run ID")
        result = await run_in_threadpool(service.inspect_staged_snapshot_job, journal_path=root / "snapshot-jobs.sqlite",
                                         run_id=run_id, artifact_dir=root)
        return JSONResponse({"run_id": run_id, **result})

    async def query_jobs(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"before", "limit"}:
            raise ValueError("invalid query job page")
        result = await run_in_threadpool(service.list_local_query_jobs, journal_path=root / "jobs.sqlite",
            artifact_dir=root, before=body.get("before"), limit=body.get("limit", 16))
        return JSONResponse(result)

    async def check_snapshot(request: Request) -> Response:
        body = await _body(request)
        run_id, check_id = body.get("run_id"), body.get("check_id", secrets.token_hex(16))
        if (set(body) not in ({"run_id"}, {"run_id", "check_id"}) or not isinstance(run_id, str)
                or not _ID.fullmatch(run_id) or not isinstance(check_id, str) or not _ID.fullmatch(check_id)):
            raise ValueError("invalid snapshot run ID")
        if not check_lock.acquire(blocking=False):
            return JSONResponse({"error": "snapshot_check_busy"}, status_code=409)
        lock_fd = None
        try:
            lock_fd = os.open(root / ".snapshot-check.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("snapshot check lock must be private")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "snapshot_check_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission, artifact_dir=root)
            if admission["status"] != "ready":
                return JSONResponse({"error": "snapshot_check_busy" if admission["status"] == "busy"
                                     else "snapshot_check_recovery_required", "admission": admission}, status_code=409)
            result = await run_in_threadpool(service.verify_staged_snapshot_scope,
                journal_path=root / "snapshot-jobs.sqlite", run_id=run_id, artifact_dir=root,
                check_id=check_id, budget_seconds=min(budget_seconds, 60))
            return JSONResponse(result)
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            check_lock.release()

    async def check_status(request: Request) -> Response:
        check_id = request.path_params["check_id"]
        if not _ID.fullmatch(check_id):
            raise ValueError("invalid snapshot check ID")
        result = await run_in_threadpool(service.inspect_snapshot_check, artifact_dir=root, check_id=check_id)
        return JSONResponse(result)

    async def index_preflight(request: Request) -> Response:
        body = await _body(request)
        run_id, check_id = body.get("run_id"), body.get("check_id")
        if (set(body) != {"run_id", "check_id"} or not isinstance(run_id, str) or not _ID.fullmatch(run_id)
                or not isinstance(check_id, str) or not _ID.fullmatch(check_id)):
            raise ValueError("invalid index preflight request")
        if not index_preflight_lock.acquire(blocking=False):
            return JSONResponse({"error": "index_preflight_busy"}, status_code=409)
        lock_fd = None
        try:
            lock_fd = os.open(root / ".index-preflight.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("index preflight lock must be private")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "index_preflight_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission, artifact_dir=root,
                                                 journal_name="index-preflight-jobs.sqlite")
            if admission["status"] != "ready":
                return JSONResponse({"error": "index_preflight_busy" if admission["status"] == "busy"
                                     else "index_preflight_recovery_required", "admission": admission}, status_code=409)
            result = await run_in_threadpool(service.submit_index_preflight, artifact_dir=root, run_id=run_id,
                                             check_id=check_id, budget_seconds=min(budget_seconds, 60))
            return JSONResponse(result)
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            index_preflight_lock.release()

    async def index_preflight_status(request: Request) -> Response:
        check_id = request.path_params["check_id"]
        if not _ID.fullmatch(check_id):
            raise ValueError("invalid index preflight ID")
        return JSONResponse(await run_in_threadpool(service.inspect_index_preflight,
                                                     artifact_dir=root, check_id=check_id))

    async def index_preflight_plan(request: Request) -> Response:
        body = await _body(request)
        check_id = body.get('check_id')
        if set(body) != {'check_id'} or not isinstance(check_id, str) or not _ID.fullmatch(check_id):
            raise ValueError('invalid index preflight plan request')
        return JSONResponse(await run_in_threadpool(service.plan_index_preflight_batches,
                                                     artifact_dir=root, check_id=check_id))

    async def index_preflight_plan_save(request: Request) -> Response:
        body = await _body(request)
        check_id = body.get('check_id')
        if set(body) != {'check_id'} or not isinstance(check_id, str) or not _ID.fullmatch(check_id):
            raise ValueError('invalid index batch plan save request')
        return JSONResponse(await run_in_threadpool(service.save_index_batch_plan, artifact_dir=root, check_id=check_id))

    async def index_preflight_plan_restore(request: Request) -> Response:
        body = await _body(request)
        plan_id = body.get('plan_id')
        if (set(body) != {'plan_id'} or not isinstance(plan_id, str)
                or re.fullmatch(r'urn:newera:index-preflight-batches:[0-9a-f]{64}', plan_id) is None):
            raise ValueError('invalid index batch plan restore request')
        return JSONResponse(await run_in_threadpool(service.restore_index_batch_plan, artifact_dir=root, plan_id=plan_id))

    async def index_preflight_plan_catalog(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {'after', 'limit'}:
            raise ValueError('invalid index batch plan catalog request')
        return JSONResponse(await run_in_threadpool(service.list_index_batch_plans, artifact_dir=root,
                                                     after=body.get('after'), limit=body.get('limit', 16)))

    async def index_preflight_plan_link(request: Request) -> Response:
        body = await _body(request)
        plan_id, batch_index, run_id = body.get('plan_id'), body.get('batch_index'), body.get('run_id')
        if (set(body) != {'plan_id', 'batch_index', 'run_id'} or not isinstance(plan_id, str)
                or re.fullmatch(r'urn:newera:index-preflight-batches:[0-9a-f]{64}', plan_id) is None
                or type(batch_index) is not int or not 0 <= batch_index < 16
                or not isinstance(run_id, str) or not _ID.fullmatch(run_id)):
            raise ValueError('invalid index batch publication link request')
        return JSONResponse(await run_in_threadpool(service.link_index_batch_publication, artifact_dir=root,
            plan_id=plan_id, batch_index=batch_index, run_id=run_id))

    async def index_preflight_jobs(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"before", "limit"}:
            raise ValueError("invalid index preflight page")
        return JSONResponse(await run_in_threadpool(service.list_index_preflights, artifact_dir=root,
                                                     before=body.get("before"), limit=body.get("limit", 16)))

    async def index_publication(request: Request) -> Response:
        body = await _body(request)
        if (set(body) != {"snapshot_run_id", "preflight_id", "run_id"}
                or any(not isinstance(body[key], str) or not _ID.fullmatch(body[key]) for key in body)):
            raise ValueError("invalid index publication request")
        if not index_publication_lock.acquire(blocking=False):
            return JSONResponse({"error": "index_publication_busy"}, status_code=409)
        fd = None
        try:
            fd = os.open(root / ".index-publication.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("index publication lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "index_publication_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_snapshot_check_admission, artifact_dir=root,
                                                 journal_name="index-publication-jobs.sqlite")
            if admission["status"] != "ready":
                return JSONResponse({"error": "index_publication_busy" if admission["status"] == "busy"
                                     else "index_publication_recovery_required", "admission": admission}, status_code=409)
            from ..jobs.supervisor import IndexPublicationBusy

            try:
                result = await run_in_threadpool(service.submit_index_publication, artifact_dir=root,
                    snapshot_run_id=body["snapshot_run_id"], preflight_id=body["preflight_id"], run_id=body["run_id"],
                    expected_gpu_name=expected_gpu_name, budget_seconds=budget_seconds)
            except IndexPublicationBusy:
                return JSONResponse({"error": "catalog_index_publication_busy", "run_id": body["run_id"]}, status_code=409)
            return JSONResponse(result)
        finally:
            if fd is not None:
                os.close(fd)
            index_publication_lock.release()

    async def index_publication_status(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid index publication ID")
        return JSONResponse(await run_in_threadpool(service.inspect_index_publication_job,
            journal_path=root / "index-publication-jobs.sqlite", artifact_dir=root, run_id=run_id))

    async def index_publication_scope(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _ID.fullmatch(run_id):
            raise ValueError("invalid index publication ID")
        return JSONResponse(await run_in_threadpool(service.published_index_scope, artifact_dir=root, run_id=run_id))

    async def index_publication_jobs(request: Request) -> Response:
        body = await _body(request)
        if set(body) - {"before", "limit"}:
            raise ValueError("invalid index publication job page")
        return JSONResponse(await run_in_threadpool(service.list_index_publication_jobs, artifact_dir=root,
                                                    before=body.get("before"), limit=body.get("limit", 16)))

    async def submit(request: Request) -> Response:
        if snapshot is None:
            return JSONResponse({"error": "hybrid_snapshot_not_configured"}, status_code=422)
        body = await _body(request)
        request_id, query, selected_run = body.get("request_id"), body.get("request"), body.get("snapshot_run_id")
        if (set(body) not in ({"request_id", "request"}, {"request_id", "request", "snapshot_run_id"})
                or (selected_run is not None and (not isinstance(selected_run, str) or not _ID.fullmatch(selected_run)))
                or ("snapshot_run_id" in body and selected_run is None)
                or not isinstance(request_id, str) or not _ID.fullmatch(request_id)
                or not isinstance(query, dict) or set(query) - _REQUEST_FIELDS
                or type(query.get("tantivy_recall", False)) is not bool
                or not isinstance(query.get("query"), str) or not query["query"].strip()):
            raise ValueError("invalid query request")
        if query.get("tantivy_recall") and find_spec("tantivy") is None:
            return JSONResponse({"error": "tantivy_not_installed"}, status_code=422)
        if not query_lock.acquire(blocking=False):
            return JSONResponse({"error": "query_busy"}, status_code=409)
        lock_fd = None
        try:
            lock_fd = os.open(root / ".query.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            lock_info = os.fstat(lock_fd)
            if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_uid != os.getuid() or lock_info.st_mode & 0o077:
                raise PermissionError("query lock must be private and owned by the current user")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "query_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_query_admission,
                                                journal_path=root / "jobs.sqlite", artifact_dir=root)
            if admission["status"] != "ready":
                return JSONResponse({"error": "query_busy" if admission["status"] == "busy"
                                     else "query_recovery_required", "admission": admission}, status_code=409)
            selected_snapshot = snapshot
            if selected_run is not None:
                checked = await run_in_threadpool(service.inspect_staged_snapshot_job,
                    journal_path=root / "snapshot-jobs.sqlite", run_id=selected_run, artifact_dir=root)
                if checked.get("state") != "succeeded" or checked.get("snapshot_status") != "staged_unverified":
                    raise PermissionError("snapshot is not a completed staged artifact")
                if "expected_snapshot_id" in query and query["expected_snapshot_id"] != checked["snapshot_id"]:
                    raise PermissionError("query snapshot identity does not match its receipt")
                query = {**query, "expected_snapshot_id": checked["snapshot_id"]}
                selected_snapshot = root / f"{selected_run}.snapshot.json"
            payload = json.dumps(query, ensure_ascii=False, allow_nan=False) + "\n"
            input_digests = await run_in_threadpool(service.reserve_query_intent, journal_path=root / "jobs.sqlite", artifact_dir=root,
                run_id=request_id, request_bytes=payload.encode("utf-8"), snapshot_path=selected_snapshot,
                snapshot_run_id=selected_run)
            request_path = root / f"{request_id}.request.json"
            fd = os.open(request_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            result = await run_in_threadpool(service.submit_scoped_query, journal_path=root / "jobs.sqlite",
                run_id=request_id, artifact_dir=root, output_name=f"{request_id}.result.json", snapshot_path=selected_snapshot,
                request_path=request_path, expected_gpu_name=expected_gpu_name, budget_seconds=budget_seconds,
                input_digests=input_digests)
            return JSONResponse({"request_id": request_id, **result})
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            query_lock.release()

    async def resume_query(request: Request) -> Response:
        if snapshot is None:
            return JSONResponse({"error": "hybrid_snapshot_not_configured"}, status_code=422)
        body = await _body(request)
        request_id = body.get("request_id")
        if set(body) != {"request_id"} or not isinstance(request_id, str) or not _ID.fullmatch(request_id):
            raise ValueError("invalid query identity")
        if not query_lock.acquire(blocking=False):
            return JSONResponse({"error": "query_busy"}, status_code=409)
        lock_fd = None
        try:
            lock_fd = os.open(root / ".query.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("query lock must be private")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "query_busy"}, status_code=409)
            admission = await run_in_threadpool(service.inspect_query_admission,
                                                journal_path=root / "jobs.sqlite", artifact_dir=root)
            if admission["status"] != "ready":
                return JSONResponse({"error": "query_busy" if admission["status"] == "busy"
                                     else "query_recovery_required", "admission": admission}, status_code=409)
            selected_snapshot, request_path, input_digests, adopt_queued = await run_in_threadpool(service.verify_orphan_query_resume,
                journal_path=root / "jobs.sqlite", artifact_dir=root, run_id=request_id, startup_snapshot=snapshot)
            result = await run_in_threadpool(service.submit_scoped_query, journal_path=root / "jobs.sqlite",
                run_id=request_id, artifact_dir=root, output_name=f"{request_id}.result.json",
                snapshot_path=selected_snapshot, request_path=request_path, expected_gpu_name=expected_gpu_name,
                budget_seconds=budget_seconds, input_digests=input_digests, adopt_queued=adopt_queued)
            return JSONResponse({"request_id": request_id, **result})
        finally:
            if lock_fd is not None:
                os.close(lock_fd)
            query_lock.release()

    async def preview_evidence(request: Request) -> Response:
        from ...runtime.context import current_runtime_context
        from ..search.preview import search

        body = await _body(request)
        if body.get("tantivy_recall") is True and find_spec("tantivy") is None:
            return JSONResponse({"error": "tantivy_not_installed"}, status_code=422)
        if body.get("bm25s_recall") is True and find_spec("bm25s") is None:
            return JSONResponse({"error": "bm25s_not_installed"}, status_code=422)
        if body.get("fuzzy_lookup") is True and find_spec("rapidfuzz") is None:
            return JSONResponse({"error": "rapidfuzz_not_installed"}, status_code=422)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(search, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def cpu_lab(request: Request) -> Response:
        from ...runtime.context import current_runtime_context
        from ..search.cpu_lab import assess, engine_names

        body = await _body(request, max_bytes=128 * 1024)
        for engine in engine_names(body):
            if engine != "sqlite" and find_spec(engine) is None:
                return JSONResponse({"error": f"{engine}_not_installed"}, status_code=422)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(assess, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def verify_evidence_pack(request: Request) -> Response:
        from ...runtime.context import current_runtime_context
        from ..search.evidence_pack import verify

        body = await _body(request, max_bytes=128 * 1024)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(verify, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def research_query(request: Request) -> Response:
        from ...runtime.context import current_runtime_context
        from ..search.research import replay, run

        body = await _body(request, max_bytes=384 * 1024)
        is_replay = request.url.path.endswith("/replay")
        options = body.get("plan", {}) if is_replay else body
        if not isinstance(options, dict):
            raise ValueError("invalid research plan")
        if options.get("engine") in ("bm25s", "hybrid") and find_spec("bm25s") is None:
            return JSONResponse({"error": "bm25s_not_installed"}, status_code=422)
        if options.get("diversity", 0) and find_spec("pyversity") is None:
            return JSONResponse({"error": "pyversity_not_installed"}, status_code=422)
        if not cpu_preview_lock.acquire(blocking=False):
            return JSONResponse({"error": "cpu_preview_busy"}, status_code=409)
        try:
            workspace = current_runtime_context().require_project_root()
            return JSONResponse(await run_in_threadpool(replay if is_replay else run, workspace, catalog, body))
        finally:
            cpu_preview_lock.release()

    async def read(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, _output = _publication_reference(root, body, extra=set())
        data = await run_in_threadpool(service.read_scoped_query_by_publication,
                                       publication_id, artifact_root=root)
        return Response(data, media_type="application/json")

    async def compare_queries(request: Request) -> Response:
        from ..search.comparison import compare
        from ..search.judgments import review

        body = await _body(request)
        is_review = request.url.path == "/v1/query/review"
        extra = {"cutoff", "grades"} if is_review else set()
        fields = {"baseline", "candidate"}
        if (set(body) - fields - extra or not fields <= set(body)
                or any(not isinstance(body[ref], dict) for ref in fields)):
            raise ValueError("comparison requires two publication references")
        baseline = _publication_reference(root, body["baseline"], extra=set())[1]
        candidate = _publication_reference(root, body["candidate"], extra=set())[1]
        if baseline == candidate:
            raise ValueError("select two distinct publications")

        def compare_authorized() -> dict:
            left = json.loads(service.read_scoped_query_by_publication(baseline, artifact_root=root))
            right = json.loads(service.read_scoped_query_by_publication(candidate, artifact_root=root))
            summary = review(left, right, body) if is_review else compare(left, right)
            return {**summary, "baseline_publication_id": baseline, "candidate_publication_id": candidate}

        return JSONResponse(await run_in_threadpool(compare_authorized))

    async def benchmark_queries(request: Request) -> Response:
        from ..search.benchmark import external_check, summarize, validate
        from ..search.judgments import review

        body = await _body(request, max_bytes=128 * 1024)
        cases, cutoff, min_delta, min_coverage = validate(body)
        cross_check = body.get("external_check", False)
        if cross_check and find_spec("ir_measures") is None:
            return JSONResponse({"error": "ir_measures_not_installed"}, status_code=422)
        references = [(_publication_reference(root, case["baseline"], extra=set())[1],
                       _publication_reference(root, case["candidate"], extra=set())[1]) for case in cases]
        if any(left == right for left, right in references):
            raise ValueError("each comparison needs two distinct publications")
        if not benchmark_lock.acquire(blocking=False):
            return JSONResponse({"error": "benchmark_busy"}, status_code=409)

        def run() -> dict:
            results = []
            for case, (baseline, candidate) in zip(cases, references, strict=True):
                left = json.loads(service.read_scoped_query_by_publication(baseline, artifact_root=root))
                right = json.loads(service.read_scoped_query_by_publication(candidate, artifact_root=root))
                scores = review(left, right, {"grades": case["grades"], "cutoff": cutoff})
                results.append({**scores, "tag": case.get("tag", "overall"),
                                "baseline_publication_id": baseline, "candidate_publication_id": candidate})
            report = summarize(results, cutoff, min_delta, min_coverage)
            if cross_check:
                report["external_check"] = external_check(report)
            return report

        try:
            return JSONResponse(await run_in_threadpool(run))
        finally:
            benchmark_lock.release()

    async def dossier(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={"include_history"})
        history = body.get("include_history", False)
        if not isinstance(history, bool):
            raise ValueError("include_history must be boolean")
        result = await run_in_threadpool(service.inspect_scoped_query_dossier, output,
                                         publication_id=publication_id, include_history=history)
        return JSONResponse(result)

    async def lineage(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={"record_id", "max_hops", "max_nodes"})
        record_id = body.get("record_id")
        if not isinstance(record_id, str) or not 1 <= len(record_id) <= 512:
            raise ValueError("invalid record identity")
        result = await run_in_threadpool(service.inspect_scoped_query_lineage, output, record_id,
            publication_id=publication_id, max_hops=body.get("max_hops", 3), max_nodes=body.get("max_nodes", 100))
        return JSONResponse(result)

    async def python_relation(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body,
            extra={'source_record_id', 'target_record_id', 'source_symbol', 'target_symbol', 'allow_scoped_target'})
        source_id, target_id = body.get('source_record_id'), body.get('target_record_id')
        source_symbol, target_symbol = body.get('source_symbol'), body.get('target_symbol')
        allow_scoped_target = body.get('allow_scoped_target', False)
        if (any(not isinstance(value, str) or not 1 <= len(value) <= 512
                for value in (source_id, target_id, source_symbol, target_symbol)) or source_id == target_id
                or not isinstance(allow_scoped_target, bool)):
            raise ValueError('invalid cross-record relation request')
        result = await run_in_threadpool(service.inspect_scoped_query_python_relation, output, source_id, target_id,
            publication_id=publication_id, source_symbol=source_symbol, target_symbol=target_symbol,
            allow_scoped_target=allow_scoped_target)
        return JSONResponse(result)

    async def python_fragments(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={'record_id', 'symbol', 'limit', 'allow_scoped_record'})
        record_id, symbol, limit = body.get('record_id'), body.get('symbol'), body.get('limit', 50)
        allow_scoped_record = body.get('allow_scoped_record', False)
        if (not isinstance(record_id, str) or not 1 <= len(record_id) <= 512 or type(limit) is not int
                or not isinstance(allow_scoped_record, bool)
                or not 1 <= limit <= 100 or (symbol is not None and (not isinstance(symbol, str)
                    or not 1 <= len(symbol) <= 512 or any(not part.isidentifier() for part in symbol.split('.'))))):
            raise ValueError('invalid Python fragment request')
        result = await run_in_threadpool(service.inspect_scoped_query_python_fragments, output, record_id,
                                         publication_id=publication_id, symbol=symbol, limit=limit,
                                         allow_scoped_record=allow_scoped_record)
        return JSONResponse(result)

    async def code_symbols(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={'record_id', 'graph_name', 'prefix', 'limit'})
        record_id, graph_name = body.get('record_id'), body.get('graph_name', 'epsilongraph_code.sqlite')
        prefix, limit = body.get('prefix', ''), body.get('limit', 50)
        if (not isinstance(record_id, str) or not 1 <= len(record_id) <= 512
                or not isinstance(graph_name, str)
                or re.fullmatch(r'(?:epsilongraph_code|candidate-code-graph-[A-Za-z0-9_-]{1,80})\.sqlite', graph_name) is None
                or not isinstance(prefix, str) or len(prefix) > 512
                or type(limit) is not int or not 1 <= limit <= 50):
            raise ValueError('invalid code symbol discovery request')
        result = await run_in_threadpool(service.discover_scoped_query_code_symbols, output, record_id,
            publication_id=publication_id, graph_name=graph_name, prefix=prefix, limit=limit)
        return JSONResponse(result)

    async def code_graph(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={'bindings', 'expected_projection_sha256', 'graph_name'})
        bindings, expected = body.get('bindings'), body.get('expected_projection_sha256')
        graph_name = body.get('graph_name', 'epsilongraph_code.sqlite')
        if (not isinstance(bindings, list) or not 1 <= len(bindings) <= 100
                or any(not isinstance(item, dict) or set(item) != {'symbol', 'record_id'}
                       or any(not isinstance(value, str) or not 1 <= len(value) <= 512 for value in item.values())
                       for item in bindings)
                or len({item['symbol'] for item in bindings}) != len(bindings)
                or not isinstance(graph_name, str)
                or re.fullmatch(r'(?:epsilongraph_code|candidate-code-graph-[A-Za-z0-9_-]{1,80})\.sqlite', graph_name) is None
                or (expected is not None and (not isinstance(expected, str)
                    or re.fullmatch(r'[0-9a-f]{64}', expected) is None))):
            raise ValueError('invalid code graph request')
        result = await run_in_threadpool(service.inspect_scoped_query_code_graph, output, bindings,
            publication_id=publication_id, expected_projection_sha256=expected, graph_name=graph_name)
        return JSONResponse(result)

    async def evidence(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={"spans"})
        spans = body.get("spans")
        if not isinstance(spans, list) or len(spans) > 50:
            raise ValueError("invalid evidence spans")
        result = await run_in_threadpool(service.verify_scoped_query_evidence, output, spans,
                                         publication_id=publication_id)
        return JSONResponse(result)

    async def evidence_bundle(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(
            root, body, extra={"claims", "spans", "syntactic_relations", "capability_metric_links"}
        )
        claims, spans = body.get("claims"), body.get("spans")
        relations = body.get("syntactic_relations", [])
        metric_links = body.get("capability_metric_links", [])
        if not isinstance(claims, list) or len(claims) > 50 or not isinstance(spans, list) or len(spans) > 50:
            raise ValueError("invalid evidence bundle claim or span count")
        if (not isinstance(relations, list) or len(relations) > 50
                or any(not isinstance(item, dict) or set(item) != {
                    "source_record_id", "target_record_id", "source_symbol", "target_symbol"}
                    or any(not isinstance(value, str) or not value for value in item.values()) for item in relations)):
            raise ValueError("invalid evidence bundle syntactic relations")
        result = await run_in_threadpool(service.build_scoped_query_evidence_bundle, output,
            publication_id=publication_id, claims=claims, span_requests=spans,
            syntactic_relation_requests=relations, capability_metric_links=metric_links)
        return JSONResponse(result)

    async def context(request: Request) -> Response:
        from ..search.symbol import is_symbol_literal

        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={"chunk_id", "radius", "offset", "assemble", "definition_symbol", "fit_budget"})
        chunk_id, radius, offset = body.get("chunk_id"), body.get("radius", 1), body.get("offset", 0)
        assemble, symbol, fit_budget = body.get("assemble", False), body.get("definition_symbol"), body.get("fit_budget", False)
        if (not isinstance(chunk_id, str) or not chunk_id or len(chunk_id) > 512
                or isinstance(radius, bool) or not isinstance(radius, int) or not 0 <= radius <= 32
                or isinstance(offset, bool) or not isinstance(offset, int) or not -1_000_000 <= offset <= 1_000_000
                or not isinstance(assemble, bool) or not isinstance(fit_budget, bool)
                or (symbol is not None and (not assemble or not is_symbol_literal(symbol)))):
            raise ValueError("invalid context request")
        result = await run_in_threadpool(service.inspect_scoped_query_context, output, chunk_id,
                                         publication_id=publication_id, radius=radius, offset=offset,
                                         assemble=assemble, definition_symbol=symbol, fit_budget=fit_budget)
        return JSONResponse(result)

    async def focus(request: Request) -> Response:
        body = await _body(request)
        request_id, publication_id, output = _publication_reference(root, body, extra={"record_ids"})
        record_ids = body.get("record_ids")
        if not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 512:
            raise ValueError("invalid focus records")
        result = await run_in_threadpool(service.prepare_scoped_query_focus, output, root / f"{request_id}.request.json",
                                         record_ids, publication_id=publication_id)
        return JSONResponse(result)

    async def exclude(request: Request) -> Response:
        body = await _body(request)
        request_id, publication_id, output = _publication_reference(root, body, extra={"record_ids"})
        record_ids = body.get("record_ids")
        if not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 100:
            raise ValueError("invalid exclusion records")
        result = await run_in_threadpool(service.prepare_scoped_query_exclusion, output, root / f"{request_id}.request.json",
                                         record_ids, publication_id=publication_id)
        return JSONResponse(result)

    async def candidates(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra=set())
        result = await run_in_threadpool(service.build_scoped_query_candidates, output, publication_id=publication_id)
        return JSONResponse(result)

    async def publish_candidates(request: Request) -> Response:
        body = await _body(request)
        _, publication_id, output = _publication_reference(root, body, extra={"candidate_id"})
        candidate_id = body.get("candidate_id")
        if not isinstance(candidate_id, str) or not _ID.fullmatch(candidate_id):
            raise ValueError("invalid candidate identity")
        result = await run_in_threadpool(service.publish_scoped_query_candidates, output,
            root / f"{candidate_id}.candidates.json", publication_id=publication_id)
        return JSONResponse({"candidate_id": candidate_id, **result})

    async def candidate_status(request: Request) -> Response:
        body = await _body(request)
        candidate_id, receipt_id, manifest = _candidate_reference(root, body)
        result = await run_in_threadpool(service.reconcile_scoped_query_candidates, manifest, receipt_id=receipt_id)
        return JSONResponse({"candidate_id": candidate_id, **result})

    async def candidate_read(request: Request) -> Response:
        body = await _body(request)
        _, receipt_id, manifest = _candidate_reference(root, body)
        data = await run_in_threadpool(service.read_scoped_query_candidates, manifest, receipt_id=receipt_id)
        return Response(data, media_type="application/json")

    async def candidate_training_preflight(request: Request) -> Response:
        body = await _body(request)
        if set(body) != {"candidate_id", "receipt_id", "route_id"}:
            raise ValueError("invalid candidate training preflight request")
        candidate_id, receipt_id, manifest = _candidate_reference(root, {
            "candidate_id": body.get("candidate_id"), "receipt_id": body.get("receipt_id")})
        route_id = body.get("route_id")
        if not isinstance(route_id, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", route_id):
            raise ValueError("invalid training route identity")
        if not candidate_preflight_lock.acquire(blocking=False):
            return JSONResponse({"error": "candidate_training_preflight_busy"}, status_code=409)
        fd = None
        try:
            fd = os.open(root / ".candidate-training-preflight.lock",
                         os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("candidate training preflight lock must be private")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return JSONResponse({"error": "candidate_training_preflight_busy"}, status_code=409)
            result = await run_in_threadpool(service.inspect_scoped_candidate_training_preflight, manifest,
                                             receipt_id=receipt_id, route_id=route_id)
            return JSONResponse({"candidate_id": candidate_id, **result})
        finally:
            if fd is not None:
                os.close(fd)
            candidate_preflight_lock.release()

    async def status(request: Request) -> Response:
        request_id = request.path_params["request_id"]
        if not _ID.fullmatch(request_id):
            raise ValueError("invalid query identity")
        try:
            result = await run_in_threadpool(service.inspect_scoped_query_job, journal_path=root / "jobs.sqlite",
                                             run_id=request_id, output_path=root / f"{request_id}.result.json")
            if result.get("state") == "queued":
                try:
                    detail = await run_in_threadpool(service.inspect_orphan_query_intent,
                        journal_path=root / "jobs.sqlite", artifact_dir=root, run_id=request_id)
                    result.update(detail)
                except (FileNotFoundError, FileExistsError):
                    pass
        except service.QueryJobNotFound:
            result = await run_in_threadpool(service.inspect_orphan_query_intent, journal_path=root / "jobs.sqlite",
                                             artifact_dir=root, run_id=request_id)
        return JSONResponse({"request_id": request_id, **result})

    app = Starlette(debug=False, routes=[Route("/", page, methods=["GET"]), Route("/v1/health", health, methods=["GET"]),
        Route("/v1/readiness", readiness, methods=["GET"]),
        Route("/v1/catalog/backups", catalog_backups, methods=["GET"]),
        Route("/v1/catalog/backup", catalog_backup_start, methods=["POST"]),
        Route("/v1/catalog/restore", catalog_restore_start, methods=["POST"]),
        Route("/v1/catalog/restore/compare", catalog_restore_compare, methods=["POST"]),
        Route("/v1/catalog/jobs/{run_id}", catalog_job_status, methods=["GET"]),
        Route("/v1/scope", discover, methods=["POST"]), Route("/v1/scope/coverage", source_coverage, methods=["POST"]),
        Route("/v1/scope/coverage/run", source_coverage_run, methods=["POST"]),
        Route("/v1/scope/coverage/restore", source_coverage_restore, methods=["POST"]),
        Route("/v1/scope/coverage/candidates", source_coverage_candidates, methods=["POST"]),
        Route("/v1/scope/coverage/jobs", source_coverage_jobs, methods=["POST"]),
        Route("/v1/scope/coverage/jobs/{run_id}/plan", source_coverage_plan_read, methods=["GET"]),
        Route("/v1/scope/coverage/jobs/{run_id}", source_coverage_status, methods=["GET"]),
        Route("/v1/local-upload/capabilities", local_extractors, methods=["GET"]),
        Route("/v1/query/table", local_table, methods=["POST"]),
        Route("/v1/query/table/rows", local_table_rows, methods=["POST"]),
        Route("/v1/query/table/evidence", local_table_evidence, methods=["POST"]),
        Route("/v1/local-upload/collections", local_collections, methods=["GET"]),
        Route("/v1/local-upload/review", local_documents, methods=["POST"]),
        Route("/v1/local-upload/apply", local_documents, methods=["POST"]),
        Route("/v1/import/sources", import_sources, methods=["POST"]),
        Route("/v1/import/preview", import_preview, methods=["POST"]),
        Route("/v1/import/preview/{preview_id}", import_preview_status, methods=["GET"]),
        Route("/v1/import/commit", import_commit, methods=["POST"]),
        Route("/v1/import/commit/{commit_id}", import_commit_status, methods=["GET"]),
        Route("/v1/import/replay", import_replay, methods=["POST"]),
        Route("/v1/snapshots", stage_snapshot, methods=["POST"]),
        Route("/v1/snapshots/status/{run_id}", snapshot_status, methods=["GET"]),
        Route("/v1/snapshots/check", check_snapshot, methods=["POST"]),
        Route("/v1/snapshots/check-status/{check_id}", check_status, methods=["GET"]),
        Route("/v1/index/preflight", index_preflight, methods=["POST"]),
        Route("/v1/index/preflight/plan", index_preflight_plan, methods=["POST"]),
        Route("/v1/index/preflight/plan/save", index_preflight_plan_save, methods=["POST"]),
        Route("/v1/index/preflight/plan/restore", index_preflight_plan_restore, methods=["POST"]),
        Route("/v1/index/preflight/plan/catalog", index_preflight_plan_catalog, methods=["POST"]),
        Route("/v1/index/preflight/plan/link", index_preflight_plan_link, methods=["POST"]),
        Route("/v1/index/preflight/jobs", index_preflight_jobs, methods=["POST"]),
        Route("/v1/index/preflight/{check_id}", index_preflight_status, methods=["GET"]),
        Route("/v1/index/publication", index_publication, methods=["POST"]),
        Route("/v1/index/publication/jobs", index_publication_jobs, methods=["POST"]),
        Route("/v1/index/publication/{run_id}/scope", index_publication_scope, methods=["GET"]),
        Route("/v1/index/publication/{run_id}", index_publication_status, methods=["GET"]),
        Route("/v1/query/preview", preview_evidence, methods=["POST"]),
        Route("/v1/query/cpu-lab", cpu_lab, methods=["POST"]),
        Route("/v1/query/research", research_query, methods=["POST"]),
        Route("/v1/query/research/replay", research_query, methods=["POST"]),
        Route("/v1/query/verify-evidence-pack", verify_evidence_pack, methods=["POST"]),
        Route("/v1/query", submit, methods=["POST"]), Route("/v1/query/resume", resume_query, methods=["POST"]),
        Route("/v1/query/jobs", query_jobs, methods=["POST"]),
        Route("/v1/query/status/{request_id}", status, methods=["GET"]),
        Route("/v1/query/read", read, methods=["POST"]), Route("/v1/query/dossier", dossier, methods=["POST"]),
        Route("/v1/query/compare", compare_queries, methods=["POST"]),
        Route("/v1/query/review", compare_queries, methods=["POST"]),
        Route("/v1/query/benchmark", benchmark_queries, methods=["POST"]),
        Route("/v1/query/lineage", lineage, methods=["POST"]), Route("/v1/query/evidence", evidence, methods=["POST"]),
        Route("/v1/query/evidence-bundle", evidence_bundle, methods=["POST"]),
        Route("/v1/query/context", context, methods=["POST"]),
        Route("/v1/query/python-fragments", python_fragments, methods=["POST"]),
        Route("/v1/query/python-relation", python_relation, methods=["POST"]),
        Route("/v1/query/code-symbols", code_symbols, methods=["POST"]),
        Route("/v1/query/code-graph", code_graph, methods=["POST"]),
        Route("/v1/query/focus", focus, methods=["POST"]), Route("/v1/query/exclude", exclude, methods=["POST"]),
        Route("/v1/query/candidates", candidates, methods=["POST"]),
        Route("/v1/query/candidates/publish", publish_candidates, methods=["POST"]),
        Route("/v1/candidates/status", candidate_status, methods=["POST"]),
        Route("/v1/candidates/read", candidate_read, methods=["POST"]),
        Route("/v1/candidates/training-preflight", candidate_training_preflight, methods=["POST"])])

    async def guard(request: Request, call_next):
        headers = request.scope.get("headers", [])
        auth = [value for key, value in headers if key.lower() == b"authorization"]
        hosts = [value for key, value in headers if key.lower() == b"host"]
        origins = [value for key, value in headers if key.lower() == b"origin"]
        try:
            address = ipaddress.ip_address(request.client.host if request.client else "")
        except ValueError:
            address = None
        host = hosts[0].decode("ascii", errors="ignore") if len(hosts) == 1 else ""
        same_origin = not origins or (len(origins) == 1 and origins[0] == ("http://" + host).encode("ascii"))
        static_page = request.method == "GET" and request.url.path == "/"
        authorized = len(auth) == 1 and hmac.compare_digest(auth[0], ("Bearer " + token).encode("ascii"))
        if (address is None or not address.is_loopback or not re.fullmatch(r"127\.0\.0\.1(?::[0-9]{1,5})?", host)
                or not same_origin or (not static_page and not authorized)):
            response = JSONResponse({"error": "request_denied"}, status_code=403)
        else:
            try:
                response = await call_next(request)
            except OverflowError:
                response = JSONResponse({"error": "request_too_large"}, status_code=413)
            except FileExistsError:
                response = JSONResponse({"error": "request_id_exists"}, status_code=409)
            except FileNotFoundError:
                response = JSONResponse({"error": "not_found"}, status_code=404)
            except QueuedContractMismatch:
                response = JSONResponse({"error": "queued_contract_changed"}, status_code=409)
            except service.ImportAlreadyReserved as error:
                response = JSONResponse({"error": "import_preview_already_reserved", "commit_id": error.commit_id}, status_code=409)
            except PermissionError:
                response = JSONResponse({"error": "authorization_or_freshness_failed"}, status_code=403)
            except (ValueError, UnicodeError, json.JSONDecodeError):
                response = JSONResponse({"error": "invalid_request"}, status_code=400)
            except (sqlite3.Error, OSError, RuntimeError):
                response = JSONResponse({"error": "operation_unavailable"}, status_code=503)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=guard)
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="published hybrid snapshot (optional for CPU evidence preview)")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--expected-gpu-name", default="")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--budget-seconds", type=float, default=90)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.snapshot is not None and not args.expected_gpu_name:
        parser.error("--expected-gpu-name is required when --snapshot is supplied")
    app = create_app(artifact_dir=args.artifact_dir, snapshot_path=args.snapshot,
                     token=_private_token(args.token_file), expected_gpu_name=args.expected_gpu_name,
                     budget_seconds=args.budget_seconds)
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, proxy_headers=False,
                access_log=False, log_level="warning", limit_concurrency=16, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
