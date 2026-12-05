"""Train-only, bounded audit snapshot that never opens evaluation payloads."""

from __future__ import annotations

import ast
import base64
import binascii
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable

from ...policy.contract import AccessDecision, Purpose, decide_access, local_reviewer_id
from ...provenance.identity import canonical_json, stable_id
from ...provenance.records import chunk_record
from ...provenance.snapshot import sha256_file
from ...runtime.context import RuntimeContext, current_runtime_context
from ...runtime.store import GovernanceStore
from ..index.fts import catalog_generation_filter
from ..search.dependencies import FIXED_INPUTS

SCHEMA = "newera-scoped-audit-snapshot-v1"
SCOPED_QUERY_MAX_RECORDS = 512
MODEL_CONFIG = "project/configs/data/governance_rag_models.json"
RESEARCH_ONLY_PREFIX = "src/newera/nlp_flow/components/research/training/data/governance/rag7/research/"
UI_STYLE_PATH = "src/newera/nlp_flow/components/research/training/data/governance/product/graph/ui.py"


def _ui_style_fence(raw: bytes) -> dict[str, str] | None:
    """Hash exact UI source bytes except the single static STYLE literal."""
    try:
        module = ast.parse(raw.decode("utf-8"))
        assignments = [node for node in module.body if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == "STYLE"]
        stores = [node for node in ast.walk(module) if isinstance(node, ast.Name)
                  and node.id == "STYLE" and isinstance(node.ctx, ast.Store)]
        if len(assignments) != 1 or len(stores) != 1:
            return None
        value = assignments[0].value
        if not isinstance(value, ast.Constant) or type(value.value) is not str or value.end_lineno is None:
            return None
        lines = raw.splitlines(keepends=True)
        start = sum(len(line) for line in lines[:value.lineno - 1]) + value.col_offset
        end = sum(len(line) for line in lines[:value.end_lineno - 1]) + value.end_col_offset
        if not 0 <= start < end <= len(raw):
            return None
        normalized = raw[:start] + b"<newera-static-style-literal>" + raw[end:]
        return {"version": "ui-style-literal-v1", "sha256": hashlib.sha256(normalized).hexdigest()}
    except (SyntaxError, UnicodeError, ValueError, RecursionError):
        return None


def _ui_assets_fence(raw: bytes) -> dict[str, str] | None:
    """Bind Python logic while separating three static presentation resources."""
    try:
        module = ast.parse(raw.decode('utf-8'))
        names = {'STYLE', 'SCRIPT', 'MARKUP'}
        assignments = {name: [] for name in names}
        for node in module.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
                assignments[node.targets[0].id].append(node.value)
        stores = [node.id for node in ast.walk(module) if isinstance(node, ast.Name)
                  and node.id in names and isinstance(node.ctx, ast.Store)]
        if any(len(assignments[name]) != 1 or stores.count(name) != 1 for name in names):
            return None
        lines = raw.splitlines(keepends=True)
        spans = []
        for name in names:
            value = assignments[name][0]
            if not isinstance(value, ast.Constant) or type(value.value) is not str or value.end_lineno is None:
                return None
            start = sum(len(line) for line in lines[:value.lineno - 1]) + value.col_offset
            end = sum(len(line) for line in lines[:value.end_lineno - 1]) + value.end_col_offset
            if not 0 <= start < end <= len(raw):
                return None
            spans.append((start, end, name))
        normalized = raw
        for start, end, name in sorted(spans, reverse=True):
            normalized = normalized[:start] + f'<newera-static-{name.lower()}-literal>'.encode() + normalized[end:]
        return {'version': 'ui-static-assets-v1', 'sha256': hashlib.sha256(normalized).hexdigest()}
    except (SyntaxError, UnicodeError, ValueError, RecursionError):
        return None


def _bounded_bytes(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("metadata file exceeds its size limit")
    return data


def _load_audit_import_grant(root: Path, dataset_id: str, reviewer_id: str) -> tuple[Any, ...]:
    """Read and validate the shared registry-bound audit grant contract."""
    registry_path = _relative_file(root, FIXED_INPUTS[0])
    registry_bytes = _bounded_bytes(registry_path, 8 * 1024 * 1024)
    registry = json.loads(registry_bytes)
    datasets = registry.get("datasets") if isinstance(registry, dict) else None
    if not isinstance(datasets, list):
        raise ValueError("registry has no dataset list")
    matches = [item for item in datasets if isinstance(item, dict) and item.get("id") == dataset_id]
    if len(matches) != 1 or matches[0].get("layer") == "evaluation_only":
        raise PermissionError("dataset is missing, duplicated, or evaluation-only")
    dataset = matches[0]
    reference = dataset.get("local_review_grant")
    if (not isinstance(reference, dict) or not isinstance(reference.get("path"), str)
            or not isinstance(reference.get("sha256"), str)):
        raise PermissionError("dataset has no bound local review grant")
    grant_path = _relative_file(root, reference["path"])
    grant_bytes = _bounded_bytes(grant_path, 1024 * 1024)
    grant_digest = hashlib.sha256(grant_bytes).hexdigest()
    if grant_digest != reference["sha256"]:
        raise PermissionError("local review grant digest differs from the registry")
    grant = json.loads(grant_bytes)
    if (not isinstance(grant, dict) or grant.get("dataset_id") != dataset_id
            or grant.get("content_access") != "local_review_only"
            or grant.get("content_access") != dataset.get("content_access")
            or grant.get("access_valid_until") != dataset.get("access_valid_until")
            or grant.get("allowed_purposes") != [Purpose.AUDIT_CONTENT_REVIEW.value]
            or not isinstance(grant.get("grant_evidence"), str) or not grant["grant_evidence"]):
        raise PermissionError("grant does not authorize this dataset for local audit review")
    initial_decision = decide_access(grant, {}, Purpose.AUDIT_CONTENT_REVIEW, reviewer_id=reviewer_id).require()
    return registry_path, registry_bytes, grant_path, grant_bytes, grant_digest, grant, initial_decision


def _audit_source_manifest_ref(root: Path, dataset_id: str, grant_digest: str,
                               grant: dict[str, Any]) -> tuple[dict[str, str] | None, bool]:
    """Resolve a source manifest bound either by the grant or by a registry sidecar.

    The sidecar form keeps an already-issued grant immutable. Its manifest must
    explicitly bind the exact grant digest; the registry snapshot binds the
    sidecar path and digest. Legacy grant-bound manifests remain supported.
    """
    if isinstance(grant.get("source_manifest"), dict):
        return grant["source_manifest"], False
    registry = json.loads(_bounded_bytes(_relative_file(root, FIXED_INPUTS[0]), 8 * 1024 * 1024))
    datasets = registry.get("datasets") if isinstance(registry, dict) else None
    matches = [item for item in datasets or [] if isinstance(item, dict) and item.get("id") == dataset_id]
    if len(matches) != 1:
        raise PermissionError("dataset source manifest binding is missing or ambiguous")
    reference = matches[0].get("audit_source_manifest")
    if reference is None:
        return None, False
    if (not isinstance(reference, dict) or not isinstance(reference.get("path"), str)
            or not isinstance(reference.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])):
        raise PermissionError("invalid registry audit source manifest binding")
    manifest_path = _relative_file(root, reference["path"])
    manifest = json.loads(_bounded_bytes(manifest_path, 1024 * 1024))
    if (not isinstance(manifest, dict) or manifest.get("grant_sha256") != grant_digest
            or manifest.get("dataset_id") != dataset_id):
        raise PermissionError("audit source manifest does not bind the active grant")
    return {"path": reference["path"], "sha256": reference["sha256"]}, True


def _import_source_ref(dataset_id: str, manifest_sha256: str, source_path: str, source_sha256: str) -> str:
    return hashlib.sha256(canonical_json({"dataset_id": dataset_id, "manifest_sha256": manifest_sha256,
                                          "source_path": source_path, "source_sha256": source_sha256})).hexdigest()


def _prepare_train_import(root: Path, *, dataset_id: str, source_path: str, reviewer_id: str,
                          expected_manifest_sha256: str | None = None) -> tuple[
    dict[str, Any], list[tuple[dict[str, Any], AccessDecision, list[dict[str, Any]]]], Callable[[], None]
]:
    """Validate a registry-bound audit source and prepare bounded in-memory records.

    The dataset grant must bind a v1 audit-source manifest; it must assert the
    exact source file is exclusively train. This validates that assertion, not
    the external authority or the correctness of upstream split labelling.
    """
    root = root.resolve(strict=True)
    if not isinstance(dataset_id, str) or not dataset_id or not isinstance(source_path, str) or not source_path:
        raise ValueError("dataset and source path are required")
    (registry_path, registry_bytes, grant_path, grant_bytes, grant_digest, grant,
     initial_decision) = _load_audit_import_grant(root, dataset_id, reviewer_id)
    manifest_ref, sidecar_bound = _audit_source_manifest_ref(root, dataset_id, grant_digest, grant)
    if (not isinstance(manifest_ref, dict) or not isinstance(manifest_ref.get("path"), str)
            or not isinstance(manifest_ref.get("sha256"), str)):
        raise PermissionError("grant or registry does not bind a source manifest")
    manifest_path = _relative_file(root, manifest_ref["path"])
    manifest_bytes = _bounded_bytes(manifest_path, 1024 * 1024)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_digest != manifest_ref["sha256"]:
        raise PermissionError("source manifest digest differs from the grant")
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise PermissionError("source manifest changed before preview")
    manifest = json.loads(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-audit-source-manifest-v1"
            or manifest.get("dataset_id") != dataset_id or not isinstance(manifest.get("files"), list)):
        raise ValueError("invalid audit source manifest")
    if sidecar_bound and manifest.get("grant_sha256") != grant_digest:
        raise PermissionError("source manifest grant binding changed")
    source = _relative_file(root, source_path)
    entries = manifest["files"]
    if (len(entries) > 1000 or any(not isinstance(item, dict) or not isinstance(item.get("path"), str)
                                   for item in entries)):
        raise ValueError("invalid or oversized audit source manifest")
    matching = [entry for entry in entries if _relative_file(root, entry["path"]) == source]
    if (len(matching) != 1 or matching[0].get("split") != "train" or matching[0].get("format") != "jsonl"
            or not isinstance(matching[0].get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", matching[0]["sha256"])):
        raise PermissionError("source must be uniquely bound as a train JSONL file with a digest")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(source, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 16 * 1024 * 1024:
            raise ValueError("source must be a regular file no larger than 16 MiB")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    def identity(item: os.stat_result) -> tuple[int, int, int, int, int]:
        return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns
    if len(data) > 16 * 1024 * 1024 or identity(before) != identity(after) or identity(after) != identity(source.stat()):
        raise PermissionError("source changed while being read")
    source_digest = hashlib.sha256(data).hexdigest()
    if source_digest != matching[0]["sha256"]:
        raise PermissionError("source digest differs from the manifest")
    record_ids = set()
    prepared = []
    chunks_count = 0
    for number, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        if number > 1000 or len(line) > 1024 * 1024:
            raise ValueError("source exceeds the line or per-line size limit")
        record = json.loads(line)
        if not isinstance(record, dict) or record.get("dataset_id") != dataset_id or record.get("split") != "train":
            raise PermissionError("source row is outside the manifest dataset/train scope")
        record.update(source_grant_evidence=grant["grant_evidence"], source_grant_sha256=grant_digest,
                      content_access=grant["content_access"], access_valid_until=grant["access_valid_until"],
                      dataset_access_valid_until=grant["access_valid_until"])
        chunks = chunk_record(record, kind=record.get("chunk_kind", "document"))
        decision = decide_access(record, {}, Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=reviewer_id).require()
        if record["id"] in record_ids:
            raise ValueError("source contains duplicate record identities")
        record_ids.add(record["id"])
        prepared.append((record, decision, chunks))
        chunks_count += len(chunks)
    if not record_ids:
        raise ValueError("source has no records")
    def recheck() -> None:
        final_decision = decide_access(grant, {}, Purpose.AUDIT_CONTENT_REVIEW, reviewer_id=reviewer_id).require()
        if (final_decision.policy_version != initial_decision.policy_version
                or identity(source.stat()) != identity(after)
                or _bounded_bytes(registry_path, 8 * 1024 * 1024) != registry_bytes
                or _bounded_bytes(grant_path, 1024 * 1024) != grant_bytes
                or _bounded_bytes(manifest_path, 1024 * 1024) != manifest_bytes):
            raise PermissionError("source authorization changed during preview or commit")

    recheck()
    report = {"schema": "newera-audit-import-preview-v1", "status": "validated", "dataset_id": dataset_id,
              "split": "train", "purpose": Purpose.AUDIT_CONTENT_REVIEW.value, "record_count": len(record_ids),
              "chunk_count": chunks_count, "record_ids": sorted(record_ids), "source_sha256": source_digest,
              "source_ref": _import_source_ref(dataset_id, manifest_digest, matching[0]["path"], source_digest),
              "manifest_sha256": manifest_digest, "grant_sha256": grant_digest,
              "registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
              "policy_version": initial_decision.policy_version, "training_eligibility": "not_evaluated",
              "committed": False}
    return report, prepared, recheck


def preview_train_import(root: Path, *, dataset_id: str, source_path: str, reviewer_id: str,
                         expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Validate an audit source without writing records or returning text."""
    report, _, _ = _prepare_train_import(root, dataset_id=dataset_id, source_path=source_path, reviewer_id=reviewer_id,
                                        expected_manifest_sha256=expected_manifest_sha256)
    return report


def inspect_import_source_declarations(root: Path, *, dataset_id: str, reviewer_id: str,
                                       limit: int = 16, cursor: int = 0,
                                       expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    """List authorized train source declarations without opening any source payload.

    These are manifest declarations, not previewed or approved imports. In
    particular, source aliases and content hashes are checked by preview later.
    """
    if (not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 512
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50
            or isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= 1000
            or (expected_manifest_sha256 is not None and (not isinstance(expected_manifest_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256)))
            or (cursor > 0 and expected_manifest_sha256 is None)):
        raise ValueError("invalid import source declaration page")
    root = root.resolve(strict=True)
    (registry_path, registry_bytes, grant_path, grant_bytes, _, grant,
     initial) = _load_audit_import_grant(root, dataset_id, reviewer_id)
    grant_digest = hashlib.sha256(grant_bytes).hexdigest()
    ref, sidecar_bound = _audit_source_manifest_ref(root, dataset_id, grant_digest, grant)
    manifest_path = None
    manifest_bytes = None
    manifest_digest = None
    declarations = []
    if ref is None:
        status = "manifest_unbound"
    else:
        if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str)
                or not isinstance(ref.get("sha256"), str)):
            raise PermissionError("invalid source manifest binding")
        manifest_path = _relative_file(root, ref["path"])
        manifest_bytes = _bounded_bytes(manifest_path, 1024 * 1024)
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_digest != ref["sha256"]:
            raise PermissionError("source manifest digest differs from its registry/grant binding")
        manifest = json.loads(manifest_bytes)
        if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-audit-source-manifest-v1"
                or manifest.get("dataset_id") != dataset_id or not isinstance(manifest.get("files"), list)
                or len(manifest["files"]) > 1000):
            raise ValueError("invalid audit source manifest")
        if sidecar_bound and manifest.get("grant_sha256") != grant_digest:
            raise PermissionError("source manifest grant binding changed")
        for item in manifest["files"]:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError("invalid audit source declaration")
            if item.get("split") != "train" or item.get("format") != "jsonl":
                continue
            path, digest = item["path"], item.get("sha256")
            if (not path or len(path) > 4096 or any(ord(c) < 32 for c in path)
                    or Path(path).is_absolute() or ".." in Path(path).parts
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("invalid train source declaration")
            source_ref = _import_source_ref(dataset_id, manifest_digest, path, digest)
            declarations.append({"source_ref": source_ref, "source_path": path, "sha256": digest})
        status = "manifest_bound"
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise PermissionError("import source manifest changed between pages")
    final = decide_access(grant, {}, Purpose.AUDIT_CONTENT_REVIEW, reviewer_id=reviewer_id).require()
    if (initial.policy_version != final.policy_version or _bounded_bytes(registry_path, 8 * 1024 * 1024) != registry_bytes
            or _bounded_bytes(grant_path, 1024 * 1024) != grant_bytes
            or (manifest_path is not None and _bounded_bytes(manifest_path, 1024 * 1024) != manifest_bytes)):
        raise PermissionError("source authorization changed during declaration inspection")
    if cursor > len(declarations):
        raise ValueError("import source cursor is outside this manifest")
    end = min(len(declarations), cursor + limit)
    return {"schema": "newera-audit-import-source-declarations-v1", "dataset_id": dataset_id,
            "status": status, "sources": declarations[cursor:end], "next_cursor": end if end < len(declarations) else None,
            "source_count": len(declarations), "manifest_sha256": manifest_digest,
            "source_content": "not_checked", "preview": "not_performed",
            "training_eligibility": "not_evaluated"}


class _CatalogDatabaseBusy(RuntimeError):
    """A cooperating catalog writer already holds this database inode."""


@contextmanager
def _catalog_database_lease(database: Path, expected_identity: dict[str, int] | None):
    """Fence cooperating local writers, including paths hard-linked to the same inode."""
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
    if expected_identity is None:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError("import database must be a regular file")
        identity = {"device": info.st_dev, "inode": info.st_ino}
        if expected_identity is not None and identity != expected_identity:
            raise PermissionError("import database identity changed")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise _CatalogDatabaseBusy("another writer holds the catalog database lease") from error
        def recheck_identity() -> None:
            current = os.stat(path, follow_symlinks=False)
            if not stat.S_ISREG(current.st_mode) or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                raise PermissionError("import database identity changed during commit")
        recheck_identity()
        yield recheck_identity
    finally:
        os.close(fd)


def commit_train_import(root: Path, database: Path, *, dataset_id: str, source_path: str, reviewer_id: str,
                        expected_preview: dict[str, Any], expected_database_identity: dict[str, int] | None = None) -> dict[str, Any]:
    """Revalidate a frozen preview and commit records independently and idempotently.

    A failure may follow a durable database commit, so partial results must be
    reconciled through idempotent replay; filesystem checks and SQLite are not atomic.
    """
    report, prepared, recheck = _prepare_train_import(root, dataset_id=dataset_id, source_path=source_path,
                                                     reviewer_id=reviewer_id)
    comparable = report if isinstance(expected_preview, dict) and "source_ref" in expected_preview else {
        key: value for key, value in report.items() if key != "source_ref"}
    if not isinstance(expected_preview, dict) or comparable != expected_preview:
        raise PermissionError("current source or authorization does not match the frozen preview")
    processed: list[str] = []
    try:
        with _catalog_database_lease(database, expected_database_identity) as recheck_database:
            recheck()
            recheck_database()
            with GovernanceStore(database) as store:
                for record, decision, chunks in prepared:
                    recheck_database()
                    recheck()
                    store.ingest_record(record, decision, chunks)
                    processed.append(record["id"])
                    recheck_database()
                    recheck()
                generation = store.generation()
    except _CatalogDatabaseBusy:
        return {"schema": "newera-audit-import-commit-v1", "status": "busy_not_started",
                "dataset_id": dataset_id, "processed_record_ids": [], "record_count": len(prepared),
                "recovery": "inspect the active catalog writer and submit a new supervised replay after it exits",
                "source_sha256": report["source_sha256"], "training_eligibility": "not_evaluated"}
    except (OSError, ValueError, PermissionError, RuntimeError, sqlite3.Error) as error:
        return {"schema": "newera-audit-import-commit-v1", "status": "partial_or_uncertain",
                "dataset_id": dataset_id, "processed_record_ids": processed, "record_count": len(prepared),
                "error_type": type(error).__name__, "recovery": "revalidate authorization and replay the frozen preview",
                "source_sha256": report["source_sha256"], "training_eligibility": "not_evaluated"}
    return {"schema": "newera-audit-import-commit-v1", "status": "committed", "dataset_id": dataset_id,
            "processed_record_ids": processed, "record_count": len(prepared), "generation": generation,
            "source_sha256": report["source_sha256"], "training_eligibility": "not_evaluated"}


def _relative_file(root: Path, name: str, *, context: RuntimeContext | None = None) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("snapshot dependency must be repository-relative")
    if context is None:
        context = current_runtime_context(cwd=root)
    if context.project_root is not None and root.resolve() == context.project_root.resolve():
        return context.resolve_project_path(relative, field="snapshot dependency")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("snapshot dependency escapes repository")
    return resolved


def inspect_route_declarations(root: Path, *, dataset_id: str, route_id: str) -> dict[str, Any]:
    """Explain a training route's registry declarations without opening any dataset artifacts."""
    if (not isinstance(dataset_id, str) or not dataset_id or len(dataset_id) > 512
            or not isinstance(route_id, str) or not route_id or len(route_id) > 128):
        raise ValueError("dataset and route identifiers are required")
    root = root.resolve(strict=True)
    registry_path = _relative_file(root, FIXED_INPUTS[0])
    raw = _bounded_bytes(registry_path, 8 * 1024 * 1024)
    registry = json.loads(raw)
    if not isinstance(registry, dict) or not isinstance(registry.get("datasets"), list):
        raise ValueError("registry dataset list is invalid")
    matches = [item for item in registry["datasets"] if isinstance(item, dict) and item.get("id") == dataset_id]
    routes = registry.get("routes")
    if len(matches) != 1 or not isinstance(routes, dict) or route_id not in routes:
        raise ValueError("dataset or route is missing or ambiguous")
    dataset, route = matches[0], routes[route_id]
    if (not isinstance(route, dict) or route.get("train_split") != "train" or route_id == "evaluation_only"
            or dataset.get("layer") == "evaluation_only"):
        raise PermissionError("route declarations require a training route and non-evaluation dataset")
    discovery = decide_access(dataset, {}, Purpose.METADATA_DISCOVERY)
    discovery.require()
    required, gates, declared = route.get("required_gates"), dataset.get("gates"), dataset.get("routes")
    evidence = dataset.get("gate_evidence", [])
    if (not isinstance(required, list) or not 1 <= len(required) <= 64
            or any(not isinstance(item, str) or not item or len(item) > 128 for item in required)
            or len(set(required)) != len(required) or not isinstance(gates, dict) or not isinstance(declared, dict)
            or not isinstance(evidence, list) or len(evidence) > 256 or any(not isinstance(item, dict) for item in evidence)):
        raise ValueError("route or dataset gate declarations are invalid")
    route_status = declared.get(route_id, "not_declared")
    if not isinstance(route_status, str) or len(route_status) > 128:
        raise ValueError("route declaration is invalid")
    checks = []
    for gate in required:
        state = gates.get(gate, "not_declared")
        if not isinstance(state, str) or len(state) > 128:
            raise ValueError("gate declaration is invalid")
        refs = []
        for entry in evidence:
            if entry.get("gate") != gate:
                continue
            path, pointer, digest = entry.get("path"), entry.get("pointer"), entry.get("sha256")
            valid_path = (isinstance(path, str) and 0 < len(path) <= 1024 and "\x00" not in path
                          and path not in {".", "./"} and not Path(path).is_absolute()
                          and ".." not in Path(path).parts)
            valid_pointer = (isinstance(pointer, str) and len(pointer) <= 1024 and (not pointer or pointer.startswith("/"))
                             and not re.search(r"~(?![01])", pointer))
            digest_state = ("not_declared" if digest is None else "declared" if isinstance(digest, str)
                            and re.fullmatch(r"[0-9a-f]{64}", digest) else "malformed")
            refs.append({"path": path if valid_path else None, "pointer": pointer if valid_pointer else None,
                         "path_syntax": "valid_relative" if valid_path else "invalid",
                         "pointer_syntax": "valid" if valid_pointer else "invalid",
                         "expected_value_declared": "equals" in entry, "sha256_declaration": digest_state})
        checks.append({"gate": gate, "declared_state": state, "evidence_references": refs})
    final = decide_access(dataset, {}, Purpose.METADATA_DISCOVERY)
    if (_bounded_bytes(registry_path, 8 * 1024 * 1024) != raw or not final.allowed
            or final.policy_version != discovery.policy_version):
        raise PermissionError("registry or metadata policy changed during route inspection")
    return {"schema": "newera-route-declarations-v1", "dataset_id": dataset_id, "route_id": route_id,
            "registry_sha256": hashlib.sha256(raw).hexdigest(), "policy_version": discovery.policy_version,
            "declared_route_state": route_status, "declared_content_access": dataset.get("content_access"),
            "required_gate_declarations": checks, "training_eligibility": "not_evaluated",
            "evidence_validation": "not_evaluated", "row_authorization": "not_evaluated",
            "limitations": ["registry declarations only; not an approval or permission to train",
                            "evidence, source files, row-level licenses and current route readiness are not checked"]}


def verify_known_loader_report(root: Path, *, dataset_id: str, route_id: str) -> dict[str, Any]:
    """Inspect the known code-pilot loader metadata report without opening corpus artifacts."""
    if dataset_id != "nlp_code_engineering_pilot_v5" or route_id != "causal_pretraining":
        raise ValueError("no reviewed loader-report recipe exists for this dataset and route")
    root = root.resolve(strict=True)
    declaration = inspect_route_declarations(root, dataset_id=dataset_id, route_id=route_id)
    registry_path = _relative_file(root, FIXED_INPUTS[0])
    raw_registry = _bounded_bytes(registry_path, 8 * 1024 * 1024)
    if hashlib.sha256(raw_registry).hexdigest() != declaration["registry_sha256"]:
        raise PermissionError("registry changed during loader report inspection")
    registry = json.loads(raw_registry)
    dataset = next(item for item in registry["datasets"] if isinstance(item, dict) and item.get("id") == dataset_id)
    declared_manifest = dataset.get("manifest")
    if (not isinstance(declared_manifest, str) or not declared_manifest or len(declared_manifest) > 1024
            or "\x00" in declared_manifest
            or Path(declared_manifest).is_absolute() or ".." in Path(declared_manifest).parts):
        raise ValueError("dataset manifest declaration is invalid")
    refs = [item for item in dataset.get("gate_evidence", []) if isinstance(item, dict) and item.get("gate") == "loader"]
    expected_path = ".data/training_data_catalog/reports/nlp_code_engineering_loader_preflight_v5.json"
    expected_status = "loader_preflight_passed_no_training_performed"
    if (len(refs) != 1 or refs[0].get("path") != expected_path or refs[0].get("pointer") != "/status"
            or refs[0].get("equals") != expected_status):
        raise PermissionError("loader evidence does not match the reviewed report recipe")
    report_path = _relative_file(root, expected_path)
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError("loader report must be a regular metadata file")
    raw = _bounded_bytes(report_path, 8192)
    observed_digest = hashlib.sha256(raw).hexdigest()
    expected_digest = refs[0].get("sha256")
    if expected_digest is not None and (not isinstance(expected_digest, str)
                                        or not re.fullmatch(r"[0-9a-f]{64}", expected_digest)
                                        or expected_digest != observed_digest):
        raise PermissionError("loader report digest does not match its registry declaration")
    report = json.loads(raw)
    expected_keys = {"status", "manifest", "pilot_status", "splits_opened", "test_split_opened", "batches"}
    batch_keys = {"split", "batch_shape", "token_min", "token_max", "families_present", "languages_present"}
    if (not isinstance(report, dict) or set(report) != expected_keys or report.get("test_split_opened") is not False
            or report.get("splits_opened") != ["train", "validation"]
            or not isinstance(report.get("manifest"), str) or len(report["manifest"]) > 1024
            or not isinstance(report.get("pilot_status"), str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", report["pilot_status"])
            or not isinstance(report.get("status"), str) or not isinstance(report.get("batches"), list)
            or len(report["batches"]) != 2 or any(not isinstance(item, dict) or set(item) != batch_keys
                                                   for item in report["batches"])
            or [item.get("split") for item in report["batches"]] != ["train", "validation"]):
        raise ValueError("loader report does not match the reviewed metadata schema")
    for batch in report["batches"]:
        shape = batch["batch_shape"]
        if (not isinstance(shape, list) or len(shape) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape)
                or shape[0] != 1
                or any(isinstance(batch[key], bool) or not isinstance(batch[key], int) for key in ("token_min", "token_max"))
                or batch["token_min"] < 0 or batch["token_max"] < batch["token_min"]
                or any(not isinstance(batch[key], list) or len(batch[key]) > 1024
                       or any(isinstance(value, bool) or not isinstance(value, int) for value in batch[key])
                       for key in ("families_present", "languages_present"))):
            raise ValueError("loader report has invalid batch metadata")
    if report["batches"][0]["batch_shape"] != report["batches"][1]["batch_shape"]:
        raise ValueError("loader report batch shapes differ across declared splits")
    final = inspect_route_declarations(root, dataset_id=dataset_id, route_id=route_id)
    if final != declaration or _bounded_bytes(report_path, 8192) != raw:
        raise PermissionError("loader report or registry changed during inspection")
    return {"schema": "newera-loader-report-inspection-v1", "dataset_id": dataset_id, "route_id": route_id,
            "gate": "loader", "report_path": expected_path, "report_sha256": observed_digest,
            "digest_binding": "registry_declared_match" if expected_digest is not None else "observed_only",
            "registry_sha256": declaration["registry_sha256"], "policy_version": declaration["policy_version"],
            "declared_status_matches": report["status"] == expected_status,
            "manifest_path_matches_registry": report["manifest"] == declared_manifest,
            "reported_pilot_status": report["pilot_status"],
            "reported_splits_opened": ["train", "validation"], "reported_test_split_opened": False,
            "producer_authenticity": "not_evaluated", "training_eligibility": "not_evaluated",
            "limitations": ["report self-assertions and shape only; producer execution and source payloads are not verified",
                            "a registry digest, when present, does not establish producer authenticity"]}


def _train_asset_stat(root: Path, name: str, expected_bytes: int | None) -> tuple[str, tuple[int, ...] | None]:
    """Inspect one declared train path without opening its contents or following symlinks."""
    path = root
    parts = Path(name).parts
    try:
        for index, part in enumerate(parts):
            path = path / part
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                return "symlink", None
            if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
                return "not_regular", None
        if not stat.S_ISREG(info.st_mode):
            return "not_regular", None
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode)
        if expected_bytes is not None and info.st_size != expected_bytes:
            return "size_mismatch", identity
        return "present", identity
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unavailable", None


def inspect_known_train_manifest(root: Path, *, dataset_id: str, route_id: str,
                                 check_file_metadata: bool = False, check_review_scope: bool = False) -> dict[str, Any]:
    """Inspect train-only metadata of the known pilot manifest, without opening split artifacts."""
    if not isinstance(check_file_metadata, bool) or not isinstance(check_review_scope, bool):
        raise ValueError("inspection options must be boolean")
    root = root.resolve(strict=True)
    loader = verify_known_loader_report(root, dataset_id=dataset_id, route_id=route_id)
    if not loader["manifest_path_matches_registry"] or not loader["declared_status_matches"]:
        raise PermissionError("loader report does not bind the declared dataset and status")
    name = ".data/nlp/pilot_code_engineering_v5/manifest.json"
    registry_path = _relative_file(root, FIXED_INPUTS[0])
    registry_raw = _bounded_bytes(registry_path, 8 * 1024 * 1024)
    if hashlib.sha256(registry_raw).hexdigest() != loader["registry_sha256"]:
        raise PermissionError("registry changed during train manifest inspection")
    registry = json.loads(registry_raw)
    dataset = next(item for item in registry["datasets"] if isinstance(item, dict) and item.get("id") == dataset_id)
    if dataset.get("manifest") != name:
        raise PermissionError("dataset does not bind the reviewed train manifest recipe")
    path = _relative_file(root, name)
    if path.is_symlink() or not path.is_file():
        raise ValueError("train manifest must be a regular metadata file")
    raw = _bounded_bytes(path, 1024 * 1024)
    grant_path = None
    grant_raw = None
    grant_decision = None
    grant_scope = None
    if check_review_scope:
        grant_ref = dataset.get("local_review_grant")
        if (not isinstance(grant_ref, dict) or not isinstance(grant_ref.get("path"), str)
                or not isinstance(grant_ref.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", grant_ref["sha256"])):
            raise PermissionError("dataset has no bound local review grant")
        grant_path = _relative_file(root, grant_ref["path"])
        grant_raw = _bounded_bytes(grant_path, 1024 * 1024)
        if hashlib.sha256(grant_raw).hexdigest() != grant_ref["sha256"]:
            raise PermissionError("review grant digest differs from registry")
        grant = json.loads(grant_raw)
        if (not isinstance(grant, dict) or grant.get("dataset_id") != dataset_id
                or grant.get("content_access") != dataset.get("content_access")
                or grant.get("access_valid_until") != dataset.get("access_valid_until")
                or not isinstance(grant.get("allowed_purposes"), list)
                or Purpose.AUDIT_CONTENT_REVIEW.value not in grant["allowed_purposes"]):
            raise PermissionError("review grant does not bind the dataset and audit purpose")
        grant_decision = decide_access(grant, {}, Purpose.AUDIT_CONTENT_REVIEW, reviewer_id=local_reviewer_id())
        grant_decision.require()
        scope = grant.get("source_scope_hashes")
        declared = scope.get("pilot_manifest_sha256") if isinstance(scope, dict) else None
        if not isinstance(declared, str) or not re.fullmatch(r"[0-9a-f]{64}", declared):
            raise ValueError("review grant lacks a valid pilot manifest digest")
        grant_scope = {"grant_sha256": grant_ref["sha256"], "manifest_sha256_matches_grant":
                       hashlib.sha256(raw).hexdigest() == declared, "grant_metadata_review_decision": "allowed",
                       "artifact_content_access": "not_evaluated", "training_use": "not_evaluated"}
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("status") != loader["reported_pilot_status"]
            or not isinstance(manifest.get("route_admission_granted"), bool)
            or not isinstance(manifest.get("training_weights_updated"), bool)
            or not isinstance(manifest.get("splits"), dict)):
        raise ValueError("pilot manifest status or structure is invalid")
    train = manifest["splits"].get("train")
    if not isinstance(train, dict) or not isinstance(train.get("groups"), dict) or not 1 <= len(train["groups"]) <= 128:
        raise ValueError("train group metadata is invalid")
    groups = train["groups"]
    expected_total = train.get("tokens")
    if isinstance(expected_total, bool) or not isinstance(expected_total, int) or expected_total < 0:
        raise ValueError("train token total is invalid")
    total = 0
    paths = set()
    asset_specs: list[tuple[str, str, str, int | None]] = []
    prefix = ".data/nlp/pilot_code_engineering_v5/train/"
    for group, item in groups.items():
        if not isinstance(group, str) or not group or len(group) > 256 or not isinstance(item, dict):
            raise ValueError("train group entry is invalid")
        tokens, byte_count = item.get("tokens"), item.get("data_bytes")
        if (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
                or isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count != tokens * 4):
            raise ValueError("train group token or byte declaration is invalid")
        for key in ("data_sha256", "source_index_sha256"):
            if not isinstance(item.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", item[key]):
                raise ValueError("train group digest declaration is invalid")
        for key in ("little_endian_u32", "source_index"):
            value = item.get(key)
            if (not isinstance(value, str) or not value.startswith(prefix) or len(value) > 1024
                    or ".." in Path(value).parts or "\x00" in value or value in paths or Path(value).as_posix() != value
                    or not value.endswith(".u32" if key == "little_endian_u32" else ".jsonl")):
                raise ValueError("train group path declaration is invalid")
            paths.add(value)
            asset_specs.append((group, "token_stream" if key == "little_endian_u32" else "source_index", value,
                                byte_count if key == "little_endian_u32" else None))
        total += tokens
    if total != expected_total:
        raise ValueError("train group tokens differ from the train total")
    observed = ([_train_asset_stat(root, name, size) for _, _, name, size in asset_specs]
                if check_file_metadata else None)
    final_loader = verify_known_loader_report(root, dataset_id=dataset_id, route_id=route_id)
    if final_loader != loader or _bounded_bytes(path, 1024 * 1024) != raw:
        raise PermissionError("train manifest or loader evidence changed during inspection")
    if grant_path is not None:
        final_grant = _bounded_bytes(grant_path, 1024 * 1024)
        current_grant = decide_access(json.loads(final_grant), {}, Purpose.AUDIT_CONTENT_REVIEW,
                                      reviewer_id=local_reviewer_id())
        if (final_grant != grant_raw or not current_grant.allowed
                or current_grant.policy_version != grant_decision.policy_version):
            raise PermissionError("review grant or policy changed during inspection")
    if observed is not None and observed != [_train_asset_stat(root, name, size) for _, _, name, size in asset_specs]:
        raise PermissionError("train artifact metadata changed during inspection")
    asset_report = None
    if observed is not None:
        asset_report = [{"group": group, "kind": kind, "status": state,
                         "declared_bytes": expected, "observed_bytes": identity[2] if identity else None}
                        for (group, kind, _, expected), (state, identity) in zip(asset_specs, observed)]
    return {"schema": "newera-train-manifest-metadata-v1", "dataset_id": dataset_id, "route_id": route_id,
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "loader_report_sha256": loader["report_sha256"],
            "registry_sha256": loader["registry_sha256"], "policy_version": loader["policy_version"],
            "split_inspected": "train", "group_count": len(groups),
            "declared_train_tokens": total, "declared_train_bytes": total * 4,
            "declared_route_admission": manifest["route_admission_granted"],
            "declared_training_weights_updated": manifest["training_weights_updated"],
            "file_metadata": asset_report,
            "review_scope": grant_scope,
            "artifact_contents": "not_opened", "training_eligibility": "not_evaluated",
            "limitations": ["manifest declarations and arithmetic only; artifacts, content hashes and licenses are not verified",
                            "whole metadata manifest is read, but held-out split entries are not inspected"]}


def scoped_catalog(root: Path, dataset_ids: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build only metadata used by audit review; do not inspect artifact payloads."""
    registry_path = _relative_file(root, FIXED_INPUTS[0])
    raw = registry_path.read_bytes()
    registry = json.loads(raw)
    datasets = registry.get("datasets") if isinstance(registry, dict) else None
    if not isinstance(datasets, list):
        raise ValueError("registry has no datasets")
    selected = []
    selected_registry_entries = []
    for dataset_id in dataset_ids:
        matching = [item for item in datasets if isinstance(item, dict) and item.get("id") == dataset_id]
        if len(matching) != 1:
            raise ValueError("requested dataset is absent or duplicated")
        item = matching[0]
        selected_registry_entries.append(item)
        if item.get("layer") == "evaluation_only" or item.get("content_access") not in {"local_review_only", "training_permitted"}:
            raise PermissionError("dataset is outside the scoped audit catalog")
        projected = {"id": dataset_id, "content_access": item.get("content_access"),
                     "access_valid_until": item.get("access_valid_until"), "routes": item.get("routes", {}),
                     "gate_evidence": []}
        for key in ("manifest", "source_contract"):
            value = item.get(key)
            if value is not None:
                if not isinstance(value, str) or not value.endswith(".json"):
                    raise ValueError("scoped dataset metadata must be a JSON path")
                _relative_file(root, value)
                projected[key] = {"path": value}
        approval = item.get("route_approval")
        if isinstance(approval, dict) and isinstance(approval.get("path"), str):
            projected["route_approval"] = {"path": approval["path"]}
        audit_manifest = item.get("audit_source_manifest")
        if audit_manifest is not None:
            if (not isinstance(audit_manifest, dict) or not isinstance(audit_manifest.get("path"), str)
                    or not isinstance(audit_manifest.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", audit_manifest["sha256"])):
                raise ValueError("invalid audit source manifest reference")
            audit_path = _relative_file(root, audit_manifest["path"])
            if hashlib.sha256(_bounded_bytes(audit_path, 1024 * 1024)).hexdigest() != audit_manifest["sha256"]:
                raise PermissionError("audit source manifest digest does not match the registry")
            projected["audit_source_manifest"] = {"path": audit_manifest["path"],
                                                   "sha256": audit_manifest["sha256"]}
        grant = item.get("local_review_grant")
        if grant is not None:
            if (not isinstance(grant, dict) or not isinstance(grant.get("path"), str)
                    or not grant["path"].endswith(".json")
                    or not isinstance(grant.get("sha256"), str)):
                raise ValueError("invalid local review grant reference")
            path = _relative_file(root, grant["path"])
            if path.stat().st_size > 1024 * 1024:
                raise ValueError("local review grant is too large")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != grant["sha256"]:
                raise PermissionError("local review grant digest does not match the registry")
            payload = json.loads(data)
            if (not isinstance(payload, dict) or payload.get("dataset_id") != dataset_id
                    or payload.get("content_access") != item.get("content_access")
                    or payload.get("access_valid_until") != item.get("access_valid_until")
                    or not isinstance(payload.get("allowed_purposes"), list)
                    or "audit_content_review" not in payload["allowed_purposes"]):
                raise PermissionError("local review grant does not match the dataset audit scope")
            projected["local_review_grant"] = {"path": grant["path"], "sha256": grant["sha256"]}
        selected.append(projected)
    registry_scope = {key: value for key, value in registry.items() if key != "datasets"}
    registry_scope["datasets"] = sorted(selected_registry_entries, key=lambda item: item["id"])
    return {"registry_sha256": hashlib.sha256(raw).hexdigest(),
            "registry_scope_sha256": hashlib.sha256(canonical_json(registry_scope)).hexdigest(),
            "datasets": selected}, {}


def build_scoped_snapshot(
    root: Path, database: Path, *, dataset_ids: list[str], record_ids: list[str],
) -> dict[str, Any]:
    """Bind up to 512 explicitly authorized train records and the local E5 model."""
    return _build_scoped_snapshot(root, database, dataset_ids=dataset_ids, record_ids=record_ids,
                                  include_research_code=True)


def _build_current_scope_projection(
    root: Path, database: Path, *, dataset_ids: list[str], record_ids: list[str],
) -> dict[str, Any]:
    """Build an internal comparison projection, never a replacement for the frozen snapshot."""
    return _build_scoped_snapshot(root, database, dataset_ids=dataset_ids, record_ids=record_ids,
                                  include_research_code=False)


def _build_scoped_snapshot(
    root: Path, database: Path, *, dataset_ids: list[str], record_ids: list[str], include_research_code: bool,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    if (not isinstance(dataset_ids, list) or not 1 <= len(dataset_ids) <= 10
            or any(not isinstance(item, str) or not item for item in dataset_ids)
            or len(set(dataset_ids)) != len(dataset_ids)
            or not isinstance(record_ids, list) or not 1 <= len(record_ids) <= SCOPED_QUERY_MAX_RECORDS
            or any(not isinstance(item, str) or not item for item in record_ids)
            or len(set(record_ids)) != len(record_ids)):
        raise ValueError(f"scoped snapshot requires 1-10 datasets and 1-{SCOPED_QUERY_MAX_RECORDS} unique records")
    dataset_ids, record_ids = sorted(dataset_ids), sorted(record_ids)
    # Resolve the installed wheel and mount identities once per projection.
    # Each caller's recheck still resolves the current runtime and reads the bytes.
    runtime_context = current_runtime_context(cwd=root)
    dependency_path = partial(_relative_file, root, context=runtime_context)
    inventory, _ = scoped_catalog(root, dataset_ids)
    dataset_map = {item["id"]: item for item in inventory["datasets"]}
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        generation = store.generation()
        marks = ",".join("?" for _ in record_ids)
        live = store.connection.execute(
            f"SELECT id FROM records WHERE id IN ({marks}) AND split='train' AND revoked=0", record_ids,
        ).fetchall()
        if {row[0] for row in live} != set(record_ids):
            raise PermissionError("scope includes unavailable or non-train records")
        metadata = [row for start in range(0, len(record_ids), 100)
                    for row in store.searchable_records(set(dataset_ids), record_ids=record_ids[start:start + 100])]
        if {row["id"] for row in metadata} != set(record_ids):
            raise PermissionError("scope includes records outside requested datasets")
        decisions = []
        for row in metadata:
            dataset = dataset_map[row["dataset_id"]]
            grant = dataset.get("local_review_grant")
            if grant is not None and row.get("source_grant_sha256") != grant["sha256"]:
                raise PermissionError("record source grant does not match the dataset audit grant")
            scoped = {**row, "id": row["id"], "content_access": dataset["content_access"],
                      "dataset_access_valid_until": dataset["access_valid_until"]}
            decisions.append(decide_access(scoped, {}, Purpose.AUDIT_CONTENT_REVIEW, split="train",
                                           reviewer_id=local_reviewer_id()))
        if any(not decision.allowed for decision in decisions):
            raise PermissionError("scope contains records not authorized for local audit")
        if set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids):
            raise PermissionError("scope cannot be revalidated against current records")
        index_generations: dict[str, str | None] = dict.fromkeys(record_ids)
        has_index_table = store.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='product_lexical_active'"
        ).fetchone()
        if has_index_table:
            active_rows = store.connection.execute(
                "SELECT a.record_id,a.generation_id,g.record_id AS owner,g.state "
                "FROM product_lexical_active a LEFT JOIN product_lexical_generations g ON g.id=a.generation_id "
                f"WHERE a.record_id IN ({marks})", record_ids,
            ).fetchall()
            for active in active_rows:
                if active["owner"] != active["record_id"] or active["state"] != "active":
                    raise PermissionError("active lexical generation pointer is invalid")
                index_generations[active["record_id"]] = active["generation_id"]
        dense_generations: dict[str, str | None] = dict.fromkeys(record_ids)
        has_dense_table = store.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='product_dense_active'"
        ).fetchone()
        if has_dense_table:
            dense_rows = store.connection.execute(
                "SELECT a.record_id,a.generation_id,d.state,l.record_id AS owner "
                "FROM product_dense_active a LEFT JOIN product_dense_generations d ON d.id=a.generation_id "
                "LEFT JOIN product_lexical_generations l ON l.id=d.lexical_generation_id "
                f"WHERE a.record_id IN ({marks})", record_ids,
            ).fetchall()
            for active in dense_rows:
                if active["owner"] != active["record_id"] or active["state"] != "active":
                    raise PermissionError("active dense generation pointer is invalid")
                dense_generations[active["record_id"]] = active["generation_id"]
        paths = set(FIXED_INPUTS) | {MODEL_CONFIG, "project/scripts/data/corpus/governance_rag.py"}
        source_contract_fences: dict[str, bytes] = {}
        reviewed_allowlists = ["project/configs/data/sources/nlp_source_registry.json",
                               "project/configs/data/sources/nlp_the_stack_smol.json"]
        governance = dependency_path("src/newera/nlp_flow/components/research/training/data/governance")
        for path in governance.rglob("*.py"):
            name = runtime_context.relative_project_path(path)
            if include_research_code or not name.startswith(RESEARCH_ONLY_PREFIX):
                paths.add(name)
        for dataset in inventory["datasets"]:
            for key in ("manifest", "source_contract", "route_approval", "local_review_grant",
                        "audit_source_manifest"):
                value = dataset.get(key)
                if isinstance(value, dict) and isinstance(value.get("path"), str):
                    paths.add(value["path"])
            source_ref = dataset.get("source_contract")
            if isinstance(source_ref, dict) and isinstance(source_ref.get("path"), str):
                profile_name = source_ref["path"]
                profile_path = dependency_path(profile_name)
                if profile_path.is_file():
                    profile_raw = _bounded_bytes(profile_path, 1024 * 1024)
                    profile = json.loads(profile_raw)
                    source_policy = profile.get("source_policy") if isinstance(profile, dict) else None
                    if (isinstance(source_policy, dict) and profile.get("dataset_id") == dataset["id"]
                            and source_policy.get("allowlist_contracts") == reviewed_allowlists):
                        source_contract_fences[profile_name] = profile_raw
                        for allowlist_name in reviewed_allowlists:
                            allowlist_path = dependency_path(allowlist_name)
                            limit = 4 * 1024 * 1024 if allowlist_name == reviewed_allowlists[0] else 1024 * 1024
                            source_contract_fences[allowlist_name] = _bounded_bytes(allowlist_path, limit)
                            paths.add(allowlist_name)
        approval = json.loads(dependency_path(FIXED_INPUTS[2]).read_bytes())
        key_path = approval.get("trusted_public_key_path")
        if isinstance(key_path, str) and key_path:
            paths.add(key_path)
        config = json.loads(dependency_path(MODEL_CONFIG).read_bytes())
        embedding = config.get("embedding", {})
        model_rel = embedding.get("local_path")
        if not isinstance(model_rel, str) or not isinstance(embedding.get("revision"), str):
            raise ValueError("embedding model configuration is incomplete")
        model_root = dependency_path(model_rel)
        if not model_root.is_dir() or not (model_root / "model.safetensors").is_file():
            raise FileNotFoundError("local embedding model is incomplete")
        paths.update(runtime_context.relative_project_path(path) for path in model_root.rglob("*")
                     if path.is_file() and ".cache" not in path.relative_to(model_root).parts)
        dependencies = []
        for name in sorted(paths):
            path = dependency_path(name)
            exists = path.is_file()
            dependencies.append({"path": name, "exists": exists, "sha256": sha256_file(path) if exists else None})
            if name == UI_STYLE_PATH and exists:
                raw = _bounded_bytes(path, 2 * 1024 * 1024)
                if hashlib.sha256(raw).hexdigest() != dependencies[-1]["sha256"]:
                    raise PermissionError("UI dependency changed during snapshot construction")
                fence = _ui_style_fence(raw)
                if fence is not None:
                    dependencies[-1]["style_fence"] = fence
                assets_fence = _ui_assets_fence(raw)
                if assets_fence is not None:
                    dependencies[-1]["assets_fence"] = assets_fence
        digests = {entry["path"]: entry for entry in dependencies}
        weight_name = (Path(model_rel) / "model.safetensors").as_posix()
        if digests[weight_name]["sha256"] != embedding.get("weight_sha256"):
            raise PermissionError("embedding weight differs from the registered model")
        if (digests[FIXED_INPUTS[0]]["sha256"] != inventory["registry_sha256"]
                or any(digests[name]["sha256"] != hashlib.sha256(content).hexdigest()
                       or _bounded_bytes(dependency_path(name), len(content)) != content
                       for name, content in source_contract_fences.items())
                or current_runtime_context(cwd=root) != runtime_context
                or store.generation() != generation
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("scoped snapshot inputs changed during construction")
    core = {"schema": SCHEMA, "scope": {"purpose": Purpose.AUDIT_CONTENT_REVIEW.value, "split": "train",
                                        "dataset_ids": dataset_ids, "record_ids": record_ids},
            "registry_sha256": inventory["registry_sha256"], "registry_scope_sha256": inventory["registry_scope_sha256"],
            "registry_scope_contract": "selected_datasets_and_globals_v1",
            "governance_database": {"generation": generation},
            "lexical_generations": [{"record_id": item, "generation_id": index_generations[item]}
                                    for item in record_ids],
            "dense_generations": [{"record_id": item, "generation_id": dense_generations[item]}
                                  for item in record_ids],
            "model_path": model_rel, "model_revision": embedding["revision"], "dependencies": dependencies,
            "implementation_binding": runtime_context.implementation_binding(),
            "routes": "not_evaluated"}
    return {**core, "snapshot_id": stable_id("snapshot", core),
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}


def validate_scoped_request(snapshot: dict[str, Any], request: dict[str, Any], *, model_path: Path, root: Path,
                            max_records: int = 512) -> None:
    """Ensure an audit query only narrows the exact snapshotted train scope."""
    if snapshot.get("implementation_binding") != current_runtime_context(cwd=root).implementation_binding():
        raise PermissionError("scoped snapshot implementation binding is stale or missing")
    scope = snapshot.get("scope", {})
    if not isinstance(scope, dict):
        raise PermissionError("invalid scoped snapshot")
    ids, datasets, scoped_ids = request.get("record_ids"), scope.get("dataset_ids"), scope.get("record_ids")
    if (request.get("purpose") != Purpose.AUDIT_CONTENT_REVIEW.value
            or request.get("retrieval") not in {"fts", "hybrid", "record_hybrid"}
            or type(max_records) is not int or not 1 <= max_records <= 512
            or not isinstance(ids, list) or not 1 <= len(ids) <= max_records
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in ids)
            or len(ids) != len(set(ids)) or not isinstance(scoped_ids, list)
            or any(not isinstance(item, str) for item in scoped_ids) or not set(ids).issubset(set(scoped_ids))
            or not isinstance(datasets, list) or any(not isinstance(item, str) for item in datasets)
            or request.get("splits") != {dataset: "train" for dataset in datasets}
            or model_path.resolve() != _relative_file(root.resolve(), snapshot.get("model_path", ""))):
        raise PermissionError("request exceeds the scoped train/audit snapshot")
    if request.get("retrieval") in {"fts", "hybrid"}:
        allowed = {"purpose", "retrieval", "record_ids", "splits", "query", "reviewer_id", "limit",
                   "row_allowed_uses"}
        query, limit = request.get("query"), request.get("limit", 10)
        if (set(request) - allowed or not isinstance(query, str) or not query.strip() or len(query) > 32768
                or type(limit) is not int or not 1 <= limit <= 100):
            raise PermissionError("scoped legacy retrieval has unsupported options or invalid query bounds")


def verify_quarantined_audit_scope(root: Path, database: Path, quarantine: Path, record_ids: list[str], *,
                                   expected_manifest_sha256: str, budget_seconds: float = 60) -> dict[str, Any]:
    """Recheck current local audit authorization for up to 100 restored records.

    Stored record hashes and active pointers are compared, but restored payloads
    and the whole database digest are not read. This never activates the copy.
    """
    from .snapshot_worker import inspect_quarantined_catalog
    from ..index.symbol_eval import _scope

    if (not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 100
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in record_ids)
            or len(record_ids) != len(set(record_ids)) or isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 600):
        raise ValueError("current audit verification requires 1-100 unique records and a finite budget")
    root = Path(root).resolve(strict=True)
    database = Path(database).resolve(strict=True)
    quarantine = Path(quarantine).resolve(strict=True)
    deadline = time.monotonic() + budget_seconds
    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("quarantined audit scope verification exceeded its budget")
        return value
    before = inspect_quarantined_catalog(database, quarantine, expected_manifest_sha256=expected_manifest_sha256,
                                         budget_seconds=remaining())
    restored = quarantine / "catalog.sqlite"
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5, isolation_level=None) as fence:
        fence.row_factory = sqlite3.Row
        fence.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            fence.execute("ATTACH DATABASE ? AS restored", (restored.as_uri() + "?mode=ro",))
            versions = (fence.execute("PRAGMA main.data_version").fetchone()[0],
                        fence.execute("PRAGMA restored.data_version").fetchone()[0])
            fence.execute("BEGIN")
            marks = ",".join("?" for _ in record_ids)
            rows = fence.execute(f"""SELECT q.id,q.dataset_id,q.split,q.revoked,q.content_sha256,
                l.dataset_id AS live_dataset,l.split AS live_split,l.revoked AS live_revoked,
                l.content_sha256 AS live_sha,
                (SELECT generation_id FROM restored.product_lexical_active WHERE record_id=q.id) AS lexical,
                (SELECT generation_id FROM restored.product_dense_active WHERE record_id=q.id) AS dense
                FROM restored.records q LEFT JOIN main.records l ON l.id=q.id WHERE q.id IN ({marks})""",
                record_ids).fetchall()
            if len(rows) != len(record_ids) or {row["id"] for row in rows} != set(record_ids):
                raise PermissionError("selected records are absent from the quarantined catalog")
            if any(row["split"] != "train" or row["revoked"] != 0 or row["live_split"] != "train"
                   or row["live_revoked"] != 0 or row["dataset_id"] != row["live_dataset"]
                   or row["content_sha256"] != row["live_sha"] for row in rows):
                raise PermissionError("selected restored records differ from current train records")
            datasets = sorted({row["dataset_id"] for row in rows})
            if len(datasets) > 10:
                raise ValueError("selected scope exceeds 10 datasets")
            snapshot = build_scoped_snapshot(root, database, dataset_ids=datasets, record_ids=record_ids)
            lex = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
            dense = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
            if any(lex[row["id"]] != row["lexical"] or dense[row["id"]] != row["dense"] for row in rows):
                raise PermissionError("selected restored index pointers differ from current pointers")
            with GovernanceStore(database, read_only=True) as store:
                decisions, allowed_ids = _scope(root, database, snapshot, store)
                if set(allowed_ids) != set(record_ids) or len(decisions) != len(record_ids):
                    raise PermissionError("selected records are not currently authorized for local audit")
                after = inspect_quarantined_catalog(database, quarantine, expected_manifest_sha256=expected_manifest_sha256,
                                                    budget_seconds=remaining())
                _scope(root, database, snapshot, store)
            fence.rollback()
            current_versions = (fence.execute("PRAGMA main.data_version").fetchone()[0],
                                fence.execute("PRAGMA restored.data_version").fetchone()[0])
            if versions != current_versions or before != after:
                raise PermissionError("catalog metadata changed during current audit verification")
            remaining()
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("quarantined audit scope verification exceeded its budget") from exc
            raise
        finally:
            fence.set_progress_handler(None, 0)
    missing_pairs = sum(row["lexical"] is None or row["dense"] is None for row in rows)
    return {"schema": "newera-quarantined-current-audit-scope-v1", "status": "live_audit_authorized_for_matching_metadata",
            "selected_records": len(rows), "dataset_count": len(datasets), "missing_index_pairs": missing_pairs,
            "selected_record_ids_sha256": hashlib.sha256(canonical_json(sorted(record_ids))).hexdigest(),
            "current_snapshot_id": snapshot["snapshot_id"], "current_generation": snapshot["governance_database"]["generation"],
            "overall_catalog_comparison": after["status"], "restored_content_integrity": "not_evaluated",
            "current_training_authorization": "not_evaluated", "activation": "not_performed"}


def verify_quarantined_audit_content(root: Path, database: Path, quarantine: Path, record_ids: list[str], *,
                                     expected_manifest_sha256: str, budget_seconds: float = 60) -> dict[str, Any]:
    """Verify selected restored records and index bytes under a current audit fence.

    Only explicitly selected records are read. The result is content-free and
    does not certify vector semantics or external authenticity.
    """
    from ..graph.evidence import verify_record_digests
    from ..index.fts import MAX_INDEXED_CHUNKS_PER_RECORD, _generation_fts, _ids_digest, verify_generation_postings
    from ..index.symbol_eval import _scope
    from ...runtime.retrieval import E5_ENCODER_REVISION, local_model_fingerprint

    if (not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 10
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in record_ids)
            or len(record_ids) != len(set(record_ids)) or isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 600):
        raise ValueError("restored content verification requires 1-10 unique records and a finite budget")
    root = Path(root).resolve(strict=True)
    database = Path(database).resolve(strict=True)
    quarantine = Path(quarantine).resolve(strict=True)
    restored = quarantine / "catalog.sqlite"
    deadline = time.monotonic() + budget_seconds
    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("restored audit content verification exceeded its budget")
        return value
    before = verify_quarantined_audit_scope(root, database, quarantine, record_ids,
        expected_manifest_sha256=expected_manifest_sha256, budget_seconds=remaining())
    restored_identity = restored.lstat()
    live_identity = database.stat()
    with sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=min(5, remaining()),
                         isolation_level=None) as fence:
        fence.execute("BEGIN IMMEDIATE")
        try:
            with GovernanceStore(database, read_only=True) as live, GovernanceStore(restored, read_only=True) as copy:
                copy_version = int(copy.connection.execute("PRAGMA data_version").fetchone()[0])
                marks = ",".join("?" for _ in record_ids)
                metadata = copy.connection.execute(
                    f"SELECT id,dataset_id,split,revoked,content_sha256 FROM records WHERE id IN ({marks})", record_ids,
                ).fetchall()
                if (len(metadata) != len(record_ids) or {row["id"] for row in metadata} != set(record_ids)
                        or any(row["split"] != "train" or row["revoked"] != 0 for row in metadata)):
                    raise PermissionError("restored content scope is not entirely non-revoked train records")
                by_id = {row["id"]: row for row in metadata}
                snapshot = build_scoped_snapshot(root, database,
                    dataset_ids=sorted({row["dataset_id"] for row in metadata}), record_ids=record_ids)
                if snapshot["snapshot_id"] != before["current_snapshot_id"]:
                    raise PermissionError("current audit scope changed before restored content verification")
                decisions, allowed = _scope(root, database, snapshot, live)
                expected_model_revision = (snapshot["model_revision"] + "+sha256:"
                                           + local_model_fingerprint(_relative_file(root, snapshot["model_path"]))
                                           + "+" + E5_ENCODER_REVISION)
                if set(allowed) != set(record_ids):
                    raise PermissionError("restored content scope is not currently authorized")
                copy_allowed = copy._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
                if set(copy_allowed) != set(record_ids):
                    raise PermissionError("restored records do not match current audit decisions")
                lex = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
                dense = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
                decision_by_id = {item.record_id: item for item in decisions}
                record_count = lexical_count = vector_count = unindexed_count = postings_count = 0
                for record_id in record_ids:
                    remaining()
                    live.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                    copy.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                    row = by_id[record_id]
                    hit = {"record_stable_id": record_id, "dataset_id": row["dataset_id"], "split": "train"}
                    lexical_id, dense_id = lex[record_id], dense[record_id]
                    evidence = []
                    if lexical_id is None and dense_id is None:
                        unindexed_count += 1
                    elif lexical_id is None or dense_id is None:
                        raise PermissionError("restored record has an incomplete active index pair")
                    else:
                        pair = copy.connection.execute("SELECT l.record_id,l.dataset_id,l.source_sha256,l.expected_count,"
                            "l.expected_ids_sha256,l.state,d.lexical_generation_id,d.model_revision,d.dimensions,"
                            "d.expected_count,d.expected_ids_sha256,d.state FROM product_lexical_generations l "
                            "JOIN product_dense_generations d ON d.lexical_generation_id=l.id "
                            "JOIN product_lexical_active la ON la.record_id=l.record_id AND la.generation_id=l.id "
                            "JOIN product_dense_active da ON da.record_id=l.record_id AND da.generation_id=d.id "
                            "WHERE l.id=? AND d.id=?", (lexical_id, dense_id)).fetchone()
                        if (pair is None or pair[0] != record_id or pair[1] != row["dataset_id"]
                                or pair[2] != row["content_sha256"] or pair[5] != "active" or pair[6] != lexical_id
                                or pair[7] != expected_model_revision or pair[8] != 384 or pair[11] != "active"):
                            raise PermissionError("restored active index manifest is inconsistent")
                        sizes = copy.connection.execute("SELECT count(*),coalesce(sum(length(content)),0),"
                            "coalesce(sum(CASE WHEN typeof(content)!='text' THEN 1 ELSE 0 END),0) "
                            "FROM product_lexical_chunks WHERE generation_id=?", (lexical_id,)).fetchone()
                        if sizes[0] > MAX_INDEXED_CHUNKS_PER_RECORD or sizes[1] > 2 * 1024 * 1024 or sizes[2]:
                            raise ValueError("restored lexical chunk data exceeds verification bounds")
                        chunks = copy.connection.execute("SELECT id,ordinal,start_char,end_char,content,content_sha256 "
                            "FROM product_lexical_chunks WHERE generation_id=? ORDER BY ordinal LIMIT ?",
                            (lexical_id, MAX_INDEXED_CHUNKS_PER_RECORD + 1)).fetchall()
                        if (not chunks or len(chunks) > MAX_INDEXED_CHUNKS_PER_RECORD or len(chunks) != pair[3]
                                or _ids_digest([item["id"] for item in chunks]) != pair[4]):
                            raise ValueError("restored lexical chunk inventory is inconsistent")
                        live_chunks = live.connection.execute(
                            "SELECT id,ordinal,start_char,end_char,content_sha256 FROM product_lexical_chunks "
                            "WHERE generation_id=? ORDER BY ordinal LIMIT ?", (lexical_id, MAX_INDEXED_CHUNKS_PER_RECORD + 1),
                        ).fetchall()
                        if ([tuple(item) for item in live_chunks] != [
                                (item["id"], item["ordinal"], item["start_char"], item["end_char"],
                                 item["content_sha256"]) for item in chunks]):
                            raise ValueError("restored lexical chunk metadata differs from current catalog")
                        evidence = [{"record_stable_id": record_id, **dict(item)} for item in chunks]
                        table = _generation_fts(lexical_id)
                        fts_sizes = copy.connection.execute(f"SELECT count(*),coalesce(sum(length(content)),0),"
                            f"coalesce(sum(CASE WHEN typeof(content)!='text' THEN 1 ELSE 0 END),0) FROM {table}").fetchone()
                        if fts_sizes[0] > MAX_INDEXED_CHUNKS_PER_RECORD or fts_sizes[1] > 2 * 1024 * 1024 or fts_sizes[2]:
                            raise ValueError("restored lexical index data exceeds verification bounds")
                        indexed = copy.connection.execute(f"SELECT rowid,content FROM {table} ORDER BY rowid LIMIT ?",
                                                          (MAX_INDEXED_CHUNKS_PER_RECORD + 1,)).fetchall()
                        if len(indexed) != len(chunks) or any(
                                indexed[i]["rowid"] != item["ordinal"] + 1 or indexed[i]["content"] != item["content"]
                                for i, item in enumerate(chunks)):
                            raise ValueError("restored lexical index content differs from stored chunks")
                        restored_postings = verify_generation_postings(copy.connection, lexical_id, chunks)
                        current_postings = verify_generation_postings(live.connection, lexical_id, chunks)
                        if current_postings != restored_postings:
                            raise ValueError("restored and current FTS postings counts differ")
                        postings_count += restored_postings
                        eligible = [item["id"] for item in chunks if item["content"].strip()]
                        vector_sizes = copy.connection.execute("SELECT count(*),coalesce(sum(CASE WHEN "
                            "typeof(vector)!='blob' OR length(vector)!=1536 THEN 1 ELSE 0 END),0) "
                            "FROM product_dense_vectors WHERE generation_id=?", (dense_id,)).fetchone()
                        if vector_sizes[0] > MAX_INDEXED_CHUNKS_PER_RECORD or vector_sizes[1]:
                            raise ValueError("restored dense vector data exceeds verification bounds")
                        vectors = copy.connection.execute("SELECT chunk_id,vector,vector_sha256 FROM product_dense_vectors "
                            "WHERE generation_id=? LIMIT ?", (dense_id, MAX_INDEXED_CHUNKS_PER_RECORD + 1)).fetchall()
                        if (not eligible or len(eligible) != pair[9] or _ids_digest(eligible) != pair[10]
                                or len(vectors) != len(eligible) or {item["chunk_id"] for item in vectors} != set(eligible)
                                or any(not isinstance(item["vector"], bytes) or len(item["vector"]) != 1536
                                       or hashlib.sha256(item["vector"]).hexdigest() != item["vector_sha256"]
                                       for item in vectors)):
                            raise ValueError("restored dense vector inventory or digest is inconsistent")
                        live_sizes = live.connection.execute("SELECT count(*),coalesce(sum(CASE WHEN "
                            "typeof(vector)!='blob' OR length(vector)!=1536 THEN 1 ELSE 0 END),0) "
                            "FROM product_dense_vectors WHERE generation_id=?", (dense_id,)).fetchone()
                        if live_sizes[0] > MAX_INDEXED_CHUNKS_PER_RECORD or live_sizes[1]:
                            raise ValueError("current dense vector data exceeds verification bounds")
                        live_vectors = live.connection.execute(
                            "SELECT chunk_id,vector,vector_sha256 FROM product_dense_vectors "
                            "WHERE generation_id=? ORDER BY chunk_id LIMIT ?", (dense_id, MAX_INDEXED_CHUNKS_PER_RECORD + 1),
                        ).fetchall()
                        if ([(item["chunk_id"], item["vector_sha256"]) for item in live_vectors] != sorted(
                                (item["chunk_id"], item["vector_sha256"]) for item in vectors)):
                            raise ValueError("restored vector digests differ from current catalog")
                        if any(hashlib.sha256(item["vector"]).hexdigest() != item["vector_sha256"]
                               for item in live_vectors):
                            raise ValueError("current vector digest does not match its bytes")
                        lexical_count += len(chunks)
                        vector_count += len(vectors)
                    for offset in range(0, max(len(evidence), 1), 100):
                        remaining()
                        checked = verify_record_digests(copy, [hit], decisions=[decision_by_id[record_id]],
                            purpose=Purpose.AUDIT_CONTENT_REVIEW, generation=copy.generation(),
                            evidence_chunks=evidence[offset:offset + 100])
                        if len(checked) != 1 or checked[0]["record_sha256"] != row["content_sha256"]:
                            raise ValueError("restored source record digest does not match")
                    record_count += 1
                _scope(root, database, snapshot, live)
                after = verify_quarantined_audit_scope(root, database, quarantine, record_ids,
                    expected_manifest_sha256=expected_manifest_sha256, budget_seconds=remaining())
                if before != after:
                    raise PermissionError("current audit authorization changed during restored content verification")
                if int(copy.connection.execute("PRAGMA data_version").fetchone()[0]) != copy_version:
                    raise PermissionError("restored catalog changed during content verification")
                end_restored, end_live = restored.lstat(), database.stat()
                if ((restored_identity.st_dev, restored_identity.st_ino) != (end_restored.st_dev, end_restored.st_ino)
                        or (live_identity.st_dev, live_identity.st_ino) != (end_live.st_dev, end_live.st_ino)):
                    raise PermissionError("catalog identity changed during content verification")
        finally:
            fence.rollback()
    return {"schema": "newera-quarantined-audit-content-verification-v1", "status": "selected_content_verified",
            "selected_records": record_count, "selected_record_ids_sha256": before["selected_record_ids_sha256"],
            "current_snapshot_id": before["current_snapshot_id"], "verified_lexical_chunks": lexical_count,
            "verified_vector_digests": vector_count, "unindexed_records": unindexed_count,
            "current_index_metadata_comparison": "selected_generations",
            "current_vector_digests_recomputed": vector_count,
            "fts_postings": "selected_generations_reconstructed", "verified_fts_postings": postings_count,
            "vector_numerical_properties": "not_evaluated",
            "whole_catalog_digest": "not_rechecked", "upstream_authenticity": "not_evaluated",
            "training_authorization": "not_evaluated", "activation": "not_performed"}


def inspect_revoked_record_status(root: Path, database: Path, *, record_id: str, event_id: str) -> dict[str, Any]:
    """Inspect registered revocation consequences without reading revoked content.

    This local metadata-only view is limited to train records in the scoped audit
    catalog and an explicitly identified matching revocation event. It does not
    grant content access or infer deletion of external artifacts.
    """
    if any(not isinstance(value, str) or not value or len(value) > 512 for value in (record_id, event_id)):
        raise ValueError("record and revocation event IDs are required")
    root = root.resolve(strict=True)
    with GovernanceStore(database, read_only=True) as store:
        conn = store.connection
        version = conn.execute("PRAGMA data_version").fetchone()[0]
        deadline = time.monotonic() + 5.0
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            conn.execute("BEGIN")
            generation = store.generation()
            record = conn.execute("SELECT dataset_id,split,revoked FROM records WHERE id=?", (record_id,)).fetchone()
            if record is None or record["split"] != "train" or not record["revoked"]:
                raise PermissionError("record or matching revocation is unavailable")
            dataset_id = record["dataset_id"]
            catalog, _ = scoped_catalog(root, [dataset_id])
            decision = decide_access({"id": dataset_id}, {}, Purpose.METADATA_DISCOVERY, reviewer_id=local_reviewer_id())
            decision.require()
            event = conn.execute("SELECT id,subject_id,created_at_utc FROM revocations "
                                 "WHERE event_id=? AND subject_id IN (?,?)", (event_id, record_id, dataset_id)).fetchall()
            if len(event) != 1:
                raise PermissionError("record or matching revocation is unavailable")
            active_lexical = conn.execute("SELECT count(*) FROM product_lexical_active WHERE record_id=?", (record_id,)).fetchone()[0]
            active_dense = conn.execute("SELECT count(*) FROM product_dense_active WHERE record_id=?", (record_id,)).fetchone()[0]
            remaining_chunks = conn.execute(
                "SELECT count(*) FROM product_lexical_chunks c JOIN product_lexical_generations g ON g.id=c.generation_id "
                "WHERE g.record_id=?", (record_id,)).fetchone()[0]
            remaining_vectors = conn.execute(
                "SELECT count(*) FROM product_dense_vectors v JOIN product_dense_generations d ON d.id=v.generation_id "
                "JOIN product_lexical_generations l ON l.id=d.lexical_generation_id WHERE l.record_id=?", (record_id,)).fetchone()[0]
            generations = conn.execute("SELECT id FROM product_lexical_generations WHERE record_id=? "
                                       "ORDER BY id LIMIT 101", (record_id,)).fetchall()
            fts_present = unrecognized_generations = 0
            for item in generations[:100]:
                match = re.fullmatch(r"urn:newera:product-lexical-generation:([0-9a-f]{64})", item["id"])
                if match is None:
                    unrecognized_generations += 1
                    continue
                table = "product_lexical_fts_g" + match.group(1)
                fts_present += bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                                                 (table,)).fetchone())
            purge = conn.execute("SELECT count(*) AS receipts,COALESCE(sum(chunks_purged),0) AS chunks, "
                                 "COALESCE(sum(vectors_purged),0) AS vectors, "
                                 "COALESCE(sum(fts_dropped),0) AS fts_tables "
                                 "FROM product_index_purges WHERE record_id=?", (record_id,)).fetchone()
            activity = conn.execute("SELECT state,count(*) AS n FROM run_consumption WHERE record_id=? GROUP BY state",
                                    (record_id,)).fetchall()
            checkpoints = conn.execute("SELECT count(*) FROM checkpoint_sources WHERE record_id=?", (record_id,)).fetchone()[0]
            has_receipts = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                        "AND name='product_query_publications'").fetchone()
            receipt_counts = None
            if has_receipts:
                receipt_counts = {row["state"]: row["n"] for row in conn.execute(
                    "SELECT state,count(*) AS n FROM product_query_publications p WHERE EXISTS "
                    "(SELECT 1 FROM json_each(p.snapshot_json,'$.scope.record_ids') WHERE value=?) GROUP BY state",
                    (record_id,))}
            current_catalog, _ = scoped_catalog(root, [dataset_id])
            current_decision = decide_access({"id": dataset_id}, {}, Purpose.METADATA_DISCOVERY, reviewer_id=local_reviewer_id())
            conn.rollback()  # Leave the read snapshot before checking for external commits.
            if time.monotonic() >= deadline:
                raise TimeoutError("revocation status inspection exceeded its budget")
            if (current_catalog != catalog or not current_decision.allowed
                    or current_decision.policy_version != decision.policy_version or store.generation() != generation
                    or conn.execute("PRAGMA data_version").fetchone()[0] != version):
                raise PermissionError("revocation status scope changed during inspection")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("revocation status inspection exceeded its budget") from exc
            raise
        finally:
            conn.set_progress_handler(None, 0)
    return {"schema": "newera-revoked-record-status-v1", "record_id": record_id, "dataset_id": dataset_id,
            "split": "train", "revocation_id": event[0]["id"], "event_id": event_id,
            "revoked_at": event[0]["created_at_utc"], "governance_generation": generation,
            "active_lexical_pointers": active_lexical, "active_dense_pointers": active_dense,
            "remaining_lexical_chunks": remaining_chunks, "remaining_dense_vectors": remaining_vectors,
            "registered_consumption_by_state": {row["state"]: row["n"] for row in activity},
            "registered_checkpoint_references": checkpoints, "query_receipts_by_state": receipt_counts,
            "fts_tables": {"generation_manifests_examined": min(len(generations), 100),
                           "generation_scoped_present": fts_present,
                           "unrecognized_generation_ids": unrecognized_generations,
                           "generation_scan_truncated": len(generations) > 100,
                           "legacy_shared_and_orphan_tables": "not_evaluated"},
            "recorded_purge_totals": {"receipts": purge["receipts"], "index_chunks": purge["chunks"],
                                      "index_vectors": purge["vectors"], "fts_tables": purge["fts_tables"]},
            "external_copies": "not_evaluated",
            "checkpoint_contents": "not_evaluated", "model_effects": "not_evaluated"}


def reauthorize_audit_record_ids(root: Path, database: Path, *, dataset_id: str, record_ids: list[str],
                                 expected_generation: int) -> None:
    """Recheck bounded audit IDs and the dataset grant without reading content."""
    if (not isinstance(dataset_id, str) or not dataset_id or not isinstance(record_ids, list)
            or len(record_ids) > 63 or any(not isinstance(item, str) or not 1 <= len(item) <= 512 for item in record_ids)
            or len(set(record_ids)) != len(record_ids)
            or type(expected_generation) is not int):
        raise ValueError("invalid audit boundary reauthorization")
    root = root.resolve(strict=True)
    catalog, _ = scoped_catalog(root, [dataset_id])
    dataset = catalog["datasets"][0]
    decision = decide_access({**dataset, "dataset_id": dataset_id}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                             split="train", reviewer_id=local_reviewer_id())
    decision.require()
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        if store.generation() != expected_generation:
            raise PermissionError("coverage plan governance generation changed")
        metadata = store.searchable_records({dataset_id}, record_ids=record_ids) if record_ids else []
        if {row["id"] for row in metadata} != set(record_ids):
            raise PermissionError("coverage plan boundary is unavailable")
        decisions = []
        for row in metadata:
            grant = dataset.get("local_review_grant")
            if grant is not None and row.get("source_grant_sha256") != grant["sha256"]:
                raise PermissionError("coverage plan boundary grant changed")
            decisions.append(decide_access({**row, "content_access": dataset["content_access"],
                                            "dataset_access_valid_until": dataset["access_valid_until"]}, {},
                                           Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id()))
        allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
        if (set(allowed) != set(record_ids) or any(value != (dataset_id, "train") for value in allowed.values())
                or any(not item.allowed for item in decisions)):
            raise PermissionError("coverage plan boundary is no longer authorized")
        final_catalog, _ = scoped_catalog(root, [dataset_id])
        final_decision = decide_access({**final_catalog["datasets"][0], "dataset_id": dataset_id}, {},
                                       Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id())
        if (final_catalog != catalog or not final_decision.allowed or final_decision.policy_version != decision.policy_version
                or store.generation() != expected_generation or store.connection.execute("PRAGMA data_version").fetchone()[0] != version
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("coverage plan authorization changed during recheck")


def suggest_audit_scope(root: Path, database: Path, *, dataset_id: str, limit: int = 16,
                        cursor: str | None = None, active_only: bool = False,
                        new_only: bool = False, source_family: str | None = None,
                        language: str | None = None, index_consistent: bool = False,
                        id_after: str | None = None, id_through: str | None = None) -> dict[str, Any]:
    """Discover bounded, currently authorized train/audit record IDs without payloads."""
    if (not isinstance(dataset_id, str) or not dataset_id or len(dataset_id) > 512 or not isinstance(active_only, bool)
            or not isinstance(new_only, bool) or not isinstance(index_consistent, bool) or (active_only and new_only)
            or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100):
        raise ValueError("audit scope discovery requires a dataset and limit in [1,100]")
    for value in (source_family, language):
        if value is not None and (not isinstance(value, str) or not value or len(value) > 128
                                  or value != value.strip() or any(ord(char) < 32 for char in value)):
            raise ValueError("source family and language must be bounded nonempty metadata values")
    for value in (id_after, id_through):
        if value is not None and (not isinstance(value, str) or not value or len(value) > 512
                                  or any(ord(char) < 32 for char in value)):
            raise ValueError("invalid audit discovery ID range")
    if id_after is not None and id_through is not None and id_after >= id_through:
        raise ValueError("empty or reversed audit discovery ID range")
    root = root.resolve(strict=True)
    catalog, _ = scoped_catalog(root, [dataset_id])
    dataset = catalog["datasets"][0]
    dataset_decision = decide_access({**dataset, "dataset_id": dataset_id}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                     split="train", reviewer_id=local_reviewer_id())
    dataset_decision.require()
    after = id_after or ""
    with GovernanceStore(database, read_only=True) as store:
        generation = store.generation()
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        schema_version = store.connection.execute("PRAGMA schema_version").fetchone()[0]
        if cursor is not None:
            if not isinstance(cursor, str) or not 1 <= len(cursor) <= 8192:
                raise ValueError("invalid audit discovery cursor")
            try:
                token = json.loads(base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True))
            except (ValueError, UnicodeError, binascii.Error) as exc:
                raise ValueError("invalid audit discovery cursor") from exc
            if not isinstance(token, dict):
                raise ValueError("invalid audit discovery cursor")
            core = {key: value for key, value in token.items() if key != "cursor_id"}
            expected_keys = {"dataset_id", "generation", "registry_sha256", "policy_version", "after", "active_only", "schema_version"}
            if source_family is not None:
                expected_keys.add("source_family")
            if language is not None:
                expected_keys.add("language")
            if active_only or index_consistent:
                expected_keys.add("active_index_sha256")
            if index_consistent:
                expected_keys.add("index_consistent")
            if new_only:
                expected_keys |= {"new_only", "index_watermark"}
            if id_after is not None or id_through is not None:
                expected_keys |= {"id_after", "id_through"}
            if (set(core) != expected_keys
                    or token.get("cursor_id") != stable_id("audit-discovery-cursor", core)
                    or core["dataset_id"] != dataset_id or core["generation"] != generation
                    or core["active_only"] is not active_only
                    or core.get("source_family") != source_family or core.get("language") != language
                    or core["schema_version"] != schema_version
                    or core["registry_sha256"] != catalog["registry_sha256"]
                    or core["policy_version"] != dataset_decision.policy_version
                    or (new_only and core.get("new_only") is not True)
                    or core.get("index_consistent", False) is not index_consistent
                    or core.get("id_after") != id_after or core.get("id_through") != id_through
                    or not isinstance(core["after"], str) or not core["after"]
                    or (id_after is not None and core["after"] <= id_after)
                    or (id_through is not None and core["after"] > id_through)):
                raise PermissionError("audit discovery cursor is stale or belongs to another scope")
            after = core["after"]
        deadline = time.monotonic() + 5.0
        store.connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            index_tables = {"product_lexical_active", "product_lexical_generations",
                            "product_dense_active", "product_dense_generations"}
            present = {row[0] for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?,?,?,?)", tuple(sorted(index_tables)))}
            if present and present != index_tables:
                raise RuntimeError("incomplete product index schema; inspect and repair the catalog before discovery")
            index_schema = "present" if present else "absent"
            current_partition = catalog_generation_filter(store.connection, "lg")
            def index_watermark() -> list[int]:
                if not present:
                    return [0, 0]
                row = store.connection.execute(
                    "SELECT count(*),coalesce(max(rowid),0) FROM product_lexical_generations"
                ).fetchone()
                return [int(row[0]), int(row[1])]
            watermark = index_watermark() if new_only else None
            if new_only and cursor is not None and core["index_watermark"] != watermark:
                raise PermissionError("audit discovery cursor is stale after index generation changed")
            def active_index_digest() -> str:
                digest = hashlib.sha256()
                if present:
                    rows = store.connection.execute(
                        "SELECT la.record_id,la.generation_id,da.generation_id FROM records r "
                        "JOIN product_lexical_active la ON la.record_id=r.id "
                        "JOIN product_lexical_generations lg ON lg.id=la.generation_id AND lg.record_id=r.id "
                        "JOIN product_dense_active da ON da.record_id=r.id "
                        "JOIN product_dense_generations dg ON dg.id=da.generation_id "
                        "AND dg.lexical_generation_id=la.generation_id "
                        "WHERE r.dataset_id=? AND r.split='train' AND r.revoked=0 "
                        f"AND lg.state='active' AND dg.state='active' AND {current_partition} ORDER BY la.record_id",
                        (dataset_id, generation),
                    )
                    for row in rows:
                        value = canonical_json(list(row))
                        digest.update(len(value).to_bytes(8, "big"))
                        digest.update(value)
                return digest.hexdigest()
            active_digest = active_index_digest() if active_only or index_consistent else None
            if (active_only or index_consistent) and cursor is not None and core["active_index_sha256"] != active_digest:
                raise PermissionError("audit discovery cursor is stale after active index changed")
            pair_sql = ("SELECT 1 FROM product_lexical_active la "
                        "JOIN product_lexical_generations lg ON lg.id=la.generation_id "
                        "JOIN product_dense_active da ON da.record_id=la.record_id "
                        "JOIN product_dense_generations dg ON dg.id=da.generation_id "
                        "AND dg.lexical_generation_id=la.generation_id "
                        "WHERE la.record_id=records.id AND lg.record_id=records.id "
                        f"AND lg.state='active' AND dg.state='active' AND {current_partition}")
            filter_sql = (f" AND EXISTS ({pair_sql})" if present else " AND 0") if active_only else ""
            if new_only and present:
                filter_sql += " AND id NOT IN (SELECT record_id FROM product_lexical_generations)"
            params: list[Any] = [dataset_id, after]
            if active_only and present:
                params.append(generation)
            if id_through is not None:
                filter_sql += " AND id<=?"
                params.append(id_through)
            for key, value in (("source_family", source_family), ("language", language)):
                if value is not None:
                    filter_sql += f" AND json_extract(metadata_json, '$.{key}')=?"
                    params.append(value)
            # Scope discovery is paged by the caller. Materializing up to 100
            # candidates for every page made one UI request repeatedly resolve
            # quality history and live route grants for records it could not
            # return. The dataset-level audit grant is common to every row;
            # when it binds a source grant, push that exact digest into the
            # content-free metadata predicate and retain the Python check below
            # as defense in depth.
            grant = dataset.get("local_review_grant")
            if grant is not None:
                filter_sql += " AND json_extract(metadata_json, '$.source_grant_sha256')=?"
                params.append(grant["sha256"])
            params.append(limit + 1)
            rows = store.connection.execute("SELECT id FROM records WHERE dataset_id=? AND split='train' "
                                            f"AND revoked=0 AND id>?{filter_sql} ORDER BY id LIMIT ?", params).fetchall()
            inspected = [row["id"] for row in rows[:limit]]
            metadata = store.searchable_records({dataset_id}, record_ids=inspected)
            by_id = {item["id"]: item for item in metadata}
            decisions = []
            for record_id in inspected:
                row = by_id.get(record_id)
                if row is None:
                    raise PermissionError("audit discovery record changed")
                grant = dataset.get("local_review_grant")
                if grant is not None and row.get("source_grant_sha256") != grant["sha256"]:
                    continue
                decision = decide_access({**row, "content_access": dataset["content_access"],
                                          "dataset_access_valid_until": dataset["access_valid_until"]}, {},
                                         Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id())
                if decision.allowed:
                    decisions.append(decision)
            allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
            selected = []
            last = after
            visited = 0
            for record_id in inspected:
                visited += 1
                last = record_id
                if allowed.get(record_id) == (dataset_id, "train"):
                    row = by_id[record_id]
                    pair = present and store.connection.execute(
                        "SELECT 1 FROM product_lexical_active l JOIN product_lexical_generations lg ON lg.id=l.generation_id "
                        "JOIN product_dense_active d ON d.record_id=l.record_id "
                        "JOIN product_dense_generations dg ON dg.id=d.generation_id AND dg.lexical_generation_id=l.generation_id "
                        "WHERE l.record_id=? AND lg.record_id=? AND lg.state='active' AND dg.state='active' "
                        f"AND {current_partition}", (record_id, record_id, generation)).fetchone()
                    selected.append({"id": record_id, "source_record_id": row.get("record_id"),
                                     "source_url": row.get("source_url"), "upstream_revision": row.get("upstream_revision"),
                                     "source_family": row.get("source_family"), "language": row.get("language"),
                                     "index_state": "active_pair_model_unchecked" if pair else "missing_or_stale_pair"})
                    if len(selected) == limit:
                        break
            has_more = len(rows) > limit
            if (active_only or index_consistent) and active_index_digest() != active_digest:
                raise PermissionError("audit discovery active index changed")
            if time.monotonic() >= deadline:
                raise TimeoutError("audit discovery exceeded its budget")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("audit discovery exceeded its budget") from exc
            raise
        finally:
            store.connection.set_progress_handler(None, 0)
        current_catalog, _ = scoped_catalog(root, [dataset_id])
        current_decision = decide_access({**current_catalog["datasets"][0], "dataset_id": dataset_id}, {},
                                         Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id())
        if (current_catalog != catalog or not current_decision.allowed
                or current_decision.policy_version != dataset_decision.policy_version
                or store.generation() != generation or store.connection.execute("PRAGMA data_version").fetchone()[0] != version
                or store.connection.execute("PRAGMA schema_version").fetchone()[0] != schema_version
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
                or (new_only and index_watermark() != watermark)
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("audit discovery scope changed")
        next_cursor = None
        if has_more and last:
            core = {"dataset_id": dataset_id, "generation": generation, "registry_sha256": catalog["registry_sha256"],
                    "policy_version": dataset_decision.policy_version, "after": last, "active_only": active_only,
                    "schema_version": schema_version}
            if source_family is not None:
                core["source_family"] = source_family
            if language is not None:
                core["language"] = language
            if new_only:
                core.update({"new_only": True, "index_watermark": watermark})
            if active_only or index_consistent:
                core["active_index_sha256"] = active_digest
            if index_consistent:
                core["index_consistent"] = True
            if id_after is not None or id_through is not None:
                core.update({"id_after": id_after, "id_through": id_through})
            token = {**core, "cursor_id": stable_id("audit-discovery-cursor", core)}
            next_cursor = base64.urlsafe_b64encode(canonical_json(token)).decode("ascii")
    result = {"schema": "newera-audit-scope-suggestion-v1", "dataset_ids": [dataset_id],
            "record_ids": [item["id"] for item in selected], "records": selected, "next_cursor": next_cursor,
            "scanned_records": visited, "active_only": active_only, "new_only": new_only,
            "source_family": source_family, "language": language,
            "purpose": "audit_content_review", "split": "train",
            "governance_generation": generation, "index_schema": index_schema,
            "index_snapshot_sha256": active_digest if index_consistent else None,
            "training_eligibility": "not_evaluated"}
    if id_after is not None or id_through is not None:
        result["authorization_scope_sha256"] = hashlib.sha256(canonical_json({
            "dataset_id": dataset_id, "registry_sha256": catalog["registry_sha256"],
            "policy_version": dataset_decision.policy_version, "reviewer_id": local_reviewer_id(),
            "generation": generation, "schema_version": schema_version,
        })).hexdigest()
    return result
