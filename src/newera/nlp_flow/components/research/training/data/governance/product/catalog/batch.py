"""Resumable, bounded metadata inventory built on the read-only page scanner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from ...runtime.context import current_runtime_context
from .inventory import scan_page, summarize_index_coverage

COVERAGE_MAX_PAGES = 1024
COVERAGE_MAX_GROUPS = 4096
COVERAGE_MAX_BUDGET_SECONDS = 300

SCHEMA = "newera-catalog-inventory-v1"
GROUPS = {
    "records": ("dataset_id", "split", "status"),
    "chunks": ("dataset_id", "split", "status"),
    "embeddings": ("dataset_id", "split", "status", "model_revision", "model_registration"),
}
RECORD_IDENTITY_SCHEMA = "newera-catalog-record-metadata-chain-v1"
RECORD_IDENTITY_INITIAL = hashlib.sha256(RECORD_IDENTITY_SCHEMA.encode("ascii")).hexdigest()
RECORD_CONTENT_IDENTITY_SCHEMA = "newera-catalog-record-metadata-content-chain-v2"


def _workspace_root() -> Path:
    return current_runtime_context().require_project_root()


def _governance_database_path() -> Path:
    return current_runtime_context().data_root / "training_data_catalog/governance.sqlite"


def _record_chain_initial(schema: str) -> str:
    return hashlib.sha256(schema.encode("ascii")).hexdigest()


def _record_chain_step(digest: str, values: Sequence[Any]) -> str:
    payload = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(bytes.fromhex(digest) + payload).hexdigest()


def _validate_record_identity(identity: Any, expected_count: int) -> None:
    if (not isinstance(identity, dict) or set(identity) != {"schema", "count", "sha256"}
            or not isinstance(identity["schema"], str)
            or identity["schema"] not in {RECORD_IDENTITY_SCHEMA, RECORD_CONTENT_IDENTITY_SCHEMA}
            or isinstance(identity["count"], bool) or not isinstance(identity["count"], int)
            or identity["count"] != expected_count or not isinstance(identity["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])
            or (expected_count == 0 and identity["sha256"] != _record_chain_initial(identity["schema"]))):
        raise ValueError("invalid record metadata identity")


def registry_coverage(registry: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Compare registry declarations with a completed metadata inventory, never source content."""
    if not isinstance(registry, dict) or registry.get("version") != "training-data-registry-v1":
        raise ValueError("unsupported training data registry")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("registry datasets must be a list")
    declared = {}
    for dataset in datasets:
        if (not isinstance(dataset, dict) or not isinstance(dataset.get("id"), str) or not dataset["id"]
                or dataset["id"] in declared):
            raise ValueError("registry dataset identities must be unique nonempty strings")
        declared[dataset["id"]] = dataset
    if (not isinstance(state, dict) or state.get("schema") != SCHEMA or state.get("status") != "complete"
            or state.get("eligibility") != "not_evaluated"):
        raise ValueError("registry comparison requires a completed metadata inventory")
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for group, fields in GROUPS.items():
        rows = state.get(group)
        if not isinstance(rows, list):
            raise ValueError("inventory aggregate is missing")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid inventory aggregate")
            key = tuple(row.get(field) for field in fields)
            count = row.get("count")
            if (any(not isinstance(item, str) or not item for item in key) or key in seen
                    or isinstance(count, bool) or not isinstance(count, int) or count <= 0):
                raise ValueError("invalid inventory aggregate")
            seen.add(key)
            groups.setdefault(key[0], {name: [] for name in GROUPS})[group].append(
                {**{field: row[field] for field in fields if field != "dataset_id"}, "count": count}
            )
    entries = []
    for dataset_id in sorted(set(declared) | set(groups)):
        dataset = declared.get(dataset_id)
        counts = groups.get(dataset_id, {name: [] for name in GROUPS})
        entries.append({"dataset_id": dataset_id,
                        "registry_status": "declared" if dataset is not None else "not_in_registry",
                        "declared_layer": dataset.get("layer") if dataset is not None else None,
                        "record_state": "records_present" if counts["records"] else "no_records_in_store",
                        **counts})
    return {"schema": "newera-registry-coverage-v1", "inventory_generation": state.get("generation"),
            "registry_dataset_count": len(declared),
            "declared_with_records": sum(bool(groups.get(item, {}).get("records")) for item in declared),
            "unregistered_with_records": sum(bool(value["records"]) for key, value in groups.items() if key not in declared),
            "datasets": entries, "authorization": "not_evaluated", "eligibility": "not_evaluated",
            "limitations": ["registry declarations and database counts do not establish local availability or permissions",
                            "embedding counts are per model revision, not unique chunk counts"]}


def reconcile_catalog(database: Path | str, state: dict[str, Any], *, budget_seconds: float = 20) -> dict[str, Any]:
    """Compare a completed inventory with independently grouped, content-free SQL counts."""
    if (isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= 60):
        raise ValueError("reconciliation budget must be in (0, 60]")
    identity = _database_identity(Path(database))
    if (not isinstance(state, dict) or state.get("schema") != SCHEMA or state.get("status") != "complete"
            or state.get("database") != identity or state.get("eligibility") != "not_evaluated"):
        raise ValueError("reconciliation requires a completed inventory for this database")
    revisions = state.get("registered_revisions")
    if (not isinstance(revisions, list) or not revisions
            or any(not isinstance(item, str) or not item for item in revisions) or len(set(revisions)) != len(revisions)):
        raise ValueError("inventory model revisions are invalid")
    expected = {}
    for group, fields in GROUPS.items():
        rows = state.get(group)
        if not isinstance(rows, list):
            raise ValueError("inventory aggregate is missing")
        expected[group] = Counter()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid inventory aggregate")
            key = tuple(row.get(field) for field in fields)
            count = row.get("count")
            if (any(not isinstance(item, str) or not item for item in key)
                    or isinstance(count, bool) or not isinstance(count, int) or count <= 0
                    or key in expected[group]):
                raise ValueError("invalid inventory aggregate")
            expected[group][key] = count
    record_identity = state.get("record_identity")
    if record_identity is not None:
        _validate_record_identity(record_identity, sum(expected["records"].values()))
    queries = {
        "records": "SELECT dataset_id,split,CASE WHEN revoked THEN 'revoked' ELSE 'authorization_unassessed' END,"
                   "count(*) FROM records GROUP BY 1,2,3",
        "chunks": "SELECT r.dataset_id,r.split,CASE WHEN r.revoked OR c.revoked THEN 'revoked' "
                  "ELSE 'authorization_unassessed' END,count(*) FROM chunks c JOIN records r "
                  "ON r.id=c.record_stable_id GROUP BY 1,2,3",
        "embeddings": "SELECT r.dataset_id,r.split,CASE WHEN r.revoked OR c.revoked THEN 'revoked' "
                      "ELSE 'authorization_unassessed' END,e.model_revision,count(*) FROM chunk_embeddings e "
                      "JOIN chunks c ON c.id=e.chunk_id JOIN records r ON r.id=c.record_stable_id GROUP BY 1,2,3,4",
    }
    deadline = time.monotonic() + budget_seconds
    try:
        with closing(sqlite3.connect(Path(identity["path"]).as_uri() + "?mode=ro", uri=True,
                                    timeout=min(budget_seconds, 1), isolation_level=None)) as db:
            db.execute("PRAGMA query_only=ON")
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
            data_version = int(db.execute("PRAGMA data_version").fetchone()[0])
            db.execute("BEGIN")
            generation_row = db.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
            generation = str(generation_row[0]) if generation_row else None
            if generation != state.get("generation"):
                return {"status": "stale", "reason": "generation_changed", "generation": generation}
            checks = {}
            for group, sql in queries.items():
                actual = Counter()
                for row in db.execute(sql):
                    values = tuple(row[:-1])
                    if group == "embeddings":
                        values += ("registered" if values[-1] in revisions else "unregistered",)
                    actual[values] += row[-1]
                checks[group] = actual == expected[group]
            if record_identity is not None:
                identity_schema = record_identity["schema"]
                digest, count = _record_chain_initial(identity_schema), 0
                columns = "id,dataset_id,split,upstream_revision,revoked"
                if identity_schema == RECORD_CONTENT_IDENTITY_SCHEMA:
                    columns += ",content_sha256"
                for row in db.execute(f"SELECT {columns} FROM records ORDER BY id"):
                    digest = _record_chain_step(digest, row)
                    count += 1
                    if time.monotonic() >= deadline:
                        raise TimeoutError("catalog reconciliation exceeded its budget")
                checks["record_metadata"] = count == record_identity["count"] and digest == record_identity["sha256"]
            if time.monotonic() >= deadline:
                raise TimeoutError("catalog reconciliation exceeded its budget")
            db.execute("ROLLBACK")
            if int(db.execute("PRAGMA data_version").fetchone()[0]) != data_version:
                current = db.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
                return {"status": "stale", "reason": "database_changed_during_reconciliation",
                        "generation": str(current[0]) if current else None}
    except sqlite3.OperationalError as error:
        if "interrupt" in str(error).lower():
            raise TimeoutError("catalog reconciliation exceeded its budget") from error
        raise
    try:
        same_database = _database_identity(Path(identity["path"])) == identity
    except FileNotFoundError:
        same_database = False
    checks["database_identity"] = same_database
    full_identity = record_identity is not None and record_identity["schema"] == RECORD_CONTENT_IDENTITY_SCHEMA
    status = "failed" if not all(checks.values()) else "pass" if full_identity else "incomplete"
    return {"schema": "newera-catalog-reconciliation-v1", "status": status,
            "generation": generation, "checks": checks, "eligibility": "not_evaluated",
            "record_identity_check": ("not_available_legacy_inventory" if record_identity is None else
                                      "checked_metadata_and_stored_content_digest" if
                                      record_identity["schema"] == RECORD_CONTENT_IDENTITY_SCHEMA else
                                      "checked_metadata_only"),
            "next_action": ("investigate_failed_checks" if status == "failed" else
                            "rescan_with_v2_record_identity" if status == "incomplete" else "none"),
            "limitations": ["metadata only; not authorization, content quality, or vector integrity",
                            "generation does not detect writes that bypass the application protocol between pages"]}


def _database_identity(database: Path) -> dict[str, Any]:
    resolved = database.resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "device": stat.st_dev, "inode": stat.st_ino}


def scan_catalog(
    database: Path | str,
    *,
    registered_revisions: Sequence[str],
    state: dict[str, Any] | None = None,
    page_size: int = 100,
    max_pages: int = 10,
    budget_seconds: float = 10,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Collect pages until completion or budget, retaining only aggregated metadata.

    The resume state is trusted local input, not a signed audit receipt. A store
    generation fence detects protocol-compliant mutations between pages; it does
    not detect arbitrary SQLite writes that bypass generation updates.
    """
    if isinstance(registered_revisions, (str, bytes)):
        raise ValueError("registered_revisions must be a sequence of exact revision strings")
    revisions = sorted(set(registered_revisions))
    if not revisions or any(not isinstance(item, str) or not item for item in revisions):
        raise ValueError("at least one exact model revision is required")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 500:
        raise ValueError("page_size must be an integer in [1, 500]")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or not 1 <= max_pages <= 100:
        raise ValueError("max_pages must be an integer in [1, 100]")
    if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 60:
        raise ValueError("budget_seconds must be in (0, 60]")
    identity = _database_identity(Path(database))
    if state is None:
        result: dict[str, Any] = {"schema": SCHEMA, "database": identity, "registered_revisions": revisions,
                                  "generation": None, "next_cursor": None, "pages": 0, "status": "partial",
                                  "eligibility": "not_evaluated", "record_identity": {
                                      "schema": RECORD_CONTENT_IDENTITY_SCHEMA, "count": 0,
                                      "sha256": _record_chain_initial(RECORD_CONTENT_IDENTITY_SCHEMA)},
                                  **{group: [] for group in GROUPS}}
    else:
        if (state.get("schema") != SCHEMA or state.get("database") != identity
                or state.get("registered_revisions") != revisions or state.get("status") != "partial"):
            raise ValueError("resume state does not match database, revisions, schema or partial status")
        result = {**state}
    counters: dict[str, Counter] = {}
    for group, fields in GROUPS.items():
        counters[group] = Counter()
        for row in result[group]:
            key = tuple(row[field] for field in fields)
            count = row["count"]
            if (any(not isinstance(value, str) or not value for value in key)
                    or isinstance(count, bool) or not isinstance(count, int) or count <= 0 or key in counters[group]):
                raise ValueError("invalid aggregate in resume state")
            counters[group][key] = count
    if result.get("record_identity") is not None:
        _validate_record_identity(result["record_identity"], sum(counters["records"].values()))
    pages, cursor, generation = result["pages"], result["next_cursor"], result["generation"]
    if (isinstance(pages, bool) or not isinstance(pages, int) or pages < 0
            or (pages == 0 and (cursor is not None or generation is not None or any(counters.values())))
            or (pages > 0 and (not isinstance(cursor, str) or not cursor
                               or not isinstance(generation, str) or not generation or not counters["records"]))
            or result.get("eligibility") != "not_evaluated"):
        raise ValueError("invalid progress in resume state")
    deadline = time.monotonic() + budget_seconds
    result.pop("reason", None)
    for _ in range(max_pages):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (cancelled and cancelled()):
            result["reason"] = "cancelled_or_timeout"
            break
        page = scan_page(identity["path"], cursor=result["next_cursor"], limit=page_size,
                         expected_generation=result["generation"], timeout_seconds=min(remaining, 2.0),
                         cancelled=cancelled,
                         include_content_sha256=(result.get("record_identity") or {}).get("schema") ==
                         RECORD_CONTENT_IDENTITY_SCHEMA)
        try:
            same_database = _database_identity(Path(identity["path"])) == identity
        except FileNotFoundError:
            same_database = False
        if not same_database:
            result.update(status="stale", reason="database_replaced")
            break
        if "records" not in page:
            result["status"] = page["status"]
            result["reason"] = page.get("reason", "generation_changed")
            if page["status"] == "stale":
                result["observed_generation"] = page["generation"]
            break
        summary = summarize_index_coverage(page, revisions)
        if result.get("record_identity") is not None:
            identity_state = dict(result["record_identity"])
            for record in page["records"]:
                values = [record[field] for field in ("id", "dataset_id", "split", "upstream_revision", "revoked")]
                if identity_state["schema"] == RECORD_CONTENT_IDENTITY_SCHEMA:
                    values.append(record["content_sha256"])
                identity_state["sha256"] = _record_chain_step(identity_state["sha256"], values)
                identity_state["count"] += 1
            result["record_identity"] = identity_state
        for group, fields in GROUPS.items():
            for row in summary[group]:
                counters[group][tuple(row[field] for field in fields)] += row["count"]
        result.update(generation=page["generation"], next_cursor=page["next_cursor"],
                      pages=result["pages"] + 1, status=page["status"])
        if result["status"] == "complete":
            break
    else:
        result["reason"] = "page_budget"
    for group, fields in GROUPS.items():
        result[group] = [dict(zip((*fields, "count"), (*key, count), strict=True))
                         for key, count in sorted(counters[group].items())]
    return result



def scan_authorized_source_coverage(dataset_id: str, *, state: dict[str, Any] | None = None,
                                    page_size: int = 100, max_pages: int = 100,
                                    budget_seconds: float = 60, page_fetch: Callable[..., dict[str, Any]] | None = None,
                                    progress: Callable[[dict[str, Any]], None] | None = None,
                                    id_after: str | None = None, id_through: str | None = None) -> dict[str, Any]:
    """Replay-verified, bounded coverage aggregation over authorized metadata pages.

    A partial checkpoint is only a hint: every prior page is re-read and its
    digest checked before continuing. A complete result requires a second pass
    over all pages. External changes that bypass the governance generation and
    occur between checks cannot be made atomic with filesystem authorization.
    """
    from ...provenance.identity import canonical_json
    from ..search.service import summarize_audit_source_coverage

    if (not isinstance(dataset_id, str) or not dataset_id or len(dataset_id) > 512
            or isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 100
            or isinstance(max_pages, bool) or not isinstance(max_pages, int) or not 1 <= max_pages <= 256
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= COVERAGE_MAX_BUDGET_SECONDS):
        raise ValueError("invalid authorized coverage scan bounds")
    for value in (id_after, id_through):
        if value is not None and (not isinstance(value, str) or not value or len(value) > 512
                                  or any(ord(char) < 32 for char in value)):
            raise ValueError("invalid authorized coverage ID range")
    if id_after is not None and id_through is not None and id_after >= id_through:
        raise ValueError("empty or reversed authorized coverage ID range")
    fetch = page_fetch or summarize_audit_source_coverage
    deadline = time.monotonic() + budget_seconds
    schema = "newera-authorized-source-coverage-scan-v1"
    history: list[str] = []
    if state is not None:
        if (not isinstance(state, dict) or state.get("schema") != schema or state.get("status") != "partial"
                or state.get("dataset_id") != dataset_id or state.get("page_size") != page_size
                or state.get("id_after") != id_after or state.get("id_through") != id_through
                or not isinstance(state.get("page_digests"), list) or len(state["page_digests"]) > COVERAGE_MAX_PAGES
                or any(not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x)
                       for x in state["page_digests"])):
            raise ValueError("invalid authorized coverage checkpoint")
        history = list(state["page_digests"])
    counts: dict[tuple[str | None, str | None], Counter] = {}
    cursor = None
    ended = False
    authorized = scanned = 0
    generation = None
    index_fingerprint = None
    authorization_scope = None
    def consume(page: dict[str, Any]) -> None:
        nonlocal authorized, scanned, generation, index_fingerprint, authorization_scope
        if generation is None:
            generation, index_fingerprint = page["governance_generation"], page["index_snapshot_sha256"]
            authorization_scope = page.get("authorization_scope_sha256")
        elif (generation, index_fingerprint) != (page["governance_generation"], page["index_snapshot_sha256"]):
            raise PermissionError("coverage generation or active index changed between pages")
        elif authorization_scope != page.get("authorization_scope_sha256"):
            raise PermissionError("coverage authorization scope changed between pages")
        authorized += page["authorized_records"]
        scanned += page["scanned_records"]
        for group in page["groups"]:
            key = (group["source_family"], group["language"])
            if key not in counts and len(counts) >= COVERAGE_MAX_GROUPS:
                raise ValueError("authorized coverage exceeds the source/language group budget")
            bucket = counts.setdefault(key, Counter())
            for name in ("records", "active_pair_model_unchecked", "missing_or_stale_pair"):
                bucket[name] += group[name]
    def report(phase: str, page_number: int) -> None:
        if progress is not None and (page_number == 1 or page_number % 10 == 0):
            progress({"phase": phase, "pages": page_number})
    def read(cursor_value: str | None) -> tuple[dict[str, Any], str]:
        if time.monotonic() >= deadline:
            raise TimeoutError("coverage replay exceeded its wall budget")
        range_args = {"id_after": id_after, "id_through": id_through} if id_after is not None or id_through is not None else {}
        page = fetch(dataset_id, cursor=cursor_value, limit=page_size, **range_args)
        if (not isinstance(page, dict) or page.get("schema") != "newera-audit-source-coverage-page-v1"
                or page.get("dataset_id") != dataset_id or page.get("scope") != "authorized_records_in_this_page_only"
                or page.get("id_after") != id_after or page.get("id_through") != id_through
                or ((id_after is not None or id_through is not None)
                    and (not isinstance(page.get("authorization_scope_sha256"), str)
                         or len(page["authorization_scope_sha256"]) != 64
                         or any(c not in "0123456789abcdef" for c in page["authorization_scope_sha256"])))
                or not isinstance(page.get("groups"), list) or not isinstance(page.get("scanned_records"), int)
                or not isinstance(page.get("authorized_records"), int)
                or isinstance(page.get("governance_generation"), bool) or not isinstance(page.get("governance_generation"), int)
                or not isinstance(page.get("index_snapshot_sha256"), str) or len(page["index_snapshot_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in page["index_snapshot_sha256"])
                or page.get("last_page") is not (page.get("next_cursor") is None)):
            raise ValueError("invalid authorized coverage page")
        return page, hashlib.sha256(canonical_json(page)).hexdigest()
    for number, expected in enumerate(history, 1):
        if ended:
            raise PermissionError("coverage checkpoint extends beyond the final page")
        page, digest = read(cursor)
        if digest != expected:
            raise PermissionError("coverage checkpoint no longer matches authorized pages")
        consume(page)
        cursor = page["next_cursor"]
        ended = page["last_page"]
        report("resume_replay", number)
    if state is not None and (state.get("pages") != len(history) or state.get("next_cursor") != cursor or state.get("end_seen") is not ended
                              or state.get("authorized_records") != authorized or state.get("scanned_records") != scanned
                              or state.get("governance_generation") != generation
                              or state.get("index_snapshot_sha256") != index_fingerprint
                              or state.get("authorization_scope_sha256") != authorization_scope):
        raise PermissionError("coverage checkpoint summary disagrees with replay")
    for _ in range(max_pages):
        if ended or len(history) >= COVERAGE_MAX_PAGES or time.monotonic() >= deadline:
            break
        page, digest = read(cursor)
        history.append(digest)
        consume(page)
        report("scan", len(history))
        cursor = page["next_cursor"]
        ended = page["last_page"]
    verified = False
    if ended:
        verify_cursor = None
        verified = True
        for index, expected in enumerate(history):
            if time.monotonic() >= deadline:
                verified = False
                break
            page, digest = read(verify_cursor)
            if digest != expected or (page["last_page"] != (index == len(history) - 1)):
                raise PermissionError("coverage changed during final replay")
            verify_cursor = page["next_cursor"]
            report("final_replay", index + 1)
        if time.monotonic() >= deadline:
            verified = False
    groups = [{"source_family": key[0], "language": key[1], **dict(bucket)}
              for key, bucket in sorted(counts.items(), key=lambda item: (item[0][0] or "", item[0][1] or ""))]
    result = {"schema": schema, "dataset_id": dataset_id, "page_size": page_size,
            "status": "complete" if verified else "partial", "end_seen": ended,
            "reason": None if verified else ("total_page_limit" if len(history) >= COVERAGE_MAX_PAGES and not ended
                                             else "final_replay_budget" if ended else "page_or_time_budget"),
            "next_cursor": cursor, "page_digests": history, "pages": len(history),
            "authorized_records": authorized, "scanned_records": scanned, "groups": groups,
            "governance_generation": generation, "index_snapshot_sha256": index_fingerprint,
            "replay_verified": verified, "training_eligibility": "not_evaluated",
            "scope": "authorized_train_audit_metadata", "model_compatibility": "not_evaluated",
            "limitations": "point-in-time replay; untracked direct writes and changes after verification are not atomic"}
    if id_after is not None or id_through is not None:
        result.update(id_after=id_after, id_through=id_through, authorization_scope_sha256=authorization_scope)
    return result


def plan_coverage_shards(dataset_id: str, boundaries: Sequence[str]) -> dict[str, Any]:
    """Describe ordered, gapless, disjoint ID ranges covering the entire dataset."""
    if (not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 512
            or not isinstance(boundaries, (list, tuple)) or not 1 <= len(boundaries) <= 63
            or any(not isinstance(value, str) or not 1 <= len(value) <= 512
                   or any(ord(char) < 32 for char in value) for value in boundaries)
            or any(left >= right for left, right in zip(boundaries, boundaries[1:]))):
        raise ValueError("coverage shard boundaries must be strictly increasing bounded strings")
    edges = [None, *boundaries, None]
    return {"schema": "newera-authorized-coverage-shard-plan-v1", "dataset_id": dataset_id,
            "boundaries": list(boundaries),
            "shards": [{"id_after": lower, "id_through": upper}
                       for lower, upper in zip(edges, edges[1:])]}


def discover_coverage_shard_plan(dataset_id: str, *, target_records: int = 5000, max_pages: int = 256,
                                 budget_seconds: float = 60, page_fetch: Callable[..., dict[str, Any]] | None = None,
                                 progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Derive shard boundaries solely from authorized IDs and replay the complete discovery."""
    from ...provenance.identity import canonical_json
    from ..catalog.scoped_snapshot import suggest_audit_scope

    if (not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 512
            or type(target_records) is not int or not 1 <= target_records <= 102400
            or type(max_pages) is not int or not 1 <= max_pages <= 1024
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= COVERAGE_MAX_BUDGET_SECONDS):
        raise ValueError("invalid authorized shard planning bounds")
    repo = _workspace_root()
    fetch = page_fetch or (lambda dataset, **kwargs: suggest_audit_scope(
        repo, _governance_database_path(), dataset_id=dataset, **kwargs))
    deadline = time.monotonic() + budget_seconds
    hashes: list[str] = []
    boundaries: list[str] = []
    identity = None
    count = 0
    cursor = None
    previous_id = None
    pending = None
    seen_cursors = set()
    def read(current: str | None) -> tuple[dict[str, Any], str]:
        if time.monotonic() >= deadline:
            raise TimeoutError("authorized shard planning exceeded its wall budget")
        page = fetch(dataset_id, limit=100, cursor=current, index_consistent=True)
        if (not isinstance(page, dict) or page.get("schema") != "newera-audit-scope-suggestion-v1"
                or page.get("dataset_ids") != [dataset_id] or page.get("purpose") != "audit_content_review"
                or page.get("split") != "train" or not isinstance(page.get("record_ids"), list)
                or len(page["record_ids"]) > 100 or type(page.get("governance_generation")) is not int
                or not isinstance(page.get("index_snapshot_sha256"), str)
                or len(page["index_snapshot_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in page["index_snapshot_sha256"])
                or (page.get("next_cursor") is not None and not isinstance(page["next_cursor"], str))):
            raise ValueError("invalid authorized discovery page for shard planning")
        projection = {key: page.get(key) for key in ("record_ids", "next_cursor", "scanned_records",
                                                       "governance_generation", "index_snapshot_sha256")}
        return page, hashlib.sha256(canonical_json(projection)).hexdigest()
    for number in range(1, max_pages + 1):
        page, digest = read(cursor)
        current_identity = (page["governance_generation"], page["index_snapshot_sha256"])
        if identity is None:
            identity = current_identity
        elif identity != current_identity:
            raise PermissionError("authorized discovery changed during shard planning")
        hashes.append(digest)
        for record_id in page["record_ids"]:
            if (not isinstance(record_id, str) or not 1 <= len(record_id) <= 512
                    or any(ord(c) < 32 for c in record_id) or (previous_id is not None and record_id <= previous_id)):
                raise ValueError("authorized discovery IDs must be strictly ordered")
            if pending is not None:
                boundaries.append(pending)
                pending = None
                if len(boundaries) > 63:
                    raise ValueError("authorized shard plan exceeds 64 shards; increase target size")
            count += 1
            if count % target_records == 0:
                pending = record_id
            previous_id = record_id
        if progress is not None and (number == 1 or number % 10 == 0):
            progress({"phase": "plan_scan", "pages": number})
        cursor = page["next_cursor"]
        if cursor is None:
            break
        if cursor in seen_cursors:
            raise PermissionError("authorized discovery cursor did not advance")
        seen_cursors.add(cursor)
    else:
        raise ValueError("authorized shard planning exceeded its page budget")
    cursor = None
    for number, expected in enumerate(hashes, 1):
        page, digest = read(cursor)
        if digest != expected or (page["next_cursor"] is None) != (number == len(hashes)):
            raise PermissionError("authorized discovery changed during shard plan replay")
        cursor = page["next_cursor"]
        if progress is not None and (number == 1 or number % 10 == 0):
            progress({"phase": "plan_replay", "pages": number})
    if time.monotonic() >= deadline:
        raise TimeoutError("authorized shard planning exceeded its wall budget")
    return {"schema": "newera-authorized-coverage-auto-plan-v1", "status": "complete",
            "dataset_id": dataset_id, "target_records": target_records, "authorized_records": count,
            "pages": len(hashes), "plan": plan_coverage_shards(dataset_id, boundaries) if boundaries else None,
            "governance_generation": identity[0], "index_snapshot_sha256": identity[1],
            "training_eligibility": "not_evaluated", "replay_verified": True,
            "limitations": "sequential replay; authorized boundaries and counts may become stale after planning"}


def verify_and_merge_coverage_shards(plan: dict[str, Any], reports: Sequence[dict[str, Any]], *,
                                     budget_seconds: float = 60,
                                     page_fetch: Callable[..., dict[str, Any]] | None = None,
                                     progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Reauthorize and replay every complete shard before returning a point-in-time aggregate.

    This internal function does not authenticate files or job receipts; callers must
    bind inputs and execution to the supervisor before exposing it as a product job.
    """
    from ...provenance.identity import canonical_json

    if (not isinstance(plan, dict) or plan.get("schema") != "newera-authorized-coverage-shard-plan-v1"
            or plan != plan_coverage_shards(plan.get("dataset_id"), plan.get("boundaries"))
            or not isinstance(reports, (list, tuple)) or len(reports) != len(plan["shards"])
            or isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float))
            or not 0 < budget_seconds <= COVERAGE_MAX_BUDGET_SECONDS):
        raise ValueError("invalid coverage shard merge inputs")
    deadline = time.monotonic() + budget_seconds
    counters: dict[tuple[str | None, str | None], Counter] = {}
    identity = None
    authorized = scanned = pages = 0
    report_digests = []
    for index, (bounds, report) in enumerate(zip(plan["shards"], reports, strict=True), 1):
        if progress is not None:
            progress({"phase": "shard_replay", "shard": index, "shards": len(reports)})
        if (not isinstance(report, dict) or report.get("schema") != "newera-authorized-source-coverage-scan-v1"
                or report.get("dataset_id") != plan["dataset_id"] or report.get("status") != "complete"
                or report.get("end_seen") is not True or report.get("replay_verified") is not True
                or report.get("id_after") != bounds["id_after"] or report.get("id_through") != bounds["id_through"]):
            raise ValueError("coverage shard report does not match its complete planned range")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("coverage shard merge exceeded its wall budget")
        replay = scan_authorized_source_coverage(plan["dataset_id"], state={**report, "status": "partial"},
            page_size=report.get("page_size"), max_pages=1, budget_seconds=remaining, page_fetch=page_fetch, **bounds)
        if replay["status"] != "complete":
            raise TimeoutError("coverage shard merge could not complete final replay")
        keys = ("page_digests", "pages", "authorized_records", "scanned_records", "groups", "governance_generation",
                "index_snapshot_sha256", "authorization_scope_sha256", "next_cursor", "end_seen")
        if any(replay.get(key) != report.get(key) for key in keys):
            raise PermissionError("coverage shard report disagrees with reauthorized replay")
        current = (replay["governance_generation"], replay["index_snapshot_sha256"], replay["authorization_scope_sha256"])
        if identity is None:
            identity = current
        elif identity != current:
            raise PermissionError("coverage shards do not share the same authorization and index snapshot")
        authorized += replay["authorized_records"]
        scanned += replay["scanned_records"]
        pages += replay["pages"]
        for group in replay["groups"]:
            key = (group["source_family"], group["language"])
            if key not in counters and len(counters) >= COVERAGE_MAX_GROUPS:
                raise ValueError("merged coverage exceeds the source/language group budget")
            bucket = counters.setdefault(key, Counter())
            for name in ("records", "active_pair_model_unchecked", "missing_or_stale_pair"):
                bucket[name] += group[name]
        report_digests.append(hashlib.sha256(canonical_json(report)).hexdigest())
    if time.monotonic() >= deadline:
        raise TimeoutError("coverage shard merge exceeded its wall budget")
    groups = [{"source_family": key[0], "language": key[1], **dict(bucket)}
              for key, bucket in sorted(counters.items(), key=lambda item: (item[0][0] or "", item[0][1] or ""))]
    return {"schema": "newera-authorized-coverage-shard-merge-v1", "status": "complete",
            "dataset_id": plan["dataset_id"], "plan_sha256": hashlib.sha256(canonical_json(plan)).hexdigest(),
            "report_sha256": report_digests, "shards": len(reports), "pages": pages, "authorized_records": authorized,
            "scanned_records": scanned, "groups": groups, "governance_generation": identity[0],
            "index_snapshot_sha256": identity[1], "authorization_scope_sha256": identity[2],
            "current_authorization": "rechecked_during_sequential_replay", "training_eligibility": "not_evaluated",
            "limitations": "sequential replay, not an atomic cross-shard or filesystem authorization snapshot"}


def run_coverage_merge_manifest(path: Path, expected_sha256: str, *, budget_seconds: float,
                                progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Replay bounded, digest-bound inputs; the submitting supervisor verifies their job receipts."""
    from ..jobs.supervisor import _read_regular_input

    raw = _read_regular_input(path, 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PermissionError("coverage merge manifest digest changed")
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "plan", "inputs"}
            or manifest["schema"] != "newera-coverage-merge-input-v1" or not isinstance(manifest["inputs"], list)
            or not 2 <= len(manifest["inputs"]) <= 64):
        raise ValueError("invalid coverage merge manifest")
    root = path.parent.resolve(strict=True)
    inputs = []
    total = 0
    for item in manifest["inputs"]:
        if (not isinstance(item, dict) or set(item) != {"run_id", "path", "sha256"}
                or not isinstance(item["path"], str) or Path(item["path"]).name != item["path"]
                or item["path"] in {"", ".", ".."} or not isinstance(item["sha256"], str)
                or len(item["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in item["sha256"])):
            raise ValueError("invalid coverage merge input reference")
        data = _read_regular_input(root / item["path"], 8 * 1024 * 1024)
        total += len(data)
        if total > 32 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise PermissionError("coverage merge input changed or exceeded its budget")
        inputs.append(data)
    result = verify_and_merge_coverage_shards(manifest["plan"], [json.loads(data) for data in inputs],
                                               budget_seconds=budget_seconds, progress=progress)
    if (_read_regular_input(path, 1024 * 1024) != raw
            or any(_read_regular_input(root / item["path"], 8 * 1024 * 1024) != data
                   for item, data in zip(manifest["inputs"], inputs, strict=True))):
        raise PermissionError("coverage merge inputs changed during replay")
    result["merge_manifest_sha256"] = expected_sha256
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only resumable catalog metadata inventory")
    parser.add_argument("database", type=Path)
    parser.add_argument("--revision", action="append", help="exact registered index revision")
    parser.add_argument("--source-coverage", help="aggregate authorized source coverage for one dataset")
    parser.add_argument("--coverage-plan", help="derive replay-verified authorized shard boundaries")
    parser.add_argument("--target-records", type=int, default=5000)
    parser.add_argument("--merge-manifest", type=Path, help="supervisor-created shard merge input")
    parser.add_argument("--merge-sha256", help="exact shard merge input digest")
    parser.add_argument("--id-after", help="exclusive lower record ID bound for a coverage shard")
    parser.add_argument("--id-through", help="inclusive upper record ID bound for a coverage shard")
    parser.add_argument("--resume-sha256", help="expected exact checkpoint digest for authorized coverage")
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument("--resume", type=Path, help="trusted JSON result from a previous partial scan")
    previous.add_argument("--reconcile", type=Path, help="compare a completed inventory against read-only SQL counts")
    parser.add_argument("--coverage-registry", type=Path, help="also compare a reconciled inventory with this registry")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--budget-seconds", type=float, default=10)
    parser.add_argument("--output", type=Path, help="create a new JSON result file; never overwrite an existing file")
    args = parser.parse_args()
    if args.coverage_registry and not args.reconcile:
        parser.error("--coverage-registry requires --reconcile")
    if args.source_coverage or args.merge_manifest or args.coverage_plan:
        if args.revision or args.reconcile or args.coverage_registry or bool(args.resume) != bool(args.resume_sha256):
            parser.error("authorized coverage accepts only a digest-bound partial resume")
        if args.merge_manifest and (args.source_coverage or not args.merge_sha256 or args.resume
                                    or args.id_after is not None or args.id_through is not None or not args.output):
            parser.error("coverage merge requires only a digest-bound manifest and output")
        if args.source_coverage and args.merge_sha256:
            parser.error("coverage scan does not accept a merge digest")
        if args.coverage_plan and (args.source_coverage or args.merge_manifest or args.merge_sha256 or args.resume
                                   or args.id_after is not None or args.id_through is not None or not args.output):
            parser.error("coverage planning requires only a dataset and output")
        if args.database.resolve(strict=True) != _governance_database_path().resolve(strict=True):
            parser.error("authorized coverage uses only the live governance catalog")
    elif (not args.revision or args.resume_sha256 or args.merge_sha256
          or args.id_after is not None or args.id_through is not None):
        parser.error("inventory requires at least one revision")
    state = None
    input_digest = None
    if args.resume or args.reconcile:
        if args.source_coverage:
            from ..jobs.supervisor import _read_regular_input
            previous_bytes = _read_regular_input(args.resume, 8 * 1024 * 1024)
        else:
            with (args.resume or args.reconcile).open("rb") as stream:
                previous_bytes = stream.read(8 * 1024 * 1024 + 1)
        if len(previous_bytes) > 8 * 1024 * 1024:
            raise ValueError("inventory state exceeds 8 MiB")
        input_digest = hashlib.sha256(previous_bytes).hexdigest()
        if args.source_coverage and input_digest != args.resume_sha256:
            raise PermissionError("authorized coverage checkpoint digest changed")
        state = json.loads(previous_bytes)
    if args.coverage_plan:
        result = discover_coverage_shard_plan(args.coverage_plan, target_records=args.target_records,
            max_pages=args.max_pages, budget_seconds=args.budget_seconds,
            progress=lambda event: print(json.dumps(event), flush=True))
    elif args.merge_manifest:
        if args.merge_manifest.resolve(strict=True).parent != args.output.resolve().parent:
            raise PermissionError("coverage merge manifest and output must share a directory")
        result = run_coverage_merge_manifest(args.merge_manifest, args.merge_sha256, budget_seconds=args.budget_seconds,
                                              progress=lambda event: print(json.dumps(event), flush=True))
    elif args.source_coverage:
        result = scan_authorized_source_coverage(args.source_coverage, state=state, page_size=args.page_size,
                                                 max_pages=args.max_pages, budget_seconds=args.budget_seconds,
                                                 id_after=args.id_after, id_through=args.id_through,
                                                 progress=(lambda event: print(json.dumps(event), flush=True))
                                                 if args.output is not None else None)
        if args.resume and _read_regular_input(args.resume, 8 * 1024 * 1024) != previous_bytes:
            raise PermissionError("authorized coverage checkpoint changed during replay")
        if args.resume:
            result["resume_input_sha256"] = input_digest
    elif args.reconcile:
        if not isinstance(state, dict) or state.get("registered_revisions") != sorted(set(args.revision)):
            raise ValueError("reconciliation revisions differ from the inventory")
        result = reconcile_catalog(args.database, state, budget_seconds=args.budget_seconds)
        result["input_sha256"] = input_digest
        if args.coverage_registry and result["status"] == "pass":
            with args.coverage_registry.open("rb") as stream:
                registry_bytes = stream.read(8 * 1024 * 1024 + 1)
            if len(registry_bytes) > 8 * 1024 * 1024:
                raise ValueError("registry exceeds 8 MiB")
            result["registry_coverage"] = registry_coverage(json.loads(registry_bytes), state)
            result["registry_sha256"] = hashlib.sha256(registry_bytes).hexdigest()
    else:
        result = scan_catalog(args.database, registered_revisions=args.revision, state=state,
                              page_size=args.page_size, max_pages=args.max_pages, budget_seconds=args.budget_seconds)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if (args.source_coverage or args.merge_manifest or args.coverage_plan) and len(rendered.encode("utf-8")) > 8 * 1024 * 1024:
        raise ValueError("authorized coverage result exceeds its artifact budget")
    if args.output is None:
        print(rendered, end="")
    else:
        if args.source_coverage or args.merge_manifest or args.coverage_plan:
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            stream = os.fdopen(fd, "w", encoding="utf-8")
        else:
            stream = args.output.open("x", encoding="utf-8")
        with stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
    return 0 if result["status"] in {"complete", "partial", "pass"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
