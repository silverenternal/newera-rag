"""Transactional SQLite catalog for record/chunk provenance and consumption."""
from __future__ import annotations

import json
import hashlib
import re
import sqlite3
import threading
import uuid
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from ..policy.contract import (AccessDecision, Purpose, _policy_version, ROUTE_BY_PURPOSE,
                               PURPOSE_BY_ROUTE, local_reviewer_id)
from ..provenance.identity import canonical_json, stable_id
from ..provenance.records import validate_record
from ..provenance.route_approval import verify_route_approval
from .gpu import require_rocm_cuda0
from ..rag5.ledger import RAG5Ledger, delivery_code_sha256


def _workspace_root() -> Path:
    """Resolve repository-bound authorization evidence through runtime config."""
    from .context import current_runtime_context

    return current_runtime_context().require_project_root()

DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS records (
 id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, record_id TEXT NOT NULL,
 upstream_revision TEXT NOT NULL, split TEXT NOT NULL, content_sha256 TEXT NOT NULL,
 metadata_json TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0,
 UNIQUE(dataset_id, record_id, upstream_revision));
CREATE TABLE IF NOT EXISTS quality_measurements (
 id TEXT PRIMARY KEY, record_stable_id TEXT NOT NULL REFERENCES records(id),
 dataset_id TEXT NOT NULL, record_content_sha256 TEXT NOT NULL,
 measurement_sha256 TEXT NOT NULL, rule_version TEXT NOT NULL, rule_sha256 TEXT NOT NULL,
 evidence_path TEXT NOT NULL, evidence_sha256 TEXT NOT NULL,
 measurement_json TEXT NOT NULL, generation INTEGER NOT NULL, created_at_utc TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS quality_measurements_by_record
 ON quality_measurements(record_stable_id,generation DESC,id);
CREATE TRIGGER IF NOT EXISTS quality_measurements_no_update BEFORE UPDATE ON quality_measurements
 BEGIN SELECT RAISE(ABORT,'quality measurements are append-only'); END;
CREATE TRIGGER IF NOT EXISTS quality_measurements_no_delete BEFORE DELETE ON quality_measurements
 BEGIN SELECT RAISE(ABORT,'quality measurements are append-only'); END;
CREATE TABLE IF NOT EXISTS chunks (
 id TEXT PRIMARY KEY, record_stable_id TEXT NOT NULL REFERENCES records(id),
 dataset_id TEXT NOT NULL, split TEXT NOT NULL, start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
 content_sha256 TEXT NOT NULL, chunker_version TEXT NOT NULL, content TEXT NOT NULL,
 metadata_json TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS chunks_by_record_offset ON chunks(record_stable_id,start_char,id);
CREATE TABLE IF NOT EXISTS chunk_embeddings (
 chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
 model_revision TEXT NOT NULL, dimensions INTEGER NOT NULL, vector BLOB NOT NULL,
 PRIMARY KEY(chunk_id, model_revision));
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(content, content='chunks', content_rowid='rowid');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
 INSERT INTO chunk_fts(rowid, content) VALUES (new.rowid, new.content); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
 INSERT INTO chunk_fts(chunk_fts, rowid, content) VALUES('delete', old.rowid, old.content); END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks
 WHEN old.content IS NOT new.content OR old.rowid IS NOT new.rowid BEGIN
 INSERT INTO chunk_fts(chunk_fts, rowid, content) VALUES('delete', old.rowid, old.content);
 INSERT INTO chunk_fts(rowid, content) VALUES (new.rowid, new.content); END;
CREATE TABLE IF NOT EXISTS product_lexical_generations (
 id TEXT PRIMARY KEY, record_id TEXT NOT NULL REFERENCES records(id), dataset_id TEXT NOT NULL,
 source_generation INTEGER NOT NULL, source_sha256 TEXT NOT NULL, chunker_version TEXT NOT NULL,
 tokenizer_fingerprint TEXT NOT NULL, expected_ids_sha256 TEXT NOT NULL, expected_count INTEGER NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('building','verified','active','retired')));
CREATE TRIGGER IF NOT EXISTS product_lexical_manifest_no_rewrite BEFORE UPDATE ON product_lexical_generations
 WHEN old.id IS NOT new.id OR old.record_id IS NOT new.record_id OR old.dataset_id IS NOT new.dataset_id
 OR old.source_generation IS NOT new.source_generation OR old.source_sha256 IS NOT new.source_sha256
 OR old.chunker_version IS NOT new.chunker_version OR old.tokenizer_fingerprint IS NOT new.tokenizer_fingerprint
 OR old.expected_ids_sha256 IS NOT new.expected_ids_sha256 OR old.expected_count IS NOT new.expected_count
 BEGIN SELECT RAISE(ABORT,'index manifest is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_lexical_manifest_no_delete BEFORE DELETE ON product_lexical_generations
 BEGIN SELECT RAISE(ABORT,'index manifest is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_lexical_manifest_state_guard BEFORE UPDATE OF state ON product_lexical_generations
 WHEN NOT ((old.state='building' AND new.state='verified') OR (old.state='verified' AND new.state='active')
 OR (old.state='active' AND new.state='retired') OR (old.state='retired' AND new.state='active')
 OR old.state=new.state) BEGIN SELECT RAISE(ABORT,'invalid index state transition'); END;
CREATE TABLE IF NOT EXISTS product_lexical_build_specs (
 generation_id TEXT PRIMARY KEY REFERENCES product_lexical_generations(id), spec_sha256 TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS product_lexical_build_spec_lookup ON product_lexical_build_specs(spec_sha256);
CREATE TABLE IF NOT EXISTS product_lexical_scope_bindings (
 generation_id TEXT NOT NULL REFERENCES product_lexical_generations(id), catalog_generation INTEGER NOT NULL,
 PRIMARY KEY(generation_id,catalog_generation));
CREATE INDEX IF NOT EXISTS product_lexical_catalog_lookup ON product_lexical_scope_bindings(catalog_generation);
CREATE TRIGGER IF NOT EXISTS product_lexical_build_spec_no_update BEFORE UPDATE ON product_lexical_build_specs
 BEGIN SELECT RAISE(ABORT,'index build specifications are immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_lexical_scope_binding_no_update BEFORE UPDATE ON product_lexical_scope_bindings
 BEGIN SELECT RAISE(ABORT,'index scope bindings are immutable'); END;
CREATE TABLE IF NOT EXISTS product_lexical_chunks (
 generation_id TEXT NOT NULL REFERENCES product_lexical_generations(id), ordinal INTEGER NOT NULL,
 id TEXT NOT NULL, start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
 content_sha256 TEXT NOT NULL, content TEXT NOT NULL,
 PRIMARY KEY(generation_id,id), UNIQUE(generation_id,ordinal));
CREATE TRIGGER IF NOT EXISTS product_lexical_chunks_insert_guard BEFORE INSERT ON product_lexical_chunks
 WHEN (SELECT state FROM product_lexical_generations WHERE id=new.generation_id) IS NOT 'building'
 BEGIN SELECT RAISE(ABORT,'index generation is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_lexical_chunks_no_update BEFORE UPDATE ON product_lexical_chunks
 BEGIN SELECT RAISE(ABORT,'index chunks are immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_lexical_chunks_no_delete BEFORE DELETE ON product_lexical_chunks
 WHEN NOT EXISTS (SELECT 1 FROM product_lexical_generations g JOIN records r ON r.id=g.record_id
                  WHERE g.id=old.generation_id AND r.revoked=1)
 BEGIN SELECT RAISE(ABORT,'index chunks are immutable until source revocation'); END;
CREATE TABLE IF NOT EXISTS product_lexical_active (
 record_id TEXT PRIMARY KEY REFERENCES records(id), generation_id TEXT NOT NULL REFERENCES product_lexical_generations(id));
CREATE TABLE IF NOT EXISTS product_dense_generations (
 id TEXT PRIMARY KEY, lexical_generation_id TEXT NOT NULL REFERENCES product_lexical_generations(id),
 model_revision TEXT NOT NULL, dimensions INTEGER NOT NULL, expected_ids_sha256 TEXT NOT NULL,
 expected_count INTEGER NOT NULL, state TEXT NOT NULL CHECK(state IN ('building','verified','active','retired')));
CREATE TABLE IF NOT EXISTS product_dense_vectors (
 generation_id TEXT NOT NULL REFERENCES product_dense_generations(id), chunk_id TEXT NOT NULL,
 vector BLOB NOT NULL, vector_sha256 TEXT NOT NULL, PRIMARY KEY(generation_id,chunk_id));
CREATE TRIGGER IF NOT EXISTS product_dense_vectors_insert_guard BEFORE INSERT ON product_dense_vectors
 WHEN (SELECT state FROM product_dense_generations WHERE id=new.generation_id) IS NOT 'building'
 BEGIN SELECT RAISE(ABORT,'dense generation is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_dense_vectors_no_update BEFORE UPDATE ON product_dense_vectors
 BEGIN SELECT RAISE(ABORT,'dense vectors are immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_dense_vectors_no_delete BEFORE DELETE ON product_dense_vectors
 WHEN NOT EXISTS (SELECT 1 FROM product_dense_generations d JOIN product_lexical_generations g
                  ON g.id=d.lexical_generation_id JOIN records r ON r.id=g.record_id
                  WHERE d.id=old.generation_id AND r.revoked=1)
 BEGIN SELECT RAISE(ABORT,'dense vectors are immutable until source revocation'); END;
CREATE TRIGGER IF NOT EXISTS product_dense_manifest_no_rewrite BEFORE UPDATE ON product_dense_generations
 WHEN old.id IS NOT new.id OR old.lexical_generation_id IS NOT new.lexical_generation_id
 OR old.model_revision IS NOT new.model_revision OR old.dimensions IS NOT new.dimensions
 OR old.expected_ids_sha256 IS NOT new.expected_ids_sha256 OR old.expected_count IS NOT new.expected_count
 BEGIN SELECT RAISE(ABORT,'dense manifest is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_dense_manifest_no_delete BEFORE DELETE ON product_dense_generations
 BEGIN SELECT RAISE(ABORT,'dense manifest is immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_dense_manifest_state_guard BEFORE UPDATE OF state ON product_dense_generations
 WHEN NOT ((old.state='building' AND new.state='verified') OR (old.state='verified' AND new.state='active')
 OR (old.state='active' AND new.state='retired') OR (old.state='retired' AND new.state='active')
 OR old.state=new.state) BEGIN SELECT RAISE(ABORT,'invalid dense index state transition'); END;
CREATE TABLE IF NOT EXISTS product_dense_active (
 record_id TEXT PRIMARY KEY REFERENCES records(id), generation_id TEXT NOT NULL REFERENCES product_dense_generations(id));
CREATE TABLE IF NOT EXISTS product_index_publications (
 id TEXT PRIMARY KEY, source_snapshot_id TEXT NOT NULL, target_mapping_json TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('prepared','committed')), created_at_utc TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS product_index_publications_immutable BEFORE UPDATE ON product_index_publications
 WHEN old.id IS NOT new.id OR old.source_snapshot_id IS NOT new.source_snapshot_id
 OR old.target_mapping_json IS NOT new.target_mapping_json OR old.created_at_utc IS NOT new.created_at_utc
 OR NOT (old.state='prepared' AND new.state='committed')
 BEGIN SELECT RAISE(ABORT,'publication receipts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS product_index_publications_no_delete BEFORE DELETE ON product_index_publications
 BEGIN SELECT RAISE(ABORT,'publication receipts are immutable'); END;
CREATE TABLE IF NOT EXISTS product_index_purges (
 lexical_generation_id TEXT PRIMARY KEY REFERENCES product_lexical_generations(id),
 record_id TEXT NOT NULL, chunks_purged INTEGER NOT NULL, vectors_purged INTEGER NOT NULL,
 fts_dropped INTEGER NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS product_index_purges_no_update BEFORE UPDATE ON product_index_purges
 BEGIN SELECT RAISE(ABORT,'index purge receipts are append-only'); END;
CREATE TRIGGER IF NOT EXISTS product_index_purges_no_delete BEFORE DELETE ON product_index_purges
 BEGIN SELECT RAISE(ABORT,'index purge receipts are append-only'); END;
CREATE TABLE IF NOT EXISTS snapshots (
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload_json TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 id TEXT PRIMARY KEY, event_type TEXT NOT NULL, subject_id TEXT NOT NULL,
 payload_json TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshot_records (
 snapshot_id TEXT NOT NULL REFERENCES snapshots(id), record_id TEXT NOT NULL,
 weight REAL NOT NULL, PRIMARY KEY(snapshot_id, record_id));
CREATE TABLE IF NOT EXISTS run_consumption (
 run_id TEXT NOT NULL, checkpoint_id TEXT, snapshot_id TEXT NOT NULL,
 record_id TEXT NOT NULL, step_start INTEGER, step_end INTEGER, tokens INTEGER,
 state TEXT NOT NULL, event_id TEXT NOT NULL, PRIMARY KEY(run_id, record_id, step_start, event_id));
CREATE TABLE IF NOT EXISTS revocations (
 id TEXT PRIMARY KEY, subject_id TEXT NOT NULL, reason TEXT NOT NULL,
 event_id TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_queue (
 id TEXT PRIMARY KEY, record_stable_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
 upstream_revision TEXT NOT NULL, issue TEXT NOT NULL, status TEXT NOT NULL,
 reviewer_id TEXT, decision_reason TEXT, evidence_json TEXT NOT NULL,
 created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL, valid_until TEXT);
CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO store_meta(key,value) VALUES('generation','0');
CREATE TABLE IF NOT EXISTS generation_changes (
 generation INTEGER PRIMARY KEY, subject_id TEXT NOT NULL, change_kind TEXT NOT NULL,
 created_at_utc TEXT NOT NULL, payload_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS route_use_grants (
 id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, route TEXT NOT NULL, purpose TEXT NOT NULL,
 manifest_sha256 TEXT NOT NULL, source_contract_sha256 TEXT NOT NULL,
 review_package_sha256 TEXT NOT NULL, approval_sha256 TEXT NOT NULL,
 reviewer_id TEXT NOT NULL, valid_until TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS route_use_grant_authorizations (
 grant_id TEXT PRIMARY KEY REFERENCES route_use_grants(id),
 authorization_kind TEXT NOT NULL, authorization_sha256 TEXT NOT NULL,
 authorization_profile_path TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS route_use_grant_records (
 grant_id TEXT NOT NULL REFERENCES route_use_grants(id),
 record_id TEXT NOT NULL REFERENCES records(id), dataset_id TEXT NOT NULL,
 upstream_revision TEXT NOT NULL, content_sha256 TEXT NOT NULL,
 PRIMARY KEY(grant_id,record_id));
CREATE INDEX IF NOT EXISTS route_use_grant_records_by_record ON route_use_grant_records(record_id,grant_id);
CREATE TABLE IF NOT EXISTS route_use_grant_revocations (
 id TEXT PRIMARY KEY, grant_id TEXT NOT NULL REFERENCES route_use_grants(id),
 reason TEXT NOT NULL, event_id TEXT NOT NULL, created_at_utc TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS route_use_grants_no_update BEFORE UPDATE ON route_use_grants
 BEGIN SELECT RAISE(ABORT,'route-use grants are append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grants_no_delete BEFORE DELETE ON route_use_grants
 BEGIN SELECT RAISE(ABORT,'route-use grants are append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_authorizations_no_update
 BEFORE UPDATE ON route_use_grant_authorizations
 BEGIN SELECT RAISE(ABORT,'route-use grant authorization metadata is append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_authorizations_no_delete
 BEFORE DELETE ON route_use_grant_authorizations
 BEGIN SELECT RAISE(ABORT,'route-use grant authorization metadata is append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_records_no_update BEFORE UPDATE ON route_use_grant_records
 BEGIN SELECT RAISE(ABORT,'route-use grant records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_records_no_delete BEFORE DELETE ON route_use_grant_records
 BEGIN SELECT RAISE(ABORT,'route-use grant records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_revocations_no_update BEFORE UPDATE ON route_use_grant_revocations
 BEGIN SELECT RAISE(ABORT,'route-use grant revocations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS route_use_grant_revocations_no_delete BEFORE DELETE ON route_use_grant_revocations
 BEGIN SELECT RAISE(ABORT,'route-use grant revocations are append-only'); END;
CREATE TABLE IF NOT EXISTS checkpoint_sources (
 checkpoint_id TEXT NOT NULL, run_id TEXT NOT NULL, snapshot_id TEXT NOT NULL,
 record_id TEXT NOT NULL, max_step INTEGER NOT NULL, event_id TEXT NOT NULL,
 PRIMARY KEY(checkpoint_id,record_id));
CREATE INDEX IF NOT EXISTS checkpoint_sources_by_run_snapshot_record
 ON checkpoint_sources(run_id,snapshot_id,record_id,max_step);
CREATE INDEX IF NOT EXISTS run_consumption_by_snapshot
 ON run_consumption(snapshot_id,run_id,record_id,step_end);
CREATE INDEX IF NOT EXISTS run_consumption_by_record ON run_consumption(record_id);
CREATE INDEX IF NOT EXISTS checkpoint_sources_by_record ON checkpoint_sources(record_id);
"""

_DENSE_CACHE_LIMIT = 2
_DENSE_CACHE_LOCK = threading.RLock()
_DENSE_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
_DENSE_BLOCK_ROWS = 4096


def _load_dense_index(connection: sqlite3.Connection, model_revision: str, dimensions: int) -> tuple[Any, Any]:
    """Load the authorized index in ID order; never silently drop corrupt vectors."""
    import numpy as np

    joins = (" FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id "
             "JOIN records r ON r.id=c.record_stable_id "
             "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
             "AND s.dataset_id=c.dataset_id AND s.split=c.split "
             "WHERE e.model_revision=? AND c.revoked=0 AND r.revoked=0")
    count = connection.execute("SELECT count(*)" + joins, (model_revision,)).fetchone()[0]
    matrix = np.empty((count, dimensions), dtype=np.float32)
    chunk_ids = np.empty(count, dtype=object)
    cursor = connection.execute("SELECT c.id,e.dimensions,e.vector" + joins + " ORDER BY c.id", (model_revision,))
    size = 0
    while rows := cursor.fetchmany(4096):
        for row in rows:
            if size >= count:
                raise RuntimeError("embedding index changed during loading")
            if row[1] != dimensions:
                raise ValueError("indexed embedding has inconsistent dimensions")
            try:
                candidate = np.frombuffer(row[2], dtype=np.float32)
            except (TypeError, ValueError) as error:
                raise ValueError("indexed embedding has an invalid vector blob") from error
            if candidate.size != dimensions or not np.isfinite(candidate).all():
                raise ValueError("indexed embedding has invalid length or non-finite values")
            matrix[size] = candidate
            chunk_ids[size] = row[0]
            size += 1
    if size != count:
        raise RuntimeError("embedding index changed during loading")
    return matrix, chunk_ids


def _dense_block_topk(queries: Any, matrix: Any, *, limit: int, block_rows: int = _DENSE_BLOCK_ROWS) -> tuple[Any, Any]:
    """Exact GPU top-k, with index-order ties, without uploading the complete matrix."""
    import torch

    target = require_rocm_cuda0(torch, "cuda:0")
    if queries.device != target:
        raise RuntimeError("dense query vectors must remain on ROCm cuda:0")
    if block_rows < 1:
        raise ValueError("dense block size must be positive")
    best_scores = best_positions = None
    for offset in range(0, len(matrix), block_rows):
        block = torch.from_numpy(matrix[offset:offset + block_rows]).to(target)
        if block.device != target:
            raise RuntimeError("indexed embedding block did not reach ROCm cuda:0")
        actual_rows = len(block)
        if offset and actual_rows < block_rows:
            # Matching GEMM shapes avoids treating identical vectors in the short
            # final block as different solely because a different kernel was used.
            block = torch.nn.functional.pad(block, (0, 0, 0, block_rows - actual_rows))
        scores = (queries @ block.T)[:, :actual_rows]
        positions = torch.arange(offset, offset + actual_rows, device=target).expand(queries.shape[0], -1)
        if best_scores is not None:
            scores = torch.cat((best_scores, scores), dim=1)
            positions = torch.cat((best_positions, positions), dim=1)
        order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :limit]
        best_scores = torch.gather(scores, 1, order)
        best_positions = torch.gather(positions, 1, order)
    if best_scores is None or best_positions is None:
        raise ValueError("dense index cannot be empty")
    return best_scores, best_positions


def _dense_cache_remove_store(store_identity: object, *, keep_scope: tuple[Any, ...] | None = None,
                              device: str | None = None) -> None:
    """Drop closed-store, stale-scope, or selected-device exact-search matrices."""
    stale = [key for key in _DENSE_CACHE
             if key[0] is store_identity
             and ((keep_scope is not None and key != keep_scope)
                  or (device is not None and key[5] == device)
                  or (keep_scope is None and device is None))]
    for key in stale:
        _DENSE_CACHE.pop(key, None)


def install_query_pointer_invalidators(connection: sqlite3.Connection) -> None:
    """Install receipt invalidators when the optional product tables exist."""
    if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                              "AND name='product_query_publications'").fetchone():
        return
    for table in ("product_lexical_active", "product_dense_active"):
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            continue
        for event, condition, records in (
            ("INSERT", "1", "NEW.record_id"),
            ("DELETE", "1", "OLD.record_id"),
            ("UPDATE", "OLD.record_id IS NOT NEW.record_id OR OLD.generation_id IS NOT NEW.generation_id",
             "OLD.record_id, NEW.record_id"),
        ):
            connection.execute(f"""CREATE TRIGGER IF NOT EXISTS query_receipt_{table}_{event.lower()}
                AFTER {event} ON {table} WHEN {condition} BEGIN
                UPDATE product_query_publications SET state='invalidated'
                WHERE state IN ('prepared','published','uncertain')
                AND EXISTS (SELECT 1 FROM json_each(snapshot_json, '$.scope.record_ids')
                            WHERE value IN ({records})); END""")


class GovernanceStore:
    def __init__(self, path: Path, *, read_only: bool = False):
        self.read_only = read_only
        if read_only:
            path = path.resolve(strict=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._dense_cache_identity = object()
        self._local_profile_cache: dict[str, tuple[tuple[int, int, int, int], str, dict[str, Any], datetime]] = {}
        self._authorization_scope_cache: OrderedDict[
            tuple[Any, ...], tuple[dict[str, tuple[str, str]], datetime, int]
        ] = OrderedDict()
        self._decision_digest_cache: OrderedDict[tuple[AccessDecision, ...], str] = OrderedDict()
        self._dense_gpu_events: list[tuple[Any, Any]] = []
        self._dense_gpu_batches = 0
        self._dense_gpu_queries = 0
        self._track_dense_gpu_events = False
        self._training_snapshot_cache: OrderedDict[
            tuple[str, str], tuple[int, dict[str, Any], dict[str, dict[str, Any]]]
        ] = OrderedDict()
        if read_only:
            self.connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        else:
            self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        if read_only:
            for table in (
                "records", "quality_measurements", "store_meta", "generation_changes",
                "route_use_grants", "route_use_grant_records",
                "route_use_grant_authorizations", "route_use_grant_revocations",
            ):
                self.connection.execute(f"SELECT 1 FROM {table} LIMIT 0")
        else:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.executescript(DDL)
            install_query_pointer_invalidators(self.connection)
        self.rag5 = RAG5Ledger(
            self.connection,
            live_batch_authorizer=self._authorize_rag5_batch,
            initialize=not read_only,
        )

    def __enter__(self) -> "GovernanceStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()

    def close(self) -> None:
        with _DENSE_CACHE_LOCK:
            _dense_cache_remove_store(self._dense_cache_identity)
        self._training_snapshot_cache.clear()
        self.connection.close()

    def clear_dense_search_cache(self, *, device: str | None = None) -> None:
        """Invalidate this store's exact-search matrix, optionally for one device."""
        with _DENSE_CACHE_LOCK:
            _dense_cache_remove_store(self._dense_cache_identity, device=device)

    @staticmethod
    def _parse_expiry(value: Any, label: str) -> datetime:
        if not isinstance(value, str) or not value:
            raise PermissionError(f"{label} is missing")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise PermissionError(f"{label} is invalid") from error
        if parsed.tzinfo is None:
            raise PermissionError(f"{label} must include a timezone")
        return parsed.astimezone(UTC)

    def generation(self) -> int:
        row = self.connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        return int(row["value"])

    def _bump_generation(self, subject_id: str, change_kind: str, created: str,
                         payload: dict[str, Any] | None = None) -> int:
        current = self.generation() + 1
        self.connection.execute("UPDATE store_meta SET value=? WHERE key='generation'", (str(current),))
        self.connection.execute("INSERT INTO generation_changes VALUES(?,?,?,?,?)",
                                (current, subject_id, change_kind, created,
                                 canonical_json(payload or {}).decode()))
        # Scoped query snapshots bind the global generation. Invalidate their
        # receipts in the same transaction; historical output files are untouched.
        if self.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                   "AND name='product_query_publications'").fetchone():
            self.connection.execute("UPDATE product_query_publications SET state='invalidated' "
                                    "WHERE state IN ('prepared','published','uncertain')")
        change_payload = payload or {}
        for dependency_key in self._rag5_changed_dependencies(subject_id, change_kind, change_payload):
            version = self.rag5.version_after_store_change(dependency_key)
            event_id = stable_id("rag5_dependency_change", {
                "generation": current, "dependency_key": dependency_key, "change_kind": change_kind,
            })
            self.rag5.record_change(
                dependency_key=dependency_key, new_version=version, change_kind=change_kind,
                event_id=event_id, payload={"subject_id": subject_id,
                                            "store_generation": current,
                                            "source_change_kind": change_kind},
                created_at_utc=created, generation=current, in_transaction=True,
            )
        self._authorization_scope_cache.clear()
        return current

    def _rag5_record_use_keys(self, record_id: str) -> set[str]:
        row = self.connection.execute("SELECT metadata_json FROM records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            return set()
        metadata = json.loads(row["metadata_json"])
        purposes = set(metadata.get("allowed_uses", []))
        purposes.update(item[0] for item in self.connection.execute(
            "SELECT DISTINCT g.purpose FROM route_use_grant_records gr "
            "JOIN route_use_grants g ON g.id=gr.grant_id WHERE gr.record_id=?", (record_id,),
        ))
        return {f"record_use:{purpose}:{record_id}" for purpose in purposes}

    def _rag5_changed_dependencies(self, subject_id: str, change_kind: str,
                                   payload: dict[str, Any]) -> list[str]:
        keys: set[str] = set()
        if change_kind in {"record_ingested", "revoked", "revoked_content_purged"}:
            rows = self.connection.execute(
                "SELECT id FROM records WHERE id=? OR dataset_id=?", (subject_id, subject_id),
            ).fetchall()
            record_ids = [row["id"] for row in rows]
            if change_kind == "record_ingested" and not record_ids:
                record_ids = [subject_id]
            for record_id in record_ids:
                keys.add("record_content:" + record_id)
                keys.update(self._rag5_record_use_keys(record_id))
        elif change_kind == "quality_measurements_appended":
            rows = self.connection.execute(
                "SELECT record_stable_id FROM quality_measurements WHERE generation=? AND dataset_id=?",
                (self.generation(), subject_id),
            ).fetchall()
            keys.update("record_quality:" + row["record_stable_id"] for row in rows)
        elif change_kind in {"route_use_granted", "local_route_use_granted", "route_use_grant_revoked"}:
            grant_id = payload.get("grant_id")
            if isinstance(grant_id, str):
                rows = self.connection.execute(
                    "SELECT record_id FROM route_use_grant_records WHERE grant_id=?", (grant_id,),
                ).fetchall()
                for row in rows:
                    keys.update(self._rag5_record_use_keys(row["record_id"]))
        elif change_kind == "embeddings_updated":
            revision = payload.get("model_revision")
            if isinstance(revision, str) and revision:
                keys.add("embedding_index:" + revision)
        elif change_kind in {"review_queued", "review_decision"}:
            keys.add("record_review:" + subject_id)
        return sorted(keys)

    def _read_local_authorization_profile(
        self, profile_path: str, expected_sha256: str, reviewer_id: str, now: datetime,
        *, force_hash: bool = False,
    ) -> tuple[dict[str, Any], datetime, str]:
        path = Path(profile_path)
        if not path.is_absolute():
            from .context import current_runtime_context

            path = current_runtime_context().resolve_project_path(
                profile_path, field="route-use authorization profile",
            )
        path = path.resolve(strict=False)
        try:
            stat = path.stat()
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            cached = self._local_profile_cache.get(path.as_posix())
            if cached is not None and cached[0] == signature and not force_hash:
                _signature, actual_sha256, profile, profile_expiry = cached
            else:
                profile_bytes = path.read_bytes()
                profile = json.loads(profile_bytes)
                if not isinstance(profile, dict):
                    raise TypeError("authorization profile is not a JSON object")
                actual_sha256 = hashlib.sha256(profile_bytes).hexdigest()
                profile_expiry = self._parse_expiry(
                    profile.get("valid_until_utc"), "local research profile validity"
                )
                self._local_profile_cache[path.as_posix()] = (
                    signature, actual_sha256, profile, profile_expiry,
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            raise PermissionError("local route-use authorization profile is unavailable") from error
        if (actual_sha256 != expected_sha256 or profile.get("status") != "active_local_only"
                or profile.get("operator_id") != reviewer_id or profile_expiry <= now):
            raise PermissionError("local route-use authorization profile is stale or revoked")
        return profile, profile_expiry, actual_sha256

    def _active_local_profile_fingerprints(
        self, decision_ids: list[str], now: datetime,
    ) -> tuple[tuple[tuple[str, str, str, str, str], ...], datetime | None]:
        """Verify each active local profile once per access boundary, not once per row."""
        bindings: set[tuple[str, str, str, str, str]] = set()
        if not decision_ids:
            return (), None
        had_transaction = self.connection.in_transaction
        self.connection.execute("SAVEPOINT governance_profile_scope_update")
        try:
            self.connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS governance_profile_decision_ids ("
                "record_id TEXT PRIMARY KEY)"
            )
            self.connection.execute("DELETE FROM governance_profile_decision_ids")
            self.connection.executemany(
                "INSERT INTO governance_profile_decision_ids(record_id) VALUES(?)",
                ((record_id,) for record_id in decision_ids),
            )
            rows = self.connection.execute(
                "SELECT DISTINCT a.authorization_profile_path,a.authorization_sha256,g.reviewer_id,"
                "g.valid_until FROM governance_profile_decision_ids d "
                "JOIN route_use_grant_records gr ON gr.record_id=d.record_id "
                "JOIN route_use_grants g ON g.id=gr.grant_id "
                "JOIN route_use_grant_authorizations a ON a.grant_id=g.id "
                "WHERE a.authorization_kind='user_session_instruction' "
                "AND g.valid_until>? AND NOT EXISTS (SELECT 1 FROM route_use_grant_revocations r "
                "WHERE r.grant_id=g.id)",
                (now.isoformat(timespec="seconds"),),
            ).fetchall()
            self.connection.execute("RELEASE SAVEPOINT governance_profile_scope_update")
            # This helper is part of a read authorization path. Its temporary
            # decision-ID table must not leave an implicit transaction behind.
            if not had_transaction:
                self.connection.commit()
        except BaseException:
            self.connection.execute("ROLLBACK TO SAVEPOINT governance_profile_scope_update")
            self.connection.execute("RELEASE SAVEPOINT governance_profile_scope_update")
            if not had_transaction:
                self.connection.rollback()
            raise
        expected_changes = self.connection.total_changes
        grant_bindings = {
            (row["authorization_profile_path"], row["authorization_sha256"],
             row["reviewer_id"], row["valid_until"])
            for row in rows
        }
        for profile_path, expected_sha, reviewer_id, grant_expiry in sorted(grant_bindings):
            _profile, profile_expiry, actual_sha256 = self._read_local_authorization_profile(
                profile_path, expected_sha, reviewer_id, now, force_hash=True,
            )
            bindings.add((profile_path, expected_sha, reviewer_id, grant_expiry,
                          f"{actual_sha256}:{profile_expiry.isoformat(timespec='seconds')}"))
        if self.connection.total_changes != expected_changes:
            raise PermissionError("governance connection changed during profile validation")
        earliest_expiry = min(
            (self._parse_expiry(item[3], "route-use grant validity") for item in bindings),
            default=None,
        )
        return tuple(sorted(bindings)), earliest_expiry

    def append_quality_measurements(
        self, *, dataset_id: str, updates: list[dict[str, Any]], evidence_path: str,
        evidence_sha256: str, created: str,
    ) -> dict[str, Any]:
        """Append a report-bound quality-measurement version for existing immutable records."""
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("quality measurement batches require a dataset ID")
        if not isinstance(evidence_path, str) or not evidence_path or Path(evidence_path).is_absolute():
            raise ValueError("quality evidence path must be repository-relative")
        if re.fullmatch(r"[0-9a-f]{64}", evidence_sha256) is None:
            raise ValueError("quality evidence SHA-256 must be lowercase hexadecimal")
        created_at = self._parse_expiry(created, "quality measurement timestamp").isoformat(timespec="seconds")
        if not isinstance(updates, list) or not updates:
            raise ValueError("quality measurement batches must contain at least one row")
        connection = self.connection
        try:
            connection.execute("BEGIN IMMEDIATE")
            prepared: list[dict[str, Any]] = []
            seen_records: set[str] = set()
            inserted = skipped = 0
            for update in updates:
                if not isinstance(update, dict):
                    raise TypeError("quality measurement update must be an object")
                record_stable_id = update.get("record_stable_id")
                measurement = update.get("measurement")
                if not isinstance(record_stable_id, str) or not record_stable_id:
                    raise ValueError("quality measurement update requires a stable record ID")
                if record_stable_id in seen_records:
                    raise ValueError("quality measurement batch contains duplicate record IDs")
                seen_records.add(record_stable_id)
                if not isinstance(measurement, dict):
                    raise TypeError("quality measurement must be an object")
                record = connection.execute(
                    "SELECT id,dataset_id,record_id,split,content_sha256,metadata_json,revoked "
                    "FROM records WHERE id=?", (record_stable_id,),
                ).fetchone()
                if record is None or record["revoked"]:
                    raise PermissionError("quality measurement must bind an active stored record")
                if (record["dataset_id"] != dataset_id
                        or measurement.get("dataset_id") != dataset_id
                        or measurement.get("record_id") != record["record_id"]
                        or measurement.get("split") != record["split"]
                        or measurement.get("content_sha256") != record["content_sha256"]):
                    raise PermissionError("quality measurement does not match stored dataset, row, split, or content")
                rule_version = measurement.get("measurement_rule_version")
                rule_sha256 = measurement.get("measurement_rule_sha256")
                if (not isinstance(rule_version, str) or not rule_version
                        or not isinstance(rule_sha256, str)
                        or re.fullmatch(r"[0-9a-f]{64}", rule_sha256) is None):
                    raise ValueError("quality measurement requires a versioned rule and rule SHA-256")
                measurement_json = canonical_json(measurement).decode()
                measurement_sha256 = hashlib.sha256(measurement_json.encode("utf-8")).hexdigest()
                measurement_id = stable_id("quality_measurement", {
                    "record_stable_id": record_stable_id,
                    "measurement_sha256": measurement_sha256,
                    "evidence_path": evidence_path,
                    "evidence_sha256": evidence_sha256,
                })
                values = {
                    "id": measurement_id,
                    "record_stable_id": record_stable_id,
                    "dataset_id": dataset_id,
                    "record_content_sha256": record["content_sha256"],
                    "measurement_sha256": measurement_sha256,
                    "rule_version": rule_version,
                    "rule_sha256": rule_sha256,
                    "evidence_path": evidence_path,
                    "evidence_sha256": evidence_sha256,
                    "measurement_json": measurement_json,
                    "created_at_utc": created_at,
                }
                existing = connection.execute(
                    "SELECT id,record_stable_id,dataset_id,record_content_sha256,measurement_sha256,"
                    "rule_version,rule_sha256,evidence_path,evidence_sha256,measurement_json,created_at_utc "
                    "FROM quality_measurements WHERE id=?", (measurement_id,),
                ).fetchone()
                if existing is not None:
                    if any(existing[key] != value for key, value in values.items()
                           if key != "created_at_utc"):
                        raise ValueError("quality measurement identity collision with different evidence")
                    skipped += 1
                else:
                    prepared.append(values)
                    inserted += 1
            generation = self.generation()
            if prepared:
                generation += 1
                for values in prepared:
                    connection.execute(
                        "INSERT INTO quality_measurements(id,record_stable_id,dataset_id,"
                        "record_content_sha256,measurement_sha256,rule_version,rule_sha256,evidence_path,"
                        "evidence_sha256,measurement_json,generation,created_at_utc) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (values["id"], values["record_stable_id"], values["dataset_id"],
                         values["record_content_sha256"], values["measurement_sha256"],
                         values["rule_version"], values["rule_sha256"], values["evidence_path"],
                         values["evidence_sha256"], values["measurement_json"], generation,
                         values["created_at_utc"]),
                    )
                observed = self._bump_generation(
                    dataset_id, "quality_measurements_appended", created_at,
                    {"count": inserted, "rule_versions": sorted({item["rule_version"] for item in prepared}),
                     "evidence_path": evidence_path, "evidence_sha256": evidence_sha256},
                )
                if observed != generation:
                    raise RuntimeError("quality measurement batch generation changed unexpectedly")
            connection.commit()
            return {"status": "appended" if inserted else "already_current",
                    "dataset_id": dataset_id, "inserted": inserted, "idempotent": skipped,
                    "generation": generation, "evidence_path": evidence_path,
                    "evidence_sha256": evidence_sha256}
        except BaseException:
            connection.rollback()
            raise

    def quality_measurement_history(self, record_stable_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT id,record_stable_id,dataset_id,record_content_sha256,measurement_sha256,"
            "rule_version,rule_sha256,evidence_path,evidence_sha256,measurement_json,generation,created_at_utc "
            "FROM quality_measurements WHERE record_stable_id=? ORDER BY generation,id",
            (record_stable_id,),
        ).fetchall()
        return [{**{key: row[key] for key in row.keys() if key != "measurement_json"},
                 "measurement": json.loads(row["measurement_json"])} for row in rows]

    def latest_quality_measurement(self, record_stable_id: str) -> dict[str, Any] | None:
        rows = self.quality_measurement_history(record_stable_id)
        return rows[-1] if rows else None

    def _current_record_quality(self, record_stable_id: str, metadata: dict[str, Any]) -> tuple[dict[str, Any] | None,
                                                                                             dict[str, Any] | None]:
        latest = self.latest_quality_measurement(record_stable_id)
        if latest is not None:
            return latest["measurement"], latest
        legacy = metadata.get("quality_measurement")
        return (legacy if isinstance(legacy, dict) else None), None

    def _quality_metadata(self, record_stable_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        quality, evidence = self._current_record_quality(record_stable_id, metadata)
        if quality is None:
            return {"quality_measurement_sha256": None}
        digest = (evidence["measurement_sha256"] if evidence is not None
                  else hashlib.sha256(canonical_json(quality)).hexdigest())
        output = {"quality_measurement": quality, "quality_measurement_sha256": digest}
        if evidence is not None:
            output["quality_measurement_evidence"] = {
                key: evidence[key] for key in (
                    "id", "rule_version", "rule_sha256", "evidence_path", "evidence_sha256",
                    "generation", "created_at_utc",
                )
            }
        return output

    @staticmethod
    def _quality_allows_training(quality: dict[str, Any] | None, content_sha256: str) -> bool:
        if not isinstance(quality, dict) or quality.get("content_sha256") != content_sha256:
            return False
        if quality.get("included_in_pilot") is not True:
            return False
        if (not isinstance(quality.get("measurement_rule_version"), str)
                or not quality.get("measurement_rule_version")
                or not isinstance(quality.get("measurement_rule_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", quality["measurement_rule_sha256"]) is None):
            return False
        measurements = quality.get("measurements")
        if not isinstance(measurements, dict):
            return False
        completeness = measurements.get("completeness")
        return (
            measurements.get("source_contract") == "row_fields_match_allowlist"
            and measurements.get("benchmark_contamination") == "no_match_in_frozen_benchmark_scan"
            and isinstance(completeness, dict) and completeness.get("status") == "nonempty"
            and measurements.get("secret_screen") == "no_configured_pattern_match"
            and measurements.get("contact_screen") == "no_configured_pattern_match"
            and measurements.get("exact_duplicate") == "no_hash_match_in_scanned_rows"
            and measurements.get("near_duplicate") == "no_candidate_under_configured_minhash"
        )

    def _effective_record_policy(
        self, record_id: str, metadata: dict[str, Any], *,
        local_profile_expiries: dict[tuple[str, str, str], datetime] | None = None,
    ) -> dict[str, Any]:
        """Resolve immutable row uses plus currently active, signed route-use grants."""
        uses = set(metadata.get("allowed_uses", []))
        grant_expiries: dict[str, list[datetime]] = {}
        grant_ids: dict[str, list[str]] = {}
        if (metadata.get("usage") == "training" and metadata.get("split") == "train"
                and metadata.get("selection", {}).get("included_in_pilot") is True):
            quality, _quality_evidence = self._current_record_quality(record_id, metadata)
            if not self._quality_allows_training(quality, str(metadata.get("content_sha256", ""))):
                rows = []
            else:
                now = datetime.now(UTC)
                rows = self.connection.execute(
                    "SELECT g.id,g.dataset_id,g.route,g.purpose,g.valid_until,g.reviewer_id,"
                    "a.authorization_kind,a.authorization_sha256,a.authorization_profile_path,"
                    "gr.dataset_id AS record_dataset_id,gr.upstream_revision,gr.content_sha256 "
                    "FROM route_use_grant_records gr JOIN route_use_grants g ON g.id=gr.grant_id "
                    "LEFT JOIN route_use_grant_authorizations a ON a.grant_id=g.id "
                    "WHERE gr.record_id=? AND NOT EXISTS (SELECT 1 FROM route_use_grant_revocations r "
                    "WHERE r.grant_id=g.id)", (record_id,)
                ).fetchall()
            for grant in rows:
                expiry = self._parse_expiry(grant["valid_until"], "route use grant validity")
                if expiry <= now:
                    continue
                if grant["authorization_kind"] == "user_session_instruction":
                    try:
                        profile_key = (str(grant["authorization_profile_path"] or ""),
                                       grant["authorization_sha256"], grant["reviewer_id"])
                        cached_expiry = (local_profile_expiries.get(profile_key)
                                         if local_profile_expiries is not None else None)
                        if cached_expiry is None or cached_expiry <= now:
                            _profile, profile_expiry, _actual_sha256 = self._read_local_authorization_profile(
                                *profile_key, now,
                            )
                            if local_profile_expiries is not None:
                                local_profile_expiries[profile_key] = profile_expiry
                    except PermissionError:
                        continue
                elif grant["authorization_kind"] not in {None, "ed25519_route_approval"}:
                    raise PermissionError("route-use grant has an unsupported authorization kind")
                if (grant["dataset_id"] != metadata.get("dataset_id")
                        or grant["record_dataset_id"] != metadata.get("dataset_id")
                        or grant["upstream_revision"] != metadata.get("upstream_revision")
                        or grant["content_sha256"] != metadata.get("content_sha256")
                        or ROUTE_BY_PURPOSE.get(Purpose(grant["purpose"])) != grant["route"]):
                    raise PermissionError("route-use grant no longer matches the source record")
                uses.add(grant["purpose"])
                grant_expiries.setdefault(grant["purpose"], []).append(expiry)
                grant_ids.setdefault(grant["purpose"], []).append(grant["id"])
        return {
            "allowed_uses": sorted(uses),
            "purpose_valid_until": {
                purpose: max(expiries).isoformat(timespec="seconds")
                for purpose, expiries in grant_expiries.items()
            },
            "route_use_grant_ids": {
                purpose: sorted(ids) for purpose, ids in grant_ids.items()
            },
        }

    def _authorize_rag5_batch(self, plan: dict[str, Any], bundle: dict[str, Any],
                              record_ids: list[str], claim: dict[str, Any] | None) -> None:
        """Recheck live row rights, citations and deadlines inside the optimizer write lock."""
        from ..provenance.route_approval import verify_local_research_profile

        purpose = str(plan["route"])
        now = datetime.now(UTC)
        verified_profiles: dict[tuple[str, str], dict[str, Any]] = {}
        for record_id in record_ids:
            row = self.connection.execute(
                "SELECT dataset_id,split,content_sha256,metadata_json,revoked FROM records WHERE id=?",
                (record_id,),
            ).fetchone()
            if row is None or row["revoked"] or row["split"] != "train":
                raise PermissionError("RAG5 batch contains an absent, revoked, or non-train record")
            metadata = json.loads(row["metadata_json"])
            if (metadata.get("dataset_id") != row["dataset_id"] or metadata.get("split") != "train"
                    or metadata.get("content_sha256") != row["content_sha256"]):
                raise PermissionError("RAG5 batch record metadata no longer matches its governed identity")
            if any(self._parse_expiry(metadata.get(key), label) <= now for key, label in (
                ("access_valid_until", "record access validity"),
                ("dataset_access_valid_until", "dataset access validity"),
            )):
                raise PermissionError("RAG5 batch source access has expired")
            policy = self._effective_record_policy(record_id, metadata)
            if purpose not in policy["allowed_uses"]:
                raise PermissionError("RAG5 batch record does not have an active grant for the training purpose")
            access = metadata.get("content_access")
            if access not in {"training_permitted", "local_review_only"}:
                raise PermissionError("RAG5 batch source does not permit local content access")
            if row["dataset_id"] == "nlp_code_engineering_pilot_v5":
                quality, _evidence = self._current_record_quality(record_id, metadata)
                if not self._quality_allows_training(quality, row["content_sha256"]):
                    raise PermissionError("RAG5 batch pilot record has no current qualifying quality measurement")
            valid_route_grant = False
            for grant_id in policy["route_use_grant_ids"].get(purpose, []):
                authorization = self.connection.execute(
                    "SELECT authorization_kind,authorization_sha256,authorization_profile_path "
                    "FROM route_use_grant_authorizations WHERE grant_id=?", (grant_id,),
                ).fetchone()
                if authorization is None or authorization["authorization_kind"] == "ed25519_route_approval":
                    valid_route_grant = True
                    continue
                if authorization["authorization_kind"] != "user_session_instruction":
                    continue
                key = (authorization["authorization_profile_path"], authorization["authorization_sha256"])
                if key not in verified_profiles:
                    path = Path(key[0])
                    if not path.is_absolute():
                        path = _workspace_root() / path
                    verified_profiles[key] = verify_local_research_profile(path)
                verified = verified_profiles[key]
                if (verified.get("status") == "pass" and verified.get("profile_sha256") == key[1]
                        and verified.get("scope", {}).get("dataset_id") == row["dataset_id"]
                        and verified.get("scope", {}).get("route") == purpose
                        and verified.get("scope", {}).get("training_run_authorized") is True):
                    prereg_binding = verified["bindings"]["preregistration"]
                    prereg_path = _workspace_root() / prereg_binding["path"]
                    protocol = json.loads(prereg_path.read_text(encoding="utf-8"))
                    if protocol.get("schema_version") == "newera-rag5-real-delivery-prereg-v1":
                        if claim is None or claim.get("profile_sha256") != key[1]:
                            continue
                        self._validate_rag5_delivery_claim(plan, record_id, metadata, verified, claim)
                    if verified.get("paired_comparison"):
                        from .training_backend.comparison_authority import require_comparison_update

                        require_comparison_update(self, verified, _workspace_root(), plan=plan)
                    valid_route_grant = True
            if ((access == "local_review_only" or purpose not in metadata.get("allowed_uses", []))
                    and not valid_route_grant):
                raise PermissionError("RAG5 batch has no current in-scope training route-use grant")
            citations = [item for item in bundle["evidence"] if item["record_id"] == record_id]
            if not citations:
                raise PermissionError("RAG5 batch record has no source citation")
            for citation in citations:
                chunk = self.connection.execute(
                    "SELECT record_stable_id,dataset_id,split,content_sha256,content,revoked "
                    "FROM chunks WHERE id=?", (citation["chunk_id"],),
                ).fetchone()
                if (chunk is None or chunk["revoked"] or chunk["record_stable_id"] != record_id
                        or chunk["dataset_id"] != row["dataset_id"] or chunk["split"] != "train"
                        or chunk["content_sha256"] != citation["content_sha256"]
                        or hashlib.sha256(chunk["content"].encode("utf-8")).hexdigest() != chunk["content_sha256"]):
                    raise PermissionError("RAG5 batch citation does not match a live source chunk")

    def _validate_rag5_delivery_claim(self, plan: dict[str, Any], record_id: str,
                                      metadata: dict[str, Any], profile: dict[str, Any],
                                      claim: dict[str, Any]) -> None:
        """Recheck the durable one-attempt budget and execution binding under the write lock."""
        from ..provenance.snapshot import check_snapshot

        binding = claim["binding"]
        if (claim.get("protocol_sha256") != profile["bindings"]["preregistration"]["sha256"]
                or claim.get("plan_id") != plan["plan_id"] or claim.get("record_id") != record_id
                or claim.get("effective_targets") != 510 or binding["store_generation"] != self.generation()
                or binding["code_sha256"] != delivery_code_sha256()):
            raise PermissionError("delivery execution claim is stale or differs from the frozen budget")
        arm = next((item for item in binding["arms"] if item["id"] == claim["arm"]), None)
        expected_language = {"source_code": "python", "engineering_text": "text"}.get(claim["arm"])
        if (arm is None or metadata.get("language") != expected_language
                or arm["record_id"] != record_id or arm["content_sha256"] != metadata.get("content_sha256")
                or arm["snapshot_id"] != plan["snapshot_id"]):
            raise PermissionError("delivery claim does not match its frozen source arm")
        root = _workspace_root()

        def bound_file(relative: str, digest: str) -> Path:
            unresolved = root / relative
            path = unresolved.resolve(strict=True)
            if (unresolved.is_symlink() or not path.is_relative_to((root / ".data").resolve())
                    or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
                raise PermissionError("delivery binding file is missing, unsafe or changed")
            return path

        preparation_path = bound_file(binding["preparation_path"], binding["preparation_sha256"])
        preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
        prepared_arm = next((item for item in preparation.get("selections", [])
                             if item.get("arm") == claim["arm"]), None)
        if (preparation.get("status") != "prepared_execution_binding_pending"
                or preparation.get("local_profile_sha256") != profile["profile_sha256"]
                or preparation.get("preregistration_sha256") != claim["protocol_sha256"]
                or preparation.get("governance_snapshot_id") != binding["governance_snapshot_id"]
                or preparation.get("store_generation") != binding["store_generation"]
                or preparation.get("preparation_code_sha256") != hashlib.sha256((
                    root / "project/scripts/data/corpus/rag5/state/prepare_real_delivery.py"
                ).read_bytes()).hexdigest()
                or prepared_arm is None
                or any(prepared_arm.get(key) != arm[key] for key in (
                    "record_id", "content_sha256", "snapshot_id", "snapshot_path", "snapshot_sha256",
                    "effective_targets",
                ))):
            raise PermissionError("delivery binding differs from its source preparation")
        snapshot_path = bound_file(arm["snapshot_path"], arm["snapshot_sha256"])
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        stored = self.connection.execute("SELECT kind,payload_json FROM snapshots WHERE id=?",
                                         (arm["snapshot_id"],)).fetchone()
        if (stored is None or stored["kind"] != "training" or json.loads(stored["payload_json"]) != snapshot
                or snapshot.get("governance_snapshot_id") != binding["governance_snapshot_id"]
                or snapshot.get("plan", {}).get("max_tokens") != 510
                or [item.get("id") for item in snapshot.get("records", [])] != [record_id]):
            raise PermissionError("delivery training snapshot differs from its frozen binding")
        governance_file = root / ".data/training_data_catalog/governance_snapshot.json"
        governance = json.loads(governance_file.read_text(encoding="utf-8"))
        kgraph = Path("kgraph")
        if (governance.get("snapshot_id") != binding["governance_snapshot_id"]
                or check_snapshot(governance, kgraph_root=kgraph if (kgraph / "epsilongraph").is_dir()
                                  else None).get("status") != "fresh"):
            raise PermissionError("delivery governance snapshot is no longer current")

    def install_route_use_grant(self, *, approval_path: Path, trusted_public_key_path: Path,
                                trusted_public_key_sha256: str, expected_dataset_id: str,
                                expected_route: str, expected_manifest_sha256: str,
                                expected_source_contract_sha256: str,
                                expected_review_package_sha256: str,
                                max_validity_days: int = 90, created: str) -> dict[str, Any]:
        """Install a verified local route approval as an immutable, per-record use overlay.

        Reverify the signature at this storage boundary so a caller cannot forge a
        successful verifier result. Only measured rows selected in the frozen
        causal-pretraining pilot receive the new purpose.
        """
        verified_approval = verify_route_approval(
            approval_path,
            trusted_public_key_path=trusted_public_key_path,
            trusted_public_key_sha256=trusted_public_key_sha256,
            expected_dataset_id=expected_dataset_id,
            expected_route=expected_route,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_source_contract_sha256=expected_source_contract_sha256,
            expected_review_package_sha256=expected_review_package_sha256,
            max_validity_days=max_validity_days,
        )
        if verified_approval.get("status") != "pass":
            raise PermissionError("route-use grant signature/evidence check failed: "
                                  + "; ".join(verified_approval.get("errors", [])))
        approval_sha256 = verified_approval.get("approval_sha256")
        if not isinstance(approval_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", approval_sha256) is None:
            raise PermissionError("verified approval has no valid content digest")
        dataset_id = verified_approval.get("dataset_id")
        route = verified_approval.get("route")
        purpose = PURPOSE_BY_ROUTE.get(route)
        if (not isinstance(dataset_id, str) or not isinstance(route, str)
                or purpose is None or purpose.value != "causal_pretraining"):
            raise PermissionError("only the verified causal-pretraining route can grant this use")
        for field in ("manifest_sha256", "source_contract_sha256", "review_package_sha256",
                      "reviewer_id", "valid_until_utc"):
            if not isinstance(verified_approval.get(field), str) or not verified_approval[field]:
                raise PermissionError(f"verified route approval is missing {field}")
        if re.fullmatch(r"[0-9a-f]{64}", approval_sha256) is None:
            raise ValueError("approval_sha256 must be a lowercase SHA-256 digest")
        expiry = self._parse_expiry(verified_approval["valid_until_utc"], "route approval validity")
        if expiry <= datetime.now(UTC):
            raise PermissionError("route approval has expired")
        grant_id = stable_id("route_use_grant", {
            "dataset_id": dataset_id, "route": route, "purpose": purpose.value,
            "approval_sha256": approval_sha256,
            "manifest_sha256": verified_approval["manifest_sha256"],
            "source_contract_sha256": verified_approval["source_contract_sha256"],
            "review_package_sha256": verified_approval["review_package_sha256"],
        })
        connection = self.connection
        created_at = self._parse_expiry(created, "route-use grant creation time").isoformat(timespec="seconds")
        created_dt = self._parse_expiry(created_at, "route-use grant creation time")
        approved_dt = self._parse_expiry(verified_approval["approved_at_utc"], "route approval timestamp")
        if created_dt < approved_dt or created_dt > datetime.now(UTC):
            raise PermissionError("route-use grant creation time is outside the signed approval window")
        try:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT id,metadata_json,content_sha256,upstream_revision FROM records "
                "WHERE dataset_id=? AND split='train' AND revoked=0 ORDER BY id", (dataset_id,)
            ).fetchall()
            eligible: list[tuple[str, str, str, str]] = []
            for row in rows:
                metadata = json.loads(row["metadata_json"])
                selection = metadata.get("selection", {})
                quality, _quality_evidence = self._current_record_quality(row["id"], metadata)
                if not isinstance(selection, dict):
                    continue
                if (metadata.get("usage") != "training"
                        or selection.get("included_in_pilot") is not True
                        or metadata.get("allowed_uses") != [Purpose.AUDIT_CONTENT_REVIEW.value]
                        or not self._quality_allows_training(quality, row["content_sha256"])
                        or not isinstance(metadata.get("license"), str)
                        or not metadata["license"].strip()):
                    continue
                eligible.append((row["id"], dataset_id, row["upstream_revision"], row["content_sha256"]))
            if not eligible:
                raise PermissionError("no train records match the signed route and measured source scope")
            existing = connection.execute(
                "SELECT dataset_id,route,purpose,approval_sha256,valid_until FROM route_use_grants WHERE id=?",
                (grant_id,),
            ).fetchone()
            if existing is not None:
                count = connection.execute(
                    "SELECT count(*) FROM route_use_grant_records WHERE grant_id=?", (grant_id,)
                ).fetchone()[0]
                if (existing["dataset_id"] != dataset_id or existing["route"] != route
                        or existing["purpose"] != purpose.value
                        or existing["approval_sha256"] != approval_sha256
                        or existing["valid_until"] != expiry.isoformat(timespec="seconds")
                        or count != len(eligible)):
                    raise ValueError("route-use grant ID collides with different immutable evidence")
                connection.commit()
                return {"grant_id": grant_id, "record_count": count, "idempotent": True,
                        "generation": self.generation()}
            connection.execute(
                "INSERT INTO route_use_grants VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (grant_id, dataset_id, route, purpose.value,
                 verified_approval["manifest_sha256"], verified_approval["source_contract_sha256"],
                 verified_approval["review_package_sha256"], approval_sha256,
                 verified_approval["reviewer_id"], expiry.isoformat(timespec="seconds"), created_at),
            )
            connection.executemany(
                "INSERT INTO route_use_grant_records VALUES(?,?,?,?,?)",
                [(grant_id, *row) for row in eligible],
            )
            generation = self._bump_generation(dataset_id, "route_use_granted", created_at,
                                               {"route": route, "purpose": purpose.value,
                                                "grant_id": grant_id, "record_count": len(eligible),
                                                "approval_sha256": approval_sha256})
            connection.commit()
            return {"grant_id": grant_id, "record_count": len(eligible), "idempotent": False,
                    "generation": generation}
        except BaseException:
            connection.rollback()
            raise

    def install_local_research_route_grant(self, *, profile_path: Path, created: str) -> dict[str, Any]:
        """Install a short-lived, exact-scope local session authorization as row-use overlay.

        This is intentionally distinct from an Ed25519 owner approval. The source
        records, profile and review evidence must all still match at installation;
        subsequent access also checks the profile digest and expiry.
        """
        from ..provenance.route_approval import verify_local_research_profile

        verified = verify_local_research_profile(profile_path)
        if verified.get("status") != "pass":
            raise PermissionError("local research profile failed verification: "
                                  + "; ".join(verified.get("errors", [])))
        scope = verified["scope"]
        dataset_id, route = scope["dataset_id"], scope["route"]
        replay_only = verified.get("preparation_only") is True
        run_allowed = scope.get("training_run_authorized")
        if (route != "causal_pretraining" or run_allowed is not (not replay_only)
                or (replay_only and scope.get("training_data_replay_authorized") is not True)
                or scope.get("source_payload_redistribution") is not False
                or scope.get("external_checkpoint_or_model_release") is not False):
            raise PermissionError("local profile does not authorize this local-only training route")
        record_scope = verified.get("record_scope") if replay_only or verified.get("paired_comparison") else None
        replay_receipt = {"preparation_only": True} if replay_only else {}
        profile_sha256 = verified["profile_sha256"]
        profile_absolute = profile_path.resolve()
        try:
            profile_relative = profile_absolute.relative_to(_workspace_root())
        except ValueError as error:
            raise PermissionError("local research profile must be stored within the repository") from error
        expiry = self._parse_expiry(verified["valid_until_utc"], "local research profile validity")
        created_at = self._parse_expiry(created, "local route-use grant creation time").isoformat(timespec="seconds")
        created_dt = self._parse_expiry(created_at, "local route-use grant creation time")
        authorized_dt = self._parse_expiry(verified["authorized_at_utc"], "local authorization timestamp")
        if created_dt < authorized_dt or created_dt > datetime.now(UTC) or created_dt >= expiry:
            raise PermissionError("local grant creation time falls outside the authorization window")
        manifest_sha256 = verified["bindings"]["pilot_manifest"]["sha256"]
        source_contract_sha256 = verified["bindings"]["source_contract"]["sha256"]
        review_sha256 = verified["bindings"]["review_package"]["sha256"]
        grant_id = stable_id("route_use_grant", {
            "dataset_id": dataset_id, "route": route, "purpose": Purpose.CAUSAL_PRETRAINING.value,
            "authorization_kind": "user_session_instruction", "authorization_sha256": profile_sha256,
            "manifest_sha256": manifest_sha256, "source_contract_sha256": source_contract_sha256,
            "review_package_sha256": review_sha256,
        })
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            rows = self.connection.execute(
                "SELECT id,metadata_json,content_sha256,upstream_revision FROM records "
                "WHERE dataset_id=? AND split='train' AND revoked=0 ORDER BY id", (dataset_id,)
            ).fetchall()
            eligible: list[tuple[str, str, str, str]] = []
            for row in rows:
                registered = record_scope.get(row["id"]) if record_scope is not None else None
                if record_scope is not None and registered is None:
                    continue
                metadata = json.loads(row["metadata_json"])
                selection = metadata.get("selection", {})
                quality, _evidence = self._current_record_quality(row["id"], metadata)
                if (metadata.get("usage") != "training"
                        or metadata.get("split") != "train"
                        or not isinstance(selection, dict)
                        or selection.get("included_in_pilot") is not True
                        or metadata.get("allowed_uses") != [Purpose.AUDIT_CONTENT_REVIEW.value]
                        or not self._quality_allows_training(quality, row["content_sha256"])
                        or not isinstance(metadata.get("license"), str)
                        or not metadata["license"].strip()):
                    continue
                if registered is not None and (
                    any(metadata.get(field) != value for field, value in registered.items()
                        if field != "quality_sha256")
                    or registered["content_sha256"] != row["content_sha256"]
                    or registered["upstream_revision"] != row["upstream_revision"]
                    or registered["quality_sha256"] != hashlib.sha256(canonical_json(quality)).hexdigest()
                ):
                    raise PermissionError("catalog record or quality evidence differs from the exact replay scope")
                eligible.append((row["id"], dataset_id, row["upstream_revision"], row["content_sha256"]))
            if not eligible:
                raise PermissionError("no current train rows match the local profile and quality scope")
            if record_scope is not None and {record[0] for record in eligible} != record_scope.keys():
                raise PermissionError("catalog is missing active qualifying records from the exact replay scope")
            if hashlib.sha256(profile_absolute.read_bytes()).hexdigest() != profile_sha256:
                raise PermissionError("local profile changed before installing its route-use grant")
            existing = self.connection.execute(
                "SELECT dataset_id,route,purpose,approval_sha256,valid_until FROM route_use_grants WHERE id=?",
                (grant_id,),
            ).fetchone()
            if existing is not None:
                auth = self.connection.execute(
                    "SELECT authorization_kind,authorization_sha256,authorization_profile_path "
                    "FROM route_use_grant_authorizations WHERE grant_id=?", (grant_id,)
                ).fetchone()
                installed = [tuple(record) for record in self.connection.execute(
                    "SELECT record_id,dataset_id,upstream_revision,content_sha256 "
                    "FROM route_use_grant_records WHERE grant_id=? ORDER BY record_id", (grant_id,),
                )]
                if (existing["dataset_id"] != dataset_id or existing["route"] != route
                        or existing["purpose"] != Purpose.CAUSAL_PRETRAINING.value
                        or existing["approval_sha256"] != profile_sha256
                        or self._parse_expiry(existing["valid_until"], "stored grant expiry") != expiry
                        or auth is None or auth["authorization_kind"] != "user_session_instruction"
                        or auth["authorization_sha256"] != profile_sha256
                        or Path(auth["authorization_profile_path"]) != profile_relative
                        or installed != eligible):
                    raise ValueError("local route-use grant ID collides with different immutable evidence")
                self.connection.commit()
                return {"grant_id": grant_id, "record_count": len(installed), "idempotent": True,
                        "generation": self.generation(), "authorization_kind": "user_session_instruction",
                        **replay_receipt}
            self.connection.execute(
                "INSERT INTO route_use_grants VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (grant_id, dataset_id, route, Purpose.CAUSAL_PRETRAINING.value,
                 manifest_sha256, source_contract_sha256, review_sha256, profile_sha256,
                 verified["operator_id"], expiry.isoformat(timespec="seconds"), created_at),
            )
            self.connection.execute(
                "INSERT INTO route_use_grant_authorizations VALUES(?,?,?,?)",
                (grant_id, "user_session_instruction", profile_sha256, profile_relative.as_posix()),
            )
            self.connection.executemany(
                "INSERT INTO route_use_grant_records VALUES(?,?,?,?,?)",
                [(grant_id, *row) for row in eligible],
            )
            generation = self._bump_generation(dataset_id, "local_route_use_granted", created_at, {
                "route": route, "purpose": Purpose.CAUSAL_PRETRAINING.value,
                "grant_id": grant_id, "record_count": len(eligible),
                "authorization_kind": "user_session_instruction",
                "authorization_sha256": profile_sha256,
            })
            self.connection.commit()
            return {"grant_id": grant_id, "record_count": len(eligible), "idempotent": False,
                    "generation": generation, "authorization_kind": "user_session_instruction",
                    **replay_receipt}
        except BaseException:
            self.connection.rollback()
            raise

    def revoke_route_use_grant(self, grant_id: str, reason: str, event_id: str,
                               created: str) -> None:
        """Revoke an authorization overlay without mutating the immutable source rows."""
        if not grant_id or not reason or not event_id:
            raise ValueError("grant revocation requires grant ID, reason and event ID")
        created_at = self._parse_expiry(created, "route-use grant revocation time").isoformat(timespec="seconds")
        connection = self.connection
        try:
            connection.execute("BEGIN IMMEDIATE")
            grant = connection.execute(
                "SELECT dataset_id FROM route_use_grants WHERE id=?", (grant_id,)
            ).fetchone()
            if grant is None:
                raise ValueError("unknown route-use grant")
            revocation_id = stable_id("route_use_grant_revocation", {
                "grant_id": grant_id, "event_id": event_id,
            })
            previous = connection.execute(
                "SELECT reason,created_at_utc FROM route_use_grant_revocations WHERE id=?",
                (revocation_id,),
            ).fetchone()
            if previous is not None and (previous["reason"] != reason
                                         or previous["created_at_utc"] != created_at):
                raise ValueError("route-use revocation event ID was reused with different contents")
            inserted = connection.execute(
                "INSERT OR IGNORE INTO route_use_grant_revocations VALUES(?,?,?,?,?)",
                (revocation_id, grant_id, reason, event_id, created_at),
            ).rowcount
            if inserted:
                self._bump_generation(grant["dataset_id"], "route_use_grant_revoked", created_at,
                                      {"grant_id": grant_id, "event_id": event_id,
                                       "reason": reason})
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _validate_decision(self, decision: AccessDecision, *, purpose: str,
                           record_id: str | None = None, dataset_id: str | None = None,
                           split: str | None = None,
                           live_row: sqlite3.Row | None = None,
                           expected_policy_version: str | None = None,
                           local_profile_expiries: dict[tuple[str, str, str], datetime] | None = None) -> None:
        """Recheck a decision against the live record and policy at the storage boundary."""
        if not decision.allowed or decision.purpose != purpose:
            raise PermissionError("access decision is denied or has the wrong purpose")
        current_policy_version = expected_policy_version or _policy_version()
        if decision.policy_version != current_policy_version:
            raise PermissionError("access decision was evaluated under a stale policy version")
        if decision.evaluated_at_utc:
            evaluated = self._parse_expiry(decision.evaluated_at_utc, "decision timestamp")
            if evaluated > datetime.now(UTC):
                raise PermissionError("access decision timestamp is in the future")
        if decision.valid_until:
            expiry = self._parse_expiry(decision.valid_until, "decision validity")
            if expiry <= datetime.now(UTC):
                raise PermissionError("access decision has expired")
        elif purpose != Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("access decision has no bounded validity")
        target_id = record_id or decision.record_id
        if target_id is None:
            return
        row = live_row
        if row is None:
            row = self.connection.execute(
                "SELECT id,dataset_id,split,metadata_json,revoked FROM records WHERE id=?", (target_id,)
            ).fetchone()
        if row is None or row["revoked"]:
            raise PermissionError("access decision references an absent or revoked record")
        metadata = json.loads(row["metadata_json"])
        if (decision.record_id != row["id"] or decision.dataset_id != row["dataset_id"]
                or decision.upstream_revision != metadata.get("upstream_revision")
                or decision.split != row["split"] or (split is not None and split != row["split"])
                or (dataset_id is not None and dataset_id != row["dataset_id"])):
            raise PermissionError("access decision scope does not match the live record")
        if decision.content_access != metadata.get("content_access"):
            raise PermissionError("access decision content grant changed")
        record_policy = self._effective_record_policy(
            row["id"], metadata, local_profile_expiries=local_profile_expiries,
        )
        allowed_uses = record_policy["allowed_uses"]
        uses_digest = hashlib.sha256(canonical_json(allowed_uses)).hexdigest()
        if decision.allowed_uses_sha256 != uses_digest:
            raise PermissionError("access decision row-use scope changed")
        required_use = (PURPOSE_BY_ROUTE.get(decision.route).value
                        if purpose == Purpose.TRAINING_SELECTION.value and decision.route in PURPOSE_BY_ROUTE
                        else purpose)
        row_expiry = self._parse_expiry(metadata.get("access_valid_until"), "record access validity")
        dataset_expiry = self._parse_expiry(metadata.get("dataset_access_valid_until"),
                                            "dataset access validity")
        effective_expiry = min(row_expiry, dataset_expiry)
        purpose_expiry = record_policy["purpose_valid_until"].get(required_use)
        if purpose_expiry:
            effective_expiry = min(effective_expiry,
                                   self._parse_expiry(purpose_expiry, "route-use grant validity"))
        decision_expiry = self._parse_expiry(decision.valid_until, "decision validity")
        if decision_expiry > effective_expiry:
            raise PermissionError("access decision outlives the current source grant")
        if purpose == Purpose.AUDIT_CONTENT_REVIEW.value:
            if not decision.actor_id or metadata.get("content_access") not in {
                "local_review_only", "training_permitted"
            }:
                raise PermissionError("audit content access requires a scoped reviewer grant")
        elif purpose not in {Purpose.METADATA_DISCOVERY.value, Purpose.MODEL_RELEASE.value}:
            if required_use not in allowed_uses:
                raise PermissionError("live record policy excludes this purpose")
            if row["split"] != "train" and purpose not in {
                Purpose.VALIDATION_SELECTION.value, Purpose.FINAL_EVALUATION.value
            }:
                raise PermissionError("live record split is not valid for this purpose")

    def _authorized_record_ids(self, decisions: list[AccessDecision], purpose: str) -> dict[str, tuple[str, str]]:
        """Validate grants against live rows, reusing a scope only within the same live generation."""
        now = datetime.now(UTC)
        current_policy_version = _policy_version()
        decision_ids = sorted({decision.record_id for decision in decisions
                               if decision.allowed and decision.record_id})
        decision_expiries = []
        for decision in decisions:
            if not decision.allowed:
                continue
            if decision.purpose != purpose or decision.policy_version != current_policy_version:
                raise PermissionError("access decision is denied or was evaluated under a stale policy")
            if decision.evaluated_at_utc:
                evaluated = self._parse_expiry(decision.evaluated_at_utc, "decision timestamp")
                if evaluated > now:
                    raise PermissionError("access decision timestamp is in the future")
            if not decision.valid_until:
                if purpose != Purpose.METADATA_DISCOVERY.value:
                    raise PermissionError("access decision has no bounded validity")
            else:
                expiry = self._parse_expiry(decision.valid_until, "decision validity")
                if expiry <= now:
                    raise PermissionError("access decision has expired")
                decision_expiries.append(expiry)

        decision_key = tuple(sorted(
            decisions, key=lambda item: (item.record_id or "", item.purpose),
        ))
        decision_digest = self._decision_digest_cache.get(decision_key)
        if decision_digest is None:
            decision_digest = hashlib.sha256(canonical_json([
                decision.__dict__ for decision in decision_key
            ])).hexdigest()
            self._decision_digest_cache[decision_key] = decision_digest
            while len(self._decision_digest_cache) > 2:
                self._decision_digest_cache.popitem(last=False)
        else:
            self._decision_digest_cache.move_to_end(decision_key)
        store_generation = self.generation()
        data_version = int(self.connection.execute("PRAGMA data_version").fetchone()[0])
        # SQLite data_version excludes writes through this same connection. Take
        # this before the profile helper's own temporary-table bookkeeping.
        own_changes_before_profile = self.connection.total_changes
        profile_fingerprints, profile_expiry = self._active_local_profile_fingerprints(decision_ids, now)
        if (store_generation != self.generation()
                or data_version != int(self.connection.execute("PRAGMA data_version").fetchone()[0])):
            raise PermissionError("governance store changed while authorization profiles were checked")
        cache_key = (store_generation, data_version, purpose, decision_digest, profile_fingerprints)
        cached = self._authorization_scope_cache.get(cache_key)
        if cached is not None:
            authorized, cached_expiry, cached_changes = cached
            if (profile_fingerprints != self._active_local_profile_fingerprints(
                    decision_ids, datetime.now(UTC))[0]
                    or store_generation != self.generation()
                    or data_version != int(self.connection.execute("PRAGMA data_version").fetchone()[0])
                    or current_policy_version != _policy_version()):
                raise PermissionError("governance policy changed during access revalidation")
            if cached_changes == own_changes_before_profile and datetime.now(UTC) < cached_expiry:
                self._authorization_scope_cache[cache_key] = (authorized, cached_expiry, self.connection.total_changes)
                self._authorization_scope_cache.move_to_end(cache_key)
                return dict(authorized)
            del self._authorization_scope_cache[cache_key]

        # Row validation is read-only. Unlike the profile staging helper, it
        # must not absorb writes made through this connection into the cache.
        validation_changes = self.connection.total_changes
        live_rows: dict[str, sqlite3.Row] = {}
        for offset in range(0, len(decision_ids), 500):
            batch = decision_ids[offset:offset + 500]
            marks = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                f"SELECT id,dataset_id,split,metadata_json,revoked FROM records WHERE id IN ({marks})",
                batch,
            ).fetchall()
            live_rows.update((row["id"], row) for row in rows)
        authorized: dict[str, tuple[str, str]] = {}
        # Memoize a valid local profile only within this scope check. The profile
        # files are force-hashed before and after the loop, and each use still
        # rechecks its expiry; a memo never crosses an authorization boundary.
        local_profile_expiries: dict[tuple[str, str, str], datetime] = {}
        for decision in decisions:
            if not decision.allowed:
                continue
            live_row = live_rows.get(decision.record_id or "")
            self._validate_decision(
                decision, purpose=purpose, live_row=live_row,
                expected_policy_version=current_policy_version,
                local_profile_expiries=local_profile_expiries,
            )
            if decision.record_id:
                authorized[decision.record_id] = (decision.dataset_id, decision.split or "")
        if self.connection.total_changes != validation_changes:
            raise PermissionError("governance connection changed during access validation")
        if (store_generation != self.generation()
                or data_version != int(self.connection.execute("PRAGMA data_version").fetchone()[0])
                or profile_fingerprints != self._active_local_profile_fingerprints(
                    decision_ids, datetime.now(UTC)
                )[0] or current_policy_version != _policy_version()):
            raise PermissionError("governance policy changed during access revalidation")
        expiries = [*decision_expiries]
        if profile_expiry is not None:
            expiries.append(profile_expiry)
        if expiries and min(expiries) <= datetime.now(UTC):
            raise PermissionError("access decision or authorization profile expired during revalidation")
        cache_expiry = min(expiries, default=now + timedelta(seconds=1))
        if cache_expiry > datetime.now(UTC):
            self._authorization_scope_cache[cache_key] = (dict(authorized), cache_expiry, self.connection.total_changes)
            self._authorization_scope_cache.move_to_end(cache_key)
            while len(self._authorization_scope_cache) > 8:
                self._authorization_scope_cache.popitem(last=False)
        return authorized

    def _set_authorized_scope(self, authorized: dict[str, tuple[str, str]]) -> None:
        """Stage a validated record scope in a temp table, avoiding SQLite bind-variable limits."""
        had_transaction = self.connection.in_transaction
        self.connection.execute("SAVEPOINT governance_authorized_scope_update")
        try:
            self.connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS governance_authorized_scope ("
                "record_id TEXT PRIMARY KEY,dataset_id TEXT NOT NULL,split TEXT NOT NULL)"
            )
            current = {row["record_id"]: (row["dataset_id"], row["split"]) for row in self.connection.execute(
                "SELECT record_id,dataset_id,split FROM governance_authorized_scope")}
            if current != authorized:
                self.connection.execute("DELETE FROM governance_authorized_scope")
                self.connection.executemany(
                    "INSERT INTO governance_authorized_scope(record_id,dataset_id,split) VALUES(?,?,?)",
                    [(record_id, dataset_id, split)
                     for record_id, (dataset_id, split) in authorized.items()],
                )
            self.connection.execute("RELEASE SAVEPOINT governance_authorized_scope_update")
            # A top-level SAVEPOINT starts an implicit transaction in sqlite3. The
            # scope table is session-local staging state, so it must not leave that
            # transaction open and block the next explicit BEGIN IMMEDIATE. Keep
            # nested callers' transaction boundaries intact.
            if not had_transaction:
                self.connection.commit()
        except BaseException:
            self.connection.execute("ROLLBACK TO SAVEPOINT governance_authorized_scope_update")
            self.connection.execute("RELEASE SAVEPOINT governance_authorized_scope_update")
            if not had_transaction:
                self.connection.rollback()
            raise

    def record_access_decisions(self, decisions: list[AccessDecision], *, query: str) -> None:
        """Append grant/deny audit events without persisting the query text."""
        self.record_access_decisions_batch(decisions, queries=[query])

    def record_access_decisions_batch(
        self,
        decisions: list[AccessDecision],
        *,
        queries: list[str],
    ) -> None:
        """Atomically append query-hash-bound decisions for a batch of searches."""
        if (not isinstance(queries, list) or len(queries) > 100
                or any(not isinstance(query, str) for query in queries)):
            raise ValueError("access audit query batch must contain at most 100 strings")
        if not queries:
            return

        batch_id = uuid.uuid4().hex

        def audit_rows():
            for query_ordinal, query in enumerate(queries):
                query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
                for decision_ordinal, decision in enumerate(decisions):
                    payload = {**decision.__dict__, "query_sha256": query_hash, "audit_batch_id": batch_id,
                               "query_ordinal": query_ordinal, "decision_ordinal": decision_ordinal}
                    event_id = stable_id("access_decision", payload)
                    yield (
                        event_id,
                        "access_granted" if decision.allowed else "access_denied",
                        decision.dataset_id,
                        canonical_json(payload).decode(),
                        decision.evaluated_at_utc or "",
                    )

        connection = self.connection
        nested_transaction = connection.in_transaction
        savepoint = "access_decision_audit_batch"
        if nested_transaction:
            connection.execute(f"SAVEPOINT {savepoint}")
        try:
            connection.executemany("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)", audit_rows())
            if nested_transaction:
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                connection.commit()
        except BaseException:
            if nested_transaction:
                connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                connection.rollback()
            raise

    def searchable_records(self, dataset_ids: set[str], *, record_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Read only lineage metadata so each record is authorized before text search."""
        if record_ids is not None and (
            not isinstance(record_ids, list) or len(record_ids) > 100
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in record_ids)
            or len(record_ids) != len(set(record_ids))
        ):
            raise ValueError("record scope must contain at most 100 unique nonempty record IDs")
        if not dataset_ids:
            return []
        if record_ids == []:
            return []
        marks = ",".join("?" for _ in dataset_ids)
        id_filter = "" if record_ids is None else f" AND id IN ({','.join('?' for _ in record_ids)})"
        rows = self.connection.execute(
            f"SELECT id,dataset_id,split,metadata_json,revoked FROM records "
            f"WHERE dataset_id IN ({marks}){id_filter} ORDER BY dataset_id,id",
            [*sorted(dataset_ids), *(record_ids or [])],
        )
        output = []
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            policy = self._effective_record_policy(row["id"], metadata)
            output.append({"id": row["id"], "dataset_id": row["dataset_id"],
                           "split": row["split"], "revoked": bool(row["revoked"]),
                           **metadata, "allowed_uses": policy["allowed_uses"],
                           "purpose_valid_until": policy["purpose_valid_until"],
                           "route_use_grant_ids": policy["route_use_grant_ids"]})
        return output

    def governance_record_metadata(self, record_id: str) -> dict[str, Any]:
        """Read current content-free record metadata for one policy decision."""
        row = self.connection.execute(
            "SELECT id,dataset_id,split,metadata_json,revoked FROM records WHERE id=?", (record_id,),
        ).fetchone()
        if row is None:
            raise PermissionError("governance query record is absent")
        metadata = json.loads(row["metadata_json"])
        policy = self._effective_record_policy(record_id, metadata)
        return {
            "id": row["id"], "dataset_id": row["dataset_id"], "split": row["split"],
            "revoked": bool(row["revoked"]), **metadata,
            "allowed_uses": policy["allowed_uses"],
            "purpose_valid_until": policy["purpose_valid_until"],
            "route_use_grant_ids": policy["route_use_grant_ids"],
        }

    def authorized_governance_binding(
        self, decision: AccessDecision, *, record_id: str,
    ) -> dict[str, Any]:
        """Return a content-free, live authorization binding for a governance query.

        The policy decision is revalidated against this row, current route-use grants,
        revocations, local authorization profiles, and store generation. The resulting
        binding ID is a hash of that exact state; it is not itself an authorization token.
        """
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("governance authorization requires a stable record ID")
        if decision.record_id != record_id or not decision.allowed:
            raise PermissionError("governance query decision is denied or bound to another record")
        purpose = decision.purpose
        start_generation = self.generation()
        start_data_version = int(self.connection.execute("PRAGMA data_version").fetchone()[0])
        allowed = self._authorized_record_ids([decision], purpose)
        if record_id not in allowed:
            raise PermissionError("governance query record is outside the current authorized scope")
        row = self.connection.execute(
            "SELECT id,dataset_id,upstream_revision,split,content_sha256,metadata_json,revoked "
            "FROM records WHERE id=?", (record_id,),
        ).fetchone()
        if row is None or row["revoked"]:
            raise PermissionError("governance query record is absent or revoked")
        self._validate_decision(decision, purpose=purpose, live_row=row)
        metadata = json.loads(row["metadata_json"])
        effective = self._effective_record_policy(record_id, metadata)
        grant_ids = effective["route_use_grant_ids"].get(purpose, [])
        binding_payload = {
            "record_id": record_id,
            "dataset_id": row["dataset_id"],
            "upstream_revision": row["upstream_revision"],
            "content_sha256": row["content_sha256"],
            "purpose": purpose,
            "policy_version": decision.policy_version,
            "allowed_uses": effective["allowed_uses"],
            "purpose_valid_until": effective["purpose_valid_until"].get(purpose),
            "decision_valid_until": decision.valid_until,
            "grant_ids": grant_ids,
            "store_generation": start_generation,
        }
        binding_id = stable_id("governance_query_authorization", binding_payload)
        if (start_generation != self.generation()
                or start_data_version != int(self.connection.execute("PRAGMA data_version").fetchone()[0])
                or self._authorized_record_ids([decision], purpose) != allowed):
            raise PermissionError("governance authorization changed while binding the query")
        basis = (
            "route_use_grant" if grant_ids else
            "local_reviewer_and_source_access" if purpose == Purpose.AUDIT_CONTENT_REVIEW.value else
            "metadata_discovery" if purpose == Purpose.METADATA_DISCOVERY.value else
            "current_record_use_policy"
        )
        return {
            "allowed": True,
            "record_id": record_id,
            "purpose": purpose,
            "authorization_binding_id": binding_id,
            "authorization_basis": basis,
            "grant_id": grant_ids[0] if len(grant_ids) == 1 else None,
            "grant_ids": list(grant_ids),
            "valid_until": decision.valid_until,
            "record_revision_id": row["upstream_revision"],
            "content_sha256": row["content_sha256"],
            "store_generation": start_generation,
        }

    def read_authorized_chunk_batch(
        self, chunk_ids: list[str], *, decisions: list[AccessDecision], purpose: Purpose | str,
        limit: int = 128, include_citation: bool = False,
    ) -> list[dict[str, Any]]:
        """Return one bounded content batch after live authorization and generation rechecks.

        This is the content-read primitive for local audit/index maintenance workflows.
        Callers must supply a decision for every requested record; metadata discovery
        cannot use this API. The returned batch is discarded if the store generation or
        authorization scope changes while it is being read. Optional citations contain
        source and policy bindings, not quality measurement evidence.
        """
        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        if purpose_value == Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("metadata discovery cannot return corpus text")
        if not isinstance(chunk_ids, list) or not chunk_ids:
            raise ValueError("authorized chunk reads require a nonempty chunk ID list")
        if not all(isinstance(chunk_id, str) and chunk_id for chunk_id in chunk_ids):
            raise ValueError("chunk IDs must be unique nonempty strings")
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("chunk IDs must be unique nonempty strings")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 2048:
            raise ValueError("authorized chunk batch limit must be in [1,2048]")
        if not isinstance(include_citation, bool):
            raise ValueError("include_citation must be a boolean")
        if len(chunk_ids) > limit:
            raise ValueError("chunk ID count exceeds the bounded read limit")
        if any(decision.purpose != purpose_value for decision in decisions):
            raise PermissionError("access decision purpose does not match chunk read")

        if include_citation and self.connection.in_transaction:
            raise PermissionError("citation recheck requires a fresh connection without an open transaction")
        data_version = (self.connection.execute("PRAGMA data_version").fetchone()[0]
                        if include_citation else None)
        start_generation = self.generation()
        allowed = self._authorized_record_ids(decisions, purpose_value)
        if not allowed:
            raise PermissionError("chunk read has no live authorized records")
        self._set_authorized_scope(allowed)
        had_transaction = self.connection.in_transaction
        self.connection.execute("SAVEPOINT governance_chunk_read")
        try:
            self.connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS governance_chunk_read_targets (chunk_id TEXT PRIMARY KEY)"
            )
            self.connection.execute("DELETE FROM governance_chunk_read_targets")
            self.connection.executemany(
                "INSERT INTO governance_chunk_read_targets(chunk_id) VALUES(?)",
                ((chunk_id,) for chunk_id in chunk_ids),
            )
            sql = (
                "SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.start_char,c.end_char,"
                "c.content_sha256,c.content" + (",r.metadata_json" if include_citation else "") +
                " FROM governance_chunk_read_targets q "
                "CROSS JOIN chunks c INDEXED BY sqlite_autoindex_chunks_1 "
                "JOIN records r ON r.id=c.record_stable_id "
                "JOIN governance_authorized_scope a ON a.record_id=c.record_stable_id "
                "AND a.dataset_id=c.dataset_id AND a.split=c.split "
                "WHERE c.id=q.chunk_id AND c.revoked=0 AND r.revoked=0 ORDER BY q.chunk_id"
            )
            raw_rows = self.connection.execute(sql).fetchall()
            rows = [self._search_hit(row, include_quality=False) if include_citation else dict(row) for row in raw_rows]
            self.connection.execute("DELETE FROM governance_chunk_read_targets")
            self.connection.execute("RELEASE SAVEPOINT governance_chunk_read")
            if not had_transaction and self.connection.in_transaction:
                self.connection.commit()
        except BaseException:
            self.connection.execute("ROLLBACK TO SAVEPOINT governance_chunk_read")
            self.connection.execute("RELEASE SAVEPOINT governance_chunk_read")
            if not had_transaction:
                self.connection.rollback()
            raise

        if self.generation() != start_generation:
            raise PermissionError("governance store changed during authorized chunk read; discard batch")
        if len(rows) != len(chunk_ids):
            raise PermissionError("chunk request includes a missing, revoked, or out-of-scope chunk")
        current_scope = self._authorized_record_ids(decisions, purpose_value)
        if current_scope != allowed or self.generation() != start_generation:
            raise PermissionError("governance access changed during authorized chunk read; discard batch")
        if include_citation and self.connection.execute("PRAGMA data_version").fetchone()[0] != data_version:
            raise PermissionError("governance database changed during citation recheck; discard batch")
        return rows

    def authorized_chunk_references(
        self, *, decisions: list[AccessDecision], purpose: Purpose | str,
        model_revision: str, split: str = "train", limit: int = 500_000,
    ) -> list[dict[str, Any]]:
        """List bounded chunk identity metadata within a live authorized embedding scope.

        This method never returns chunk text or vectors. It supports deterministic
        sampling and coverage audits that must select exact indexed chunks before
        using :meth:`read_authorized_chunk_batch` to open a small authorized sample.
        """
        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        if purpose_value == Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("metadata discovery cannot enumerate governed chunk identities")
        if not isinstance(model_revision, str) or not model_revision.strip():
            raise ValueError("chunk reference inventory requires a model revision")
        if split not in {"train", "validation", "test", "evaluation_only"}:
            raise ValueError("chunk reference inventory has an unsupported split")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500_000:
            raise ValueError("chunk reference limit must be in [1,500000]")
        if any(decision.purpose != purpose_value for decision in decisions):
            raise PermissionError("access decision purpose does not match chunk inventory")

        start_generation = self.generation()
        allowed = self._authorized_record_ids(decisions, purpose_value)
        if not allowed:
            return []
        self._set_authorized_scope(allowed)
        rows = [dict(row) for row in self.connection.execute(
            "SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.start_char,c.end_char,c.content_sha256 "
            "FROM chunks c JOIN records r ON r.id=c.record_stable_id "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split "
            "JOIN chunk_embeddings e ON e.chunk_id=c.id AND e.model_revision=? "
            "WHERE c.split=? AND c.revoked=0 AND r.revoked=0 ORDER BY c.id LIMIT ?",
            (model_revision, split, limit + 1),
        ).fetchall()]
        if len(rows) > limit:
            raise ValueError("authorized chunk reference inventory exceeds the caller's explicit bound")
        if self.generation() != start_generation:
            raise PermissionError("governance store changed during chunk inventory; discard results")
        current_scope = self._authorized_record_ids(decisions, purpose_value)
        if current_scope != allowed or self.generation() != start_generation:
            raise PermissionError("governance access changed during chunk inventory; discard results")
        return rows

    def _search_hit(self, row: sqlite3.Row, *, include_quality: bool = True) -> dict[str, Any]:
        item = {key: row[key] for key in row.keys()
                if key not in {"metadata_json", "dimensions", "vector"}}
        metadata = json.loads(row["metadata_json"])
        record_policy = self._effective_record_policy(row["record_stable_id"], metadata)
        item["citation"] = {
            "dataset_id": row["dataset_id"],
            "record_id": metadata.get("record_id"),
            "record_stable_id": row["record_stable_id"],
            "source_id": metadata.get("source_id"),
            "source_family": metadata.get("source_family"),
            "source_url": metadata.get("source_url"),
            "upstream_revision": metadata.get("upstream_revision"),
            "license": metadata.get("license"),
            "license_url": metadata.get("license_url"),
            "training_data_shape": metadata.get("training_data_shape"),
            "split": row["split"],
            "allowed_uses": record_policy["allowed_uses"],
            "purpose_valid_until": record_policy["purpose_valid_until"],
            "route_use_grant_ids": record_policy["route_use_grant_ids"],
            "content_access": metadata.get("content_access"),
            "access_valid_until": metadata.get("access_valid_until"),
            "source_char_range": [row["start_char"], row["end_char"]],
            "chunk_sha256": row["content_sha256"],
        }
        if metadata.get("local_upload_name") and isinstance(metadata.get("document_source"), dict):
            item["citation"]["document_source"] = metadata["document_source"]
        if include_quality:
            item["citation"].update(self._quality_metadata(row["record_stable_id"], metadata))
        return item

    @staticmethod
    def _fts_query(query: str) -> str:
        """Treat user text as terms, never as FTS5 query syntax."""
        stopwords = {"a", "an", "and", "are", "as", "at", "be", "can", "does", "for", "from",
                     "how", "in", "is", "it", "of", "on", "or", "the", "this", "to", "what",
                     "which", "why", "with"}
        terms = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", query.casefold())
        unique = list(dict.fromkeys(term for term in terms if term not in stopwords))[:64]
        return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique)

    def ingest_record(self, record: dict[str, Any], decision: AccessDecision,
                      chunks: Iterable[dict[str, Any]], *, _in_transaction: bool = False) -> None:
        validate_record(record)
        if not decision.allowed:
            raise PermissionError("ingest access decision is denied")
        if (decision.dataset_id != record["dataset_id"] or decision.record_id != record["id"]
                or decision.split != record["split"]
                or decision.upstream_revision != record["upstream_revision"]
                or decision.actor_id != local_reviewer_id()):
            raise PermissionError("ingest decision must bind reviewer, dataset, record revision, and split")
        if decision.purpose != Purpose.AUDIT_CONTENT_REVIEW.value:
            raise PermissionError("raw content ingestion requires an explicit audit-review decision")
        if decision.policy_version != _policy_version():
            raise PermissionError("ingest decision was evaluated under a stale policy version")
        if decision.content_access not in {"local_review_only", "training_permitted"}:
            raise PermissionError("dataset policy does not allow audit-content review")
        decision_expiry = self._parse_expiry(decision.valid_until, "decision validity")
        row_expiry = self._parse_expiry(record.get("access_valid_until"), "record validity")
        dataset_expiry = self._parse_expiry(decision.dataset_access_valid_until,
                                            "dataset access validity")
        if decision_expiry > min(row_expiry, dataset_expiry):
            raise PermissionError("ingest decision outlives source access validity")
        if decision_expiry <= datetime.now(UTC):
            raise PermissionError("ingest access decision has expired")
        if decision.evaluated_at_utc and self._parse_expiry(decision.evaluated_at_utc, "decision timestamp") > datetime.now(UTC):
            raise PermissionError("ingest access decision timestamp is in the future")

        def check_live_decision() -> None:
            if decision_expiry <= datetime.now(UTC) or decision.policy_version != _policy_version():
                raise PermissionError("ingest access decision expired or policy changed during the transaction")

        if decision.upstream_revision != record["upstream_revision"]:
            raise PermissionError("ingest decision is bound to another source revision")
        if decision.allowed_uses_sha256 != hashlib.sha256(canonical_json(record["allowed_uses"])).hexdigest():
            raise PermissionError("ingest decision is bound to another row-use declaration")
        metadata = {key: value for key, value in record.items() if key != "content"}
        metadata["content_access"] = decision.content_access
        metadata["dataset_access_valid_until"] = decision.dataset_access_valid_until
        if not metadata["dataset_access_valid_until"]:
            raise PermissionError("record ingest requires the source-level grant expiry")
        conn = self.connection
        if _in_transaction and not conn.in_transaction:
            raise RuntimeError("local import requires an open catalog transaction")
        try:
            if not _in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            # The write lock may have blocked while the grant expired or policy changed.
            check_live_decision()
            normalized_chunks = list(chunks)
            last_end = 0
            for index, chunk in enumerate(normalized_chunks):
                start, end = chunk.get("start_char"), chunk.get("end_char")
                if (chunk.get("record_stable_id") != record["id"]
                        or chunk.get("dataset_id") != record["dataset_id"]
                        or chunk.get("split") != record["split"]
                        or not isinstance(start, int) or not isinstance(end, int)
                        or start < 0 or end <= start or end > len(record["content"])
                        or (index == 0 and start != 0) or (index > 0 and start > last_end)
                        or chunk.get("content") != record["content"][start:end]
                        or chunk.get("content_sha256") != hashlib.sha256(
                            record["content"][start:end].encode("utf-8")).hexdigest()):
                    raise ValueError("chunk provenance, offsets, or content hash do not match the source record")
                last_end = end
            if not normalized_chunks or last_end != len(record["content"]):
                raise ValueError("chunks must cover the complete source record")
            current = conn.execute("SELECT content_sha256,metadata_json,revoked FROM records WHERE id=?",
                                   (record["id"],)).fetchone()
            if current is not None and current["revoked"]:
                raise PermissionError("revoked records require a new upstream revision and review event")
            if current is not None and current["content_sha256"] != record["content_sha256"]:
                raise ValueError("record identity collision: changed content needs a new upstream revision")
            if current is not None:
                old_metadata = json.loads(current["metadata_json"])
                new_chunks = normalized_chunks
                old_chunks = [dict(row) for row in conn.execute(
                    "SELECT id,start_char,end_char,content_sha256,chunker_version,content FROM chunks "
                    "WHERE record_stable_id=? ORDER BY start_char,id", (record["id"],))]
                comparable = [{key: item[key] for key in
                               ("id", "start_char", "end_char", "content_sha256", "chunker_version", "content")}
                              for item in new_chunks]
                comparable.sort(key=lambda item: (item["start_char"], item["id"]))
                if old_metadata != metadata or old_chunks != comparable:
                    raise ValueError("immutable record revision differs; create a new upstream revision")
                check_live_decision()
                if not _in_transaction:
                    conn.commit()
                return
            conn.execute("INSERT INTO records(id,dataset_id,record_id,upstream_revision,split,content_sha256,metadata_json,revoked) VALUES(?,?,?,?,?,?,?,0)",
                         (record["id"], record["dataset_id"], record["record_id"], record["upstream_revision"],
                          record["split"], record["content_sha256"], canonical_json(metadata).decode()))
            for chunk in normalized_chunks:
                conn.execute("INSERT INTO chunks(id,record_stable_id,dataset_id,split,start_char,end_char,content_sha256,chunker_version,content,metadata_json,revoked) VALUES(?,?,?,?,?,?,?,?,?,?,0)",
                             (chunk["id"], chunk["record_stable_id"], chunk["dataset_id"], chunk["split"],
                              chunk["start_char"], chunk["end_char"], chunk["content_sha256"],
                              chunk["chunker_version"], chunk["content"],
                              canonical_json({k: v for k, v in chunk.items() if k != "content"}).decode()))
            self._bump_generation(record["id"], "record_ingested", datetime.now(UTC).isoformat(),
                                  {"record_sha256": record["content_sha256"],
                                   "chunk_count": len(normalized_chunks)})
            check_live_decision()
            if not _in_transaction:
                conn.commit()
        except BaseException:
            if not _in_transaction:
                conn.rollback()
            raise

    def search(self, query: str, *, decisions: list[AccessDecision], purpose: Purpose | str,
               limit: int = 10) -> list[dict[str, Any]]:
        """Run one FTS query through the same revocation-safe batch access boundary."""
        return self.search_batch(
            [query], decisions=decisions, purpose=purpose, limit=limit,
        )[0]

    def search_batch(self, queries: list[str], *, decisions: list[AccessDecision],
                     purpose: Purpose | str, limit: int = 10) -> list[list[dict[str, Any]]]:
        """Run a read-only FTS batch with authorization revalidated before and after.

        This is one logical access operation: its citations are held until the complete
        batch has passed the same live scope and revocation checks used by scalar search.
        """
        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        if purpose_value == Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("metadata discovery cannot return corpus text")
        if (not isinstance(queries, list) or not 1 <= len(queries) <= 100
                or not all(isinstance(query, str) for query in queries)):
            raise ValueError("FTS query batch must contain 1-100 strings")
        if not 1 <= limit <= 100:
            raise ValueError("FTS result limit must be in [1,100]")
        if any(decision.purpose != purpose_value for decision in decisions):
            raise PermissionError("access decision purpose does not match query purpose")
        data_version = self.connection.execute("PRAGMA data_version").fetchone()[0]
        allowed = self._authorized_record_ids(decisions, purpose_value)
        results: list[list[dict[str, Any]]] = [[] for _ in queries]
        if not allowed:
            return results
        start_generation = self.generation()
        self._set_authorized_scope(allowed)
        sql = """SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.start_char,c.end_char,
                         c.content_sha256,c.chunker_version,c.content,r.metadata_json,bm25(chunk_fts) AS score
                  FROM chunk_fts JOIN chunks c ON c.rowid=chunk_fts.rowid
                  JOIN records r ON r.id=c.record_stable_id
                  JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id
                    AND s.dataset_id=c.dataset_id AND s.split=c.split
                  WHERE chunk_fts MATCH ? AND c.revoked=0 AND r.revoked=0
                  ORDER BY score,c.id LIMIT ?"""
        for index, query in enumerate(queries):
            match_query = self._fts_query(query)
            if match_query:
                results[index] = [self._search_hit(row) for row in self.connection.execute(
                    sql, [match_query, limit],
                )]
        if (self.generation() != start_generation
                or self.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("governance store changed during FTS scoring; discard stale candidates")
        current_scope = self._authorized_record_ids(decisions, purpose_value)
        if (current_scope != allowed or self.generation() != start_generation
                or self.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("governance access changed during the FTS batch")
        self._set_authorized_scope(current_scope)
        return results

    def search_record_scores(self, query: str, *, decisions: list[AccessDecision],
                             purpose: Purpose | str, score_corpus_record_ids: list[str],
                             limit: int = 512) -> list[dict[str, Any]]:
        """Return best shared-index BM25 score per authorized record.

        Unlike :meth:`search`, this does not return record text. Scores use the
        same SQLite FTS5 index statistics for every disjoint authorization scope,
        so callers may merge bounded scope results by score. The caller must bind
        the complete record inventory whose statistics are intentionally shared;
        this method rejects an index containing records outside that inventory.
        Authorization,
        generation and cross-connection data-version fences match search_batch.
        """
        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        if purpose_value == Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("metadata discovery cannot score corpus content")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("record-score query must be nonempty text")
        if (not isinstance(score_corpus_record_ids, list) or not score_corpus_record_ids
                or len(score_corpus_record_ids) > 100_000
                or any(not isinstance(record_id, str) or not record_id for record_id in score_corpus_record_ids)
                or len(score_corpus_record_ids) != len(set(score_corpus_record_ids))):
            raise ValueError("BM25 score corpus must bind a bounded unique record inventory")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
            raise ValueError("record-score limit must be in [1,512]")
        if any(decision.purpose != purpose_value for decision in decisions):
            raise PermissionError("access decision purpose does not match query")

        data_version = int(self.connection.execute("PRAGMA data_version").fetchone()[0])
        allowed = self._authorized_record_ids(decisions, purpose_value)
        if not allowed:
            return []
        expected_corpus_ids = set(score_corpus_record_ids)
        if not set(allowed).issubset(expected_corpus_ids):
            raise PermissionError("authorized BM25 scope is outside the bound score corpus")
        indexed_corpus_ids = {
            row[0] for row in self.connection.execute(
                "SELECT DISTINCT c.record_stable_id FROM chunks c "
                "JOIN records r ON r.id=c.record_stable_id "
                "WHERE c.revoked=0 AND r.revoked=0 ORDER BY c.record_stable_id"
            )
        }
        expected_corpus_sha256 = hashlib.sha256(canonical_json(sorted(expected_corpus_ids))).hexdigest()
        indexed_corpus_sha256 = hashlib.sha256(canonical_json(sorted(indexed_corpus_ids))).hexdigest()
        if indexed_corpus_sha256 != expected_corpus_sha256 or indexed_corpus_ids != expected_corpus_ids:
            raise PermissionError("SQLite BM25 statistics include records outside the bound score corpus")
        start_generation = self.generation()
        self._set_authorized_scope(allowed)
        match_query = self._fts_query(query)
        if match_query:
            rows = self.connection.execute(
                """WITH matching_chunks AS (
                       SELECT c.id,c.record_stable_id,bm25(chunk_fts) AS score
                       FROM chunk_fts JOIN chunks c ON c.rowid=chunk_fts.rowid
                       JOIN records r ON r.id=c.record_stable_id
                       JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id
                         AND s.dataset_id=c.dataset_id AND s.split=c.split
                       WHERE chunk_fts MATCH ? AND c.revoked=0 AND r.revoked=0
                   ), ranked_chunks AS (
                       SELECT id,record_stable_id,score,
                              ROW_NUMBER() OVER (
                                  PARTITION BY record_stable_id ORDER BY score ASC,id ASC
                              ) AS record_chunk_rank
                       FROM matching_chunks
                   )
                   SELECT id,record_stable_id,score FROM ranked_chunks
                   WHERE record_chunk_rank=1
                   ORDER BY score ASC,record_stable_id ASC LIMIT ?""",
                (match_query, limit),
            ).fetchall()
            result = [{"id": row["id"], "record_stable_id": row["record_stable_id"],
                       "bm25_score": float(row["score"])} for row in rows]
        else:
            result = []
        if (self.generation() != start_generation
                or int(self.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("governance store changed during FTS record scoring; discard candidates")
        current_scope = self._authorized_record_ids(decisions, purpose_value)
        if (current_scope != allowed or self.generation() != start_generation
                or int(self.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("governance access changed during FTS record scoring")
        self._set_authorized_scope(current_scope)
        return result

    def store_embeddings(self, embeddings: Iterable[tuple[str, Any]], *, model_revision: str,
                         decisions: list[AccessDecision], purpose: Purpose | str) -> int:
        """Atomically persist vectors only for chunks under current record-level grants."""
        import numpy as np

        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            authorized = self._authorized_record_ids(decisions, purpose_value)
            rows = []
            for chunk_id, vector in embeddings:
                source = self.connection.execute(
                    "SELECT record_stable_id FROM chunks WHERE id=? AND revoked=0", (chunk_id,)
                ).fetchone()
                if source is None or source["record_stable_id"] not in authorized:
                    raise PermissionError("embedding write includes an unauthorized or revoked chunk")
                normalized = np.asarray(vector, dtype=np.float32)
                if normalized.ndim != 1 or not normalized.size or not np.isfinite(normalized).all():
                    raise ValueError("embedding must be a finite, nonempty vector")
                norm = float(np.linalg.norm(normalized))
                if norm == 0.0 or abs(norm - 1.0) > 1e-3:
                    raise ValueError("embedding vectors must be L2 normalized")
                rows.append((chunk_id, model_revision, int(normalized.size), normalized.tobytes()))
            changed = False
            for chunk_id, revision, dimensions, vector_bytes in rows:
                previous = self.connection.execute(
                    "SELECT dimensions,vector FROM chunk_embeddings WHERE chunk_id=? AND model_revision=?",
                    (chunk_id, revision),
                ).fetchone()
                if previous is None or previous["dimensions"] != dimensions or previous["vector"] != vector_bytes:
                    changed = True
            self.connection.executemany(
                "INSERT INTO chunk_embeddings VALUES(?,?,?,?) "
                "ON CONFLICT(chunk_id,model_revision) DO UPDATE SET "
                "dimensions=excluded.dimensions,vector=excluded.vector", rows,
            )
            if changed:
                self._bump_generation("embedding-index:" + model_revision, "embeddings_updated",
                                      datetime.now(UTC).isoformat(timespec="seconds"),
                                      {"model_revision": model_revision, "chunk_count": len(rows)})
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise
        return len(rows)

    def embedding_candidates(self, *, model_revision: str, decisions: list[AccessDecision],
                             purpose: Purpose | str) -> list[dict[str, Any]]:
        """Return unembedded chunks only after rechecking exact live record grants."""
        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        allowed = self._authorized_record_ids(decisions, purpose_value)
        if not allowed:
            return []
        self._set_authorized_scope(allowed)
        rows = self.connection.execute(
            "SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.content,c.content_sha256 "
            "FROM chunks c JOIN records r ON r.id=c.record_stable_id "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split "
            "LEFT JOIN chunk_embeddings e ON e.chunk_id=c.id AND e.model_revision=? "
            "WHERE e.chunk_id IS NULL AND c.revoked=0 AND r.revoked=0 ORDER BY c.id",
            [model_revision],
        )
        # Whitespace-only chunks carry no retrievable semantic content and the local
        # encoder correctly rejects empty passage inputs. Keep them in provenance,
        # FTS, and source offsets; omit them only from dense-vector generation.
        return [dict(row) for row in rows if row["content"].strip()]

    def search_embeddings(self, query_vector: Any, *, decisions: list[AccessDecision],
                           purpose: Purpose | str, model_revision: str,
                           limit: int = 10, device: str = "cuda:0") -> list[dict[str, Any]]:
        """Run one exact dense query through the mandatory ROCm batch-search path."""
        return self.search_embeddings_batch(
            query_vector, decisions=decisions, purpose=purpose,
            model_revision=model_revision, limit=limit, device=device,
        )[0]

    def search_embeddings_batch(self, query_vectors: Any, *, decisions: list[AccessDecision],
                                purpose: Purpose | str, model_revision: str,
                                limit: int = 10, device: str = "cuda:0") -> list[list[dict[str, Any]]]:
        """Score a query batch on ROCm and return only top-k scores and citations to the host.

        SQLite, authorization, and payload loading remain CPU control-plane work. Query
        normalization, matrix scoring, and deterministic top-k ranking are mandatory GPU
        operations. CPU scoring and fallback are intentionally unsupported.
        """
        import numpy as np
        import torch

        target_device = require_rocm_cuda0(torch, device)
        if torch.is_tensor(query_vectors):
            if query_vectors.device != target_device:
                raise RuntimeError(
                    f"dense query vectors must remain on {target_device}; got {query_vectors.device}"
                )
            queries = query_vectors.to(dtype=torch.float32)
        else:
            array = np.asarray(query_vectors, dtype=np.float32)
            if array.ndim not in (1, 2) or not array.size or not np.isfinite(array).all():
                raise ValueError("query embeddings must be a finite, nonempty vector batch")
            queries = torch.as_tensor(array, dtype=torch.float32, device=target_device)
        if queries.ndim == 1:
            queries = queries.unsqueeze(0)
        if queries.ndim != 2 or queries.shape[0] < 1 or queries.shape[1] < 1:
            raise ValueError("query embeddings must have shape [batch, dimensions]")
        if not bool(torch.isfinite(queries).all().item()):
            raise ValueError("query embeddings contain non-finite values")
        norms = torch.linalg.vector_norm(queries, dim=1)
        if bool((norms == 0).any().item()):
            raise ValueError("query embeddings cannot be zero")
        queries = torch.nn.functional.normalize(queries, p=2, dim=1)

        purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
        if purpose_value == Purpose.METADATA_DISCOVERY.value:
            raise PermissionError("metadata discovery cannot return corpus text")
        if not 1 <= limit <= 100:
            raise ValueError("dense result limit must be in [1,100]")
        if any(decision.purpose != purpose_value for decision in decisions):
            raise PermissionError("access decision purpose does not match vector query purpose")
        allowed = self._authorized_record_ids(decisions, purpose_value)
        if not allowed:
            return [[] for _ in range(queries.shape[0])]
        self._set_authorized_scope(allowed)
        scope_fingerprint = hashlib.sha256(
            json.dumps(sorted((record_id, dataset_id, split)
                              for record_id, (dataset_id, split) in allowed.items()),
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        index_dependency = "embedding_index:" + model_revision
        index_version = self.rag5.current_versions([index_dependency])[index_dependency]
        data_version = int(self.connection.execute("PRAGMA data_version").fetchone()[0])
        cache_key = (self._dense_cache_identity, index_version, purpose_value,
                     scope_fingerprint, model_revision, str(target_device), data_version)
        with _DENSE_CACHE_LOCK:
            cached = _DENSE_CACHE.get(cache_key)
            if cached is None:
                _dense_cache_remove_store(self._dense_cache_identity, keep_scope=cache_key)
                dimension_row = self.connection.execute(
                    "SELECT dimensions FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id "
                    "JOIN records r ON r.id=c.record_stable_id "
                    "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
                    "AND s.dataset_id=c.dataset_id AND s.split=c.split "
                    "WHERE e.model_revision=? AND c.revoked=0 AND r.revoked=0 LIMIT 1",
                    (model_revision,),
                ).fetchone()
                if dimension_row is None:
                    return [[] for _ in range(queries.shape[0])]
                dimensions = int(dimension_row[0])
                if dimensions != queries.shape[1]:
                    raise ValueError("query and indexed embedding dimensions do not match")
                matrix, chunk_ids = _load_dense_index(self.connection, model_revision, dimensions)
                cached = (matrix, chunk_ids)
                _DENSE_CACHE[cache_key] = cached
                while len(_DENSE_CACHE) > _DENSE_CACHE_LIMIT:
                    _DENSE_CACHE.popitem(last=False)
            else:
                _DENSE_CACHE.move_to_end(cache_key)

        matrix, chunk_ids = cached
        if not len(chunk_ids):
            return [[] for _ in range(queries.shape[0])]
        if (self.rag5.current_versions([index_dependency])[index_dependency] != index_version
                or int(self.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("embedding index changed before dense scoring; discard stale candidates")

        event_start = event_end = None
        if self._track_dense_gpu_events:
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        top_scores, top_positions = _dense_block_topk(queries, matrix, limit=limit)
        if event_end is not None:
            event_end.record()
        if event_start is not None and event_end is not None:
            self._dense_gpu_events.append((event_start, event_end))
        self._dense_gpu_batches += 1
        self._dense_gpu_queries += int(queries.shape[0])
        host_positions = top_positions.detach().cpu().tolist()
        host_scores = top_scores.detach().cpu().tolist()
        ranked = [
            [(float(score), str(chunk_ids[position]))
             for position, score in zip(position_row, score_row, strict=True)]
            for position_row, score_row in zip(host_positions, host_scores, strict=True)
        ]
        if (self.rag5.current_versions([index_dependency])[index_dependency] != index_version
                or int(self.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("embedding index changed during dense scoring; discard stale candidates")

        # Revalidate once for the batch before any citations are loaded.
        current_scope = self._authorized_record_ids(decisions, purpose_value)
        if not current_scope:
            return [[] for _ in ranked]
        current_scope_fingerprint = hashlib.sha256(
            json.dumps(sorted((record_id, dataset_id, split)
                              for record_id, (dataset_id, split) in current_scope.items()),
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if current_scope_fingerprint != scope_fingerprint:
            raise PermissionError("authorized retrieval scope changed during dense search")
        self._set_authorized_scope(current_scope)
        unique_ids = sorted({chunk_id for row in ranked for _score, chunk_id in row})
        hits: dict[str, dict[str, Any]] = {}
        for offset in range(0, len(unique_ids), 500):
            batch_ids = unique_ids[offset:offset + 500]
            marks = ",".join("?" for _ in batch_ids)
            payload_rows = self.connection.execute(
                f"SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.start_char,c.end_char,"
                f"c.content_sha256,c.chunker_version,c.content,r.metadata_json "
                f"FROM chunks c JOIN chunk_embeddings e ON e.chunk_id=c.id AND e.model_revision=? "
                f"JOIN records r ON r.id=c.record_stable_id "
                f"JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
                f"AND s.dataset_id=c.dataset_id AND s.split=c.split "
                f"WHERE c.id IN ({marks}) AND c.revoked=0 AND r.revoked=0",
                [model_revision, *batch_ids],
            )
            hits.update((row["id"], self._search_hit(row)) for row in payload_rows)
        if (self.rag5.current_versions([index_dependency])[index_dependency] != index_version
                or int(self.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("embedding index changed while dense citations were loaded")
        if set(hits) != set(unique_ids):
            raise PermissionError("dense citations are missing from the authorized index")
        return [
            [{**hits[chunk_id], "dense_score": score}
             for score, chunk_id in row]
            for row in ranked
        ]

    def dense_device_execution_report(self) -> dict[str, Any]:
        """Return measured dense-kernel work and clear the bounded CUDA event history."""
        import torch

        device = require_rocm_cuda0(torch, "cuda:0")
        torch.cuda.synchronize(device)
        elapsed_ms = sum(start.elapsed_time(end) for start, end in self._dense_gpu_events)
        report = {
            "requested_device": str(device),
            "rocm_hip_version": str(torch.version.hip),
            "gpu_name": torch.cuda.get_device_name(device),
            "matrix_multiply_and_topk_batches": self._dense_gpu_batches,
            "query_vectors_scored": self._dense_gpu_queries,
            "measured_gpu_dense_ms": round(elapsed_ms, 3),
        }
        self._dense_gpu_events.clear()
        self._dense_gpu_batches = self._dense_gpu_queries = 0
        self._track_dense_gpu_events = False
        return report

    def enable_dense_gpu_telemetry(self) -> None:
        """Capture CUDA events for one bounded, explicitly measured run."""
        self._dense_gpu_events.clear()
        self._dense_gpu_batches = self._dense_gpu_queries = 0
        self._track_dense_gpu_events = True

    def store_snapshot(self, snapshot_id: str, kind: str, payload: dict[str, Any], created: str,
                       records: list[tuple[str, float]]) -> None:
        conn = self.connection
        nested_transaction = conn.in_transaction
        savepoint = "store_snapshot_nested"
        try:
            if nested_transaction:
                conn.execute(f"SAVEPOINT {savepoint}")
            else:
                conn.execute("BEGIN IMMEDIATE")
            if kind == "training":
                if payload.get("policy_version") != _policy_version():
                    raise PermissionError("training snapshot was compiled under a stale policy")
                if ROUTE_BY_PURPOSE.get(Purpose(payload.get("purpose"))) != payload.get("route"):
                    raise PermissionError("training snapshot route and purpose do not match")
                declared = {item["id"]: item for item in payload.get("records", [])}
                if set(declared) != {record_id for record_id, _weight in records}:
                    raise ValueError("training snapshot rows do not match its record manifest")
                for record_id, _weight in records:
                    row = conn.execute(
                        "SELECT dataset_id,content_sha256,metadata_json,revoked FROM records WHERE id=?",
                        (record_id,),
                    ).fetchone()
                    if row is None or row["revoked"]:
                        raise PermissionError(f"training record is absent or revoked: {record_id}")
                    lineage = declared[record_id]
                    metadata = json.loads(row["metadata_json"])
                    record_policy = self._effective_record_policy(record_id, metadata)
                    declared_weight = next(weight for candidate_id, weight in records if candidate_id == record_id)
                    row_expiry = self._parse_expiry(metadata.get("access_valid_until"),
                                                    "training record validity")
                    dataset_expiry = self._parse_expiry(metadata.get("dataset_access_valid_until"),
                                                        "training dataset validity")
                    access_expiry = min(row_expiry, dataset_expiry)
                    purpose_expiry = record_policy["purpose_valid_until"].get(payload.get("purpose"))
                    if purpose_expiry:
                        access_expiry = min(
                            access_expiry,
                            self._parse_expiry(purpose_expiry, "route-use grant validity"),
                        )
                    current_grant_ids = record_policy["route_use_grant_ids"].get(
                        payload.get("purpose"), []
                    )
                    mismatches = []
                    for field, expected in (
                        ("dataset_id", row["dataset_id"]),
                        ("content_sha256", row["content_sha256"]),
                        ("upstream_revision", metadata.get("upstream_revision")),
                        ("purpose_valid_until", purpose_expiry),
                        ("route_use_grant_ids", current_grant_ids),
                        ("sampling_weight", declared_weight),
                        ("license", metadata.get("license")),
                        ("license_url", metadata.get("license_url")),
                        ("source_url", metadata.get("source_url")),
                        ("split", metadata.get("split")),
                    ):
                        if lineage.get(field, [] if field == "route_use_grant_ids" else None) != expected:
                            mismatches.append(field)
                    if lineage.get("split") != "train":
                        mismatches.append("train_split")
                    if payload.get("purpose") not in record_policy["allowed_uses"]:
                        mismatches.append("purpose_authorization")
                    if access_expiry <= datetime.now(UTC):
                        mismatches.append("access_expiry")
                    if mismatches:
                        raise PermissionError(
                            f"training record lineage changed: {record_id}; fields={sorted(set(mismatches))}"
                        )
            existing = conn.execute("SELECT kind,payload_json FROM snapshots WHERE id=?",
                                    (snapshot_id,)).fetchone()
            if existing is not None:
                previous = json.loads(existing["payload_json"])
                previous.pop("created_at_utc", None)
                candidate = dict(payload)
                candidate.pop("created_at_utc", None)
                if existing["kind"] != kind or canonical_json(previous) != canonical_json(candidate):
                    raise ValueError("snapshot identity collision with different immutable contents")
                if nested_transaction:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                else:
                    conn.commit()
                return
            conn.execute("INSERT INTO snapshots VALUES(?,?,?,?)",
                         (snapshot_id, kind, canonical_json(payload).decode(), created))
            conn.executemany("INSERT INTO snapshot_records VALUES(?,?,?)",
                             [(snapshot_id, rid, weight) for rid, weight in records])
            if nested_transaction:
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                conn.commit()
        except BaseException:
            if nested_transaction:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                conn.rollback()
            raise

    def record_consumption(self, *, run_id: str, checkpoint_id: str | None, snapshot_id: str,
                           records: list[dict[str, Any]], step_start: int | None,
                           step_end: int | None, state: str, created: str,
                           current_snapshot_id: str, attempt_id: str | None = None) -> str:
        if state not in {"planned", "read", "gradient_update"}:
            raise ValueError("consumption state must be planned, read, or gradient_update")
        if state == "gradient_update" and (step_start is None or step_end is None or step_end < step_start):
            raise ValueError("gradient consumption requires a valid step interval")
        if not run_id or not records or any(not isinstance(item.get("record_id"), str) for item in records):
            raise ValueError("consumption requires a run ID and record IDs")
        record_ids = [item["record_id"] for item in records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("one consumption event cannot list a record more than once")
        if state in {"read", "gradient_update"} and any(item.get("tokens") is None for item in records):
            raise ValueError("read and gradient_update events must record effective token counts")
        effective_attempt_id = attempt_id or created
        if state in {"read", "gradient_update"} and not effective_attempt_id:
            raise ValueError("read and gradient updates require a stable attempt ID")
        if any(item.get("tokens") is not None and
               (not isinstance(item["tokens"], int) or isinstance(item["tokens"], bool) or item["tokens"] < 0)
               for item in records):
            raise ValueError("token counts must be nonnegative integers")
        event_id = stable_id("consumption_event", {"run": run_id, "checkpoint": checkpoint_id,
                            "snapshot": snapshot_id,
                            "records": sorted((r["record_id"], r.get("tokens")) for r in records),
                            "steps": [step_start, step_end], "state": state,
                            "attempt_id": effective_attempt_id})
        conn = self.connection
        try:
            conn.execute("BEGIN IMMEDIATE")
            if state == "gradient_update":
                prior_read = conn.execute(
                    "SELECT 1 FROM events WHERE event_type='training_consumption' AND subject_id=? "
                    "AND json_extract(payload_json,'$.state')='read' "
                    "AND json_extract(payload_json,'$.attempt_id')=? LIMIT 1",
                    (run_id, effective_attempt_id),
                ).fetchone()
                if prior_read is None:
                    raise PermissionError("gradient update must follow a committed read event for its attempt")
            payload, record_index = self._cached_training_snapshot(
                snapshot_id, current_snapshot_id=current_snapshot_id,
            )
            if payload.get("governance_snapshot_id") != current_snapshot_id:
                raise PermissionError("cannot consume a stale training snapshot")
            consumed = {item["record_id"] for item in records}
            if not consumed or not consumed <= record_index.keys():
                raise PermissionError("consumption records are outside the frozen training snapshot")
            for record_id in consumed:
                self._validate_training_snapshot_record(payload, record_index[record_id])
            conn.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)",
                         (event_id, "training_consumption", run_id,
                          canonical_json({"checkpoint_id": checkpoint_id, "snapshot_id": snapshot_id,
                                          "state": state, "attempt_id": effective_attempt_id,
                                          "record_count": len(records)}).decode(), created))
            for item in records:
                conn.execute("INSERT OR IGNORE INTO run_consumption VALUES(?,?,?,?,?,?,?,?,?)",
                             (run_id, checkpoint_id, snapshot_id, item["record_id"], step_start,
                              step_end, item.get("tokens"), state, event_id))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return event_id

    def record_checkpoint_event(self, *, state: str, run_id: str, checkpoint_id: str,
                                snapshot_id: str, step: int, checkpoint_sha256: str,
                                created: str, current_snapshot_id: str) -> str:
        """Bind a saved/restored checkpoint to its governed plan and consumed records."""
        if state not in {"saved", "restored"} or not run_id or not checkpoint_id:
            raise ValueError("checkpoint event requires saved/restored state and stable IDs")
        if not isinstance(step, int) or step < 0 or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None:
            raise ValueError("checkpoint step or SHA-256 is invalid")
        self.load_training_snapshot(snapshot_id, current_snapshot_id=current_snapshot_id)
        event_payload = {"run_id": run_id, "checkpoint_id": checkpoint_id,
                         "snapshot_id": snapshot_id, "governance_snapshot_id": current_snapshot_id,
                         "step": step, "checkpoint_sha256": checkpoint_sha256, "state": state}
        if state == "restored":
            saved = self.connection.execute(
                "SELECT 1 FROM events WHERE event_type='checkpoint_saved' AND subject_id=? "
                "AND json_extract(payload_json,'$.checkpoint_sha256')=? "
                "AND json_extract(payload_json,'$.snapshot_id')=? LIMIT 1",
                (checkpoint_id, checkpoint_sha256, snapshot_id),
            ).fetchone()
            if saved is None:
                raise PermissionError("checkpoint restore has no matching saved governance lineage")
        event_id = stable_id("checkpoint_event", {**event_payload, "created_at_utc": created})
        self.connection.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)",
                                (event_id, "checkpoint_saved" if state == "saved" else "checkpoint_restored",
                                 checkpoint_id, canonical_json(event_payload).decode(), created))
        if state == "saved":
            rows = self.connection.execute(
                "SELECT DISTINCT record_id FROM run_consumption WHERE run_id=? AND snapshot_id=? "
                "AND state='gradient_update' AND step_end<=?", (run_id, snapshot_id, step)
            ).fetchall()
            self.connection.executemany(
                "INSERT OR IGNORE INTO checkpoint_sources VALUES(?,?,?,?,?,?)",
                [(checkpoint_id, run_id, snapshot_id, row["record_id"], step, event_id) for row in rows],
            )
        self.connection.commit()
        return event_id

    def unresolved_consumption(self) -> list[dict[str, Any]]:
        """Find reads without a committed gradient event; these may be failed or crash-uncertain."""
        rows = self.connection.execute(
            "SELECT subject_id,payload_json,id,created_at_utc FROM events "
            "WHERE event_type='training_consumption' ORDER BY created_at_utc,id"
        )
        attempts: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            payload = json.loads(row["payload_json"])
            attempt_id = payload.get("attempt_id")
            if not attempt_id:
                continue
            key = (row["subject_id"], attempt_id)
            state = payload.get("state")
            attempt = attempts.setdefault(key, {"run_id": row["subject_id"], "attempt_id": attempt_id,
                                                 "states": set(), "events": []})
            attempt["states"].add(state)
            attempt["events"].append(row["id"])
        return [{**item, "states": sorted(item["states"]),
                 "outcome": "gradient_committed" if "gradient_update" in item["states"]
                 else "read_without_gradient_commit; failed or crash-uncertain"}
                for item in attempts.values() if "read" in item["states"] and
                "gradient_update" not in item["states"]]

    def load_training_snapshot(self, snapshot_id: str, *, current_snapshot_id: str) -> dict[str, Any]:
        row = self.connection.execute("SELECT kind,payload_json FROM snapshots WHERE id=?",
                                      (snapshot_id,)).fetchone()
        payload, _record_index = self._cached_training_snapshot(
            snapshot_id, current_snapshot_id=current_snapshot_id, row=row,
        )
        self._validate_training_snapshot_records(payload)
        return payload

    def _cached_training_snapshot(
        self, snapshot_id: str, *, current_snapshot_id: str, row: sqlite3.Row | None = None,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Decode an immutable snapshot once per store generation for per-row delivery checks."""
        key = (snapshot_id, current_snapshot_id)
        generation = self.generation()
        cached = self._training_snapshot_cache.get(key)
        if cached is not None and cached[0] == generation:
            self._training_snapshot_cache.move_to_end(key)
            return cached[1], cached[2]
        if row is None:
            row = self.connection.execute(
                "SELECT kind,payload_json FROM snapshots WHERE id=?", (snapshot_id,),
            ).fetchone()
        if row is None or row["kind"] != "training":
            raise ValueError("unknown or non-training snapshot")
        payload = json.loads(row["payload_json"])
        if payload.get("governance_snapshot_id") != current_snapshot_id:
            raise PermissionError("training snapshot is stale against current governance state")
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError("training snapshot records must be a list")
        record_index: dict[str, dict[str, Any]] = {}
        for item in records:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise ValueError("training snapshot contains a malformed record entry")
            if item["id"] in record_index:
                raise ValueError("training snapshot contains duplicate record IDs")
            record_index[item["id"]] = item
        self._training_snapshot_cache[key] = (generation, payload, record_index)
        self._training_snapshot_cache.move_to_end(key)
        while len(self._training_snapshot_cache) > 4:
            self._training_snapshot_cache.popitem(last=False)
        return payload, record_index

    def validate_training_records(self, snapshot_id: str, record_ids: list[str] | tuple[str, ...], *,
                                  current_snapshot_id: str) -> None:
        """Recheck only records reserved for the imminent optimizer update."""
        payload, record_index = self._cached_training_snapshot(
            snapshot_id, current_snapshot_id=current_snapshot_id,
        )
        if not record_ids or len(record_ids) != len(set(record_ids)):
            raise ValueError("live training revalidation requires unique record IDs")
        for record_id in record_ids:
            item = record_index.get(record_id)
            if item is None:
                raise PermissionError("record is outside the frozen training snapshot")
            self._validate_training_snapshot_record(payload, item)

    def training_text(self, snapshot_id: str, record_id: str, *,
                      current_snapshot_id: str) -> tuple[dict[str, Any], str]:
        """Load one immutable source record only after snapshot and current grant checks."""
        conn = self.connection
        try:
            conn.execute("BEGIN")
            payload, record_index = self._cached_training_snapshot(
                snapshot_id, current_snapshot_id=current_snapshot_id,
            )
            declared = record_index.get(record_id)
            if declared is None:
                raise PermissionError("record is outside the frozen training snapshot")
            row = conn.execute("SELECT id,dataset_id,content_sha256,metadata_json,revoked FROM records "
                               "WHERE id=?", (record_id,)).fetchone()
            if row is None or row["revoked"]:
                raise PermissionError("record was revoked before training delivery")
            self._validate_training_snapshot_record(payload, declared, row=row)
            chunks = conn.execute(
                "SELECT start_char,end_char,content,content_sha256 FROM chunks "
                "WHERE record_stable_id=? AND revoked=0 ORDER BY start_char,id", (record_id,)
            ).fetchall()
            if not chunks:
                raise PermissionError("record has no active indexed content")
            assembled = ""
            end = 0
            for index, chunk in enumerate(chunks):
                text = chunk["content"]
                if (hashlib.sha256(text.encode("utf-8")).hexdigest() != chunk["content_sha256"]
                        or (index == 0 and chunk["start_char"] != 0)
                        or chunk["start_char"] > end or chunk["end_char"] <= chunk["start_char"]):
                    raise PermissionError("stored source chunk integrity check failed")
                assembled += text[max(0, end - chunk["start_char"]):]
                end = chunk["end_char"]
            if hashlib.sha256(assembled.encode("utf-8")).hexdigest() != row["content_sha256"]:
                raise PermissionError("reconstructed source content hash does not match the frozen record")
            conn.commit()
            metadata = json.loads(row["metadata_json"])
            policy = self._effective_record_policy(row["id"], metadata)
            quality_metadata = self._quality_metadata(row["id"], metadata)
            return ({**metadata, "id": row["id"], "dataset_id": row["dataset_id"],
                     "content_sha256": row["content_sha256"],
                     **quality_metadata,
                     "allowed_uses": policy["allowed_uses"],
                     "purpose_valid_until": policy["purpose_valid_until"],
                     "route_use_grant_ids": policy["route_use_grant_ids"]}, assembled)
        except BaseException:
            conn.rollback()
            raise

    def _validate_training_snapshot_records(self, payload: dict[str, Any]) -> None:
        """Recheck each frozen record against current, nonrevoked store lineage."""
        if payload.get("policy_version") != _policy_version():
            raise PermissionError("training snapshot policy version is stale")
        try:
            if ROUTE_BY_PURPOSE.get(Purpose(payload.get("purpose"))) != payload.get("route"):
                raise PermissionError("training snapshot route and purpose do not match")
        except ValueError as error:
            raise PermissionError("training snapshot purpose is unsupported") from error
        declared = payload.get("records", [])
        subjects = {item.get("id") for item in declared} | {item.get("dataset_id") for item in declared}
        subjects.discard(None)
        if subjects:
            marks = ",".join("?" for _ in subjects)
            revoked_event = self.connection.execute(
                f"SELECT 1 FROM revocations WHERE subject_id IN ({marks}) LIMIT 1",
                sorted(subjects),
            ).fetchone()
            if revoked_event:
                raise PermissionError("training snapshot contains a revoked record or dataset")
        for item in declared:
            self._validate_training_snapshot_record(payload, item)

    def _validate_training_snapshot_record(
        self, payload: dict[str, Any], item: dict[str, Any], *, row: sqlite3.Row | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Recheck a single row's live rights, revocations, content and quality lineage."""
        if payload.get("policy_version") != _policy_version():
            raise PermissionError("training snapshot policy version is stale")
        purpose = payload.get("purpose")
        try:
            if ROUTE_BY_PURPOSE.get(Purpose(purpose)) != payload.get("route"):
                raise PermissionError("training snapshot route and purpose do not match")
        except ValueError as error:
            raise PermissionError("training snapshot purpose is unsupported") from error
        record_id = item.get("id")
        if not isinstance(record_id, str):
            raise PermissionError("training snapshot record ID is malformed")
        dataset_id = item.get("dataset_id")
        if not isinstance(dataset_id, str):
            raise PermissionError("training snapshot dataset ID is malformed")
        revoked_event = self.connection.execute(
            "SELECT 1 FROM revocations WHERE subject_id IN (?,?) LIMIT 1", (record_id, dataset_id),
        ).fetchone()
        if revoked_event:
            raise PermissionError("training snapshot contains a revoked record or dataset")
        if row is None:
            row = self.connection.execute(
                "SELECT dataset_id,content_sha256,metadata_json,revoked FROM records WHERE id=?",
                (record_id,),
            ).fetchone()
        if row is None or row["revoked"]:
            raise PermissionError(f"training snapshot contains an absent or revoked record: {record_id}")
        metadata = json.loads(row["metadata_json"])
        record_policy = self._effective_record_policy(record_id, metadata)
        quality_metadata = self._quality_metadata(record_id, metadata)
        row_expiry = self._parse_expiry(metadata.get("access_valid_until"), "training record validity")
        dataset_expiry = self._parse_expiry(
            metadata.get("dataset_access_valid_until"), "training dataset validity",
        )
        expiry = min(row_expiry, dataset_expiry)
        purpose_expiry = record_policy["purpose_valid_until"].get(purpose)
        if purpose_expiry:
            expiry = min(expiry, self._parse_expiry(purpose_expiry, "route-use grant validity"))
        current_grant_ids = record_policy["route_use_grant_ids"].get(purpose, [])
        if (item.get("dataset_id") != row["dataset_id"]
                or item.get("content_sha256") != row["content_sha256"]
                or any(item.get(field) != metadata.get(field) for field in (
                    "license", "license_url", "source_url", "upstream_revision", "split",
                ))
                or item.get("purpose_valid_until") != purpose_expiry
                or item.get("route_use_grant_ids", []) != current_grant_ids
                or item.get("quality_measurement_sha256") != quality_metadata["quality_measurement_sha256"]
                or item.get("split") != "train"
                or purpose not in record_policy["allowed_uses"]
                or expiry <= datetime.now(UTC)):
            raise PermissionError(f"training snapshot lineage changed for record: {record_id}")
        return record_policy, quality_metadata

    def training_records(self) -> dict[str, dict[str, Any]]:
        """Return exact nonrevoked record metadata available to the compiler."""
        rows = self.connection.execute(
            "SELECT id,dataset_id,content_sha256,metadata_json FROM records WHERE revoked=0 ORDER BY id"
        )
        records = {}
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            policy = self._effective_record_policy(row["id"], metadata)
            quality_metadata = self._quality_metadata(row["id"], metadata)
            records[row["id"]] = {**metadata, "id": row["id"],
                                   "dataset_id": row["dataset_id"],
                                   "content_sha256": row["content_sha256"],
                                   **quality_metadata,
                                   "allowed_uses": policy["allowed_uses"],
                                   "purpose_valid_until": policy["purpose_valid_until"],
                                   "route_use_grant_ids": policy["route_use_grant_ids"]}
        return records

    def chunk_lineage(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Return metadata-only lineage for a bounded set of retrieved evidence chunks."""
        if len(chunk_ids) > 100 or len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("chunk lineage lookup requires at most 100 unique chunk IDs")
        if not chunk_ids:
            return {}
        marks = ",".join("?" for _ in chunk_ids)
        rows = self.connection.execute(
            f"SELECT id,record_stable_id,split,content_sha256,start_char,end_char,revoked FROM chunks "
            f"WHERE id IN ({marks}) ORDER BY id", chunk_ids,
        )
        return {row["id"]: {"record_id": row["record_stable_id"], "split": row["split"],
                             "content_sha256": row["content_sha256"],
                             "source_char_range": [row["start_char"], row["end_char"]],
                             "revoked": bool(row["revoked"])} for row in rows}

    def graph_activities(self) -> list[dict[str, Any]]:
        """Return metadata-only lineage with indexed joins and one decode per snapshot."""
        rows = self.connection.execute(
            "SELECT rc.run_id,coalesce(rc.checkpoint_id,cs.checkpoint_id) AS checkpoint_id,"
            "rc.snapshot_id,rc.record_id,rc.step_start,rc.step_end,"
            "rc.tokens,rc.state,rc.event_id FROM run_consumption rc "
            "JOIN snapshots s ON s.id=rc.snapshot_id "
            "LEFT JOIN checkpoint_sources cs ON cs.run_id=rc.run_id AND cs.snapshot_id=rc.snapshot_id "
            "AND cs.record_id=rc.record_id AND (rc.step_end IS NULL OR rc.step_end<=cs.max_step) "
            "WHERE s.kind='training' ORDER BY rc.run_id,rc.checkpoint_id,rc.snapshot_id,rc.record_id,rc.state"
        )
        output = []
        snapshot_records: dict[str, dict[str, dict[str, Any]]] = {}
        snapshot_metadata: dict[str, tuple[str | None, str | None]] = {}
        for row in rows:
            snapshot_id = row["snapshot_id"]
            if snapshot_id not in snapshot_records:
                snapshot_row = self.connection.execute(
                    "SELECT payload_json FROM snapshots WHERE id=? AND kind='training'", (snapshot_id,),
                ).fetchone()
                if snapshot_row is None:
                    continue
                payload = json.loads(snapshot_row["payload_json"])
                records = payload.get("records", [])
                if not isinstance(records, list):
                    raise ValueError("training snapshot records must be a list for graph projection")
                snapshot_records[snapshot_id] = {
                    item["id"]: item for item in records
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                }
                snapshot_metadata[snapshot_id] = (
                    payload.get("route"), payload.get("governance_snapshot_id"),
                )
            record = snapshot_records[snapshot_id].get(row["record_id"])
            if record is None:
                continue
            route, governance_snapshot_id = snapshot_metadata[snapshot_id]
            output.append({"run_id": row["run_id"], "checkpoint_id": row["checkpoint_id"],
                           "snapshot_id": snapshot_id, "record": record,
                           "route": route,
                           "governance_snapshot_id": governance_snapshot_id,
                           "step_start": row["step_start"], "step_end": row["step_end"],
                           "tokens": row["tokens"], "state": row["state"], "event_id": row["event_id"]})
        return output

    def graph_quality_history(self) -> list[dict[str, Any]]:
        """Return append-only quality-version metadata with an explicit current marker."""
        rows = self.connection.execute(
            "SELECT q.id,q.record_stable_id,q.dataset_id,q.record_content_sha256,"
            "q.measurement_sha256,q.rule_version,q.rule_sha256,q.evidence_path,"
            "q.evidence_sha256,q.measurement_json,q.generation,q.created_at_utc,"
            "r.record_id,r.upstream_revision,r.split,r.metadata_json,r.revoked "
            "FROM quality_measurements q JOIN records r ON r.id=q.record_stable_id "
            "ORDER BY q.record_stable_id,q.generation,q.id"
        ).fetchall()
        by_record: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_record.setdefault(row["record_stable_id"], []).append(row)
        output = []
        for record_id, history in by_record.items():
            for index, row in enumerate(history):
                metadata = json.loads(row["metadata_json"])
                output.append({
                    "id": row["id"], "record_stable_id": record_id,
                    "dataset_id": row["dataset_id"], "record_id": row["record_id"],
                    "record_content_sha256": row["record_content_sha256"],
                    "upstream_revision": row["upstream_revision"], "split": row["split"],
                    "source_url": metadata.get("source_url"),
                    "license": metadata.get("license"),
                    "revoked": bool(row["revoked"]),
                    "measurement_sha256": row["measurement_sha256"],
                    "rule_version": row["rule_version"], "rule_sha256": row["rule_sha256"],
                    "evidence_path": row["evidence_path"],
                    "evidence_sha256": row["evidence_sha256"],
                    "measurement": json.loads(row["measurement_json"]),
                    "generation": row["generation"], "created_at_utc": row["created_at_utc"],
                    "is_current": index == len(history) - 1,
                })
        return output

    def graph_revocations(self) -> list[dict[str, Any]]:
        """Return revocation events and their recorded checkpoint impact metadata."""
        rows = self.connection.execute(
            "SELECT id,subject_id,reason,event_id,created_at_utc FROM revocations "
            "ORDER BY created_at_utc,id"
        ).fetchall()
        output = []
        for row in rows:
            change_rows = self.connection.execute(
                "SELECT payload_json FROM generation_changes WHERE subject_id=? "
                "AND change_kind='revoked' ORDER BY generation DESC", (row["subject_id"],),
            ).fetchall()
            payloads = [json.loads(item["payload_json"]) for item in change_rows]
            payload = next((item for item in payloads if item.get("event_id") == row["event_id"]), {})
            records = self.connection.execute(
                "SELECT id,dataset_id,record_id,content_sha256,upstream_revision,split,"
                "metadata_json FROM records WHERE id=? OR dataset_id=? ORDER BY id",
                (row["subject_id"], row["subject_id"]),
            ).fetchall()
            output.append({
                "id": row["id"], "subject_id": row["subject_id"],
                "reason": row["reason"], "event_id": row["event_id"],
                "created_at_utc": row["created_at_utc"],
                "affected_checkpoints": payload.get("affected_checkpoints", []),
                "records": [
                    {
                        "id": item["id"], "dataset_id": item["dataset_id"],
                        "record_id": item["record_id"],
                        "content_sha256": item["content_sha256"],
                        "upstream_revision": item["upstream_revision"],
                        "split": item["split"],
                        "source_url": json.loads(item["metadata_json"]).get("source_url"),
                        "license": json.loads(item["metadata_json"]).get("license"),
                    }
                    for item in records
                ],
            })
        return output

    def checkpoint_lineage(self, checkpoint_id: str) -> dict[str, Any]:
        sources = self.connection.execute(
            "SELECT run_id,snapshot_id,record_id,max_step,event_id FROM checkpoint_sources "
            "WHERE checkpoint_id=? ORDER BY record_id", (checkpoint_id,)
        ).fetchall()
        activities = [{"run_id": row["run_id"], "checkpoint_id": checkpoint_id,
                       "snapshot_id": row["snapshot_id"], "record_id": row["record_id"],
                       "step_end": row["max_step"], "event_id": row["event_id"]} for row in sources]
        return {"checkpoint_id": checkpoint_id,
                "runs": sorted({item["run_id"] for item in activities}),
                "snapshots": sorted({item["snapshot_id"] for item in activities}),
                "records": activities,
                "datasets": sorted({row[0] for row in self.connection.execute(
                    "SELECT DISTINCT dataset_id FROM records WHERE id IN "
                    "(SELECT record_id FROM checkpoint_sources WHERE checkpoint_id=?)", (checkpoint_id,))})}

    def enqueue_review(self, *, dataset_id: str, record_stable_id: str, upstream_revision: str,
                       issue: str, created: str) -> str:
        if not all(isinstance(value, str) and value for value in
                   (dataset_id, record_stable_id, upstream_revision, issue, created)):
            raise ValueError("review queue entries require source identity, issue, and timestamp")
        review_id = stable_id("review_activity", {"dataset_id": dataset_id,
                                  "record_stable_id": record_stable_id,
                                  "upstream_revision": upstream_revision, "issue": issue,
                                  "queued_at_utc": created})
        payload = {"review_id": review_id, "dataset_id": dataset_id,
                   "record_stable_id": record_stable_id, "upstream_revision": upstream_revision,
                   "issue": issue, "status": "pending"}
        self.connection.execute(
            "INSERT OR IGNORE INTO review_queue VALUES(?,?,?,?,?,'pending',NULL,NULL,'[]',?,?,NULL)",
            (review_id, record_stable_id, dataset_id, upstream_revision, issue, created, created),
        )
        event_id = stable_id("review_queued", payload)
        self.connection.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)",
                                (event_id, "review_queued", record_stable_id,
                                 canonical_json(payload).decode(), created))
        self._bump_generation(record_stable_id, "review_queued", created,
                              {"review_id": review_id, "dataset_id": dataset_id,
                               "upstream_revision": upstream_revision})
        self.connection.commit()
        return review_id

    def decide_review(self, *, review_id: str, reviewer_id: str, decision: str, reason: str,
                      evidence_refs: list[dict[str, Any]], valid_until: str, created: str) -> dict[str, Any]:
        if decision not in {"approved", "rejected", "needs_evidence"}:
            raise ValueError("review decision must be approved, rejected, or needs_evidence")
        if not reviewer_id or not reason or not valid_until:
            raise ValueError("reviewer, reason, and review validity are required")
        if reviewer_id != local_reviewer_id():
            raise PermissionError("review decisions must bind the authenticated local process UID")
        try:
            expiry = datetime.fromisoformat(valid_until.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("review validity must be an ISO-8601 timestamp") from error
        if expiry.tzinfo is None or expiry <= datetime.now(UTC):
            raise ValueError("review validity must include a timezone and be in the future")
        if decision == "approved" and not evidence_refs:
            raise ValueError("approval requires exact evidence references")
        verified_evidence = []
        root = _workspace_root()
        for evidence in evidence_refs:
            if not isinstance(evidence, dict) or not all(
                isinstance(evidence.get(field), str) and evidence[field]
                for field in ("path", "pointer", "sha256")
            ):
                raise ValueError("review evidence requires path, pointer, and sha256")
            if re.fullmatch(r"[0-9a-f]{64}", evidence["sha256"]) is None:
                raise ValueError("review evidence sha256 must be a lowercase 64-character digest")
            path = Path(evidence["path"])
            if not path.is_absolute():
                path = root / path
            try:
                resolved = path.resolve(strict=True)
                resolved.relative_to(root.resolve())
            except (OSError, ValueError) as error:
                raise PermissionError("review evidence must be an existing local file under the repository") from error
            if not resolved.is_file() or hashlib.sha256(resolved.read_bytes()).hexdigest() != evidence["sha256"]:
                raise PermissionError("review evidence file is missing or its SHA-256 does not match")
            if resolved.suffix.lower() == ".json":
                try:
                    selected: Any = json.loads(resolved.read_text(encoding="utf-8"))
                    pointer = evidence["pointer"]
                    if pointer and not pointer.startswith("/"):
                        raise ValueError("JSON evidence pointer must be an RFC 6901 JSON Pointer")
                    for component in pointer.strip("/").split("/") if pointer else []:
                        component = component.replace("~1", "/").replace("~0", "~")
                        selected = selected[int(component)] if isinstance(selected, list) else selected[component]
                except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as error:
                    raise PermissionError("review JSON evidence pointer does not resolve") from error
            verified_evidence.append({**evidence, "path": resolved.relative_to(root).as_posix()})
        evidence_refs = verified_evidence
        row = self.connection.execute("SELECT record_stable_id,dataset_id,upstream_revision,status "
                                      "FROM review_queue WHERE id=?", (review_id,)).fetchone()
        if row is None:
            raise ValueError("unknown review item")
        if row["status"] != "pending":
            raise ValueError("review item is already decided; enqueue a new revision for a new review")
        payload = {"review_id": review_id, "record_stable_id": row["record_stable_id"],
                   "dataset_id": row["dataset_id"], "upstream_revision": row["upstream_revision"],
                   "decision": decision, "reason": reason, "reviewer_id": reviewer_id,
                   "evidence": evidence_refs, "valid_until": valid_until}
        event_id = stable_id("review_decision", {**payload, "created_at_utc": created})
        self.connection.execute(
            "UPDATE review_queue SET status=?,reviewer_id=?,decision_reason=?,evidence_json=?,"
            "updated_at_utc=?,valid_until=? WHERE id=?",
            (decision, reviewer_id, reason, canonical_json(evidence_refs).decode(), created, valid_until, review_id),
        )
        self.connection.execute("INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)",
                                (event_id, "review_decision", row["record_stable_id"],
                                 canonical_json(payload).decode(), created))
        self._bump_generation(row["record_stable_id"], "review_decision", created,
                              {"review_id": review_id, "decision": decision,
                               "evidence_count": len(evidence_refs)})
        self.connection.commit()
        return {**payload, "event_id": event_id,
                "catalog_qualification_changed": False,
                "note": "review events are advisory; catalog route qualification remains separately governed"}

    def list_reviews(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None and status not in {"pending", "approved", "rejected", "needs_evidence", "expired"}:
            raise ValueError("unknown review status")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        sql = ("SELECT *,CASE WHEN status='approved' AND valid_until IS NOT NULL AND valid_until<=? "
               "THEN 'expired' ELSE status END AS effective_status FROM review_queue")
        params: tuple[Any, ...] = (now,)
        if status is not None:
            sql += " WHERE CASE WHEN status='approved' AND valid_until IS NOT NULL AND valid_until<=? "
            sql += "THEN 'expired' ELSE status END=?"
            params = (now, now, status)
        sql += " ORDER BY created_at_utc,id"
        return [{**dict(row), "status": row["effective_status"],
                 "evidence": json.loads(row["evidence_json"])}
                for row in self.connection.execute(sql, params)]

    def revoke(self, subject_id: str, reason: str, event_id: str, created: str, *,
               _in_transaction: bool = False) -> list[dict[str, Any]]:
        """Tombstone a record/dataset and return dependent run/checkpoint pairs."""
        conn = self.connection
        if _in_transaction and not conn.in_transaction:
            raise RuntimeError("local import requires an open catalog transaction")
        try:
            if not _in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            inserted = conn.execute(
                "INSERT OR IGNORE INTO revocations VALUES(?,?,?,?,?)",
                (stable_id("revocation", {"subject": subject_id, "event": event_id}),
                 subject_id, reason, event_id, created),
            ).rowcount
            rows = conn.execute("SELECT id FROM records WHERE id=? OR dataset_id=?",
                                (subject_id, subject_id)).fetchall()
            record_ids = [row["id"] for row in rows]
            if record_ids:
                conn.executemany("UPDATE records SET revoked=1 WHERE id=?", [(rid,) for rid in record_ids])
                conn.executemany("UPDATE chunks SET revoked=1 WHERE record_stable_id=?", [(rid,) for rid in record_ids])
                for rid in record_ids:
                    conn.execute("UPDATE product_dense_generations SET state='retired' WHERE state='active' AND id IN "
                                 "(SELECT generation_id FROM product_dense_active WHERE record_id=?)", (rid,))
                    conn.execute("UPDATE product_lexical_generations SET state='retired' WHERE state='active' AND id IN "
                                 "(SELECT generation_id FROM product_lexical_active WHERE record_id=?)", (rid,))
                    conn.execute("DELETE FROM product_dense_active WHERE record_id=?", (rid,))
                    conn.execute("DELETE FROM product_lexical_active WHERE record_id=?", (rid,))
            affected: list[dict[str, Any]] = []
            if record_ids:
                marks = ",".join("?" for _ in record_ids)
                affected = [dict(row) for row in conn.execute(
                    f"SELECT DISTINCT snapshot_id,run_id,checkpoint_id FROM run_consumption WHERE record_id IN ({marks})",
                    record_ids)]
                checkpoint_rows = [dict(row) for row in conn.execute(
                    f"SELECT DISTINCT snapshot_id,run_id,checkpoint_id FROM checkpoint_sources "
                    f"WHERE record_id IN ({marks})", record_ids)]
                affected = list({(item["snapshot_id"], item["run_id"], item["checkpoint_id"]): item
                                 for item in affected + checkpoint_rows}.values())
            if inserted:
                self._bump_generation(subject_id, "revoked", created,
                                      {"event_id": event_id, "affected_checkpoints": affected})
            if not _in_transaction:
                conn.commit()
            return affected
        except BaseException:
            if not _in_transaction:
                conn.rollback()
            raise

    def purge_revoked_content(self, subject_id: str, *, confirm: bool, created: str) -> dict[str, int]:
        """Remove live-table revoked payloads; WAL, backups and external copies may persist."""
        if confirm is not True:
            raise PermissionError("physical purge requires explicit confirm=True")
        conn = self.connection
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT id,revoked FROM records WHERE id=? OR dataset_id=?",
                                (subject_id, subject_id)).fetchall()
            if not rows or any(not row["revoked"] for row in rows):
                raise PermissionError("all targeted records must already be revoked")
            record_ids = [row["id"] for row in rows]
            marks = ",".join("?" for _ in record_ids)
            # Upgrade the former unconditional no-delete triggers in the same
            # transaction. The replacement permits deletion only after source
            # revocation; rollback restores the prior triggers on failure.
            conn.execute("DROP TRIGGER IF EXISTS product_lexical_chunks_no_delete")
            conn.execute("CREATE TRIGGER product_lexical_chunks_no_delete BEFORE DELETE ON product_lexical_chunks "
                         "WHEN NOT EXISTS (SELECT 1 FROM product_lexical_generations g JOIN records r ON r.id=g.record_id "
                         "WHERE g.id=old.generation_id AND r.revoked=1) "
                         "BEGIN SELECT RAISE(ABORT,'index chunks are immutable until source revocation'); END")
            conn.execute("DROP TRIGGER IF EXISTS product_dense_vectors_no_delete")
            conn.execute("CREATE TRIGGER product_dense_vectors_no_delete BEFORE DELETE ON product_dense_vectors "
                         "WHEN NOT EXISTS (SELECT 1 FROM product_dense_generations d JOIN product_lexical_generations g "
                         "ON g.id=d.lexical_generation_id JOIN records r ON r.id=g.record_id "
                         "WHERE d.id=old.generation_id AND r.revoked=1) "
                         "BEGIN SELECT RAISE(ABORT,'dense vectors are immutable until source revocation'); END")
            legacy_fts = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='product_lexical_fts'").fetchone()
            legacy_trigger = conn.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='product_lexical_chunks_ai'").fetchone()
            index_rows = conn.execute(
                f"SELECT g.id,g.record_id FROM product_lexical_generations g WHERE g.record_id IN ({marks}) "
                "AND NOT EXISTS (SELECT 1 FROM product_index_purges p WHERE p.lexical_generation_id=g.id)", record_ids,
            ).fetchall()
            index_chunks_purged = index_vectors_purged = fts_tables_dropped = 0
            for item in index_rows:
                generation_id, record_id = item["id"], item["record_id"]
                match = re.fullmatch(r"urn:newera:product-lexical-generation:([0-9a-f]{64})", generation_id)
                if match is None:
                    raise ValueError("cannot purge an unrecognized lexical generation identity")
                conn.execute("UPDATE product_dense_generations SET state='retired' WHERE state='active' AND id IN "
                             "(SELECT generation_id FROM product_dense_active WHERE record_id=?)", (record_id,))
                conn.execute("UPDATE product_lexical_generations SET state='retired' WHERE state='active' AND id IN "
                             "(SELECT generation_id FROM product_lexical_active WHERE record_id=?)", (record_id,))
                conn.execute("DELETE FROM product_dense_active WHERE record_id=?", (record_id,))
                conn.execute("DELETE FROM product_lexical_active WHERE record_id=?", (record_id,))
                if legacy_fts and legacy_trigger:
                    conn.execute("INSERT INTO product_lexical_fts(product_lexical_fts,rowid,content) "
                                 "SELECT 'delete',rowid,content FROM product_lexical_chunks WHERE generation_id=?",
                                 (generation_id,))
                index_table = "product_lexical_fts_g" + match.group(1)
                exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (index_table,)).fetchone()
                if exists:
                    conn.execute(f"DROP TABLE {index_table}")
                    fts_tables_dropped += 1
                vectors = conn.execute("DELETE FROM product_dense_vectors WHERE generation_id IN "
                                       "(SELECT id FROM product_dense_generations WHERE lexical_generation_id=?)",
                                       (generation_id,)).rowcount
                removed = conn.execute("DELETE FROM product_lexical_chunks WHERE generation_id=?", (generation_id,)).rowcount
                index_chunks_purged += removed
                index_vectors_purged += vectors
                conn.execute("INSERT INTO product_index_purges VALUES(?,?,?,?,?,?)", (
                    generation_id, record_id, removed, vectors, int(bool(exists)), created,
                ))
            chunks = conn.execute(f"SELECT id FROM chunks WHERE record_stable_id IN ({marks})",
                                  record_ids).fetchall()
            chunk_ids = [row["id"] for row in chunks]
            if chunk_ids:
                chunk_marks = ",".join("?" for _ in chunk_ids)
                conn.execute(f"DELETE FROM chunk_embeddings WHERE chunk_id IN ({chunk_marks})", chunk_ids)
            conn.execute(f"DELETE FROM chunks WHERE record_stable_id IN ({marks})", record_ids)
            generation = self._bump_generation(subject_id, "revoked_content_purged", created,
                                               {"record_ids": record_ids, "chunk_ids": chunk_ids,
                                                "index_chunks_purged": index_chunks_purged,
                                                "index_vectors_purged": index_vectors_purged,
                                                "index_fts_tables_dropped": fts_tables_dropped})
            conn.commit()
            return {"records_tombstoned": len(record_ids), "chunks_purged": len(chunk_ids),
                    "index_chunks_purged": index_chunks_purged, "index_vectors_purged": index_vectors_purged,
                    "index_fts_tables_dropped": fts_tables_dropped, "generation": generation}
        except BaseException:
            conn.rollback()
            raise
