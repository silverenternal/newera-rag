"""Fixed-size synthetic ROCm comparison of block and full-matrix dense ranking."""

from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...policy.contract import ROUTE_BY_PURPOSE, AccessDecision, Purpose, decide_access, local_reviewer_id
from ...provenance.identity import canonical_json, stable_id
from ...provenance.records import chunk_record
from ...runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ...runtime.retrieval import LocalE5Embedder
from ...runtime.store import GovernanceStore, _dense_block_topk, install_query_pointer_invalidators
from ...runtime.context import current_runtime_context
from ..search.fusion import RetrievalPolicy
from .code_chunker import preview_authorized_record
from .fts import (
    MAX_INDEXED_CHUNKS_PER_RECORD,
    _ScopedAuthorizationContext, _authorize_generation, _generation_fts, _ids_digest, _verify_generation_locked,
    _search_scoped_active_generation, catalog_generation_filter, reusable_code_partition,
    search_active_code_generation, stage_code_generation, verify_code_generation,
)

_PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD = MAX_INDEXED_CHUNKS_PER_RECORD
_PERSISTENT_BUILD_MAX_CHUNKS_TOTAL = 1024
_PERSISTENT_BUILD_MAX_RECORDS = 64


def _runtime_workspace_root() -> Path:
    """Resolve repository-bound query and index resources from runtime config."""
    return current_runtime_context().require_project_root()


def _query_runtime_roots(root: Path | None = None) -> tuple[Path, Path]:
    """Resolve query policy resources and durable receipts from one runtime context."""
    if root is not None:
        project_root = Path(root).resolve(strict=True)
        return project_root, _governance_database_path(root=project_root)
    context = current_runtime_context()
    return context.require_project_root(), context.data_root / "training_data_catalog/governance.sqlite"


def _lexical_row(store: GovernanceStore, generation_id: str, decisions: list[AccessDecision], *,
                 authorization_context: _ScopedAuthorizationContext | None = None,
                 staging_retained: bool = False) -> Any:
    row = store.connection.execute("SELECT * FROM product_lexical_generations WHERE id=?", (generation_id,)).fetchone()
    if row is None or row["state"] not in {"verified", "active", "retired"}:
        raise ValueError("dense indexing requires a verified lexical generation")
    if authorization_context is None:
        _authorize_generation(store, row, decisions, staging_retained=staging_retained)
    else:
        authorization_context.authorize_generation_within_query(store, row, decisions)
    return row


def stage_dense_generation(
    store: GovernanceStore, lexical_generation_id: str, *, decisions: list[AccessDecision],
    embedder: LocalE5Embedder, batch_size: int = 4, max_chunks: int = 256,
    on_reuse: Callable[[], None] | None = None, staging_retained: bool = False,
) -> str:
    """Encode one authorized lexical generation on ROCm, then stage vectors atomically."""
    if (store.read_only or not isinstance(embedder, LocalE5Embedder)
            or isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 8
            or isinstance(max_chunks, bool) or not isinstance(max_chunks, int)
            or not 1 <= max_chunks <= MAX_INDEXED_CHUNKS_PER_RECORD):
        raise ValueError("a writable store, E5 encoder and bounded batch/chunk limits are required")
    target = require_model_on_rocm_cuda0(torch, embedder._model, name="dense generation encoder")
    if str(embedder.device) != str(target) or not isinstance(embedder.model_revision, str) or not embedder.model_revision:
        raise RuntimeError("dense generation requires the registered ROCm encoder revision")
    conn = store.connection
    data_version = conn.execute("PRAGMA data_version").fetchone()[0]
    lexical = _lexical_row(store, lexical_generation_id, decisions, staging_retained=staging_retained)
    chunks = conn.execute("SELECT id,content,content_sha256 FROM product_lexical_chunks "
                          "WHERE generation_id=? ORDER BY ordinal LIMIT ?", (lexical_generation_id, max_chunks + 1)).fetchall()
    if len(chunks) > max_chunks:
        raise ValueError("lexical generation exceeds the dense staging chunk limit")
    if any(hashlib.sha256(row["content"].encode("utf-8")).hexdigest() != row["content_sha256"] for row in chunks):
        raise ValueError("lexical chunk digest mismatch")
    eligible = [row for row in chunks if row["content"].strip()]
    if not eligible:
        raise ValueError("generation contains no embeddable chunks")
    ids = [row["id"] for row in eligible]
    expected = _ids_digest(ids)
    generation_id = stable_id("product-dense-generation", {"lexical_generation_id": lexical_generation_id,
        "model_revision": embedder.model_revision, "dimensions": 384, "expected_ids_sha256": expected})
    if conn.execute("SELECT 1 FROM product_dense_generations WHERE id=?", (generation_id,)).fetchone():
        try:
            conn.execute("BEGIN IMMEDIATE")
            _verify_dense_locked(store, generation_id, decisions, staging_retained=staging_retained)
            if conn.execute("PRAGMA data_version").fetchone()[0] != data_version:
                raise PermissionError("store changed during dense index reuse")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        if on_reuse:
            on_reuse()
        return generation_id
    serialized: list[tuple[str, bytes, str]] = []
    for offset in range(0, len(eligible), batch_size):
        _authorize_generation(store, lexical, decisions, staging_retained=staging_retained)
        if conn.execute("PRAGMA data_version").fetchone()[0] != data_version:
            raise PermissionError("store changed during dense encoding")
        batch = eligible[offset:offset + batch_size]
        texts = [row["content"] for row in batch]
        # LocalE5Embedder tokenizes and encodes bounded overlapping windows,
        # so long chunks keep their tail instead of being truncated or rejected.
        vectors = embedder.encode_passages_device(texts)
        if (not torch.is_tensor(vectors) or vectors.device != target or vectors.shape != (len(batch), 384)
                or not bool(torch.isfinite(vectors).all().item())
                or not bool(torch.allclose(torch.linalg.vector_norm(vectors.float(), dim=1),
                                           torch.ones(len(batch), device=target), atol=1e-4, rtol=1e-4))):
            raise RuntimeError("E5 passage vectors must be finite normalized tensors on ROCm cuda:0")
        array = vectors.detach().float().cpu().numpy().astype("<f4", copy=False)
        for row, vector in zip(batch, array, strict=True):
            raw = vector.tobytes()
            serialized.append((row["id"], raw, hashlib.sha256(raw).hexdigest()))
    try:
        conn.execute("BEGIN IMMEDIATE")
        fresh = _verify_generation_locked(store, lexical_generation_id, decisions, staging_retained=staging_retained)
        if (fresh["state"] not in {"verified", "active", "retired"}
                or conn.execute("PRAGMA data_version").fetchone()[0] != data_version):
            raise PermissionError("lexical source changed during dense staging")
        existing = conn.execute("SELECT id FROM product_dense_generations WHERE id=?", (generation_id,)).fetchone()
        if existing:
            _verify_dense_locked(store, generation_id, decisions, staging_retained=staging_retained)
            conn.commit()
            return generation_id
        conn.execute("INSERT INTO product_dense_generations VALUES(?,?,?,?,?,?,?)", (
            generation_id, lexical_generation_id, embedder.model_revision, 384, expected, len(ids), "building"))
        conn.executemany("INSERT INTO product_dense_vectors VALUES(?,?,?,?)", [
            (generation_id, chunk_id, raw, digest) for chunk_id, raw, digest in serialized
        ])
        _authorize_generation(store, fresh, decisions, staging_retained=staging_retained)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return generation_id


def _verify_dense_locked(store: GovernanceStore, generation_id: str, decisions: list[AccessDecision], *,
                         staging_retained: bool = False) -> tuple[Any, Any]:
    conn = store.connection
    dense = conn.execute("SELECT * FROM product_dense_generations WHERE id=?", (generation_id,)).fetchone()
    if dense is None:
        raise ValueError("unknown dense generation")
    lexical = _verify_generation_locked(store, dense["lexical_generation_id"], decisions,
                                        staging_retained=staging_retained)
    chunks = conn.execute("SELECT id,content FROM product_lexical_chunks WHERE generation_id=? ORDER BY ordinal",
                          (lexical["id"],)).fetchall()
    eligible_ids = [row["id"] for row in chunks if row["content"].strip()]
    vectors = conn.execute("SELECT chunk_id,vector,vector_sha256 FROM product_dense_vectors WHERE generation_id=?",
                           (generation_id,)).fetchall()
    by_id = {row["chunk_id"]: row for row in vectors}
    if (dense["dimensions"] != 384 or not eligible_ids or len(eligible_ids) != dense["expected_count"]
            or _ids_digest(eligible_ids) != dense["expected_ids_sha256"] or set(by_id) != set(eligible_ids)):
        raise ValueError("dense vector inventory does not match its lexical generation")
    for chunk_id in eligible_ids:
        vector, digest = by_id[chunk_id]["vector"], by_id[chunk_id]["vector_sha256"]
        if len(vector) != 384 * 4 or hashlib.sha256(vector).hexdigest() != digest:
            raise ValueError("dense vector digest or dimensions are invalid")
        values = np.frombuffer(vector, dtype="<f4")
        if not np.isfinite(values).all() or not np.isclose(np.linalg.norm(values), 1.0, atol=1e-4, rtol=1e-4):
            raise ValueError("stored dense vector is non-finite or not normalized")
    _authorize_generation(store, lexical, decisions, staging_retained=staging_retained)
    return dense, lexical


def verify_dense_generation(store: GovernanceStore, generation_id: str, *, decisions: list[AccessDecision],
                            staging_retained: bool = False) -> None:
    conn = store.connection
    try:
        conn.execute("BEGIN IMMEDIATE")
        dense, _ = _verify_dense_locked(store, generation_id, decisions, staging_retained=staging_retained)
        if dense["state"] != "building":
            raise ValueError("only a building dense generation can be verified")
        conn.execute("UPDATE product_dense_generations SET state='verified' WHERE id=?", (generation_id,))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def activate_dense_generation(store: GovernanceStore, generation_id: str, *, decisions: list[AccessDecision]) -> None:
    """Activate only when the corresponding lexical generation is currently active."""
    conn = store.connection
    try:
        conn.execute("BEGIN IMMEDIATE")
        dense, lexical = _verify_dense_locked(store, generation_id, decisions)
        active_lexical = conn.execute("SELECT generation_id FROM product_lexical_active WHERE record_id=?",
                                      (lexical["record_id"],)).fetchone()
        if (dense["state"] not in {"verified", "retired"} or lexical["state"] != "active"
                or active_lexical is None or active_lexical[0] != lexical["id"]):
            raise PermissionError("dense activation requires its verified active lexical generation")
        old = conn.execute("SELECT generation_id FROM product_dense_active WHERE record_id=?",
                           (lexical["record_id"],)).fetchone()
        if old:
            conn.execute("UPDATE product_dense_generations SET state='retired' WHERE id=? AND state='active'", (old[0],))
        conn.execute("UPDATE product_dense_generations SET state='active' WHERE id=?", (generation_id,))
        conn.execute("INSERT INTO product_dense_active VALUES(?,?) ON CONFLICT(record_id) "
                     "DO UPDATE SET generation_id=excluded.generation_id", (lexical["record_id"], generation_id))
        _authorize_generation(store, lexical, decisions)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _activate_hybrid_locked(store: GovernanceStore, dense: Any, lexical: Any) -> None:
    conn = store.connection
    if dense["state"] not in {"verified", "retired", "active"} or lexical["state"] not in {
        "verified", "retired", "active"
    }:
        raise ValueError("hybrid activation requires verified generations")
    for table, generation_table, target in (
        ("product_lexical_active", "product_lexical_generations", lexical),
        ("product_dense_active", "product_dense_generations", dense),
    ):
        previous = conn.execute(f"SELECT generation_id FROM {table} WHERE record_id=?",
                                (lexical["record_id"],)).fetchone()
        if previous is not None and previous[0] != target["id"]:
            updated = conn.execute(f"UPDATE {generation_table} SET state='retired' WHERE id=? AND state='active'",
                                   (previous[0],)).rowcount
            if updated != 1:
                raise PermissionError("previous active generation is inconsistent")
        if target["state"] == "active" and (previous is None or previous[0] != target["id"]):
            raise PermissionError("generation state and active pointer disagree")
        if target["state"] != "active":
            conn.execute(f"UPDATE {generation_table} SET state='active' WHERE id=?", (target["id"],))
        conn.execute(f"INSERT INTO {table}(record_id,generation_id) VALUES(?,?) ON CONFLICT(record_id) "
                     "DO UPDATE SET generation_id=excluded.generation_id", (lexical["record_id"], target["id"]))


def activate_hybrid_generation(store: GovernanceStore, generation_id: str, *, decisions: list[AccessDecision]) -> None:
    """Verify and switch a matching lexical/dense pair in one SQLite transaction."""
    conn = store.connection
    try:
        conn.execute("BEGIN IMMEDIATE")
        dense, lexical = _verify_dense_locked(store, generation_id, decisions)
        _activate_hybrid_locked(store, dense, lexical)
        _authorize_generation(store, lexical, decisions)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _ensure_publication_job_binding_schema(conn: sqlite3.Connection) -> None:
    """Create binding metadata in the publication transaction, not on catalog read."""
    conn.execute("""CREATE TABLE IF NOT EXISTS product_index_publication_jobs (
        publication_id TEXT PRIMARY KEY REFERENCES product_index_publications(id),
        run_id TEXT NOT NULL, intent_sha256 TEXT NOT NULL UNIQUE, snapshot_sha256 TEXT NOT NULL)""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS product_index_publication_jobs_no_update
        BEFORE UPDATE ON product_index_publication_jobs
        BEGIN SELECT RAISE(ABORT,'index publication job binding is immutable'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS product_index_publication_jobs_no_delete
        BEFORE DELETE ON product_index_publication_jobs
        BEGIN SELECT RAISE(ABORT,'index publication job binding is immutable'); END""")


def activate_scoped_hybrid_generations(
    store: GovernanceStore, snapshot: dict[str, Any], generation_ids: dict[str, str], *,
    decisions: list[AccessDecision], precommit_check: Callable[[], None],
    publication_binding: dict[str, str] | None = None, retained: frozenset[str] = frozenset(),
) -> str:
    """Atomically switch every pair in a frozen audit scope after live revalidation.

    The trusted callback revalidates external registry/model/policy dependencies;
    those files and the SQLite commit are not a cross-resource transaction.
    """
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != "newera-scoped-audit-snapshot-v1"
            or not isinstance(generation_ids, dict) or not callable(precommit_check)):
        raise ValueError("snapshot, generation mapping and freshness callback are required")
    if publication_binding is not None and (not isinstance(publication_binding, dict)
            or set(publication_binding) != {"run_id", "intent_sha256", "snapshot_sha256"}
            or not isinstance(publication_binding["run_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", publication_binding["run_id"])
            or any(not isinstance(publication_binding[key], str) or not re.fullmatch(r"[0-9a-f]{64}", publication_binding[key])
                   for key in ("intent_sha256", "snapshot_sha256"))):
        raise ValueError("invalid publication job binding")
    core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
    if stable_id("snapshot", core) != snapshot.get("snapshot_id"):
        raise PermissionError("snapshot identity does not match its contents")
    scope = snapshot.get("scope", {})
    ids = scope.get("record_ids") if isinstance(scope, dict) else None
    if (not isinstance(ids, list) or not 1 <= len(ids) <= _PERSISTENT_BUILD_MAX_RECORDS
            or len(set(ids)) != len(ids)
            or any(not isinstance(item, str) or not item for item in ids)
            or scope.get("purpose") != "audit_content_review" or scope.get("split") != "train"
            or set(generation_ids) != set(ids) or not retained.issubset(ids)
            or any(not isinstance(value, str) or not value
                                                       for value in generation_ids.values())):
        raise PermissionError("generation mapping must exactly match an audit/train snapshot")
    expected: dict[str, dict[str, str | None]] = {}
    for key in ("lexical_generations", "dense_generations"):
        entries = snapshot.get(key)
        if (not isinstance(entries, list) or any(not isinstance(item, dict)
                or not isinstance(item.get("record_id"), str)
                or (item.get("generation_id") is not None and not isinstance(item.get("generation_id"), str))
                for item in entries)):
            raise PermissionError("snapshot index pointers are invalid")
        expected[key] = {item["record_id"]: item.get("generation_id") for item in entries}
        if len(expected[key]) != len(entries) or set(expected[key]) != set(ids):
            raise PermissionError("snapshot index pointers do not match its scope")
    conn = store.connection
    publication_id = stable_id("index-publication", {"snapshot_id": snapshot["snapshot_id"],
                                                      "target_generations": generation_ids})
    try:
        conn.execute("BEGIN IMMEDIATE")
        if store.generation() != snapshot.get("governance_database", {}).get("generation"):
            raise PermissionError("snapshot source generation is stale")
        pairs = []
        model_revision = None
        for record_id in ids:
            for key, table in (("lexical_generations", "product_lexical_active"),
                               ("dense_generations", "product_dense_active")):
                pointer = conn.execute(f"SELECT generation_id FROM {table} WHERE record_id=?", (record_id,)).fetchone()
                if (pointer[0] if pointer else None) != expected[key][record_id]:
                    raise PermissionError("snapshot active index pointer is stale")
            dense, lexical = _verify_dense_locked(store, generation_ids[record_id], decisions,
                                                  staging_retained=record_id in retained)
            if lexical["record_id"] != record_id or lexical["dataset_id"] not in scope.get("dataset_ids", []):
                raise PermissionError("generation does not belong to the snapshot record")
            catalog_generation = snapshot["governance_database"]["generation"]
            if record_id in retained and lexical["source_generation"] != catalog_generation:
                conn.execute("INSERT OR IGNORE INTO product_lexical_scope_bindings VALUES(?,?)",
                             (lexical["id"], catalog_generation))
            if model_revision is not None and dense["model_revision"] != model_revision:
                raise ValueError("a scoped generation set must use one model revision")
            model_revision = dense["model_revision"]
            pairs.append((dense, lexical))
        conn.execute("INSERT INTO product_index_publications VALUES(?,?,?,?,?)", (
            publication_id, snapshot["snapshot_id"], canonical_json(generation_ids).decode(), "prepared",
            datetime.now(UTC).isoformat(timespec="seconds")))
        if publication_binding is not None:
            _ensure_publication_job_binding_schema(conn)
            conn.execute("INSERT INTO product_index_publication_jobs VALUES(?,?,?,?)", (
                publication_id, publication_binding["run_id"], publication_binding["intent_sha256"],
                publication_binding["snapshot_sha256"]))
        for dense, lexical in pairs:
            _activate_hybrid_locked(store, dense, lexical)
        for _, lexical in pairs:
            _authorize_generation(store, lexical, decisions)
        precommit_check()
        conn.execute("UPDATE product_index_publications SET state='committed' WHERE id=?", (publication_id,))
        conn.commit()
        return publication_id
    except BaseException:
        conn.rollback()
        raise


def search_active_dense_generation(
    store: GovernanceStore, record_id: str, query: str, *, decisions: list[AccessDecision],
    embedder: LocalE5Embedder, limit: int = 10,
) -> list[dict[str, Any]]:
    """Score a live authorized single-record generation exclusively on ROCm cuda:0."""
    if (not isinstance(query, str) or not query.strip() or len(query) > 32768
            or not isinstance(embedder, LocalE5Embedder) or isinstance(limit, bool)
            or not isinstance(limit, int) or not 1 <= limit <= 100):
        raise ValueError("a bounded query, E5 encoder and valid limit are required")
    target = require_model_on_rocm_cuda0(torch, embedder._model, name="dense query encoder")
    if str(embedder.device) != str(target):
        raise RuntimeError("dense query encoder must use ROCm cuda:0")
    conn = store.connection
    data_version = conn.execute("PRAGMA data_version").fetchone()[0]
    dense = conn.execute("SELECT d.* FROM product_dense_active a JOIN product_dense_generations d "
                         "ON d.id=a.generation_id WHERE a.record_id=? AND d.state='active'", (record_id,)).fetchone()
    if dense is None:
        return []
    lexical = _lexical_row(store, dense["lexical_generation_id"], decisions)
    pointer = conn.execute("SELECT generation_id FROM product_lexical_active WHERE record_id=?", (record_id,)).fetchone()
    if (lexical["record_id"] != record_id or lexical["state"] != "active" or pointer is None
            or pointer[0] != lexical["id"] or dense["model_revision"] != embedder.model_revision
            or dense["dimensions"] != 384):
        raise PermissionError("active dense and lexical generations or encoder revision disagree")
    rows = conn.execute("SELECT c.id,c.start_char,c.end_char,c.content,c.content_sha256,v.vector,v.vector_sha256 "
                        "FROM product_lexical_chunks c JOIN product_dense_vectors v ON v.chunk_id=c.id "
                        "WHERE c.generation_id=? AND v.generation_id=? ORDER BY c.ordinal",
                        (lexical["id"], dense["id"])).fetchall()
    if (len(rows) != dense["expected_count"] or _ids_digest([row["id"] for row in rows]) != dense["expected_ids_sha256"]
            or any(len(row["vector"]) != 1536 or hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]
                   or hashlib.sha256(row["content"].encode()).hexdigest() != row["content_sha256"] for row in rows)):
        raise ValueError("active dense vector inventory or content is inconsistent")
    vector = embedder.encode_queries_device([query])
    if (not torch.is_tensor(vector) or vector.device != target or vector.shape != (1, 384)
            or not bool(torch.isfinite(vector).all().item()) or bool((torch.linalg.vector_norm(vector.float()) == 0).item())):
        raise RuntimeError("query encoder did not return a finite ROCm cuda:0 vector")
    matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
    if not np.isfinite(matrix).all():
        raise ValueError("active dense matrix contains non-finite values")
    device_matrix = torch.as_tensor(matrix, device=target, dtype=torch.float32)
    scores = device_matrix @ torch.nn.functional.normalize(vector.float(), dim=1)[0]
    positions = torch.argsort(scores, descending=True, stable=True)[:limit]
    selected = [(int(index), float(scores[index].item())) for index in positions.tolist()]
    _authorize_generation(store, lexical, decisions)
    latest_dense = conn.execute("SELECT generation_id FROM product_dense_active WHERE record_id=?", (record_id,)).fetchone()
    latest_lexical = conn.execute("SELECT generation_id FROM product_lexical_active WHERE record_id=?", (record_id,)).fetchone()
    if (latest_dense is None or latest_dense[0] != dense["id"] or latest_lexical is None
            or latest_lexical[0] != lexical["id"] or conn.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("dense index changed during retrieval")
    return [{"id": rows[i]["id"], "record_stable_id": record_id, "dataset_id": lexical["dataset_id"],
             "split": "train", "start_char": rows[i]["start_char"], "end_char": rows[i]["end_char"],
             "content": rows[i]["content"], "content_sha256": rows[i]["content_sha256"],
             "dense_score": score, "dense_generation_id": dense["id"], "index_generation_id": lexical["id"]}
            for i, score in selected]


def search_active_hybrid_generation(
    store: GovernanceStore, record_id: str, query: str, *, decisions: list[AccessDecision],
    embedder: LocalE5Embedder, limit: int = 10, candidate_limit: int = 50,
) -> list[dict[str, Any]]:
    """Fuse lexical and GPU dense chunks from one unchanged, authorized generation pair."""
    if (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100
            or isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int)
            or not 1 <= candidate_limit <= 100):
        raise ValueError("hybrid limits must be between 1 and 100")
    conn = store.connection
    version = conn.execute("PRAGMA data_version").fetchone()[0]
    pair = conn.execute(
        "SELECT l.generation_id AS lexical,d.generation_id AS dense FROM product_lexical_active l "
        "JOIN product_dense_active d ON d.record_id=l.record_id "
        "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
        "WHERE l.record_id=? AND g.state='active'", (record_id,),
    ).fetchone()
    if pair is None:
        raise PermissionError("no active matching lexical and dense generation pair")
    lexical = search_active_code_generation(store, record_id, query, decisions=decisions, limit=candidate_limit)
    dense = search_active_dense_generation(store, record_id, query, decisions=decisions, embedder=embedder,
                                           limit=candidate_limit)
    result: dict[str, dict[str, Any]] = {}
    for branch, hits in (("lexical", lexical), ("dense", dense)):
        for rank, hit in enumerate(hits, 1):
            if (hit.get("index_generation_id") != pair["lexical"]
                    or (branch == "dense" and hit.get("dense_generation_id") != pair["dense"])):
                raise PermissionError("hybrid branch returned another index generation")
            current = result.setdefault(hit["id"], {**hit, "branch_ranks": {}})
            if any(current.get(key) != hit.get(key) for key in
                   ("record_stable_id", "dataset_id", "split", "content_sha256", "content", "start_char", "end_char")):
                raise PermissionError("hybrid branches disagree on source evidence")
            current["branch_ranks"][branch] = rank
    metadata = conn.execute("SELECT metadata_json,content_sha256 FROM records WHERE id=? AND revoked=0", (record_id,)).fetchone()
    if metadata is None:
        raise PermissionError("hybrid source is missing or revoked")
    source = json.loads(metadata["metadata_json"])
    lexical_row = _lexical_row(store, pair["lexical"], decisions)
    latest = conn.execute(
        "SELECT l.generation_id,d.generation_id FROM product_lexical_active l "
        "JOIN product_dense_active d ON d.record_id=l.record_id WHERE l.record_id=?", (record_id,),
    ).fetchone()
    if (latest is None or tuple(latest) != (pair["lexical"], pair["dense"])
            or conn.execute("PRAGMA data_version").fetchone()[0] != version):
        raise PermissionError("hybrid index pair changed during retrieval")
    for hit in result.values():
        hit["rrf_score"] = sum(1.0 / (60 + rank) for rank in hit["branch_ranks"].values())
        hit["dense_generation_id"] = pair["dense"]
        hit["citation"] = {"dataset_id": lexical_row["dataset_id"], "record_id": source.get("record_id"),
                           "record_stable_id": record_id, "source_url": source.get("source_url"),
                           "upstream_revision": source.get("upstream_revision"), "license": source.get("license"),
                           "license_url": source.get("license_url"), "split": "train",
                           "source_char_range": [hit["start_char"], hit["end_char"]],
                           "chunk_sha256": hit["content_sha256"], "record_sha256": metadata["content_sha256"]}
    return sorted(result.values(), key=lambda hit: (-hit["rrf_score"], hit["id"]))[:limit]


def _scoped_rrf_score(branch_ranks: dict[str, int], *, policy: RetrievalPolicy | None = None) -> float:
    """Combine scoped chunk evidence under an explicit versioned policy."""
    effective = policy or RetrievalPolicy.named_profile("scoped_code")
    if not isinstance(effective, RetrievalPolicy) or effective.ranking_granularity != "chunk":
        raise ValueError("scoped chunk RRF requires a chunk-granularity retrieval policy")
    weights = dict(effective.branch_weights)
    if set(branch_ranks) - set(weights):
        raise ValueError("scoped retrieval policy has no explicit weight for an active branch")
    if any(isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 for rank in branch_ranks.values()):
        raise ValueError("scoped branch ranks must be positive integers")
    return math.fsum(weights[branch] / (effective.rrf_k + rank)
                     for branch, rank in sorted(branch_ranks.items()))


def _unique_alias_terms(alias: str, records: list[str], matches: Callable[[str, str], bool], *,
                        max_records: int = 16) -> list[tuple[str, str]]:
    """Find bounded distinct-record alias evidence, without choosing among conflicting terms."""
    excluded = {"find", "locate", "search", "show", "code", "source", "implementation", "function", "class", "with", "from"}
    terms = list(dict.fromkeys(term for term in re.findall(r"[a-z0-9_]+", alias.casefold())
                               if 4 <= len(term) <= 64 and term not in excluded))[:16]
    found: list[tuple[str, str]] = []
    found_records: set[str] = set()
    for term in terms:
        owners = []
        for record in records:
            if matches(term, record):
                owners.append(record)
                if len(owners) > 1:
                    break
        if len(owners) == 1 and owners[0] not in found_records:
            found.append((term, owners[0]))
            found_records.add(owners[0])
            if len(found) == max_records:
                break
    return found


def _unique_alias_term(alias: str, records: list[str], matches: Callable[[str, str], bool]) -> tuple[str, str] | None:
    """Return the first distinct-record match for existing diagnostic callers."""
    return next(iter(_unique_alias_terms(alias, records, matches, max_records=1)), None)


def _unique_alias_path_record(alias: str, paths: dict[str, str | None]) -> str | None:
    """Find a unique selected source path supported by two alias terms including its filename."""
    stop = {"find", "locate", "search", "show", "code", "codes", "source", "implementation", "function",
            "class", "with", "from", "using", "that", "for", "the", "and", "data", "model", "models",
            "file", "library", "documentation", "interface"}
    def words(text: str) -> set[str]:
        return {term[:-1] if len(term) > 4 and term.endswith("s") else term
                for term in re.findall(r"[a-z0-9]+", text.casefold()) if len(term) >= 3 and term not in stop}
    query_terms = words(alias)
    candidates = []
    for record, path in paths.items():
        if not isinstance(path, str) or len(path) > 4096:
            continue
        parts = path.rsplit("#", 1)[0].split("/")
        path_terms = words("/".join(parts[-3:]))
        filename_terms = words(parts[-1])
        if ((query_terms & {"forward", "fwd"} and path_terms & {"backward", "bwd"})
                or (query_terms & {"backward", "bwd"} and path_terms & {"forward", "fwd"})):
            continue
        if len(query_terms & path_terms) >= 2 and query_terms & filename_terms:
            candidates.append(record)
            if len(candidates) > 1:
                return None
    return candidates[0] if candidates else None


def _scoped_query_views(query: str) -> list[str]:
    """Supply a generic code-domain view for Han-script queries without changing their content."""
    return [query, "software source code implementation: " + query] if re.search(r"[\u3400-\u9fff]", query) else [query]


def _bounded_scoped_query_views(query: str, tokenizer: Callable[..., Any]) -> list[str]:
    """Keep the full primary query and admit a domain hint only as a single window."""
    views = _scoped_query_views(query)
    if len(views) == 2 and len(tokenizer("query: " + views[1], truncation=False, verbose=False)["input_ids"]) > 512:
        return views[:1]
    return views


def _select_domain_scores(original: Any, augmented: Any, record_ids: list[str]) -> tuple[Any, str]:
    """Use augmented scores only when both views choose the same leading source record."""
    if not record_ids or len(record_ids) != len(original) or len(record_ids) != len(augmented):
        raise ValueError("query score views must match the nonempty candidate records")
    first = int(original.argmax().item())
    second = int(augmented.argmax().item())
    if record_ids[first] != record_ids[second]:
        return original, "original_top_record_disagreement"
    return augmented, "domain_top_record_agreement"


def _blocked_single_vector_topk(query: Any, matrix: np.ndarray, *, limit: int, block_rows: int = 4096) -> tuple[Any, Any]:
    """ROCm block ranking using matrix-vector kernels and stable global ties."""
    target = require_rocm_cuda0(torch, "cuda:0")
    if query.device != target or query.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError("blocked comparison requires a GPU query and compatible matrix")
    if not 1 <= limit <= 100 or block_rows < 1 or not len(matrix):
        raise ValueError("blocked comparison has invalid limits")
    best_scores = best_positions = None
    for offset in range(0, len(matrix), block_rows):
        block = torch.from_numpy(matrix[offset:offset + block_rows]).to(target)
        actual = len(block)
        if offset and actual < block_rows:
            block = torch.nn.functional.pad(block, (0, 0, 0, block_rows - actual))
        scores = (block @ query)[:actual]
        positions = torch.arange(offset, offset + actual, device=target)
        if best_scores is not None:
            scores = torch.cat((best_scores, scores))
            positions = torch.cat((best_positions, positions))
        order = torch.argsort(scores, descending=True, stable=True)[:limit]
        best_scores, best_positions = scores[order], positions[order]
    return best_scores, best_positions


def _blocked_scoped_dense_ranks(matrix: np.ndarray, encoded_views: Any, vector: Any,
                                record_ids: list[str], *, limit: int,
                                domain_view: bool, alias: bool) -> tuple[list[int], dict[int, float], list[int], dict[int, float], str]:
    """Rank bounded host vectors on ROCm blocks; keep only exact global top-k per view."""
    if domain_view and alias:
        raise ValueError("domain and alias views are mutually exclusive")
    if len(matrix) != len(record_ids) or not record_ids:
        raise ValueError("dense rows and record IDs must match")
    primary = torch.nn.functional.normalize(vector.float(), dim=1)
    if domain_view:
        query_vectors = torch.cat((torch.nn.functional.normalize(encoded_views[:1].float(), dim=1), primary), dim=0)
    elif alias:
        query_vectors = torch.cat((primary, torch.nn.functional.normalize(encoded_views[1:2].float(), dim=1)), dim=0)
    else:
        query_vectors = primary
    ranked = [_blocked_single_vector_topk(view, matrix, limit=limit, block_rows=4096) for view in query_vectors]
    values = torch.stack([item[0] for item in ranked])
    indices = torch.stack([item[1] for item in ranked])
    selected, view = 0, "single_view"
    if domain_view:
        if record_ids[int(indices[0, 0].item())] == record_ids[int(indices[1, 0].item())]:
            selected, view = 1, "domain_top_record_agreement"
        else:
            view = "original_top_record_disagreement"
    elif alias:
        view = "independent_alias_fusion"
    positions = [int(item) for item in indices[selected].tolist()]
    scores = dict(zip(positions, (float(item) for item in values[selected].tolist()), strict=True))
    alias_positions = [int(item) for item in indices[1].tolist()] if alias else []
    alias_scores = (dict(zip(alias_positions, (float(item) for item in values[1].tolist()), strict=True))
                    if alias else {})
    return positions, scores, alias_positions, alias_scores, view


def _exact_record_max_cosines(matrix: np.ndarray, rows: list[tuple[str, Any]], query: Any,
                              *, device: Any) -> list[dict[str, Any]]:
    """Return the maximum same-view chunk cosine for every scoped record on ROCm."""
    if len(matrix) != len(rows) or not rows:
        raise ValueError("exact record dense scoring requires matching nonempty rows and vectors")
    target = require_rocm_cuda0(torch, device)
    if not torch.is_tensor(query) or query.device != target or query.numel() != matrix.shape[1]:
        raise RuntimeError("exact global dense query vector must remain on ROCm cuda:0")
    record_ids = sorted({record_id for record_id, _row in rows})
    record_positions = {record_id: index for index, record_id in enumerate(record_ids)}
    row_groups = torch.as_tensor([record_positions[record_id] for record_id, _row in rows],
                                 dtype=torch.long, device=target)
    positions = torch.arange(len(rows), dtype=torch.long, device=target)
    vectors = torch.as_tensor(matrix, dtype=torch.float32, device=target)
    q = torch.nn.functional.normalize(query.reshape(1, -1).float(), p=2, dim=1)[0]
    chunk_scores = vectors @ q
    maxima = torch.full((len(record_ids),), -torch.inf, dtype=torch.float32, device=target)
    best_positions = torch.full((len(record_ids),), len(rows), dtype=torch.long, device=target)
    try:
        maxima.scatter_reduce_(0, row_groups, chunk_scores, reduce="amax", include_self=True)
        tied_positions = torch.where(chunk_scores == maxima.index_select(0, row_groups), positions,
                                     torch.full_like(positions, len(rows)))
        best_positions.scatter_reduce_(0, row_groups, tied_positions, reduce="amin", include_self=True)
    except (AttributeError, RuntimeError) as error:
        raise RuntimeError("ROCm torch must support scatter_reduce_ for exact record aggregation") from error
    if (not bool(torch.isfinite(maxima).all().item())
            or bool((best_positions >= len(rows)).any().item())):
        raise RuntimeError("exact record dense aggregation produced a missing or non-finite score")
    host_scores = maxima.detach().cpu().tolist()
    host_positions = best_positions.detach().cpu().tolist()
    return [{"id": rows[position][1]["id"], "record_stable_id": record_id,
             "dense_score": float(score)}
            for record_id, position, score in zip(record_ids, host_positions, host_scores, strict=True)]


def _cpp_mask_comments_and_strings(content: str) -> str:
    """Mask locally visible C++ comments and strings, preserving character offsets and newlines."""
    chars = list(content)
    size = len(content)
    def mask(start: int, end: int) -> None:
        for index in range(start, end):
            if chars[index] != '\n':
                chars[index] = ' '
    i = 0
    while i < size:
        if content.startswith('//', i):
            end = content.find('\n', i + 2)
            while end >= 0 and end > i and content[end - 1] == '\\':
                end = content.find('\n', end + 1)
            end = size if end < 0 else end
            mask(i, end)
            i = end
        elif content.startswith('/*', i):
            end = content.find('*/', i + 2)
            end = size if end < 0 else end + 2
            mask(i, end)
            i = end
        elif content.startswith('R"', i):
            opening = content.find('(', i + 2, min(size, i + 19))
            delimiter = content[i + 2:opening] if opening >= 0 else None
            if delimiter is not None and not any(c.isspace() or c in '()\\' for c in delimiter):
                closing = content.find(')' + delimiter + '"', opening + 1)
                end = size if closing < 0 else closing + len(delimiter) + 2
                mask(i, end)
                i = end
            else:
                i += 1
        elif (content[i] == "'" and i > 0 and i + 1 < size
              and content[i - 1].isdigit() and content[i + 1].isdigit()):
            i += 1  # C++ digit separator, not a character literal.
        elif content[i] in {'"', "'"}:
            quote = content[i]
            end = i + 1
            while end < size:
                if content[end] == '\\':
                    end = min(size, end + 2)
                elif content[end] == quote:
                    end += 1
                    break
                else:
                    end += 1
            mask(i, end)
            i = end
        else:
            i += 1
    return ''.join(chars)


def _cpp_textual_declaration_representatives(candidates: list[dict[str, Any]], *, query: str,
                                              literal: str | None, languages: dict[str, str],
                                              record_rows: list | None = None,
                                              source_digests: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Find unique textual C++ class/struct headers; this does not establish syntax or semantics."""
    from ..search.symbol import _has_definition_intent

    if (not isinstance(literal, str) or not re.fullmatch(r'[A-Za-z_]\w*', literal, flags=re.ASCII)
            or not _has_definition_intent(query, literal)):
        return {}
    if (record_rows is None) != (source_digests is None):
        raise ValueError('record rows and source digests must be supplied together')
    if record_rows is not None:
        parsed_records = {hit['record_stable_id'] for hit in candidates if 'symbol_definition' in hit['branch_ranks']}
        pools: dict[str, list[dict[str, Any]]] = {}
        for hit in candidates:
            rid = hit['record_stable_id']
            if (languages.get(rid, '').casefold() in {'cpp', 'c++', 'cxx'} and rid not in parsed_records
                    and 'symbol_exact_local' in hit['branch_ranks']):
                pools.setdefault(rid, []).append(hit)
        return _filter_cpp_representatives_by_record(pools, record_rows, source_digests, literal=literal)
    pattern = re.compile(r'(?m)^[ \t]*(?:class|struct)[ \t]+(?P<name>' + re.escape(literal) + r')\b')
    positions: dict[str, dict[int, dict[str, Any]]] = {}
    parsed_records = {hit['record_stable_id'] for hit in candidates if 'symbol_definition' in hit['branch_ranks']}
    for hit in candidates:
        rid = hit['record_stable_id']
        if (languages.get(rid, '').casefold() not in {'cpp', 'c++', 'cxx'} or rid in parsed_records
                or 'symbol_exact_local' not in hit['branch_ranks'] or not isinstance(hit.get('content'), str)
                or type(hit.get('start_char')) is not int or hit['start_char'] < 0):
            continue
        for match in pattern.finditer(_cpp_mask_comments_and_strings(hit['content'])):
            positions.setdefault(rid, {}).setdefault(hit['start_char'] + match.start('name'), hit)
    return {rid: next(iter(found.values())) for rid, found in positions.items() if len(found) == 1}


def _filter_cpp_representatives_by_record(representatives: dict[str, dict[str, Any] | list[dict[str, Any]]], rows: list,
                                          source_digests: dict[str, str], *, literal: str | None) -> dict[str, dict[str, Any]]:
    """Require complete digest-matched stored-record context for a textual C++ header."""
    if not representatives or not isinstance(literal, str) or not re.fullmatch(r'[A-Za-z_]\w*', literal, re.ASCII):
        return {}
    grouped: dict[str, list] = {rid: [] for rid in representatives}
    for rid, row in rows:
        if rid in grouped:
            grouped[rid].append(row)
    pattern = re.compile(r'(?m)^[ \t]*(?:class|struct)[ \t]+(?P<name>' + re.escape(literal) + r')\b')
    accepted = {}
    maximum = 8 * 1024 * 1024
    for rid, candidate_pool in representatives.items():
        stream = io.StringIO()
        covered = 0
        valid = bool(grouped[rid])
        for row in grouped[rid]:
            start, end, text = row['start_char'], row['end_char'], row['content']
            if (type(start) is not int or type(end) is not int or not isinstance(text, str)
                    or start < 0 or start > covered or end < start or end > maximum or end - start != len(text)):
                valid = False
                break
            overlap = min(end, covered) - start
            stream.seek(start)
            if stream.read(overlap) != text[:overlap]:
                valid = False
                break
            if end > covered:
                stream.seek(covered)
                stream.write(text[overlap:])
                covered = end
        if not valid:
            continue
        content = stream.getvalue()
        encoded = content.encode('utf-8')
        if len(encoded) > maximum or hashlib.sha256(encoded).hexdigest() != source_digests.get(rid):
            continue
        masked = _cpp_mask_comments_and_strings(content)
        matches = [match for match in pattern.finditer(masked)
                   if not re.match(r'\s*;', masked[match.end('name'):match.end('name') + 4096])]
        if len(matches) != 1:
            continue
        for candidate in candidate_pool if isinstance(candidate_pool, list) else [candidate_pool]:
            start, end = candidate.get('start_char'), candidate.get('end_char')
            if (type(start) is int and type(end) is int and 0 <= start <= end <= len(content)
                    and candidate.get('content') == content[start:end]
                    and start <= matches[0].start('name') and matches[0].end('name') <= end):
                accepted[rid] = candidate
                break
    return accepted


def _select_scoped_candidates(candidates: list[dict[str, Any]], *, limit: int,
                              has_symbol_hits: bool, has_definition_hits: bool,
                              reserve_lexical: bool = True, max_chunks_per_record: int | None = None,
                              prefer_definition_headers: bool = False, prefer_lexical_dense_consensus: bool = False,
                              cpp_declaration_representatives: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Retain a bounded lexical-only candidate when it expands the returned records."""
    ordered = sorted(candidates, key=lambda item: (
        (0 if "symbol_definition" in item["branch_ranks"] else
         1 if "symbol_exact_local" in item["branch_ranks"] else 2) if has_definition_hits else
        int(has_symbol_hits and "symbol_exact_local" not in item["branch_ranks"]),
        -item["rrf_score"], item["id"],
    ))
    if not isinstance(prefer_definition_headers, bool) or (prefer_definition_headers and max_chunks_per_record != 1):
        raise ValueError("prefer_definition_headers requires max_chunks_per_record=1")
    if not isinstance(prefer_lexical_dense_consensus, bool) or (prefer_lexical_dense_consensus and max_chunks_per_record != 1):
        raise ValueError("prefer_lexical_dense_consensus requires max_chunks_per_record=1")
    if prefer_definition_headers and cpp_declaration_representatives:
        replaced_cpp = []
        seen_cpp: set[str] = set()
        for hit in ordered:
            record_id = hit['record_stable_id']
            if record_id not in seen_cpp:
                chosen = cpp_declaration_representatives.get(record_id, hit)
                replaced_cpp.append({**chosen, 'selection_reason': 'textual_cpp_declaration_header_unverified'}
                                    if chosen['id'] != hit['id'] else hit)
                seen_cpp.add(record_id)
        ordered = replaced_cpp
    if (prefer_definition_headers or prefer_lexical_dense_consensus) and not has_symbol_hits and not has_definition_hits:
        preferred: dict[str, tuple[int, int, dict[str, Any]]] = {}
        consensus: dict[str, dict[str, Any]] = {}
        for hit in ordered:
            branch = hit["branch_ranks"]
            dense_rank = branch.get("dense_global")
            if (prefer_lexical_dense_consensus and type(branch.get("lexical_local")) is int
                    and branch["lexical_local"] == 1 and type(dense_rank) is int and 1 <= dense_rank <= 3):
                consensus.setdefault(hit["record_stable_id"], hit)
            ranks = [(rank, priority) for priority, key in enumerate(("lexical_local", "han_path_lexical"))
                     if type(rank := hit["branch_ranks"].get(key)) is int and 1 <= rank <= 2]
            content = hit.get("content")
            if (prefer_definition_headers and ranks and isinstance(content, str)
                    and re.match(r"\A[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+[A-Za-z_]\w*", content)):
                record_id = hit["record_stable_id"]
                rank, priority = min(ranks)
                if record_id not in preferred or (rank, priority) < preferred[record_id][:2]:
                    preferred[record_id] = (rank, priority, hit)
        replaced = []
        seen_records: set[str] = set()
        for hit in ordered:
            record_id = hit["record_stable_id"]
            if record_id not in seen_records:
                chosen = preferred[record_id][2] if record_id in preferred else consensus.get(record_id, hit)
                reason = ("textual_definition_header_unverified" if record_id in preferred
                          else "lexical_dense_consensus_unverified")
                replaced.append({**chosen, "selection_reason": reason} if chosen["id"] != hit["id"] else hit)
                seen_records.add(record_id)
        ordered = replaced
    if max_chunks_per_record is not None:
        if isinstance(max_chunks_per_record, bool) or not isinstance(max_chunks_per_record, int) or not 1 <= max_chunks_per_record <= 10:
            raise ValueError("max_chunks_per_record must be in [1,10]")
        counts: dict[str, int] = {}
        diverse = []
        for hit in ordered:
            record_id = hit["record_stable_id"]
            if counts.get(record_id, 0) < max_chunks_per_record:
                diverse.append(hit)
                counts[record_id] = counts.get(record_id, 0) + 1
        ordered = diverse
    selected = ordered[:limit]
    if not reserve_lexical or has_symbol_hits or limit < 5 or len(selected) < limit:
        return selected
    selected_ids = {item["id"] for item in selected}
    if any("lexical_local" in hit["branch_ranks"] and "dense_global" not in hit["branch_ranks"]
           for hit in selected):
        return selected
    record_counts: dict[str, int] = {}
    for item in selected:
        record_id = item["record_stable_id"]
        record_counts[record_id] = record_counts.get(record_id, 0) + 1
    victim = next((index for index in range(len(selected) - 1, -1, -1)
                   if record_counts[selected[index]["record_stable_id"]] > 1), None)
    if victim is None:
        return selected
    represented = set(record_counts)
    eligible = [hit for hit in ordered if hit["id"] not in selected_ids
                and hit["record_stable_id"] not in represented and "lexical_local" in hit["branch_ranks"]
                and "dense_global" not in hit["branch_ranks"]]
    if eligible:
        selected.pop(victim)
        selected.append({**eligible[0], "selection_reason": "lexical_only_record_reservation"})
    return selected


def _dense_preselection_trace(candidates: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    """Expose bounded candidate identities, dense scores, and ranks for internal evaluation."""
    dense = [hit for hit in candidates if 'dense_global' in hit['branch_ranks']]
    dense.sort(key=lambda hit: hit['branch_ranks']['dense_global'])
    if any(type(hit['branch_ranks']['dense_global']) is not int or hit['branch_ranks']['dense_global'] != rank
           for rank, hit in enumerate(dense, 1)):
        raise ValueError('dense candidate ranks are not contiguous')
    return [{'id': hit['id'], 'record_stable_id': hit['record_stable_id'],
             'dense_rank': hit['branch_ranks']['dense_global'],
             'dense_score': None if hit.get('dense_score') is None else float(hit['dense_score'])}
            for hit in dense[:limit]]


def search_scoped_hybrid_generations(
    store: GovernanceStore, snapshot: dict[str, Any], query: str, *, decisions: list[AccessDecision],
    embedder: LocalE5Embedder, limit: int = 10, lexical_per_record: int = 8, dense_candidates: int = 50,
    source_path: str | None = None, source_family: str | None = None,
    reserve_lexical: bool = True, domain_query_view: bool = False,
    exclude_record_ids: list[str] | None = None, exclude_source_ids: list[str] | None = None,
    max_chunks_per_record: int | None = None, include_record_ids: list[str] | None = None,
    prefer_definition_headers: bool = False, prefer_lexical_dense_consensus: bool = False,
    retrieval_alias: str | None = None,
    unique_alias_lexical: bool = False, han_path_hint: bool = False, _alias_first_only: bool = False,
    tantivy_recall: bool = False,
    _tantivy_receipt: dict[str, Any] | None = None,
    _dense_candidate_trace: list[dict[str, Any]] | None = None,
    _candidate_trace_summary: dict[str, Any] | None = None,
    _generation_fts_candidate_trace: list[dict[str, Any]] | None = None,
    _global_dense_record_trace: list[dict[str, Any]] | None = None,
    retrieval_policy: RetrievalPolicy | None = None,
) -> list[dict[str, Any]]:
    """Retrieve across a bounded, authorized snapshot with one ROCm dense batch.

    Lexical ranks are local to each isolated record index; they are not compared
    as global BM25 scores. The caller must independently revalidate snapshot file
    dependencies immediately before and after this operation and publication.
    """
    from ..catalog.scoped_snapshot import SCOPED_QUERY_MAX_RECORDS
    from ..search.symbol import (definition_candidates, extract_symbol, source_exclusion_applies, source_path_matches,
                                 unique_acronym_path_records, validate_excluded_record_ids, validate_excluded_source_ids,
                                 validate_included_record_ids, validate_source_family, validate_source_path)

    if source_path is not None:
        validate_source_path(source_path)
    if source_family is not None:
        validate_source_family(source_family)
    exclusions = set(validate_excluded_record_ids(exclude_record_ids if exclude_record_ids is not None else []))
    source_exclusions = set(validate_excluded_source_ids(exclude_source_ids if exclude_source_ids is not None else []))
    inclusions = set(validate_included_record_ids(include_record_ids)) if include_record_ids is not None else None
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != "newera-scoped-audit-snapshot-v1"
            or not isinstance(query, str) or not query.strip() or len(query) > 32768
            or not isinstance(embedder, LocalE5Embedder) or not isinstance(reserve_lexical, bool)
            or not isinstance(domain_query_view, bool) or type(tantivy_recall) is not bool
            or (retrieval_alias is not None and (not isinstance(retrieval_alias, str) or not retrieval_alias.strip()
                or len(retrieval_alias) > 512 or retrieval_alias == query or domain_query_view))
            or not isinstance(unique_alias_lexical, bool) or (unique_alias_lexical and retrieval_alias is None)
            or not isinstance(han_path_hint, bool) or (han_path_hint and len(query) > 512)
            or not isinstance(_alias_first_only, bool) or (_alias_first_only and not unique_alias_lexical)
            or (_dense_candidate_trace is not None and (type(_dense_candidate_trace) is not list or _dense_candidate_trace))
            or (_candidate_trace_summary is not None
                and (type(_candidate_trace_summary) is not dict or _candidate_trace_summary))
            or (_generation_fts_candidate_trace is not None
                and (type(_generation_fts_candidate_trace) is not list or _generation_fts_candidate_trace))
            or (_global_dense_record_trace is not None
                and (type(_global_dense_record_trace) is not list or _global_dense_record_trace
                     or domain_query_view or retrieval_alias is not None))
            or not isinstance(prefer_definition_headers, bool)
            or (prefer_definition_headers and max_chunks_per_record != 1)
            or not isinstance(prefer_lexical_dense_consensus, bool)
            or (prefer_lexical_dense_consensus and max_chunks_per_record != 1)
            or (max_chunks_per_record is not None and (isinstance(max_chunks_per_record, bool)
                or not isinstance(max_chunks_per_record, int) or not 1 <= max_chunks_per_record <= 10))
            or any(isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100
                   for value in (limit, lexical_per_record, dense_candidates))):
        raise ValueError("invalid scoped hybrid snapshot, query, encoder or limits")
    if retrieval_policy is None:
        retrieval_policy = RetrievalPolicy.named_profile(
            "scoped_code", candidate_budget=dense_candidates, result_limit=limit,
            lexical_per_record_budget=lexical_per_record,
        )
    elif not isinstance(retrieval_policy, RetrievalPolicy) or retrieval_policy.ranking_granularity != "chunk":
        raise ValueError("scoped hybrid search requires a chunk-granularity RetrievalPolicy")
    else:
        dense_candidates = retrieval_policy.candidate_budget
        limit = retrieval_policy.result_limit
        lexical_per_record = retrieval_policy.lexical_per_record_budget
    core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
    if stable_id("snapshot", core) != snapshot.get("snapshot_id"):
        raise PermissionError("snapshot identity does not match its contents")
    scope = snapshot.get("scope")
    if not isinstance(scope, dict):
        raise PermissionError("snapshot scope is invalid")
    ids, datasets = scope.get("record_ids"), scope.get("dataset_ids")
    if (scope.get("purpose") != "audit_content_review" or scope.get("split") != "train"
            or not isinstance(ids, list) or not 1 <= len(ids) <= SCOPED_QUERY_MAX_RECORDS
            or any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids)
            or not isinstance(datasets, list) or any(not isinstance(item, str) or not item for item in datasets)):
        raise PermissionError(f"scoped hybrid retrieval requires 1-{SCOPED_QUERY_MAX_RECORDS} audit/train records")
    if not exclusions.issubset(ids):
        raise ValueError("excluded records must belong to the snapshot scope")
    if inclusions is not None and (not inclusions.issubset(ids) or inclusions.intersection(exclusions)):
        raise ValueError("included records must belong to the snapshot scope and not be excluded")
    def mapping(key: str) -> dict[str, str]:
        items = snapshot.get(key)
        if (not isinstance(items, list) or any(not isinstance(item, dict)
                                               or not isinstance(item.get("record_id"), str)
                                               or not isinstance(item.get("generation_id"), str) for item in items)):
            raise PermissionError("snapshot has no complete active index pair")
        result = {item["record_id"]: item["generation_id"] for item in items}
        if len(result) != len(items) or set(result) != set(ids):
            raise PermissionError("snapshot index pairs do not match its record scope")
        return result

    lexical_ids, dense_ids = mapping("lexical_generations"), mapping("dense_generations")
    conn = store.connection
    data_version = conn.execute("PRAGMA data_version").fetchone()[0]
    generation = store.generation()
    if snapshot.get("governance_database", {}).get("generation") != generation:
        raise PermissionError("snapshot governance generation is stale")
    authorized = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    if any(item not in authorized or authorized[item][0] not in datasets or authorized[item][1] != "train" for item in ids):
        raise PermissionError("snapshot includes unauthorized or non-train records")
    authorization_context = _ScopedAuthorizationContext.from_validated_scope(
        store, decisions, authorized, generation=generation, data_version=data_version,
    )

    validated_lexical_generations: dict[str, Any] = {}

    def search_authorized_generation(record_id: str, term: str, *, limit: int) -> list[dict[str, Any]]:
        row = validated_lexical_generations.get(record_id)
        if row is None:
            raise PermissionError("record has no query-validated active lexical generation")
        return _search_scoped_active_generation(store, row, term, decisions=decisions,
                                                authorization_context=authorization_context, limit=limit)

    target = require_model_on_rocm_cuda0(torch, embedder._model, name="scoped hybrid encoder")
    if str(embedder.device) != str(target):
        raise RuntimeError("scoped hybrid encoder must use ROCm cuda:0")
    metadata, rows, lexical_hits, symbol_hits = {}, [], [], []
    content_bytes = 0
    path_records: set[str] = set()
    target_symbol = extract_symbol(query) if retrieval_policy.symbol_search else None
    for record_id in ids:
        lexical = _lexical_row(store, lexical_ids[record_id], decisions,
                               authorization_context=authorization_context)
        pair = conn.execute(
            "SELECT l.generation_id AS lexical,d.generation_id AS dense,g.model_revision,g.dimensions,g.expected_count,"
            "g.expected_ids_sha256 FROM product_lexical_active l JOIN product_dense_active d ON d.record_id=l.record_id "
            "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
            "WHERE l.record_id=? AND g.state='active'", (record_id,),
        ).fetchone()
        if (pair is None or lexical["record_id"] != record_id or lexical["state"] != "active"
                or pair["lexical"] != lexical_ids[record_id] or pair["dense"] != dense_ids[record_id]
                or pair["model_revision"] != embedder.model_revision or pair["dimensions"] != 384):
            raise PermissionError("active index pair differs from the authorized snapshot")
        validated_lexical_generations[record_id] = lexical
        if (not isinstance(pair["expected_count"], int) or pair["expected_count"] < 0
                or len(rows) + pair["expected_count"] > 16384):
            raise ValueError("scoped hybrid matrix exceeds 16384 vectors")
        source = conn.execute("SELECT metadata_json,content_sha256 FROM records WHERE id=? AND revoked=0", (record_id,)).fetchone()
        if source is None or source["content_sha256"] != lexical["source_sha256"]:
            raise PermissionError("index source is missing or changed")
        metadata[record_id] = (lexical, json.loads(source["metadata_json"]), source["content_sha256"])
        local_rows = conn.execute(
            "SELECT c.id,c.start_char,c.end_char,c.content,c.content_sha256,v.vector,v.vector_sha256 "
            "FROM product_lexical_chunks c JOIN product_dense_vectors v ON v.chunk_id=c.id "
            "WHERE c.generation_id=? AND v.generation_id=? ORDER BY c.ordinal LIMIT 4097", (pair["lexical"], pair["dense"]),
        ).fetchall()
        if (len(local_rows) != pair["expected_count"] or _ids_digest([row["id"] for row in local_rows]) != pair["expected_ids_sha256"]
                or any(len(row["vector"]) != 1536 or hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]
                       or hashlib.sha256(row["content"].encode()).hexdigest() != row["content_sha256"]
                       or not np.isfinite(np.frombuffer(row["vector"], dtype="<f4")).all() for row in local_rows)):
            raise ValueError("scoped dense inventory is inconsistent")
        content_bytes += sum(len(row["content"].encode("utf-8")) for row in local_rows)
        if content_bytes > 64 * 1024 * 1024:
            raise ValueError("scoped hybrid content exceeds 64 MiB")
        rows.extend((record_id, row) for row in local_rows)
        if len(rows) > 16384:
            raise ValueError("scoped hybrid matrix exceeds 16384 vectors")
        source_excluded = source_exclusion_applies(metadata[record_id][1], source_exclusions)
        if ((inclusions is not None and record_id not in inclusions) or record_id in exclusions or source_excluded
                or (source_path is not None and not source_path_matches(
                    source_path, metadata[record_id][1].get("record_id"), metadata[record_id][1].get("source_url")))
                or (source_family is not None and metadata[record_id][1].get("source_family") != source_family)):
            continue
        path_records.add(record_id)
        lexical_hits.extend((record_id, rank, hit) for rank, hit in enumerate(
            search_authorized_generation(record_id, query, limit=lexical_per_record), 1))
        if target_symbol is not None:
            exact = search_authorized_generation(record_id, target_symbol, limit=lexical_per_record)
            symbol_hits.extend((record_id, rank, hit) for rank, hit in enumerate(
                (hit for hit in exact if target_symbol in hit["content"]), 1))
    if source_exclusions and not source_exclusions.issubset({item[1]["source_id"] for item in metadata.values()}):
        raise ValueError("excluded source IDs must belong to the snapshot scope")
    alias_unique_hits = []
    alias_path_hits = []
    han_path_hits = []
    if han_path_hint and target_symbol is None:
        from ..search.symbol import unique_han_path_hint
        hint = unique_han_path_hint(query, {record_id: metadata[record_id][1].get("record_id")
                                           for record_id in path_records})
        if hint is not None:
            hint_record, hint_term, tool_sha256 = hint
            han_path_hits = [(hint_record, rank, hit, hint_term, tool_sha256) for rank, hit in enumerate(
                search_authorized_generation(hint_record, hint_term, limit=lexical_per_record), 1)]
    alias_evidence_disagreement = None
    alias_unique_record_count = 0
    if unique_alias_lexical:
        def matches(term: str, record_id: str) -> bool:
            table = _generation_fts(lexical_ids[record_id])
            return conn.execute(f"SELECT 1 FROM {table} WHERE {table} MATCH ? LIMIT 1", (f'"{term}"',)).fetchone() is not None

        selected_records = [item for item in ids if item in path_records]
        unique_terms = (_unique_alias_terms(retrieval_alias, selected_records, matches, max_records=1)
                        if _alias_first_only else _unique_alias_terms(retrieval_alias, selected_records, matches))
        alias_unique_record_count = len(unique_terms)
        path_record = _unique_alias_path_record(retrieval_alias, {
            record_id: metadata[record_id][1].get("record_id") for record_id in path_records})
        if path_record is not None:
            alias_path_hits = [(path_record, rank, hit) for rank, hit in enumerate(
                search_authorized_generation(path_record, retrieval_alias, limit=lexical_per_record), 1)]
        if unique_terms and path_record is not None and any(record_id != path_record for _, record_id in unique_terms):
            alias_evidence_disagreement = "path_content_hit" if alias_path_hits else "path_content_empty"
        for term, record_id in unique_terms:
            if alias_path_hits and record_id != path_record:
                continue
            for hit in search_authorized_generation(record_id, term, limit=lexical_per_record):
                alias_unique_hits.append((record_id, len(alias_unique_hits) + 1, hit))
    if not rows:
        raise ValueError("scope contains no dense vectors")
    views = _bounded_scoped_query_views(query, embedder._tokenizer) if domain_query_view else [query]
    if retrieval_alias is not None:
        views.append(retrieval_alias)
    encoded_views = embedder.encode_queries_device(views)
    if (not torch.is_tensor(encoded_views) or encoded_views.device != target or encoded_views.shape != (len(views), 384)
            or not bool(torch.isfinite(encoded_views).all().item())
            or bool((torch.linalg.vector_norm(encoded_views.float(), dim=1) == 0).any().item())):
        raise RuntimeError("query encoder did not return a finite nonzero ROCm vector")
    vector = (encoded_views[:1] if len(views) == 1 or retrieval_alias is not None
              else encoded_views[:1] + 0.5 * encoded_views[1:2])
    if bool((torch.linalg.vector_norm(vector.float(), dim=1) == 0).any().item()):
        raise RuntimeError("combined query encoder vector must be nonzero")
    eligible_rows = [(record_id, row) for record_id, row in rows if record_id in path_records]
    query_view_selection = "single_view"
    if eligible_rows:
        matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for _, row in eligible_rows])
        if len(matrix) > 4096:
            positions, scores, alias_positions, alias_scores, query_view_selection = _blocked_scoped_dense_ranks(
                matrix, encoded_views, vector, [record_id for record_id, _ in eligible_rows], limit=dense_candidates,
                domain_view=len(views) == 2 and retrieval_alias is None, alias=retrieval_alias is not None)
        else:
            matrix_device = torch.as_tensor(matrix, dtype=torch.float32, device=target)
            scores = matrix_device @ torch.nn.functional.normalize(vector.float(), dim=1)[0]
            if len(views) == 2 and retrieval_alias is None:
                original_scores = matrix_device @ torch.nn.functional.normalize(encoded_views[:1].float(), dim=1)[0]
                scores, query_view_selection = _select_domain_scores(
                    original_scores, scores, [record_id for record_id, _ in eligible_rows])
            positions = torch.argsort(scores, descending=True, stable=True)[:dense_candidates].tolist()
            if retrieval_alias is not None:
                alias_scores = matrix_device @ torch.nn.functional.normalize(encoded_views[1:2].float(), dim=1)[0]
                alias_positions = torch.argsort(alias_scores, descending=True, stable=True)[:dense_candidates].tolist()
                query_view_selection = "independent_alias_fusion"
            else:
                alias_scores, alias_positions = None, []
    else:
        scores = None
        positions = []
        alias_scores, alias_positions = None, []
    if _global_dense_record_trace is not None and eligible_rows:
        selected_query = vector[0]
        if (len(views) == 2 and retrieval_alias is None
                and query_view_selection == "original_top_record_disagreement"):
            selected_query = encoded_views[0]
        _global_dense_record_trace.extend(
            _exact_record_max_cosines(matrix, eligible_rows, selected_query, device=target)
        )
    if _candidate_trace_summary is not None:
        _candidate_trace_summary.update({
            "eligible_dense_chunk_count": len(eligible_rows),
            "dense_candidate_limit": dense_candidates,
            "selected_dense_chunk_count": len(positions),
            "dense_chunk_truncated_count": max(0, len(eligible_rows) - len(positions)),
        })
    candidates: dict[str, dict[str, Any]] = {}
    if _generation_fts_candidate_trace is not None:
        _generation_fts_candidate_trace.extend({
            "record_id": record_id,
            "chunk_id": hit["id"],
            "within_record_rank": rank,
        } for record_id, rank, hit in lexical_hits)
    for record_id, rank, hit in lexical_hits:
        candidates[hit["id"]] = {**hit, "branch_ranks": {"lexical_local": rank}}
    for record_id, rank, hit in symbol_hits:
        current = candidates.setdefault(hit["id"], {**hit, "branch_ranks": {}})
        if any(current.get(key) != hit.get(key) for key in
               ("record_stable_id", "content_sha256", "content", "start_char", "end_char")):
            raise PermissionError("symbol and lexical branches disagree on evidence")
        current["branch_ranks"]["symbol_exact_local"] = rank
    for record_id, rank, hit in alias_unique_hits:
        current = candidates.setdefault(hit["id"], {**hit, "branch_ranks": {}})
        if any(current.get(key) != hit.get(key) for key in
               ("record_stable_id", "content_sha256", "content", "start_char", "end_char")):
            raise PermissionError("alias and lexical branches disagree on evidence")
        current["branch_ranks"]["alias_unique_lexical"] = rank
    for record_id, rank, hit in alias_path_hits:
        current = candidates.setdefault(hit["id"], {**hit, "branch_ranks": {}})
        if any(current.get(key) != hit.get(key) for key in
               ("record_stable_id", "content_sha256", "content", "start_char", "end_char")):
            raise PermissionError("alias path and lexical branches disagree on evidence")
        current["branch_ranks"]["alias_path_lexical"] = rank
    for record_id, rank, hit, term, tool_sha256 in han_path_hits:
        current = candidates.setdefault(hit["id"], {**hit, "branch_ranks": {}})
        if any(current.get(key) != hit.get(key) for key in
               ("record_stable_id", "content_sha256", "content", "start_char", "end_char")):
            raise PermissionError("Han path and lexical branches disagree on evidence")
        current["branch_ranks"]["han_path_lexical"] = rank
        current["han_path_hint"] = {"term": term, "uconv_sha256": tool_sha256,
                                    "status": "unverified_transliteration_path_hint"}
    definition_hits = []
    if target_symbol is not None and symbol_hits:
        scoped_hits = [{**hit, "citation": {"record_id": metadata[record_id][1].get("record_id"),
                                             "source_url": metadata[record_id][1].get("source_url"),
                                             "language": metadata[record_id][1].get("language")}}
                       for record_id, _, hit in symbol_hits]
        definition_hits = definition_candidates(query, target_symbol, scoped_hits)
        for rank, hit in enumerate(definition_hits, 1):
            candidates[hit["id"]]["branch_ranks"]["symbol_definition"] = rank
    supplemental_positions = []
    if tantivy_recall:
        from .tantivy_recall import search, with_sparse_branch

        chunk_ids, receipt = search(query, [(row["id"], row["content"]) for _, row in eligible_rows],
                                    limit=dense_candidates)
        index_by_id = {row["id"]: position for position, (_, row) in enumerate(eligible_rows)}
        if len(set(chunk_ids)) != len(chunk_ids) or any(chunk not in index_by_id for chunk in chunk_ids):
            raise PermissionError("supplemental retrieval returned invalid chunk identities")
        supplemental_positions = [index_by_id[chunk] for chunk in chunk_ids]
        if _tantivy_receipt is not None:
            _tantivy_receipt.update(receipt)
        retrieval_policy = with_sparse_branch(retrieval_policy)
    for branch, ranked_positions, branch_scores in (("dense_global", positions, scores),
                                                     ("dense_alias", alias_positions, alias_scores),
                                                     ("tantivy_sparse", supplemental_positions, None)):
        for rank, position in enumerate(ranked_positions, 1):
            record_id, row = eligible_rows[position]
            item = {"id": row["id"], "record_stable_id": record_id, "dataset_id": metadata[record_id][0]["dataset_id"],
                    "split": "train", "start_char": row["start_char"], "end_char": row["end_char"],
                    "content": row["content"], "content_sha256": row["content_sha256"],
                    "index_generation_id": lexical_ids[record_id], "dense_generation_id": dense_ids[record_id]}
            current = candidates.setdefault(row["id"], {**item, "branch_ranks": {}})
            if any(current.get(key) != item[key] for key in ("record_stable_id", "content_sha256", "content", "start_char", "end_char")):
                raise PermissionError("scoped hybrid branches disagree on evidence")
            current["branch_ranks"][branch] = rank
            if branch_scores is not None:
                score = branch_scores[position]
                current["dense_score" if branch == "dense_global" else "dense_alias_score"] = float(
                    score.item() if torch.is_tensor(score) else score)
    latest_scope = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    for record_id in ids:
        current = conn.execute("SELECT l.generation_id,d.generation_id FROM product_lexical_active l "
                               "JOIN product_dense_active d ON d.record_id=l.record_id WHERE l.record_id=?",
                               (record_id,)).fetchone()
        if current is None or tuple(current) != (lexical_ids[record_id], dense_ids[record_id]) or latest_scope.get(record_id) != authorized[record_id]:
            raise PermissionError("scope or active index changed during hybrid retrieval")
    if store.generation() != generation or conn.execute("PRAGMA data_version").fetchone()[0] != data_version:
        raise PermissionError("store changed during scoped hybrid retrieval")
    acronym_records = unique_acronym_path_records(query, {record_id: metadata[record_id][1].get("record_id")
                                                          for record_id in path_records})
    for hit in candidates.values():
        record_id = hit["record_stable_id"]
        lexical, source, source_digest = metadata[record_id]
        if alias_evidence_disagreement is not None:
            hit["alias_evidence_disagreement"] = alias_evidence_disagreement
        if unique_alias_lexical:
            hit["alias_unique_record_count"] = alias_unique_record_count
        if record_id in acronym_records:
            hit["branch_ranks"]["path_acronym"] = 1
        hit["rrf_score"] = _scoped_rrf_score(hit["branch_ranks"], policy=retrieval_policy)
        hit["retrieval_policy"] = retrieval_policy.to_dict()
        hit["retrieval_policy_sha256"] = retrieval_policy.sha256
        hit["query_view_selection"] = query_view_selection
        hit["dense_generation_id"] = dense_ids[record_id]
        hit["citation"] = {"dataset_id": lexical["dataset_id"], "record_id": source.get("record_id"),
            "record_stable_id": record_id, "source_url": source.get("source_url"),
            "upstream_revision": source.get("upstream_revision"), "license": source.get("license"),
            "license_url": source.get("license_url"), "split": "train",
            "source_char_range": [hit["start_char"], hit["end_char"]],
            "chunk_sha256": hit["content_sha256"], "record_sha256": source_digest}
    cpp_representatives = (_cpp_textual_declaration_representatives(list(candidates.values()), query=query,
        literal=target_symbol, languages={rid: str(meta[1].get('language') or '') for rid, meta in metadata.items()},
        record_rows=rows, source_digests={rid: meta[2] for rid, meta in metadata.items()})
        if prefer_definition_headers and symbol_hits else None)
    selected = _select_scoped_candidates(list(candidates.values()), limit=limit,
                                     has_symbol_hits=bool(symbol_hits), has_definition_hits=bool(definition_hits),
                                     reserve_lexical=reserve_lexical, max_chunks_per_record=max_chunks_per_record,
                                     prefer_definition_headers=prefer_definition_headers,
                                     prefer_lexical_dense_consensus=prefer_lexical_dense_consensus,
                                     cpp_declaration_representatives=cpp_representatives)
    if _dense_candidate_trace is not None:
        _dense_candidate_trace.extend(_dense_preselection_trace(list(candidates.values()), limit=dense_candidates))
    return selected


def compare() -> dict:
    device = require_rocm_cuda0(torch, "cuda:0")
    random = np.random.default_rng(613)
    matrix = random.standard_normal((8193, 64), dtype=np.float32)
    matrix[4096] = matrix[0]
    matrix[8192] = matrix[0]
    query_array = random.standard_normal((3, 64), dtype=np.float32)
    query_array[0] = matrix[0]
    queries = torch.from_numpy(query_array).to(device)
    full_matrix = torch.from_numpy(matrix).to(device)
    full_scores = queries @ full_matrix.T
    full_positions = torch.argsort(full_scores, dim=1, descending=True, stable=True)[:, :10]
    reference = full_scores.gather(1, full_positions)
    actual, positions = _dense_block_topk(queries, matrix, limit=10, block_rows=4096)
    torch.cuda.synchronize(device)
    ids_match = bool(torch.equal(positions, full_positions))
    max_error = float(torch.max(torch.abs(reference - actual)).item())
    views = torch.nn.functional.normalize(queries[:2].float(), dim=1)
    combined = views[:1] + 0.5 * views[1:2]
    record_ids = [f"record-{index // 3}" for index in range(len(matrix))]
    branch_checks = {}
    for domain, alias, name in ((False, False, "single"), (True, False, "domain"), (False, True, "alias")):
        found, found_scores, alias_found, alias_scores, selection = _blocked_scoped_dense_ranks(
            matrix, views, combined if domain else views[:1], record_ids, limit=10,
            domain_view=domain, alias=alias)
        primary_vector = torch.nn.functional.normalize((combined if domain else views[:1]).float(), dim=1)[0]
        expected_scores = full_matrix @ primary_vector
        if domain:
            original_scores = full_matrix @ views[0]
            expected_scores, expected_selection = _select_domain_scores(original_scores, expected_scores, record_ids)
        else:
            expected_selection = "independent_alias_fusion" if alias else "single_view"
        expected = torch.argsort(expected_scores, descending=True, stable=True)[:10].tolist()
        alias_expected_scores = full_matrix @ views[1] if alias else None
        alias_expected = torch.argsort(alias_expected_scores, descending=True, stable=True)[:10].tolist() if alias else []
        error = max((abs(found_scores[position] - float(expected_scores[position].item())) for position in found), default=0.0)
        if alias:
            error = max(error, max((abs(alias_scores[position] - float(alias_expected_scores[position].item()))
                                    for position in alias_found), default=0.0))
        branch_checks[name] = {"positions_match": found == expected and alias_found == alias_expected,
                               "selection_match": selection == expected_selection, "max_absolute_score_error": error}
    branch_pass = all(item["positions_match"] and item["selection_match"] and item["max_absolute_score_error"] <= 1e-5
                      for item in branch_checks.values())
    return {"schema": "newera-dense-block-check-v1", "device": str(device),
            "hip": str(torch.version.hip), "rows": len(matrix), "dimensions": 64, "queries": 3,
            "block_rows": 4096, "limit": 10, "seed": 613, "positions_match": ids_match,
            "max_absolute_score_error": max_error, "score_tolerance": 1e-5,
            "scoped_branch_checks": branch_checks,
            "status": "pass" if ids_match and max_error <= 1e-5 and branch_pass else "failed"}


def compare_generation() -> dict:
    """Exercise the complete bounded dense lifecycle against synthetic data on ROCm."""
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    root = _runtime_workspace_root()
    config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
    model = root / config["local_path"]
    embedder = LocalE5Embedder(model, model_revision=config["revision"], device="cuda:0", batch_size=2)
    embedder.enable_device_telemetry()
    device = require_model_on_rocm_cuda0(torch, embedder._model)
    torch.cuda.reset_peak_memory_stats(device)
    expiry = (datetime.now(UTC) + timedelta(days=1)).isoformat(timespec="seconds")
    record = {"dataset_id": "synthetic", "record_id": "demo.py", "source_url": "https://example.test/demo.py",
              "upstream_revision": "test", "license": "MIT", "license_url": "https://example.test/license",
              "split": "train", "domain": "code", "task": "test", "language": "python",
              "source_grant_evidence": "urn:test", "source_grant_sha256": "e" * 64,
              "allowed_uses": [Purpose.AUDIT_CONTENT_REVIEW.value], "access_valid_until": expiry,
              "content": "def add_values(a, b):\n    return a + b\n\ndef reverse_text(s):\n    return s[::-1]\n"}
    chunks = chunk_record(record, kind="python", max_chars=128, overlap_chars=0)
    decision = decide_access({**record, "content_access": "local_review_only", "dataset_access_valid_until": expiry},
                             {}, Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id())
    with tempfile.TemporaryDirectory(prefix="newera-dense-generation-") as directory:
        with GovernanceStore(Path(directory) / "synthetic.sqlite") as store:
            store.ingest_record(record, decision, chunks)
            other = {**{key: value for key, value in record.items() if key not in {"id", "content_sha256"}},
                     "record_id": "other.py", "content": "def multiply_values(a, b):\n    return add_values(a, b)\n"}
            other_chunks = chunk_record(other, kind="python", max_chars=128, overlap_chars=0)
            other_decision = decide_access({**other, "content_access": "local_review_only",
                                            "dataset_access_valid_until": expiry}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                           split="train", reviewer_id=local_reviewer_id())
            store.ingest_record(other, other_decision, other_chunks)
            lexical = stage_code_generation(
                store, record_id=record["id"], dataset_id="synthetic", decisions=[decision], language="python",
                count_tokens=lambda text: len(embedder._tokenizer("passage: " + text, truncation=False)["input_ids"]),
                tokenizer_fingerprint="model:" + embedder.model_revision, max_tokens=512, overlap_chars=16,
            )
            verify_code_generation(store, lexical, decisions=[decision])
            dense = stage_dense_generation(store, lexical, decisions=[decision], embedder=embedder, batch_size=2,
                                           max_chunks=8)
            verify_dense_generation(store, dense, decisions=[decision])
            activate_hybrid_generation(store, dense, decisions=[decision])
            query = "function that adds two numbers"
            actual = search_active_dense_generation(store, record["id"], query, decisions=[decision],
                                                    embedder=embedder, limit=8)
            hybrid = search_active_hybrid_generation(store, record["id"], query, decisions=[decision],
                                                     embedder=embedder, limit=8, candidate_limit=8)
            if not hybrid or any(item["citation"]["chunk_sha256"] != item["content_sha256"] for item in hybrid):
                raise RuntimeError("hybrid generation did not return valid cited evidence")
            rows = store.connection.execute(
                "SELECT c.id,v.vector FROM product_lexical_chunks c JOIN product_dense_vectors v ON v.chunk_id=c.id "
                "WHERE c.generation_id=? AND v.generation_id=? ORDER BY c.ordinal", (lexical, dense),
            ).fetchall()
            matrix = torch.as_tensor(np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows]),
                                     dtype=torch.float32, device=device)
            query_vector = embedder.encode_queries_device([query])
            scores = matrix @ torch.nn.functional.normalize(query_vector.float(), dim=1)[0]
            order = torch.argsort(scores, descending=True, stable=True).tolist()
            expected = [rows[index]["id"] for index in order]
            error = max((abs(hit["dense_score"] - float(scores[index].item()))
                         for hit, index in zip(actual, order, strict=True)), default=0.0)
            if [item["id"] for item in actual] != expected or error > 1e-5 or not actual:
                raise RuntimeError("dense generation ranking disagrees with full ROCm matrix oracle")
            other_lexical = stage_code_generation(
                store, record_id=other["id"], dataset_id="synthetic", decisions=[other_decision], language="python",
                count_tokens=lambda text: len(embedder._tokenizer("passage: " + text, truncation=False)["input_ids"]),
                tokenizer_fingerprint="model:" + embedder.model_revision, max_tokens=512, overlap_chars=16,
            )
            verify_code_generation(store, other_lexical, decisions=[other_decision])
            other_dense = stage_dense_generation(store, other_lexical, decisions=[other_decision], embedder=embedder,
                                                 batch_size=2, max_chunks=8)
            verify_dense_generation(store, other_dense, decisions=[other_decision])
            activate_hybrid_generation(store, other_dense, decisions=[other_decision])
            pairs = sorted([(record["id"], lexical, dense), (other["id"], other_lexical, other_dense)])
            core = {"schema": "newera-scoped-audit-snapshot-v1", "scope": {
                "purpose": "audit_content_review", "split": "train", "dataset_ids": ["synthetic"],
                "record_ids": [item[0] for item in pairs]}, "governance_database": {"generation": store.generation()},
                "lexical_generations": [{"record_id": a, "generation_id": b} for a, b, _ in pairs],
                "dense_generations": [{"record_id": a, "generation_id": c} for a, _, c in pairs]}
            scoped_snapshot = {**core, "snapshot_id": stable_id("snapshot", core)}
            scoped_hits = search_scoped_hybrid_generations(store, scoped_snapshot, "add_values", embedder=embedder,
                decisions=[decision, other_decision], limit=8, lexical_per_record=8, dense_candidates=8)
            if not scoped_hits or scoped_hits[0]["record_stable_id"] != record["id"]:
                raise RuntimeError("synthetic scoped hybrid query missed the known target")
            try:
                search_scoped_hybrid_generations(store, scoped_snapshot, "add_values", embedder=embedder,
                    decisions=[decision], limit=8, lexical_per_record=8, dense_candidates=8)
                raise RuntimeError("scoped hybrid search allowed an unauthorized record")
            except PermissionError:
                pass
            from unittest.mock import patch
            from ..search import symbol as symbol_module

            collision_query = "in context of multiply_values, find definition of add_values"
            with patch.object(symbol_module, "definition_candidates", return_value=[]):
                without_definitions = search_scoped_hybrid_generations(store, scoped_snapshot, collision_query,
                    embedder=embedder, decisions=[decision, other_decision], limit=8, lexical_per_record=8,
                    dense_candidates=8)
            with_definitions = search_scoped_hybrid_generations(store, scoped_snapshot, collision_query,
                embedder=embedder, decisions=[decision, other_decision], limit=8, lexical_per_record=8,
                dense_candidates=8)
            def target_rank(hits):
                order = list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
                return order.index(record["id"]) + 1 if record["id"] in order else None
            if (not with_definitions or with_definitions[0]["record_stable_id"] != record["id"]
                    or "symbol_definition" not in with_definitions[0]["branch_ranks"]):
                raise RuntimeError("syntax-confirmed definition did not lead the collision query")
            telemetry = embedder.device_execution_report()
            peak = int(torch.cuda.max_memory_allocated(device))
            return {"schema": "newera-dense-generation-gpu-check-v1", "status": "pass", "synthetic": True,
                    "device": str(device), "encoded_chunks": len(rows), "returned_hits": len(actual),
                    "hybrid_hits": len(hybrid), "joint_activation": True,
                    "scoped_records": 2, "scoped_hits": len(scoped_hits), "scoped_target_at_1": True,
                    "definition_collision": {"without_definition_branch_rank": target_rank(without_definitions),
                                             "with_definition_branch_rank": target_rank(with_definitions)},
                    "unauthorized_scope_rejected": True,
                    "oracle_positions_match": True, "max_score_error": error,
                    "peak_allocated_bytes": peak, "telemetry": telemetry}


def compare_scoped_batch(snapshot_path: Path) -> dict[str, Any]:
    """Compare legacy scalar and batch retrieval on a bounded authorized temporary index."""
    from ..catalog.scoped_snapshot import scoped_catalog
    from ...runtime.retrieval import index_embeddings, search_hybrid, search_hybrid_batch
    from .symbol_eval import _scope

    root, database = _query_runtime_roots()
    raw = snapshot_path.read_bytes()
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    snapshot = json.loads(raw)
    scope = snapshot.get("scope", {})
    if not 1 <= len(scope.get("record_ids", [])) <= 4 or len(scope.get("dataset_ids", [])) != 1:
        raise PermissionError("batch comparison requires 1-4 authorized records in one dataset")
    queries = ["function initialization", "error handling", "configuration settings", "data pipeline"] * 2
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as source:
        decisions, record_ids = _scope(root, database, snapshot, source)
        rows = source.searchable_records(set(scope["dataset_ids"]), record_ids=record_ids)
        if len(rows) != len(record_ids) or any(row.get("language") not in {"python", "rust", "cpp"} for row in rows):
            raise ValueError("batch comparison requires supported code records")
        records, chunks, sources = [], [], []
        for row in rows:
            preview = preview_authorized_record(source, record_id=row["id"], dataset_id=row["dataset_id"],
                decisions=decisions, language=row["language"], count_tokens=len,
                tokenizer_fingerprint="batch-reconstruction-v1", max_tokens=2048)
            text, end = "", 0
            for chunk in preview["chunks"]:
                if chunk["start_char"] > end or chunk["end_char"] <= end:
                    raise ValueError("source preview does not cover its record")
                text += chunk["content"][end - chunk["start_char"]:]
                end = chunk["end_char"]
            if hashlib.sha256(text.encode()).hexdigest() != preview["source_sha256"]:
                raise ValueError("source preview digest mismatch")
            record = {**row, "content": text, "content_sha256": preview["source_sha256"]}
            record_chunks = chunk_record(record, kind="python" if row["language"] == "python" else "code")
            records.append((record, record_chunks))
            chunks.extend(record_chunks)
            sources.append({"record_id": row["id"], "source_id": row.get("source_id"),
                            "source_sha256": preview["source_sha256"], "chunk_count": len(record_chunks)})
        if not 1 <= len(chunks) <= 64:
            raise ValueError("batch comparison source exceeds its 64-chunk budget")
        inventory, routes = scoped_catalog(root, scope["dataset_ids"])
        datasets = {item["id"]: item for item in inventory["datasets"]}
        with tempfile.TemporaryDirectory(prefix="newera-batch-comparison-") as directory:
            with GovernanceStore(Path(directory) / "audit.sqlite") as store:
                for record, record_chunks in records:
                    decision = next(item for item in decisions if item.record_id == record["id"])
                    store.ingest_record(record, decision, record_chunks)
                _scope(root, database, snapshot, source)
                config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
                embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                           device="cuda:0", batch_size=2)
                torch.cuda.reset_peak_memory_stats(device)
                index_embeddings(store, chunks, embedder, decisions=decisions,
                                 purpose=Purpose.AUDIT_CONTENT_REVIEW, batch_size=2)
                kwargs = {"datasets": datasets, "routes": routes, "purpose": Purpose.AUDIT_CONTENT_REVIEW,
                          "splits": {row["dataset_id"]: "train"}, "reviewer_id": local_reviewer_id(),
                          "embedder": embedder, "limit": 10}
                measurements, outcomes, audits = {}, {}, {}
                for mode in ("scalar", "batch"):
                    before = store.connection.execute("SELECT COALESCE(max(rowid),0) FROM events").fetchone()[0]
                    embedder.enable_device_telemetry()
                    store.enable_dense_gpu_telemetry()
                    start = time.monotonic()
                    outcomes[mode] = ([search_hybrid(store, query, **kwargs) for query in queries]
                                      if mode == "scalar" else search_hybrid_batch(store, queries, **kwargs))
                    encoder_telemetry = embedder.device_execution_report()
                    dense_telemetry = store.dense_device_execution_report()
                    audit_rows = store.connection.execute(
                        "SELECT id,event_type,payload_json FROM events WHERE rowid>? "
                        "AND event_type IN ('access_granted','access_denied') ORDER BY rowid",
                        (before,)).fetchall()
                    audits[mode] = [{**json.loads(item["payload_json"]), "event_id": item["id"],
                                     "event_type": item["event_type"]} for item in audit_rows]
                    measurements[mode] = {"wall_ms": round((time.monotonic() - start) * 1000, 3),
                                          "encoder": encoder_telemetry, "dense": dense_telemetry}
                comparisons = []
                for query, (scalar, scalar_decisions), (batch, batch_decisions) in zip(
                        queries, outcomes["scalar"], outcomes["batch"], strict=True):
                    def identity(hits):
                        return [(h["id"], h["record_stable_id"], h["citation"], h["lexical_rank"],
                                 h["dense_rank"], h["rrf_score"]) for h in hits]
                    def decisions_key(values):
                        return [(d.allowed, d.record_id, d.dataset_id, d.reason) for d in values]
                    same = identity(scalar) == identity(batch) and decisions_key(scalar_decisions) == decisions_key(batch_decisions)
                    error = max((abs(a.get("dense_score", 0.0) - b.get("dense_score", 0.0))
                                 for a, b in zip(scalar, batch, strict=True)), default=0.0) if same else None
                    def ranks(hits):
                        return [{"chunk_id": h["id"], "record_id": h["record_stable_id"],
                                 "lexical_rank": h["lexical_rank"], "dense_rank": h["dense_rank"],
                                 "rrf_score": h["rrf_score"], "dense_score": h.get("dense_score")}
                                for h in hits]
                    comparisons.append({"query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                                        "returned": len(scalar), "identity_matches": same,
                                        "max_dense_score_error": error, "scalar_ranks": ranks(scalar),
                                        "batch_ranks": ranks(batch)})
                _scope(root, database, snapshot, source)
                def audit_signature(events):
                    return sorted((e["query_sha256"], e["record_id"], e["dataset_id"], e["allowed"], e["reason"])
                                  for e in events)
                audit_matches = audit_signature(audits["scalar"]) == audit_signature(audits["batch"])
                passed = audit_matches and all(item["identity_matches"] and item["max_dense_score_error"] <= 1e-4
                                               for item in comparisons)
                return {"schema": "newera-scoped-hybrid-batch-comparison-v1", "status": "pass" if passed else "fail",
                        "snapshot_id": snapshot["snapshot_id"], "sources": sources, "chunk_count": len(chunks),
                        "query_count": len(queries), "unique_query_count": len(set(queries)),
                        "query_results": comparisons, "measurements": measurements,
                        "audit_matches": audit_matches, "audit_counts": {key: len(value) for key, value in audits.items()},
                        "audit_events": {key: [{field: event.get(field) for field in (
                            "event_id", "event_type", "query_sha256", "record_id", "dataset_id", "allowed", "reason",
                            "audit_batch_id", "query_ordinal", "decision_ordinal")} for event in value]
                                         for key, value in audits.items()},
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                        "limitations": ["bounded authorized records and a fixed development query set",
                                        "sequential scalar-then-batch runs are not a controlled performance benchmark"],
                        "training_eligibility": "not_evaluated"}


def compare_scoped_generation(snapshot_path: Path) -> dict:
    """Run a bounded audit/train smoke on one authorized source in a private temporary store."""
    from ..catalog.scoped_snapshot import build_scoped_snapshot
    from .symbol_eval import _scope

    root, database = _query_runtime_roots()
    with snapshot_path.open("rb") as stream:
        payload = stream.read(4 * 1024 * 1024 + 1)
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError("scoped snapshot exceeds its size limit")
    snapshot = json.loads(payload)
    scope = snapshot.get("scope", {})
    if isinstance(scope.get("record_ids"), list) and len(scope["record_ids"]) == 2:
        return compare_scoped_development(snapshot)
    if (not isinstance(scope.get("record_ids"), list) or len(scope["record_ids"]) != 1
            or not isinstance(scope.get("dataset_ids"), list) or len(scope["dataset_ids"]) != 1):
        raise PermissionError("GPU generation smoke requires exactly one scoped record and dataset")
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as source:
        decisions, record_ids = _scope(root, database, snapshot, source)
        metadata = source.searchable_records(set(scope["dataset_ids"]), record_ids=record_ids)
        if len(metadata) != 1 or metadata[0].get("language") not in {"python", "rust", "cpp"}:
            raise ValueError("scope must identify one supported code record")
        row = metadata[0]
        preview = preview_authorized_record(source, record_id=row["id"], dataset_id=row["dataset_id"],
            decisions=decisions, language=row["language"], count_tokens=len,
            tokenizer_fingerprint="source-reconstruction-v1", max_tokens=2048)
        text = ""
        end = 0
        for chunk in preview["chunks"]:
            if chunk["start_char"] > end or chunk["end_char"] <= end:
                raise ValueError("source preview does not cover the record")
            text += chunk["content"][end - chunk["start_char"]:]
            end = chunk["end_char"]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != preview["source_sha256"]:
            raise ValueError("source preview digest mismatch")
        record = {**row, "content": text, "content_sha256": preview["source_sha256"]}
        chunks = chunk_record(record, kind="python" if row["language"] == "python" else "code")
        with tempfile.TemporaryDirectory(prefix="newera-audit-generation-") as directory:
            with GovernanceStore(Path(directory) / "audit.sqlite") as store:
                store.ingest_record(record, decisions[0], chunks)
                _scope(root, database, snapshot, source)
                config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
                embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                           device="cuda:0", batch_size=2)
                embedder.enable_device_telemetry()
                torch.cuda.reset_peak_memory_stats(device)
                lexical = stage_code_generation(store, record_id=row["id"], dataset_id=row["dataset_id"],
                    decisions=decisions, language=row["language"],
                    count_tokens=lambda value: len(embedder._tokenizer("passage: " + value, truncation=False)["input_ids"]),
                    tokenizer_fingerprint="model:" + embedder.model_revision, max_tokens=512, overlap_chars=120)
                verify_code_generation(store, lexical, decisions=decisions)
                _scope(root, database, snapshot, source)
                dense = stage_dense_generation(store, lexical, decisions=decisions, embedder=embedder,
                                               batch_size=2, max_chunks=64)
                verify_dense_generation(store, dense, decisions=decisions)
                activate_hybrid_generation(store, dense, decisions=decisions)
                query = "function initialization"
                hits = search_active_hybrid_generation(store, row["id"], query, decisions=decisions,
                                                       embedder=embedder, limit=5, candidate_limit=32)
                if not hits or any(item["record_stable_id"] != row["id"]
                                   or item["citation"]["record_sha256"] != preview["source_sha256"] for item in hits):
                    raise PermissionError("hybrid smoke returned evidence outside its source")
                _scope(root, database, snapshot, source)
                current = build_scoped_snapshot(root, database, dataset_ids=scope["dataset_ids"], record_ids=record_ids)
                if current["snapshot_id"] != snapshot["snapshot_id"]:
                    raise PermissionError("source snapshot changed before report")
                telemetry = embedder.device_execution_report()
                return {"schema": "newera-scoped-hybrid-gpu-check-v1", "status": "pass", "synthetic": False,
                        "scope": "one-authorized-audit-train-record", "source_snapshot_id": snapshot["snapshot_id"],
                        "source_sha256": preview["source_sha256"], "record_id": row["id"],
                        "lexical_generation": lexical, "dense_generation": dense, "hybrid_hits": len(hits),
                        "chunk_count": store.connection.execute(
                            "SELECT count(*) FROM product_lexical_chunks WHERE generation_id=?", (lexical,)).fetchone()[0],
                        "vector_count": store.connection.execute(
                            "SELECT count(*) FROM product_dense_vectors WHERE generation_id=?", (dense,)).fetchone()[0],
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "telemetry": telemetry,
                        "query_sha256": hashlib.sha256(query.encode()).hexdigest(), "quality": "not_evaluated",
                        "temporary_index_published": False}


def compare_scoped_development(snapshot: dict[str, Any]) -> dict:
    """Compare legacy FTS and scoped hybrid on a frozen authorized development suite."""
    from ..catalog.scoped_snapshot import build_scoped_snapshot
    from .symbol_eval import _scope

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    suite_path = root / ".data/diagnostics/rag_product_engineering_baseline/symbol-context-in-scope-suite-20261115-v1.json"
    suite_bytes = suite_path.read_bytes()
    if len(suite_bytes) > 1024 * 1024:
        raise ValueError("development suite exceeds its input bound")
    suite = json.loads(suite_bytes)
    scope = snapshot["scope"]
    ids = scope["record_ids"]
    if len(ids) != 2 or len(scope.get("dataset_ids", [])) != 1:
        raise PermissionError("development comparison requires two records in one dataset")
    cases = [case for case in suite.get("cases", []) if case.get("target_record_id") in ids]
    if not 1 <= len(cases) <= 16 or any(not isinstance(case.get("query"), str) or not case["query"] for case in cases):
        raise ValueError("development suite has no bounded cases for this scope")
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as source:
        decisions, record_ids = _scope(root, database, snapshot, source)
        metadata = source.searchable_records(set(scope["dataset_ids"]), record_ids=record_ids)
        if len(metadata) != 2 or any(row.get("language") not in {"python", "rust", "cpp"} for row in metadata):
            raise PermissionError("development scope requires two supported code records")
        records = []
        for row in metadata:
            preview = preview_authorized_record(source, record_id=row["id"], dataset_id=row["dataset_id"],
                decisions=decisions, language=row["language"], count_tokens=len,
                tokenizer_fingerprint="source-reconstruction-v1", max_tokens=2048)
            content, end = "", 0
            for chunk in preview["chunks"]:
                if chunk["start_char"] > end or chunk["end_char"] <= end:
                    raise ValueError("source preview has a gap")
                content += chunk["content"][end - chunk["start_char"]:]
                end = chunk["end_char"]
            if hashlib.sha256(content.encode()).hexdigest() != preview["source_sha256"]:
                raise ValueError("source preview digest mismatch")
            record = {**row, "content": content, "content_sha256": preview["source_sha256"]}
            records.append((record, chunk_record(record, kind="python" if row["language"] == "python" else "code")))
        by_id = {decision.record_id: decision for decision in decisions}
        with tempfile.TemporaryDirectory(prefix="newera-audit-multirecord-") as directory:
            with GovernanceStore(Path(directory) / "audit.sqlite") as store:
                for record, chunks in records:
                    store.ingest_record(record, by_id[record["id"]], chunks)
                _scope(root, database, snapshot, source)
                config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
                embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                           device="cuda:0", batch_size=2)
                embedder.enable_device_telemetry()
                torch.cuda.reset_peak_memory_stats(device)
                pairs, vector_count = [], 0
                for record, _ in records:
                    own = [by_id[record["id"]]]
                    lexical = stage_code_generation(store, record_id=record["id"], dataset_id=record["dataset_id"],
                        decisions=own, language=record["language"],
                        count_tokens=lambda text: len(embedder._tokenizer("passage: " + text, truncation=False)["input_ids"]),
                        tokenizer_fingerprint="model:" + embedder.model_revision, max_tokens=512, overlap_chars=120)
                    verify_code_generation(store, lexical, decisions=own)
                    _scope(root, database, snapshot, source)
                    dense = stage_dense_generation(store, lexical, decisions=own, embedder=embedder,
                                                   batch_size=2, max_chunks=64)
                    verify_dense_generation(store, dense, decisions=own)
                    activate_hybrid_generation(store, dense, decisions=own)
                    vector_count += store.connection.execute(
                        "SELECT count(*) FROM product_dense_vectors WHERE generation_id=?", (dense,)).fetchone()[0]
                    pairs.append((record["id"], lexical, dense))
                pairs.sort()
                core = {"schema": "newera-scoped-audit-snapshot-v1", "scope": {
                    "purpose": "audit_content_review", "split": "train", "dataset_ids": scope["dataset_ids"],
                    "record_ids": [item[0] for item in pairs]}, "governance_database": {"generation": store.generation()},
                    "lexical_generations": [{"record_id": a, "generation_id": b} for a, b, _ in pairs],
                    "dense_generations": [{"record_id": a, "generation_id": c} for a, _, c in pairs]}
                temporary_snapshot = {**core, "snapshot_id": stable_id("snapshot", core)}
                outcomes = []
                for case in cases:
                    _scope(root, database, snapshot, source)
                    baseline = store.search(case["query"], decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=50)
                    candidate = search_scoped_hybrid_generations(store, temporary_snapshot, case["query"],
                        decisions=decisions, embedder=embedder, limit=50, lexical_per_record=8, dense_candidates=50)
                    def record_rank(hits: list[dict[str, Any]]) -> int | None:
                        order = list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
                        return order.index(case["target_record_id"]) + 1 if case["target_record_id"] in order else None
                    outcomes.append({"query_sha256": hashlib.sha256(case["query"].encode()).hexdigest(),
                                     "baseline_rank": record_rank(baseline), "candidate_rank": record_rank(candidate)})
                _scope(root, database, snapshot, source)
                if build_scoped_snapshot(root, database, dataset_ids=scope["dataset_ids"], record_ids=record_ids)["snapshot_id"] != snapshot["snapshot_id"]:
                    raise PermissionError("development snapshot changed before reporting")
                def metrics(key: str) -> dict[str, Any]:
                    ranks = [item[key] for item in outcomes]
                    return {"denominator": len(ranks), "hit_at_1": sum(rank == 1 for rank in ranks),
                            "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks),
                            "mrr": sum(1.0 / rank for rank in ranks if rank is not None) / len(ranks)}
                return {"schema": "newera-scoped-hybrid-development-v1", "status": "pass", "synthetic": False,
                        "source_snapshot_id": snapshot["snapshot_id"], "source_records": len(records),
                        "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(), "scope": "authorized-audit-train-development",
                        "vector_count": vector_count, "baseline_legacy_fts": metrics("baseline_rank"),
                        "candidate_scoped_hybrid": metrics("candidate_rank"), "cases": outcomes,
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                        "telemetry": embedder.device_execution_report(), "temporary_index_published": False,
                        "limitations": ["development-only", "one source scope", "template queries", "record-level gold"]}


def _index_language(row: dict[str, Any]) -> str | None:
    """Resolve an explicit code language or the governed document chunk kind."""
    language = row.get("language")
    if language in {"python", "rust", "cpp", "text"}:
        return language
    if language is None and row.get("chunk_kind") == "document":
        return "text"
    return language


def _summarize_build_preflight(row: dict[str, Any], preview: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Classify one record without disclosing its content or masking authorization failures."""
    language = _index_language(row)
    if language not in {"python", "rust", "cpp", "text"}:
        return {"record_id": row["id"], "language": language, "status": "unsupported_language"}
    try:
        result = preview()
    except ValueError as error:
        return {"record_id": row["id"], "language": language, "status": "record_validation_failed",
                "error_type": type(error).__name__,
                "error_sha256": hashlib.sha256(str(error).encode("utf-8")).hexdigest()}
    chunks = result["chunks"]
    eligible = sum(bool(chunk["content"].strip()) for chunk in chunks)
    status = ("ready_for_build" if 0 < eligible and len(chunks) <= _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD
              else "chunk_limit_or_empty")
    return {"record_id": row["id"], "language": language, "status": status,
            "chunk_count": len(chunks), "embeddable_chunks": eligible,
            "source_sha256": result["source_sha256"]}


def _index_input_path(relative_path: str, *, root: Path | None) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("index inputs require a project-relative path")
    if root is None:
        return current_runtime_context().resolve_project_path(relative, field="index input")
    if os.environ.get("NEWERA_RUNTIME_MODE") == "installed":
        context = current_runtime_context()
        if context.project_root == root.resolve():
            return context.resolve_project_path(relative, field="index input")
    return root / relative


def _snapshot_model_path(model_path: str, *, root: Path | None = None) -> Path:
    """Resolve a snapshot model through the installed data mount or workspace root."""
    return _index_input_path(model_path, root=root)


def _governance_database_path(*, root: Path | None = None) -> Path:
    """Resolve the writable catalog mount for installed runtimes and workspaces."""
    return _index_input_path(".data/training_data_catalog/governance.sqlite", root=root)


def preflight_scoped_build(snapshot_path: Path, *, root: Path | None = None,
                           database: Path | None = None,
                           preflight_context: "ScopedBuildPreflightContext | None" = None) -> dict[str, Any]:
    """Rechunk authorized records in memory and report bounded build counts, without publishing."""
    from transformers import AutoTokenizer
    from ...runtime.retrieval import local_model_fingerprint
    from .code_chunker import preview_authorized_record
    from .symbol_eval import _load, _scope

    workspace_override = root
    root = _runtime_workspace_root() if root is None else root.resolve(strict=True)
    database = _governance_database_path(root=workspace_override) if database is None else database.resolve(strict=True)
    snapshot, digest = _load(snapshot_path)
    scope = snapshot.get("scope", {})
    if (not isinstance(scope.get("record_ids"), list)
            or not 1 <= len(scope["record_ids"]) <= _PERSISTENT_BUILD_MAX_RECORDS
            or not isinstance(scope.get("dataset_ids"), list) or len(scope["dataset_ids"]) != 1):
        raise PermissionError(f"build preflight requires 1-{_PERSISTENT_BUILD_MAX_RECORDS} audit/train records in one dataset")
    config_path = root / "project/configs/data/governance_rag_models.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)["embedding"]
    model = _snapshot_model_path(snapshot["model_path"], root=workspace_override)
    if config.get("revision") != snapshot["model_revision"]:
        raise PermissionError("preflight tokenizer revision differs from snapshot")
    if preflight_context is None:
        fingerprint = local_model_fingerprint(model)
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    else:
        preflight_context.validate(root=root, model=model, config_path=config_path,
                                  config_bytes=config_bytes, model_revision=config["revision"])
        fingerprint = preflight_context.model_fingerprint
        tokenizer = preflight_context.tokenizer
    with GovernanceStore(database, read_only=True) as store:
        decisions, ids = _scope(root, database, snapshot, store)
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        metadata = store.searchable_records(set(scope["dataset_ids"]), record_ids=ids)
        if len(metadata) != len(ids):
            raise PermissionError("preflight records changed")
        rows = []
        for row in metadata:
            def preview() -> dict[str, Any]:
                tokenizer_id = "model:" + config["revision"] + "+sha256:" + fingerprint
                reused = reusable_code_partition(
                    store, record_id=row["id"], dataset_id=row["dataset_id"], decisions=decisions,
                    language=_index_language(row), tokenizer_fingerprint=tokenizer_id,
                    max_tokens=512, overlap_chars=120,
                )
                if reused is not None:
                    return reused
                return preview_authorized_record(
                    store, record_id=row["id"], dataset_id=row["dataset_id"], decisions=decisions,
                    language=_index_language(row), count_tokens=lambda text: len(tokenizer("passage: " + text, truncation=False)["input_ids"]),
                    tokenizer_fingerprint=tokenizer_id,
                    max_tokens=512, overlap_chars=120,
                )
            rows.append(_summarize_build_preflight(row, preview))
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("governance database changed during preflight")
        _scope(root, database, snapshot, store)
    if config_path.read_bytes() != config_bytes:
        raise PermissionError("preflight tokenizer or model changed")
    if preflight_context is None and local_model_fingerprint(model) != fingerprint:
        raise PermissionError("preflight tokenizer or model changed")
    return {"schema": "newera-index-build-preflight-v1", "snapshot_sha256": digest,
            "snapshot_id": snapshot["snapshot_id"], "records": rows,
            "max_chunks_per_record": _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD,
            "max_chunks_total": _PERSISTENT_BUILD_MAX_CHUNKS_TOTAL,
            "status_scope": "local_chunk_budget_only_not_publication_or_training_eligibility"}


class ScopedBuildPreflightContext:
    """Share one pinned tokenizer/model digest across a bounded corpus preflight.

    Per-batch calls stat every non-cache model file and recheck the config bytes;
    the caller must invoke ``verify_unchanged`` before any GPU publication. That
    final pass recomputes the complete model-tree digest, preserving the existing
    fail-closed artifact check without rehashing hundreds of MiB per batch.
    """

    def __init__(self, root: Path):
        from transformers import AutoTokenizer
        from ...runtime.retrieval import local_model_fingerprint

        self.root = Path(root).resolve(strict=True)
        self.config_path = self.root / "project/configs/data/governance_rag_models.json"
        self.config_bytes = self.config_path.read_bytes()
        self.model_config = json.loads(self.config_bytes)["embedding"]
        self.model_path = _snapshot_model_path(self.model_config["local_path"], root=self.root)
        self.model_revision = self.model_config["revision"]
        self.model_fingerprint = local_model_fingerprint(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=False,
        )
        self._file_state = self._stat_model_files()

    def _stat_model_files(self) -> tuple[tuple[str, int, int, int], ...]:
        files = sorted(path for path in self.model_path.rglob("*")
                       if path.is_file() and ".cache" not in path.relative_to(self.model_path).parts)
        return tuple((path.relative_to(self.model_path).as_posix(), path.stat().st_ino,
                      path.stat().st_size, path.stat().st_mtime_ns) for path in files)

    def validate(self, *, root: Path, model: Path, config_path: Path,
                 config_bytes: bytes, model_revision: str) -> None:
        if (Path(root).resolve(strict=True) != self.root or Path(model).resolve(strict=True) != self.model_path
                or Path(config_path).resolve(strict=True) != self.config_path
                or config_bytes != self.config_bytes or model_revision != self.model_revision
                or self._stat_model_files() != self._file_state):
            raise PermissionError("shared preflight model or tokenizer artifacts changed between batches")

    def verify_unchanged(self) -> None:
        from ...runtime.retrieval import local_model_fingerprint

        if (self.config_path.read_bytes() != self.config_bytes
                or self._stat_model_files() != self._file_state
                or local_model_fingerprint(self.model_path) != self.model_fingerprint):
            raise PermissionError("shared preflight model or tokenizer artifacts changed before GPU publication")


def prepare_scoped_build_preflight(root: Path) -> ScopedBuildPreflightContext:
    """Load pinned preflight artifacts once for a multi-batch corpus audit."""
    return ScopedBuildPreflightContext(root)


def _require_build_preflight(report: dict[str, Any], record_ids: list[str], snapshot_sha256: str) -> None:
    """Reject unsupported or oversized batches before creating persistent generations."""
    rows = report.get("records") if isinstance(report, dict) else None
    if (not isinstance(report, dict) or report.get("schema") != "newera-index-build-preflight-v1"
            or report.get("snapshot_sha256") != snapshot_sha256 or not isinstance(rows, list)
            or len(rows) != len(record_ids) or {row.get("record_id") for row in rows if isinstance(row, dict)} != set(record_ids)
            or any(not isinstance(row, dict) or row.get("status") != "ready_for_build"
                   or isinstance(row.get("chunk_count"), bool) or not isinstance(row.get("chunk_count"), int)
                   or not 1 <= row["chunk_count"] <= _PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD for row in rows)
            or sum(row["chunk_count"] for row in rows) > _PERSISTENT_BUILD_MAX_CHUNKS_TOTAL):
        raise ValueError("index build preflight rejected unsupported or oversized records")


_SCOPED_PREFLIGHT_RECEIPT_SEAL = object()


class ScopedBuildPreflightReceipt:
    """In-process proof that a specific immutable snapshot passed build preflight."""

    __slots__ = ("report", "snapshot_sha256", "record_ids", "_seal")

    def __init__(self, seal: object, report: dict[str, Any], snapshot_sha256: str,
                 record_ids: tuple[str, ...]):
        if seal is not _SCOPED_PREFLIGHT_RECEIPT_SEAL:
            raise PermissionError("scoped preflight receipts can only be created by the verifier")
        self.report = report
        self.snapshot_sha256 = snapshot_sha256
        self.record_ids = record_ids
        self._seal = seal


def pin_scoped_build_preflight(report: dict[str, Any], *, record_ids: list[str],
                               snapshot_sha256: str) -> ScopedBuildPreflightReceipt:
    """Bind a successful build preflight result to one snapshot and ordered scope."""
    _require_build_preflight(report, record_ids, snapshot_sha256)
    return ScopedBuildPreflightReceipt(
        _SCOPED_PREFLIGHT_RECEIPT_SEAL, report, snapshot_sha256, tuple(record_ids),
    )


def publish_scoped_generations(snapshot_path: Path, *, root: Path | None = None,
                               database: Path | None = None, expected_snapshot_sha256: str | None = None,
                               publication_binding: dict[str, str] | None = None,
                               publication_check: Callable[[], None] | None = None,
                               preflight_receipt: ScopedBuildPreflightReceipt | None = None,
                               embedder: LocalE5Embedder | None = None) -> dict[str, Any]:
    """Fence cooperating catalog imports throughout the publication worker."""
    from ..catalog.scoped_snapshot import _CatalogDatabaseBusy, _catalog_database_lease

    repo = _runtime_workspace_root() if root is None else root.resolve(strict=True)
    catalog = (_governance_database_path(root=repo) if database is None else database).resolve(strict=True)
    info = catalog.stat()
    try:
        with _catalog_database_lease(catalog, {"device": info.st_dev, "inode": info.st_ino}) as lease_check:
            return _publish_scoped_generations_locked(snapshot_path, root=repo, database=catalog,
                expected_snapshot_sha256=expected_snapshot_sha256, publication_binding=publication_binding,
                publication_check=publication_check, preflight_receipt=preflight_receipt,
                lease_check=lease_check, embedder=embedder)
    except _CatalogDatabaseBusy:
        result = {"schema": "newera-scoped-index-publication-v1", "status": "busy_not_started",
                  "committed": False, "training_eligibility": "not_evaluated"}
        if (isinstance(publication_binding, dict) and set(publication_binding) == {"run_id", "intent_sha256", "snapshot_sha256"}
                and publication_binding.get("snapshot_sha256") == expected_snapshot_sha256):
            result["job_binding"] = publication_binding
        return result


def _publish_scoped_generations_locked(snapshot_path: Path, *, root: Path | None = None,
                                      database: Path | None = None, expected_snapshot_sha256: str | None = None,
                                      publication_binding: dict[str, str] | None = None,
                                      publication_check: Callable[[], None] | None = None,
                                      preflight_receipt: ScopedBuildPreflightReceipt | None = None,
                                      lease_check: Callable[[], None],
                                      embedder: LocalE5Embedder | None = None) -> dict[str, Any]:
    """Build and atomically activate a small registered local audit scope.

    A committed SQLite activation cannot be atomic with registry files or the
    later report write. A failed final recheck is reported as uncertain.
    """
    from ..catalog.scoped_snapshot import build_scoped_snapshot
    from ..jobs.supervisor import _read_regular_input
    from .symbol_eval import _scope

    root = _runtime_workspace_root() if root is None else root.resolve(strict=True)
    database = _governance_database_path(root=root) if database is None else database.resolve(strict=True)
    payload = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
    snapshot_digest = hashlib.sha256(payload).hexdigest()
    if (expected_snapshot_sha256 is not None and (not isinstance(expected_snapshot_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_snapshot_sha256)
            or snapshot_digest != expected_snapshot_sha256)):
        raise PermissionError("publication snapshot differs from its bound digest")
    if publication_binding is not None and (not isinstance(publication_binding, dict)
            or publication_binding.get("snapshot_sha256") != snapshot_digest
            or expected_snapshot_sha256 != snapshot_digest):
        raise PermissionError("publication binding does not match the bound snapshot")
    snapshot = json.loads(payload)
    scope = snapshot.get("scope", {})
    if (not isinstance(scope.get("record_ids"), list)
            or not 1 <= len(scope["record_ids"]) <= _PERSISTENT_BUILD_MAX_RECORDS
            or not isinstance(scope.get("dataset_ids"), list) or len(scope["dataset_ids"]) != 1):
        raise PermissionError(f"persistent build requires 1-{_PERSISTENT_BUILD_MAX_RECORDS} audit/train records in one dataset")
    lease_check()
    if preflight_receipt is None:
        report = preflight_scoped_build(snapshot_path, root=root, database=database)
    else:
        if (not isinstance(preflight_receipt, ScopedBuildPreflightReceipt)
                or preflight_receipt._seal is not _SCOPED_PREFLIGHT_RECEIPT_SEAL
                or preflight_receipt.snapshot_sha256 != snapshot_digest
                or preflight_receipt.record_ids != tuple(scope["record_ids"])):
            raise PermissionError("scoped build preflight receipt differs from the publication snapshot")
        report = preflight_receipt.report
    _require_build_preflight(report, scope["record_ids"], snapshot_digest)
    if _read_regular_input(snapshot_path, 4 * 1024 * 1024) != payload:
        raise PermissionError("publication snapshot changed during preflight")
    lease_check()
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.08, device)
    with GovernanceStore(database, read_only=True) as source:
        decisions, ids = _scope(root, database, snapshot, source)
        metadata = source.searchable_records(set(scope["dataset_ids"]), record_ids=ids)
        if len(metadata) != len(ids) or any(_index_language(row) not in {"python", "rust", "cpp", "text"} for row in metadata):
            raise PermissionError("persistent build requires supported authorized code or document records")
        config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
        if embedder is None:
            embedder = LocalE5Embedder(_snapshot_model_path(snapshot["model_path"], root=root),
                                       model_revision=config["revision"],
                                       device="cuda:0", batch_size=2)
        elif (not isinstance(embedder, LocalE5Embedder) or str(embedder.device) != str(device)
              or not embedder.model_revision.startswith(snapshot["model_revision"] + "+sha256:")):
            raise PermissionError("reused encoder must match the snapshotted model and ROCm cuda:0")
        if not embedder.model_revision.startswith(snapshot["model_revision"] + "+sha256:"):
            raise PermissionError("encoder does not match the snapshotted model revision")
        embedder.enable_device_telemetry()
        torch.cuda.reset_peak_memory_stats(device)
        generations: dict[str, str] = {}
        reused_lexical: list[str] = []
        reused_dense: list[str] = []
        lease_check()
        with GovernanceStore(database) as store:
            for row in metadata:
                lease_check()
                lexical = stage_code_generation(store, record_id=row["id"], dataset_id=row["dataset_id"],
                    decisions=decisions, language=_index_language(row),
                    count_tokens=lambda text: len(embedder._tokenizer("passage: " + text, truncation=False)["input_ids"]),
                    tokenizer_fingerprint="model:" + embedder.model_revision, max_tokens=512, overlap_chars=120,
                    on_reuse=lambda: reused_lexical.append(row["id"]), stage_retained=True)
                state = store.connection.execute("SELECT state FROM product_lexical_generations WHERE id=?", (lexical,)).fetchone()[0]
                if state == "building":
                    verify_code_generation(store, lexical, decisions=decisions)
                dense = stage_dense_generation(store, lexical, decisions=decisions, embedder=embedder,
                                               batch_size=8, max_chunks=_PERSISTENT_BUILD_MAX_CHUNKS_PER_RECORD,
                                               on_reuse=lambda: reused_dense.append(row["id"]),
                                               staging_retained=row["id"] in reused_lexical)
                state = store.connection.execute("SELECT state FROM product_dense_generations WHERE id=?", (dense,)).fetchone()[0]
                if state == "building":
                    verify_dense_generation(store, dense, decisions=decisions,
                                            staging_retained=row["id"] in reused_lexical)
                generations[row["id"]] = dense
            def precommit_check() -> None:
                lease_check()
                # The catalog lease prevents cooperating writes while the batch is staged.
                # Rebuild the full authorization projection once at the commit fence instead
                # of rescanning the entire corpus before and after every record. Staged rows
                # remain inactive until this fresh, snapshot-bound check passes.
                _scope(root, database, snapshot, source)
                if _read_regular_input(snapshot_path, 4 * 1024 * 1024) != payload:
                    raise PermissionError("publication snapshot changed before commit")
                if publication_check is not None:
                    publication_check()
            publication_id = activate_scoped_hybrid_generations(
                store, snapshot, generations, decisions=decisions,
                precommit_check=precommit_check, publication_binding=publication_binding,
                retained=frozenset(reused_lexical))
            telemetry = embedder.device_execution_report()
            peak = int(torch.cuda.max_memory_allocated(device))
            try:
                lease_check()
                current = build_scoped_snapshot(root, database, dataset_ids=scope["dataset_ids"], record_ids=ids)
                _scope(root, database, current, source)
                if {item["record_id"]: item["generation_id"] for item in current["dense_generations"]} != generations:
                    raise PermissionError("published dense pointers differ from the requested scope")
            except Exception as error:
                return {"schema": "newera-scoped-index-publication-v1", "status": "uncertain",
                        "committed": True, "reason_type": type(error).__name__, "source_snapshot_id": snapshot["snapshot_id"],
                        "publication_id": publication_id, "dense_generations": generations,
                        "telemetry": telemetry, "peak_allocated_bytes": peak}
    work = {"reused_lexical": reused_lexical, "reused_dense": reused_dense,
            "rebuilt_lexical": sorted(set(generations) - set(reused_lexical)),
            "rebuilt_dense": sorted(set(generations) - set(reused_dense))}
    return {"schema": "newera-scoped-index-publication-v1", "status": "pass", "committed": True,
            "source_snapshot_id": snapshot["snapshot_id"], "published_snapshot": current,
            "publication_id": publication_id,
            "dense_generations": generations, "telemetry": telemetry, "peak_allocated_bytes": peak,
            "index_work": work,
            "purpose": "audit_content_review", "split": "train", "training_eligibility": "not_evaluated"}


def inspect_scoped_index_publications(snapshot_path: Path, *, root: Path | None = None,
                                      database: Path | None = None,
                                      expected_job_binding: dict[str, str] | None = None) -> dict[str, Any]:
    """Observe receipts and active pointers for a source snapshot without mutating or retrying work.

    Absence is only an observation: a worker may still commit later. Current
    authorization is checked against a newly constructed scope because the
    original snapshot's active pointers legitimately change after publication.
    """
    from ..catalog.scoped_snapshot import build_scoped_snapshot
    from ..jobs.supervisor import _read_regular_input
    from .symbol_eval import _scope

    root = _runtime_workspace_root() if root is None else root.resolve(strict=True)
    database = _governance_database_path(root=root) if database is None else database.resolve(strict=True)
    raw = _read_regular_input(snapshot_path, 4 * 1024 * 1024)
    if expected_job_binding is not None and (not isinstance(expected_job_binding, dict)
            or set(expected_job_binding) != {"run_id", "intent_sha256", "snapshot_sha256"}
            or not isinstance(expected_job_binding["run_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", expected_job_binding["run_id"])
            or any(not isinstance(expected_job_binding[key], str) or not re.fullmatch(r"[0-9a-f]{64}", expected_job_binding[key])
                   for key in ("intent_sha256", "snapshot_sha256"))
            or expected_job_binding["snapshot_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise PermissionError("invalid expected publication job binding")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or snapshot.get("schema") != "newera-scoped-audit-snapshot-v1":
        raise ValueError("invalid source snapshot")
    core = {key: value for key, value in snapshot.items() if key not in {"snapshot_id", "created_at_utc"}}
    if stable_id("snapshot", core) != snapshot.get("snapshot_id"):
        raise PermissionError("source snapshot identity is invalid")
    scope = snapshot.get("scope")
    if (not isinstance(scope, dict) or scope.get("purpose") != "audit_content_review" or scope.get("split") != "train"
            or not isinstance(scope.get("dataset_ids"), list) or len(scope["dataset_ids"]) != 1
            or not isinstance(scope.get("record_ids"), list)
            or not 1 <= len(scope["record_ids"]) <= _PERSISTENT_BUILD_MAX_RECORDS
            or any(not isinstance(value, str) or not value for value in scope["dataset_ids"] + scope["record_ids"])
            or len(set(scope["record_ids"])) != len(scope["record_ids"])):
        raise PermissionError("source snapshot is not a bounded audit/train scope")
    current = build_scoped_snapshot(root, database, dataset_ids=scope["dataset_ids"], record_ids=scope["record_ids"])
    with GovernanceStore(database, read_only=True) as store:
        _scope(root, database, current, store)
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        receipts = store.connection.execute(
            "SELECT id,target_mapping_json,state FROM product_index_publications WHERE source_snapshot_id=? ORDER BY id LIMIT ?",
            (snapshot["snapshot_id"], _PERSISTENT_BUILD_MAX_RECORDS + 1)).fetchall()
        if len(receipts) > _PERSISTENT_BUILD_MAX_RECORDS:
            raise ValueError("too many publications for one source snapshot")
        has_bindings = bool(store.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                                     "AND name='product_index_publication_jobs'").fetchone())
        publications = []
        for receipt in receipts:
            targets = json.loads(receipt["target_mapping_json"])
            if (not isinstance(targets, dict) or set(targets) != set(scope["record_ids"])
                    or any(not isinstance(value, str) or not value for value in targets.values())
                    or receipt["id"] != stable_id("index-publication", {
                        "snapshot_id": snapshot["snapshot_id"], "target_generations": targets})
                    or receipt["state"] != "committed"):
                raise PermissionError("index publication receipt is inconsistent")
            matching = 0
            for record_id, dense_id in targets.items():
                pair = store.connection.execute(
                    "SELECT d.lexical_generation_id,g.record_id,da.generation_id,la.generation_id "
                    "FROM product_dense_generations d JOIN product_lexical_generations g ON g.id=d.lexical_generation_id "
                    "LEFT JOIN product_dense_active da ON da.record_id=g.record_id "
                    "LEFT JOIN product_lexical_active la ON la.record_id=g.record_id WHERE d.id=?", (dense_id,)).fetchone()
                if pair is None or pair[1] != record_id:
                    raise PermissionError("index publication generation is inconsistent")
                matching += pair[2] == dense_id and pair[3] == pair[0]
            item = {"publication_id": receipt["id"], "state": "committed",
                    "active_pairs": matching, "record_count": len(targets),
                    "active_status": "all_match" if matching == len(targets) else "changed_or_missing"}
            if expected_job_binding is not None:
                link = (store.connection.execute("SELECT run_id,intent_sha256,snapshot_sha256 "
                        "FROM product_index_publication_jobs WHERE publication_id=?", (receipt["id"],)).fetchone()
                        if has_bindings else None)
                expected = tuple(expected_job_binding[key] for key in ("run_id", "intent_sha256", "snapshot_sha256"))
                item["job_binding"] = "matched" if link is not None and tuple(link) == expected else "not_matched"
            publications.append(item)
        _scope(root, database, current, store)
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("index data changed during publication inspection")
    if _read_regular_input(snapshot_path, 4 * 1024 * 1024) != raw:
        raise PermissionError("source snapshot changed during publication inspection")
    return {"schema": "newera-index-publication-observation-v1", "source_snapshot_id": snapshot["snapshot_id"],
            "source_snapshot_sha256": hashlib.sha256(raw).hexdigest(), "publications": publications,
            "observation": "receipts_found" if publications else "no_receipt_observed",
            "worker_liveness": "not_checked", "vector_integrity": "not_checked",
            "training_eligibility": "not_evaluated", "validity": "point_in_time_not_reserved"}


def scoped_query_coverage(store: GovernanceStore, snapshot: dict[str, Any], *, decisions: list[AccessDecision],
                          returned_hits: int, limit: int, source_path: str | None = None,
                          source_family: str | None = None,
                          exclude_record_ids: list[str] | None = None,
                          exclude_source_ids: list[str] | None = None,
                          include_record_ids: list[str] | None = None) -> dict[str, Any]:
    """Describe the authorized indexed scope, not coverage of the whole corpus."""
    from ..catalog.scoped_snapshot import SCOPED_QUERY_MAX_RECORDS
    from ..search.symbol import (source_exclusion_applies, source_path_matches, validate_excluded_record_ids,
                                 validate_excluded_source_ids, validate_included_record_ids,
                                 validate_source_family, validate_source_path)

    if source_path is not None:
        validate_source_path(source_path)
    if source_family is not None:
        validate_source_family(source_family)
    exclusions = set(validate_excluded_record_ids(exclude_record_ids if exclude_record_ids is not None else []))
    source_exclusions = set(validate_excluded_source_ids(exclude_source_ids if exclude_source_ids is not None else []))
    inclusions = set(validate_included_record_ids(include_record_ids)) if include_record_ids is not None else None
    scope = snapshot.get("scope", {})
    ids = scope.get("record_ids") if isinstance(scope, dict) else None
    datasets = scope.get("dataset_ids") if isinstance(scope, dict) else None
    if (not isinstance(ids, list) or not ids or len(ids) > SCOPED_QUERY_MAX_RECORDS
            or any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids)
            or not isinstance(datasets, list) or not datasets
            or any(not isinstance(item, str) or not item for item in datasets)
            or any(isinstance(v, bool) or not isinstance(v, int) for v in (returned_hits, limit))
            or not 1 <= limit <= 100 or not 0 <= returned_hits <= limit):
        raise ValueError("invalid scope or result counts for coverage")
    if not exclusions.issubset(ids):
        raise ValueError("excluded records must belong to the snapshot scope")
    if inclusions is not None and (not inclusions.issubset(ids) or inclusions.intersection(exclusions)):
        raise ValueError("included records must belong to the snapshot scope and not be excluded")
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    generation = store.generation()
    version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    if generation != snapshot.get("governance_database", {}).get("generation"):
        raise PermissionError("coverage snapshot generation is stale")
    lexical_map = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
    dense_map = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
    if set(lexical_map) != set(ids) or set(dense_map) != set(ids):
        raise PermissionError("coverage snapshot index scope is incomplete")
    lexical_chunks = dense_chunks = whitespace_chunks = 0
    searched_records = searched_vectors = excluded_records = source_excluded_records = 0
    represented_datasets: set[str] = set()
    seen_sources: set[str] = set()
    for record_id in ids:
        authorization = allowed.get(record_id)
        if authorization is None or authorization[0] not in datasets or authorization[1] != "train":
            raise PermissionError("coverage scope is not fully authorized")
        represented_datasets.add(authorization[0])
        pair = store.connection.execute(
            "SELECT l.generation_id AS lexical,d.generation_id AS dense,g.expected_count "
            "FROM product_lexical_active l JOIN product_dense_active d ON d.record_id=l.record_id "
            "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
            "WHERE l.record_id=? AND g.state='active'", (record_id,)).fetchone()
        if pair is None or pair["lexical"] != lexical_map[record_id] or pair["dense"] != dense_map[record_id]:
            raise PermissionError("coverage active index changed")
        chunks = store.connection.execute("SELECT content FROM product_lexical_chunks WHERE generation_id=? LIMIT 4097",
                                          (pair["lexical"],)).fetchall()
        vector_count = store.connection.execute("SELECT count(*) FROM product_dense_vectors WHERE generation_id=?",
                                                (pair["dense"],)).fetchone()[0]
        empty_count = sum(not row["content"].strip() for row in chunks)
        if (len(chunks) > 4096 or vector_count != pair["expected_count"]
                or vector_count != len(chunks) - empty_count):
            raise ValueError("coverage index inventory is inconsistent")
        lexical_chunks += len(chunks)
        dense_chunks += vector_count
        whitespace_chunks += empty_count
        source = store.connection.execute("SELECT metadata_json FROM records WHERE id=? AND revoked=0",
                                          (record_id,)).fetchone()
        if source is None:
            raise PermissionError("coverage source is missing")
        metadata = json.loads(source["metadata_json"])
        source_excluded = source_exclusion_applies(metadata, source_exclusions)
        if source_exclusions:
            seen_sources.add(metadata["source_id"])
        source_excluded_records += int(source_excluded)
        excluded_records += int(record_id in exclusions or source_excluded)
        if ((inclusions is None or record_id in inclusions) and record_id not in exclusions and not source_excluded
                and (source_path is None or source_path_matches(
                    source_path, metadata.get("record_id"), metadata.get("source_url")))
                and (source_family is None or metadata.get("source_family") == source_family)):
            searched_records += 1
            searched_vectors += vector_count
    if not source_exclusions.issubset(seen_sources):
        raise ValueError("excluded source IDs must belong to the snapshot scope")
    if (store.generation() != generation or store.connection.execute("PRAGMA data_version").fetchone()[0] != version
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed):
        raise PermissionError("coverage scope changed during inspection")
    return {"scope": "explicit_authorized_audit_train_records", "record_count": len(ids),
            "dataset_count": len(represented_datasets), "lexical_chunks": lexical_chunks,
            "dense_vectors": dense_chunks, "whitespace_chunks_without_vector": whitespace_chunks,
            "source_path_filter_applied": source_path is not None,
            "source_family_filter_applied": source_family is not None,
            "excluded_record_count": excluded_records,
            "source_excluded_record_count": source_excluded_records,
            "record_inclusion_filter_applied": inclusions is not None,
            "included_record_count": len(inclusions) if inclusions is not None else None,
            "searched_record_count": searched_records,
            "searched_dense_vectors": searched_vectors,
            "dense_candidates_limit": 50, "lexical_per_record_limit": 8, "result_limit": limit,
            "returned_chunks": returned_hits, "result_limit_reached": returned_hits == limit,
            "catalog_coverage": "not_evaluated", "training_eligibility": "not_evaluated"}


def _read_query_input(path: Path, maximum: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise PermissionError("query input must be a regular file")
        data = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if len(data) > maximum:
        raise ValueError("query input exceeds its size limit")
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)  # noqa: E731
    if identity(before) != identity(after) or len(data) != before.st_size:
        raise PermissionError("query input changed during read")
    return data


def query_published_scope(snapshot_path: Path, request_path: Path, *, input_digests: str | None = None) -> dict[str, Any]:
    """Query published local audit indexes after revalidating source files and grants."""
    from .symbol_eval import _scope
    from ..search.fusion import group_returned_evidence
    from ..search.service import open_request_store

    root, database = _query_runtime_roots()
    snapshot_bytes = _read_query_input(snapshot_path, 4 * 1024 * 1024)
    request_bytes = _read_query_input(request_path, 1024 * 1024)
    if input_digests is not None:
        if (not isinstance(input_digests, str) or not re.fullmatch(r"[0-9a-f]{64}:[0-9a-f]{64}", input_digests)
                or input_digests != hashlib.sha256(request_bytes).hexdigest() + ":" + hashlib.sha256(snapshot_bytes).hexdigest()):
            raise PermissionError("query or snapshot bytes changed after intent verification")
    snapshot, request = json.loads(snapshot_bytes), json.loads(request_bytes)
    if (not isinstance(snapshot, dict) or not isinstance(request, dict) or set(request) - {"query", "limit", "source_path", "source_family", "include_graph", "domain_query_view", "exclude_record_ids", "exclude_source_ids", "max_chunks_per_record", "include_record_ids", "expected_snapshot_id", "prefer_definition_headers", "prefer_lexical_dense_consensus", "retrieval_alias", "unique_alias_lexical", "han_path_hint", "tantivy_recall"}
            or not isinstance(request.get("query"), str) or not request["query"].strip()):
        raise ValueError("request requires a query and optional limit")
    if "expected_snapshot_id" in request and (not isinstance(request["expected_snapshot_id"], str)
            or not 1 <= len(request["expected_snapshot_id"]) <= 512
            or request["expected_snapshot_id"] != snapshot.get("snapshot_id")):
        raise PermissionError("query request does not match the expected snapshot")
    from ..search.symbol import (validate_excluded_record_ids, validate_excluded_source_ids,
                                 validate_included_record_ids, validate_source_family, validate_source_path)

    tantivy_recall = request.get("tantivy_recall", False)
    if type(tantivy_recall) is not bool:
        raise ValueError("tantivy_recall must be boolean")
    tantivy_receipt: dict[str, Any] = {}
    include_graph = request.get("include_graph", False)
    if not isinstance(include_graph, bool):
        raise ValueError("include_graph must be boolean")
    domain_query_view = request.get("domain_query_view", False)
    if not isinstance(domain_query_view, bool):
        raise ValueError("domain_query_view must be boolean")
    retrieval_alias = request.get("retrieval_alias")
    if "retrieval_alias" in request and (not isinstance(retrieval_alias, str) or not retrieval_alias.strip()
            or len(retrieval_alias) > 512 or retrieval_alias == request["query"] or domain_query_view):
        raise ValueError("retrieval_alias must be a distinct bounded query without domain_query_view")
    unique_alias_lexical = request.get("unique_alias_lexical", False)
    if not isinstance(unique_alias_lexical, bool) or (unique_alias_lexical and retrieval_alias is None):
        raise ValueError("unique_alias_lexical requires a retrieval alias")
    han_path_hint = request.get("han_path_hint", False)
    if not isinstance(han_path_hint, bool) or (han_path_hint and len(request["query"]) > 512):
        raise ValueError("han_path_hint requires a boolean and query of at most 512 characters")
    source_path = request.get("source_path")
    source_family = request.get("source_family")
    if "source_family" in request:
        validate_source_family(source_family)
    exclusions = validate_excluded_record_ids(request.get("exclude_record_ids", []))
    inclusions = validate_included_record_ids(request["include_record_ids"]) if "include_record_ids" in request else None
    if inclusions is not None and set(inclusions).intersection(exclusions):
        raise ValueError("included records must not be excluded")
    source_exclusions = validate_excluded_source_ids(request.get("exclude_source_ids", []))
    max_chunks_per_record = request.get("max_chunks_per_record")
    if "max_chunks_per_record" in request and (isinstance(max_chunks_per_record, bool)
            or not isinstance(max_chunks_per_record, int) or not 1 <= max_chunks_per_record <= 10):
        raise ValueError("max_chunks_per_record must be in [1,10]")
    prefer_definition_headers = request.get("prefer_definition_headers", False)
    if not isinstance(prefer_definition_headers, bool) or (prefer_definition_headers and max_chunks_per_record != 1):
        raise ValueError("prefer_definition_headers requires max_chunks_per_record=1")
    prefer_lexical_dense_consensus = request.get("prefer_lexical_dense_consensus", False)
    if not isinstance(prefer_lexical_dense_consensus, bool) or (prefer_lexical_dense_consensus and max_chunks_per_record != 1):
        raise ValueError("prefer_lexical_dense_consensus requires max_chunks_per_record=1")
    if "source_path" in request:
        validate_source_path(source_path)
    limit = request.get("limit", 10)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("query result limit must be in [1,100]")
    retrieval_policy = RetrievalPolicy.named_profile(
        "scoped_code", candidate_budget=max(50, limit), result_limit=limit, lexical_per_record_budget=8,
    )
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with open_request_store(database) as store:
        decisions, _ = _scope(root, database, snapshot, store)
        config_path = current_runtime_context().resolve_project_path("project/configs/data/governance_rag_models.json")
        config = json.loads(config_path.read_bytes())["embedding"]
        embedder = LocalE5Embedder(_snapshot_model_path(snapshot["model_path"]), model_revision=config["revision"],
                                   device="cuda:0", batch_size=2)
        embedder.enable_device_telemetry()
        hits = search_scoped_hybrid_generations(store, snapshot, request["query"], decisions=decisions,
                                                embedder=embedder, limit=limit, source_path=source_path,
                                                source_family=source_family,
                                                domain_query_view=domain_query_view, exclude_record_ids=exclusions,
                                                exclude_source_ids=source_exclusions,
                                                max_chunks_per_record=max_chunks_per_record, include_record_ids=inclusions,
                                                retrieval_policy=retrieval_policy,
                                                prefer_definition_headers=prefer_definition_headers,
                                                prefer_lexical_dense_consensus=prefer_lexical_dense_consensus,
                                                retrieval_alias=retrieval_alias, unique_alias_lexical=unique_alias_lexical,
                                                han_path_hint=han_path_hint, tantivy_recall=tantivy_recall,
                                                _tantivy_receipt=tantivy_receipt)
        telemetry = embedder.device_execution_report()
        coverage = scoped_query_coverage(store, snapshot, decisions=decisions, returned_hits=len(hits), limit=limit,
                                         source_path=source_path, source_family=source_family,
                                         exclude_record_ids=exclusions,
                                         exclude_source_ids=source_exclusions, include_record_ids=inclusions)
        record_view = group_returned_evidence(hits)
        graph = None
        if include_graph:
            from ..graph.projection import project_scoped_index_graph

            graph = project_scoped_index_graph(store, hits, snapshot=snapshot, decisions=decisions)
        _scope(root, database, snapshot, store)
        record_ids = snapshot["scope"]["record_ids"]
        implementation = snapshot.get("implementation_binding")
        if implementation is not None and (not isinstance(implementation, dict)
                or implementation.get("schema") != "newera-governance-implementation-manifest-v1"
                or not isinstance(implementation.get("implementation_version"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", str(implementation.get("sha256", "")))):
            raise PermissionError("snapshot implementation binding is malformed")
        runtime_binding = {
            "schema": "newera-query-runtime-binding-v1",
            "python_version": platform.python_version(),
            "implementation_manifest_state": (
                "verified" if implementation is not None else
                "workspace_unpinned" if "implementation_binding" in snapshot else
                "legacy_snapshot_unversioned"
            ),
            "implementation_manifest": implementation,
        }
        receipt_versions = {
            "api": "newera-governance-query-api-v1",
            "result_schema": "newera-published-hybrid-query-v1",
            "retrieval_policy_schema": retrieval_policy.schema_version,
        }
        if tantivy_recall:
            from .tantivy_recall import with_sparse_branch

            retrieval_policy = with_sparse_branch(retrieval_policy)
        effective_config = {
            "receipt_versions": receipt_versions,
            "runtime_binding": runtime_binding,
            "retrieval_policy": retrieval_policy.to_dict(),
            "retrieval_policy_sha256": retrieval_policy.sha256,
            "embedding_model_revision": config["revision"],
            "limit": limit,
            "domain_query_view": domain_query_view,
            "include_graph": include_graph,
            "source_path_sha256": hashlib.sha256(source_path.encode()).hexdigest() if source_path else None,
            "source_family": source_family,
            "exclude_record_ids_sha256": hashlib.sha256(json.dumps(
                sorted(exclusions), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "exclude_source_ids_sha256": hashlib.sha256(json.dumps(
                sorted(source_exclusions), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "include_record_ids_sha256": hashlib.sha256(json.dumps(
                sorted(inclusions) if inclusions is not None else None, ensure_ascii=False,
                separators=(",", ":")).encode("utf-8")).hexdigest(),
            "max_chunks_per_record": max_chunks_per_record,
            "prefer_definition_headers": prefer_definition_headers,
            "prefer_lexical_dense_consensus": prefer_lexical_dense_consensus,
            "retrieval_alias_sha256": hashlib.sha256(retrieval_alias.encode()).hexdigest() if retrieval_alias else None,
            "unique_alias_lexical": unique_alias_lexical,
            "han_path_hint": han_path_hint,
            **({"supplemental_retrieval": tantivy_receipt} if tantivy_recall else {}),
        }
        binding = {
            "route_id": "governed_product_scoped_hybrid_v1",
            "effective_config": effective_config,
            "index_kind": ("scoped_generation_fts_plus_dense_and_tantivy" if tantivy_recall
                           else "scoped_generation_fts_plus_dense"),
            "corpus_scope": {
                "snapshot_id": snapshot["snapshot_id"],
                "record_count": len(record_ids),
                "record_ids_sha256": hashlib.sha256(json.dumps(
                    sorted(record_ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
                "catalog_generation": snapshot["governance_database"]["generation"],
            },
            "aggregation_kind": "chunk_branch_fusion_then_chunk_rank_and_record_projection",
            "product_entrypoint": "product.index.dense_check.query_published_scope",
            "qrels_filtering": "not_applicable; governed audit query has no relevance labels",
        }
        binding["implementation_binding_sha256"] = hashlib.sha256(json.dumps(
            binding, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()
        return {"schema": "newera-published-hybrid-query-v1", "status": "pass", "coverage": coverage,
                **binding,
                "domain_query_view_requested": domain_query_view,
                "max_chunks_per_record": max_chunks_per_record,
                "prefer_definition_headers_requested": prefer_definition_headers,
                "prefer_lexical_dense_consensus_requested": prefer_lexical_dense_consensus,
                "unique_alias_lexical_requested": unique_alias_lexical,
                "han_path_hint_requested": han_path_hint,
                "retrieval_alias_sha256": hashlib.sha256(retrieval_alias.encode()).hexdigest() if retrieval_alias else None,
                "excluded_record_ids_sha256": hashlib.sha256(json.dumps(sorted(exclusions), ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8")).hexdigest(),
                "excluded_source_ids_sha256": hashlib.sha256(json.dumps(sorted(source_exclusions), ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8")).hexdigest(),
                "graph": graph,
                "snapshot_id": snapshot["snapshot_id"], "purpose": "audit_content_review", "split": "train",
                "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
                "query_sha256": hashlib.sha256(request["query"].encode()).hexdigest(), "hits": hits,
                "records": record_view, "record_view_scope": "returned_chunks_only",
                "telemetry": telemetry, "training_eligibility": "not_evaluated"}


_QUERY_RECEIPTS = """CREATE TABLE IF NOT EXISTS product_query_publications (
 id TEXT PRIMARY KEY, output_path TEXT NOT NULL, snapshot_json TEXT NOT NULL,
 result_sha256 TEXT NOT NULL, state TEXT NOT NULL
 CHECK(state IN ('prepared','published','uncertain','invalidated')), created_at TEXT NOT NULL)"""


def _query_receipt_connection(database: Path, *, timeout: float = 5) -> sqlite3.Connection:
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True, timeout=timeout)
    try:
        _initialize_query_receipts(connection)
    except BaseException:
        connection.close()
        raise
    return connection


def _initialize_query_receipts(connection: sqlite3.Connection) -> None:
    connection.execute(_QUERY_RECEIPTS)
    connection.execute("""CREATE TABLE IF NOT EXISTS product_query_staging (
        id TEXT PRIMARY KEY, output_path TEXT NOT NULL, stage_path TEXT NOT NULL, lock_path TEXT NOT NULL,
        lock_dev INTEGER NOT NULL, lock_ino INTEGER NOT NULL, stage_dev INTEGER, stage_ino INTEGER,
        state TEXT NOT NULL CHECK(state IN ('reserved','writing','cleaned')), created_at TEXT NOT NULL)""")
    connection.execute("""CREATE TRIGGER IF NOT EXISTS product_query_staging_guard
        BEFORE UPDATE ON product_query_staging WHEN
        old.id IS NOT new.id OR old.output_path IS NOT new.output_path OR old.stage_path IS NOT new.stage_path
        OR old.lock_path IS NOT new.lock_path OR old.lock_dev IS NOT new.lock_dev OR old.lock_ino IS NOT new.lock_ino
        OR old.created_at IS NOT new.created_at
        OR NOT ((old.state='reserved' AND new.state='writing' AND old.stage_dev IS NULL AND old.stage_ino IS NULL
                 AND new.stage_dev IS NOT NULL AND new.stage_ino IS NOT NULL)
                OR (old.state IN ('reserved','writing') AND new.state='cleaned'
                    AND old.stage_dev IS new.stage_dev AND old.stage_ino IS new.stage_ino))
        BEGIN SELECT RAISE(ABORT,'invalid query staging transition'); END""")
    connection.execute("""CREATE TRIGGER IF NOT EXISTS product_query_staging_no_delete
        BEFORE DELETE ON product_query_staging BEGIN SELECT RAISE(ABORT,'query staging records cannot be deleted'); END""")
    connection.execute("CREATE INDEX IF NOT EXISTS product_query_publications_state "
                       "ON product_query_publications(state)")
    connection.execute("""CREATE TRIGGER IF NOT EXISTS product_query_receipt_update_guard
        BEFORE UPDATE ON product_query_publications WHEN
        old.id IS NOT new.id OR old.output_path IS NOT new.output_path
        OR old.snapshot_json IS NOT new.snapshot_json OR old.result_sha256 IS NOT new.result_sha256
        OR old.created_at IS NOT new.created_at OR (old.state='invalidated' AND new.state!='invalidated')
        BEGIN SELECT RAISE(ABORT,'query receipt identity or terminal state is immutable'); END""")
    connection.execute("""CREATE TRIGGER IF NOT EXISTS product_query_receipt_no_delete
        BEFORE DELETE ON product_query_publications
        BEGIN SELECT RAISE(ABORT,'query receipts cannot be deleted'); END""")
    install_query_pointer_invalidators(connection)
    connection.commit()


def _read_query_output(path: Path) -> tuple[bytes, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 8 * 1024 * 1024:
            raise ValueError("query output is not a bounded private regular file")
        digest = hashlib.sha256()
        total = 0
        blocks = []
        with os.fdopen(fd, "rb", closefd=False) as stream:
            for block in iter(lambda: stream.read(65536), b""):
                total += len(block)
                if total > 8 * 1024 * 1024:
                    raise ValueError("query output exceeds its size limit")
                digest.update(block)
                blocks.append(block)
        after = os.fstat(fd)
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("query output changed during verification")
        if not os.path.samestat(after, path.lstat()):
            raise ValueError("query output was replaced during verification")
        return b"".join(blocks), digest.hexdigest()
    finally:
        os.close(fd)


def _query_output_digest(path: Path) -> str:
    return _read_query_output(path)[1]


def _fsync_directory(path: Path) -> None:
    """Persist directory entry changes before their SQLite state is committed."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_scoped_query_result(destination: Path, result: dict[str, Any], snapshot_path: Path, *,
                                root: Path | None = None) -> str:
    """Reserve a durable intent, then publish under a scoped authorization fence."""
    from .symbol_eval import _scope

    root, database = _query_runtime_roots(root)
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or snapshot.get("snapshot_id") != result.get("snapshot_id"):
        raise PermissionError("query result and publication snapshot differ")
    destination = destination.parent.resolve(strict=True) / destination.name
    publication_id = uuid.uuid4().hex
    result = {**result, "publication_id": publication_id}
    temporary = destination.parent / f".newera-query-{publication_id}.pending"
    lock_path = destination.parent / f".newera-query-{publication_id}.lock"
    linked = tracked = False
    lock_fd: int | None = None
    stage_fd: int | None = None
    stage_identity: os.stat_result | None = None
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(lock_path, flags, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        lock_identity = os.fstat(lock_fd)
        _fsync_directory(destination.parent)
        with closing(_query_receipt_connection(database)) as fence:
            fence.execute("INSERT INTO product_query_staging VALUES(?,?,?,?,?,?,?,?,?,?)",
                          (publication_id, str(destination), str(temporary), str(lock_path), lock_identity.st_dev,
                           lock_identity.st_ino, None, None, "reserved", datetime.now(UTC).isoformat()))
            fence.commit()
            tracked = True
        stage_fd = os.open(temporary, flags, 0o600)
        stage_identity = os.fstat(stage_fd)
        _fsync_directory(destination.parent)
        with closing(_query_receipt_connection(database)) as fence:
            fence.execute("UPDATE product_query_staging SET stage_dev=?,stage_ino=?,state='writing' WHERE id=?",
                          (stage_identity.st_dev, stage_identity.st_ino, publication_id))
            fence.commit()
        with os.fdopen(stage_fd, "w", encoding="utf-8") as stream:
            stage_fd = None
            json.dump(result, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        digest = _query_output_digest(temporary)
        with closing(_query_receipt_connection(database)) as fence:
            fence.execute("BEGIN IMMEDIATE")
            with GovernanceStore(database, read_only=True) as store:
                _scope(root, database, snapshot, store)
            fence.execute("INSERT INTO product_query_publications VALUES(?,?,?,?,?,?)",
                          (publication_id, str(destination), raw.decode("utf-8"), digest, "prepared",
                           datetime.now(UTC).isoformat()))
            fence.commit()
            fence.execute("BEGIN IMMEDIATE")
            try:
                with GovernanceStore(database, read_only=True) as store:
                    _scope(root, database, snapshot, store)
                    os.link(temporary, destination, follow_symlinks=False)
                    linked = True
                    _fsync_directory(destination.parent)
                    if _query_output_digest(destination) != digest:
                        raise ValueError("query output changed during publication")
                    _scope(root, database, snapshot, store)
                fence.execute("UPDATE product_query_publications SET state='published' WHERE id=?", (publication_id,))
                fence.commit()
            except BaseException:
                fence.rollback()
                raise
        return publication_id
    except BaseException:
        if linked and temporary is not None:
            try:
                if os.path.samestat(temporary.stat(), destination.lstat()):
                    destination.unlink()
                    _fsync_directory(destination.parent)
            except FileNotFoundError:
                pass
        raise
    finally:
        if stage_fd is not None:
            os.close(stage_fd)
        if lock_fd is not None:
            try:
                if stage_identity is not None:
                    try:
                        if not os.path.samestat(stage_identity, temporary.lstat()):
                            raise PermissionError("staging file identity changed")
                        temporary.unlink()
                    except FileNotFoundError:
                        pass
                elif temporary.exists():
                    raise PermissionError("unregistered staging file cannot be removed")
                _fsync_directory(destination.parent)
                if tracked:
                    with closing(_query_receipt_connection(database)) as fence:
                        fence.execute("UPDATE product_query_staging SET state='cleaned' WHERE id=?", (publication_id,))
                        fence.commit()
                if not os.path.samestat(os.fstat(lock_fd), lock_path.lstat()):
                    raise PermissionError("staging lock identity changed")
                lock_path.unlink()
                _fsync_directory(destination.parent)
            finally:
                os.close(lock_fd)


def list_query_staging(destination: Path, *, root: Path | None = None) -> dict[str, Any]:
    """List bounded unfinished staging intents for one explicit output path."""
    root, database = _query_runtime_roots(root)
    destination = destination.parent.resolve(strict=True) / destination.name
    with closing(_query_receipt_connection(database)) as conn:
        rows = conn.execute("SELECT id,state,created_at FROM product_query_staging "
                            "WHERE output_path=? AND state!='cleaned' ORDER BY rowid LIMIT 101",
                            (str(destination),)).fetchall()
    return {"schema": "newera-query-staging-list-v1", "items": [
        {"publication_id": row[0], "state": row[1], "created_at": row[2]} for row in rows[:100]],
        "truncated": len(rows) > 100}


def cleanup_query_staging(destination: Path, publication_id: str, *, root: Path | None = None) -> dict[str, Any]:
    """Remove only a registered dead publisher's matching staging inode, never the output."""
    if not isinstance(publication_id, str) or len(publication_id) != 32 or any(
        char not in "0123456789abcdef" for char in publication_id
    ):
        raise ValueError("invalid publication ID")
    root, database = _query_runtime_roots(root)
    destination = destination.parent.resolve(strict=True) / destination.name
    with closing(_query_receipt_connection(database)) as conn:
        row = conn.execute("SELECT stage_path,lock_path,lock_dev,lock_ino,stage_dev,stage_ino,state "
                           "FROM product_query_staging WHERE id=? AND output_path=?",
                           (publication_id, str(destination))).fetchone()
        if row is None:
            raise ValueError("no registered staging intent for output")
        stage_path, lock_path = Path(row[0]), Path(row[1])
        if (stage_path != destination.parent / f".newera-query-{publication_id}.pending"
                or lock_path != destination.parent / f".newera-query-{publication_id}.lock"):
            raise PermissionError("staging paths differ from their expected names")
        if row[6] == "cleaned" and not lock_path.exists():
            return {"publication_id": publication_id, "state": "already_cleaned"}
        try:
            fd = os.open(lock_path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return {"publication_id": publication_id, "state": "uncertain"}
        try:
            lock_info = os.fstat(fd)
            if not stat.S_ISREG(lock_info.st_mode) or (lock_info.st_dev, lock_info.st_ino) != (row[2], row[3]):
                return {"publication_id": publication_id, "state": "uncertain"}
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"publication_id": publication_id, "state": "busy"}
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("SELECT stage_path,lock_path,lock_dev,lock_ino,stage_dev,stage_ino,state "
                                   "FROM product_query_staging WHERE id=? AND output_path=?",
                                   (publication_id, str(destination))).fetchone()
            if current != row:
                conn.rollback()
                return {"publication_id": publication_id, "state": "uncertain"}
            try:
                staged = stage_path.lstat()
            except FileNotFoundError:
                staged = None
            if staged is not None:
                if (row[4] is None or row[5] is None or not stat.S_ISREG(staged.st_mode)
                        or (staged.st_dev, staged.st_ino) != (row[4], row[5])):
                    conn.rollback()
                    return {"publication_id": publication_id, "state": "uncertain"}
                stage_path.unlink()
            _fsync_directory(destination.parent)
            if row[6] != "cleaned":
                conn.execute("UPDATE product_query_staging SET state='cleaned' WHERE id=?", (publication_id,))
            conn.commit()
            try:
                if not os.path.samestat(lock_info, lock_path.lstat()):
                    return {"publication_id": publication_id, "state": "uncertain"}
                lock_path.unlink()
                _fsync_directory(destination.parent)
            except FileNotFoundError:
                pass
            return {"publication_id": publication_id, "state": "cleaned"}
        finally:
            os.close(fd)


_RECONCILE_BUSY_TIMEOUT_SECONDS = 30.0


def _is_sqlite_busy(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    return code is not None and (code & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def reconcile_scoped_query_result(destination: Path, *, publication_id: str | None = None,
                                  root: Path | None = None) -> dict[str, Any]:
    """Revalidate the latest intent; never expose or remove result content."""
    from .symbol_eval import _scope

    root, database = _query_runtime_roots(root)
    destination = destination.parent.resolve(strict=True) / destination.name
    try:
        fence = _query_receipt_connection(database, timeout=_RECONCILE_BUSY_TIMEOUT_SECONDS)
    except sqlite3.OperationalError as exc:
        if not _is_sqlite_busy(exc):
            raise
        return {"publication_id": publication_id, "state": "busy", "reason": "database_busy"}
    with closing(fence):
        try:
            fence.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if not _is_sqlite_busy(exc):
                raise
            return {"publication_id": publication_id, "state": "busy", "reason": "database_busy"}
        query = "SELECT id,snapshot_json,result_sha256,state FROM product_query_publications WHERE output_path=?"
        params = [str(destination)]
        if publication_id is not None:
            query += " AND id=?"
            params.append(publication_id)
        row = fence.execute(query + " ORDER BY rowid DESC LIMIT 1", params).fetchone()
        if row is None:
            raise ValueError("no query publication receipt for output")
        publication_id, snapshot_json, expected, old_state = row
        state = old_state
        reason = None
        if state != "invalidated":
            try:
                snapshot = json.loads(snapshot_json)
                with GovernanceStore(database, read_only=True) as store:
                    _scope(root, database, snapshot, store)
                    if _query_output_digest(destination) != expected:
                        raise ValueError("query output digest differs from receipt")
                    _scope(root, database, snapshot, store)
                state = "published"
            except (PermissionError, FileNotFoundError, ValueError):
                state, reason = "invalidated", "scope_or_artifact_invalid"
            except (OSError, sqlite3.Error):
                state, reason = "uncertain", "verification_unavailable"
        fence.execute("UPDATE product_query_publications SET state=? WHERE id=?", (state, publication_id))
        fence.commit()
    return {"publication_id": publication_id, "state": state, "reason": reason}


def reconcile_query_publications(*, cursor: int = 0, upper_bound: int | None = None, limit: int = 10,
                                 root: Path | None = None) -> dict[str, Any]:
    """Recheck a bounded page of query receipts without returning source content.

    Resume with both returned cursor and upper_bound. On an error the failed
    row is not advanced, so the same cursor retries it on the next invocation.
    """
    for name, value in (("cursor", cursor), ("limit", limit)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    if upper_bound is not None and (isinstance(upper_bound, bool) or not isinstance(upper_bound, int)
                                    or upper_bound < cursor):
        raise ValueError("upper_bound must be an integer at least cursor")
    root, database = _query_runtime_roots(root)
    counts = {"published": 0, "invalidated": 0, "uncertain": 0}
    try:
        with closing(_query_receipt_connection(database, timeout=_RECONCILE_BUSY_TIMEOUT_SECONDS)) as connection:
            if upper_bound is None:
                upper_bound = int(connection.execute("SELECT COALESCE(MAX(rowid),0) FROM product_query_publications").fetchone()[0])
                if cursor > upper_bound:
                    raise ValueError("cursor exceeds current receipt watermark")
            rows = connection.execute("SELECT rowid,id,output_path FROM product_query_publications "
                                      "WHERE rowid>? AND rowid<=? AND state!='invalidated' ORDER BY rowid LIMIT ?",
                                      (cursor, upper_bound, limit + 1)).fetchall()
    except sqlite3.OperationalError as exc:
        if not _is_sqlite_busy(exc):
            raise
        return {"schema": "newera-query-reconciliation-page-v1", "status": "partial",
                "upper_bound": upper_bound, "next_cursor": cursor, "has_more": True,
                "counts": counts, "failed_row": None, "reason": "database_busy"}
    failed_row = None
    next_cursor = cursor
    for rowid, publication_id, output_path in rows[:limit]:
        try:
            result = reconcile_scoped_query_result(Path(output_path), publication_id=publication_id, root=root)
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            failed_row = rowid
            break
        if result["state"] == "busy":
            failed_row = rowid
            break
        counts[result["state"]] += 1
        next_cursor = rowid
    has_more = failed_row is not None or len(rows) > limit
    status = "partial" if has_more else "needs_attention" if counts["uncertain"] else "complete"
    return {"schema": "newera-query-reconciliation-page-v1", "status": status,
            "upper_bound": upper_bound, "next_cursor": next_cursor, "has_more": has_more,
            "counts": counts, "failed_row": failed_row}


def consume_scoped_query_result(destination: Path, *, publication_id: str, root: Path | None = None) -> bytes:
    """Return the verified bytes for a published receipt under a fresh authorization fence.

    This protects the returned bytes at the time of the check, not later use or external copies.
    """
    from .symbol_eval import _scope

    if not isinstance(publication_id, str) or not publication_id:
        raise ValueError("a publication ID is required")
    root, database = _query_runtime_roots(root)
    destination = destination.parent.resolve(strict=True) / destination.name
    with closing(_query_receipt_connection(database)) as fence:
        fence.execute("BEGIN IMMEDIATE")
        row = fence.execute("SELECT snapshot_json,result_sha256,state FROM product_query_publications "
                            "WHERE output_path=? AND id=?", (str(destination), publication_id)).fetchone()
        if row is None or row[2] != "published":
            raise PermissionError("query publication is not confirmed")
        try:
            snapshot = json.loads(row[0])
            with GovernanceStore(database, read_only=True) as store:
                _scope(root, database, snapshot, store)
                payload, digest = _read_query_output(destination)
                if digest != row[1]:
                    raise ValueError("query output digest differs from receipt")
                _scope(root, database, snapshot, store)
        except (PermissionError, FileNotFoundError, ValueError) as exc:
            fence.execute("UPDATE product_query_publications SET state='invalidated' WHERE id=?", (publication_id,))
            fence.commit()
            raise PermissionError("query publication is no longer valid") from exc
        except (OSError, sqlite3.Error) as exc:
            fence.execute("UPDATE product_query_publications SET state='uncertain' WHERE id=?", (publication_id,))
            fence.commit()
            raise OSError("query publication verification is unavailable") from exc
        fence.commit()
        return payload


def resolve_scoped_query_output_path(publication_id: str, *, artifact_root: Path,
                                    root: Path | None = None) -> Path:
    """Resolve one query result from its authoritative publication row.

    Adapters provide the publication ID and expected artifact root; they do not
    guess a result filename or scan the artifact directory for a plausible file.
    """
    if not isinstance(publication_id, str) or not publication_id or len(publication_id) > 128:
        raise ValueError("publication ID is invalid")
    artifact_root = Path(artifact_root).resolve(strict=True)
    if not artifact_root.is_dir():
        raise ValueError("query artifact root must be an existing directory")
    _project_root, database = _query_runtime_roots(root)
    try:
        connection = sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=2)
    except sqlite3.Error as exc:
        raise PermissionError("query publication journal is unavailable") from exc
    try:
        row = connection.execute(
            "SELECT output_path FROM product_query_publications WHERE id=?", (publication_id,)
        ).fetchone()
    except sqlite3.Error as exc:
        raise PermissionError("query publication journal has no compatible receipt schema") from exc
    finally:
        connection.close()
    if row is None or not isinstance(row[0], str):
        raise FileNotFoundError("query publication ID is not present in the authoritative journal")
    output = Path(row[0])
    if not output.is_absolute() or output.name in {"", ".", ".."}:
        raise PermissionError("query receipt contains an invalid output reference")
    parent = output.parent.resolve(strict=True)
    if parent != artifact_root:
        raise PermissionError("query publication belongs to a different artifact root")
    return parent / output.name


def _published_query_snapshot(database: Path, destination: Path, publication_id: str) -> dict[str, Any]:
    canonical_output = destination.parent.resolve(strict=True) / destination.name
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT snapshot_json,state FROM product_query_publications WHERE id=? AND output_path=?",
                                 (publication_id, str(canonical_output))).fetchone()
    if row is None or row[1] != "published":
        raise PermissionError("query publication is not confirmed")
    snapshot = json.loads(row[0])
    if not isinstance(snapshot, dict):
        raise ValueError("published query snapshot is invalid")
    return snapshot


def _load_source_contract(root: Path, snapshot: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    """Load one snapshot-bound reviewed source-policy context for a batch."""
    from ...policy.source_eligibility import build_source_allowlist
    from ..catalog.scoped_snapshot import _bounded_bytes, _relative_file, scoped_catalog

    inventory, _ = scoped_catalog(root, [dataset_id])
    dataset = inventory["datasets"][0]
    contract = dataset.get("source_contract")
    if not isinstance(contract, dict) or not isinstance(contract.get("path"), str):
        # Local-review-only evaluation corpora intentionally have no training
        # source contract.  They still need to produce auditable candidates;
        # absence must remain an explicit non-applicable status, never a
        # training-ready declaration or an error that hides the route block.
        grant_ref = dataset.get("local_review_grant")
        manifest_ref = dataset.get("audit_source_manifest")
        if (dataset.get("content_access") != "local_review_only"
                or not isinstance(grant_ref, dict) or not isinstance(manifest_ref, dict)
                or snapshot.get("registry_sha256") != inventory.get("registry_sha256")):
            raise ValueError("dataset has no source contract")
        registry_path = _relative_file(root, "project/configs/data/training_data_registry.json")
        registry_raw = _bounded_bytes(registry_path, 8 * 1024 * 1024)
        grant_path = _relative_file(root, grant_ref["path"])
        grant_raw = _bounded_bytes(grant_path, 1024 * 1024)
        manifest_path = _relative_file(root, manifest_ref["path"])
        manifest_raw = _bounded_bytes(manifest_path, 1024 * 1024)
        grant = json.loads(grant_raw)
        if (hashlib.sha256(registry_raw).hexdigest() != inventory["registry_sha256"]
                or hashlib.sha256(grant_raw).hexdigest() != grant_ref.get("sha256")
                or hashlib.sha256(manifest_raw).hexdigest() != manifest_ref.get("sha256")
                or not isinstance(grant, dict) or grant.get("dataset_id") != dataset_id
                or grant.get("content_access") != "local_review_only"
                or grant.get("allowed_purposes") != ["audit_content_review"]
                or grant.get("training_use_granted") is not False
                or grant.get("redistribution_granted") is not False):
            raise PermissionError("audit-only source grant is not current or is broader than local review")
        return {"audit_only": True, "dataset_id": dataset_id, "registry_path": registry_path,
                "registry_raw": registry_raw, "registry_sha256": inventory["registry_sha256"],
                "grant_path": grant_path, "grant_raw": grant_raw,
                "manifest_path": manifest_path, "manifest_raw": manifest_raw}
    if not isinstance(contract, dict) or not isinstance(contract.get("path"), str):
        raise ValueError("dataset has no source contract")
    profile_path = _relative_file(root, contract["path"])
    profile_raw = _bounded_bytes(profile_path, 1024 * 1024)
    dependencies = snapshot.get("dependencies", [])
    pinned = [entry for entry in dependencies if isinstance(entry, dict) and entry.get("path") == contract["path"]]
    if len(pinned) != 1 or pinned[0].get("sha256") != hashlib.sha256(profile_raw).hexdigest():
        raise PermissionError("source contract is not bound by the current snapshot")
    profile = json.loads(profile_raw)
    policy = profile.get("source_policy", {}) if isinstance(profile, dict) else {}
    registry_name = "project/configs/data/sources/nlp_source_registry.json"
    stack_name = "project/configs/data/sources/nlp_the_stack_smol.json"
    if (not isinstance(profile, dict) or profile.get("dataset_id") != dataset_id or not isinstance(policy, dict)
            or policy.get("allowed_usage") != ["training"] or policy.get("revision_match_required") is not True
            or policy.get("allowlist_contracts") != [registry_name, stack_name]):
        raise ValueError("source contract does not match the reviewed source-policy recipe")
    source_path, stack_path = _relative_file(root, registry_name), _relative_file(root, stack_name)
    source_raw, stack_raw = _bounded_bytes(source_path, 4 * 1024 * 1024), _bounded_bytes(stack_path, 1024 * 1024)
    for name, content in ((registry_name, source_raw), (stack_name, stack_raw)):
        matching = [entry for entry in dependencies if isinstance(entry, dict) and entry.get("path") == name]
        if (len(matching) != 1 or matching[0].get("exists") is not True
                or matching[0].get("sha256") != hashlib.sha256(content).hexdigest()):
            raise PermissionError("source allowlist is not bound by the current snapshot")
    registry, stack = json.loads(source_raw), json.loads(stack_raw)
    sources = registry.get("sources") if isinstance(registry, dict) else None
    if (not isinstance(sources, list) or len(sources) > 10000
            or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in sources)
            or len({item["id"] for item in sources}) != len(sources)
            or any(item["id"] == "the_stack_smol" for item in sources)):
        raise ValueError("source registry contains invalid or duplicate source identities")
    if not isinstance(stack, dict):
        raise ValueError("stack source contract is invalid")
    return {"profile_path": profile_path, "profile_raw": profile_raw, "source_path": source_path,
            "source_raw": source_raw, "stack_path": stack_path, "stack_raw": stack_raw,
            "allowlist": build_source_allowlist(registry, stack)}


def _source_contract_result(context: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    from ...policy.source_eligibility import row_eligibility_reason

    if context.get("audit_only") is True:
        return {"status": "not_applicable", "reason": "dataset_has_no_training_source_contract",
                "profile_sha256": None, "source_registry_sha256": None, "stack_contract_sha256": None,
                "source_contract_snapshot_binding": "audit_only_registry_and_grant",
                "external_source_authenticity": "not_evaluated", "training_authorization": "not_granted"}
    if metadata.get("usage") is not None and (not isinstance(metadata["usage"], str) or len(metadata["usage"]) > 128):
        raise ValueError("record usage metadata is invalid")
    for key in ("licenses", "license_spdx_urls"):
        value = metadata.get(key)
        if value is not None and (not isinstance(value, list) or len(value) > 64
                                  or any(not isinstance(item, str) or len(item) > 4096 for item in value)):
            raise ValueError("record license metadata is invalid")
    reason = row_eligibility_reason(metadata, allowed_usage={"training"}, allowed_sources=context["allowlist"])
    return {"status": "consistent" if reason is None else "inconsistent", "reason": reason,
            "profile_sha256": hashlib.sha256(context["profile_raw"]).hexdigest(),
            "source_registry_sha256": hashlib.sha256(context["source_raw"]).hexdigest(),
            "stack_contract_sha256": hashlib.sha256(context["stack_raw"]).hexdigest(),
            "source_contract_snapshot_binding": "profile_and_allowlists",
            "external_source_authenticity": "not_evaluated", "training_authorization": "not_evaluated"}


def _recheck_source_contract(context: dict[str, Any]) -> None:
    from ..catalog.scoped_snapshot import _bounded_bytes

    if context.get("audit_only") is True:
        if (context["registry_sha256"] != hashlib.sha256(
                _bounded_bytes(context["registry_path"], 8 * 1024 * 1024)).hexdigest()
                or context["grant_raw"] != _bounded_bytes(context["grant_path"], 1024 * 1024)
                or context["manifest_raw"] != _bounded_bytes(context["manifest_path"], 1024 * 1024)):
            raise PermissionError("audit-only registry or grant changed during inspection")
        return
    if (_bounded_bytes(context["profile_path"], 1024 * 1024) != context["profile_raw"]
            or _bounded_bytes(context["source_path"], 4 * 1024 * 1024) != context["source_raw"]
            or _bounded_bytes(context["stack_path"], 1024 * 1024) != context["stack_raw"]):
        raise PermissionError("source contract changed during inspection")


def _check_record_source_contract(root: Path, snapshot: dict[str, Any], dataset_id: str,
                                  metadata: dict[str, Any]) -> dict[str, Any]:
    """Compare one record against a snapshot-bound reviewed source policy."""
    context = _load_source_contract(root, snapshot, dataset_id)
    result = _source_contract_result(context, metadata)
    _recheck_source_contract(context)
    return result


def inspect_scoped_record_provenance(snapshot_path: Path, record_id: str, *, root: Path | None = None,
                                     check_source_contract: bool = False) -> dict[str, Any]:
    """Return selected provenance metadata for one currently authorized audit record."""
    from .symbol_eval import _scope

    if not isinstance(record_id, str) or not record_id or len(record_id) > 512 or not isinstance(check_source_contract, bool):
        raise ValueError("a bounded record ID is required")
    root = root if root is not None else _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    snapshot = json.loads(raw)
    scope = snapshot.get("scope", {}) if isinstance(snapshot, dict) else {}
    if not isinstance(scope, dict) or record_id not in scope.get("record_ids", []):
        raise PermissionError("record is outside the scoped snapshot")
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        decisions, _ = _scope(root, database, snapshot, store)
        metadata = store.searchable_records(set(scope["dataset_ids"]), record_ids=[record_id])
        row = store.connection.execute("SELECT id,dataset_id,split,content_sha256,revoked FROM records WHERE id=?",
                                       (record_id,)).fetchone()
        if (len(metadata) != 1 or row is None or row["revoked"] or row["split"] != "train"
                or metadata[0].get("id") != row["id"] or metadata[0].get("dataset_id") != row["dataset_id"]
                or metadata[0].get("split") != row["split"]
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(record_id)
                != (row["dataset_id"], "train")):
            raise PermissionError("record provenance is outside the authorized scope")
        item = metadata[0]
        fields = ("record_id", "source_id", "source_url", "upstream_revision", "license", "license_url",
                  "source_grant_sha256", "access_valid_until")
        projected = {}
        for field in fields:
            value = item.get(field)
            if value is not None and (not isinstance(value, str) or len(value) > 4096):
                raise ValueError("record provenance metadata has an invalid field")
            projected[field] = value
        uses = item.get("allowed_uses")
        if (not isinstance(uses, list) or len(uses) > 64
                or any(not isinstance(value, str) or not value or len(value) > 128 for value in uses)):
            raise ValueError("record allowed-use metadata is invalid")
        source_contract = (_check_record_source_contract(root, snapshot, row["dataset_id"], item)
                           if check_source_contract else None)
        _scope(root, database, snapshot, store)
        if source_contract is not None:
            from ..catalog.scoped_snapshot import _bounded_bytes, _relative_file

            for name, key, limit in (("project/configs/data/sources/nlp_source_registry.json", "source_registry_sha256", 4 * 1024 * 1024),
                                     ("project/configs/data/sources/nlp_the_stack_smol.json", "stack_contract_sha256", 1024 * 1024)):
                if hashlib.sha256(_bounded_bytes(_relative_file(root, name), limit)).hexdigest() != source_contract[key]:
                    raise PermissionError("source allowlist changed during final authorization recheck")
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("record provenance changed during inspection")
    return {"schema": "newera-scoped-record-provenance-v1", "snapshot_id": snapshot["snapshot_id"],
            "record_stable_id": record_id, "dataset_id": row["dataset_id"], "split": "train",
            "content_sha256": row["content_sha256"], "source": projected, "effective_allowed_uses": uses,
            "source_contract_consistency": source_contract,
            "source_authenticity": "not_evaluated", "license_assessment": "not_evaluated",
            "route_readiness": "not_evaluated", "training_eligibility": "not_evaluated",
            "artifact_contents": "not_opened",
            "limitations": ["effective uses are record-level policy metadata, not a route or training authorization",
                            "source and license fields are declarations, not externally verified facts"]}


def inspect_scoped_source_contracts(snapshot_path: Path, record_ids: list[str], *, root: Path | None = None) -> dict[str, Any]:
    """Evaluate up to 100 scoped records against snapshot-bound source policies."""
    root = root if root is not None else _runtime_workspace_root()
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    return _inspect_scoped_source_contracts(root, json.loads(raw), record_ids)


def _verify_returned_index_membership(store: GovernanceStore, snapshot: dict[str, Any],
                                      hits: list[dict[str, Any]]) -> None:
    """Bind already validated returned chunks to the snapshot's live index pair without reading payloads."""
    lexical = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
    dense = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
    for hit in hits:
        record_id = hit["record_stable_id"]
        row = store.connection.execute(
            "SELECT c.content_sha256,c.start_char,c.end_char FROM product_lexical_active l "
            "JOIN product_lexical_generations lg ON lg.id=l.generation_id AND lg.record_id=l.record_id "
            "JOIN product_lexical_chunks c ON c.generation_id=l.generation_id "
            "JOIN product_dense_active d ON d.record_id=l.record_id "
            "JOIN product_dense_generations dg ON dg.id=d.generation_id AND dg.lexical_generation_id=l.generation_id "
            "WHERE l.record_id=? AND l.generation_id=? AND d.generation_id=? "
            "AND lg.state='active' AND dg.state='active' AND c.id=?",
            (record_id, lexical.get(record_id), dense.get(record_id), hit["id"]),
        ).fetchone()
        if (row is None or row["content_sha256"] != hit["content_sha256"]
                or row["start_char"] != hit["start_char"] or row["end_char"] != hit["end_char"]):
            raise PermissionError("returned chunk differs from the active scoped index")


def _inspect_scoped_source_contracts(root: Path, snapshot: dict[str, Any], record_ids: list[str], *,
                                     expected_citations: dict[str, dict[str, Any]] | None = None,
                                     returned_hits: list[dict[str, Any]] | None = None,
                                     database_path: Path | None = None) -> dict[str, Any]:
    from .symbol_eval import _scope

    if (not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 100
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in record_ids)
            or len(set(record_ids)) != len(record_ids)):
        raise ValueError("source contract batch requires 1-100 distinct record IDs")
    # ``root`` identifies packaged/project resources.  Installed and split-root
    # runtimes keep the mutable catalog under RuntimeContext.data_root, so the
    # caller that resolved both roots must pass its exact database binding.
    database = (root / ".data/training_data_catalog/governance.sqlite"
                if database_path is None else Path(database_path).resolve(strict=True))
    scope = snapshot.get("scope", {}) if isinstance(snapshot, dict) else {}
    scoped_ids = scope.get("record_ids") if isinstance(scope, dict) else None
    if not isinstance(scoped_ids, list) or not set(record_ids).issubset(scoped_ids):
        raise PermissionError("record batch is outside the scoped snapshot")
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        decisions, _ = _scope(root, database, snapshot, store)
        allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
        rows = store.searchable_records(set(scope["dataset_ids"]), record_ids=record_ids)
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != set(record_ids):
            raise PermissionError("source contract batch is missing authorized records")
        authoritative = {}
        if expected_citations is not None:
            if set(expected_citations) != set(record_ids):
                raise PermissionError("citation records differ from the authorized batch")
            marks = ",".join("?" for _ in record_ids)
            authoritative = {row["id"]: row for row in store.connection.execute(
                f"SELECT id,dataset_id,record_id,upstream_revision,split,content_sha256,revoked "
                f"FROM records WHERE id IN ({marks})", record_ids)}
        contexts: dict[str, dict[str, Any]] = {}
        results = []
        for record_id in sorted(record_ids):
            row = by_id[record_id]
            dataset_id = row.get("dataset_id")
            if (not isinstance(dataset_id, str) or allowed.get(record_id) != (dataset_id, "train")
                    or row.get("split") != "train" or row.get("revoked") is not False):
                raise PermissionError("source contract batch contains an unauthorized record")
            if expected_citations is not None:
                stored = authoritative.get(record_id)
                citation = expected_citations[record_id]
                if stored is None or not isinstance(citation, dict):
                    raise PermissionError("citation has no authorized record")
                expected = {"record_stable_id": stored["id"], "record_id": stored["record_id"],
                            "dataset_id": stored["dataset_id"], "split": stored["split"],
                            "upstream_revision": stored["upstream_revision"], "record_sha256": stored["content_sha256"],
                            "source_url": row.get("source_url"), "license": row.get("license"),
                            "license_url": row.get("license_url")}
                if (stored["revoked"] or any(citation.get(key) != value for key, value in expected.items())
                        or any(row.get(key) != stored[key] for key in
                               ("id", "dataset_id", "record_id", "upstream_revision", "split"))):
                    raise PermissionError("returned citation differs from authorized record metadata")
            source_id = row.get("source_id")
            if source_id is not None and (not isinstance(source_id, str) or len(source_id) > 512):
                raise ValueError("record source identity is invalid")
            if dataset_id not in contexts:
                contexts[dataset_id] = _load_source_contract(root, snapshot, dataset_id)
            result = _source_contract_result(contexts[dataset_id], row)
            results.append({"record_id": record_id, "dataset_id": dataset_id, "source_id": source_id, **result})
        if returned_hits is not None:
            _verify_returned_index_membership(store, snapshot, returned_hits)
        _scope(root, database, snapshot, store)
        for context in contexts.values():
            _recheck_source_contract(context)
        if (store.connection.execute("PRAGMA data_version").fetchone()[0] != version
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("source contract batch changed during inspection")
    consistent = sum(item["status"] == "consistent" for item in results)
    return {"schema": "newera-scoped-source-contract-batch-v1", "snapshot_id": snapshot["snapshot_id"],
            "record_count": len(results), "consistent_count": consistent, "inconsistent_count": len(results) - consistent,
            "results": results, "artifact_contents": "not_opened", "training_authorization": "not_evaluated",
            "limitations": ["compares local source declarations only; external licenses and source authenticity are not verified",
                            "record consistency does not establish route readiness or training permission"]}


def inspect_query_source_contracts(destination: Path, *, publication_id: str,
                                   root: Path | None = None) -> dict[str, Any]:
    """Check source-policy declarations of records in one authorized published result."""
    from ..search.fusion import group_returned_evidence

    runtime_root = root
    project_root, database = _query_runtime_roots(runtime_root)
    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
    payload = json.loads(initial)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    records = group_returned_evidence(payload["hits"])
    record_ids = [item["source"]["record_stable_id"] for item in records]
    snapshot = _published_query_snapshot(database, destination, publication_id)
    if snapshot.get("snapshot_id") != payload.get("snapshot_id"):
        raise PermissionError("query receipt and result snapshots differ")
    citations = {item["source"]["record_stable_id"]: item["source"] for item in records}
    batch = (_inspect_scoped_source_contracts(project_root, snapshot, record_ids, expected_citations=citations,
                                               returned_hits=payload["hits"], database_path=database) if record_ids else
             {"record_count": 0, "consistent_count": 0, "inconsistent_count": 0, "results": []})
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during source-contract inspection")
    return {"schema": "newera-query-source-contracts-v1", "publication_id": publication_id,
            "snapshot_id": snapshot["snapshot_id"], "scope": "returned_records_only",
            "record_count": batch["record_count"], "consistent_count": batch["consistent_count"],
            "inconsistent_count": batch["inconsistent_count"], "results": batch["results"],
            "external_source_authenticity": "not_evaluated", "training_authorization": "not_evaluated",
            "limitations": ["checks local declarations and index membership for returned records only",
                            "does not independently verify index contents against original source artifacts",
                            "source consistency does not establish external license validity or training readiness"]}


def inspect_query_quality(destination: Path, *, publication_id: str, include_history: bool = False,
                          root: Path | None = None) -> dict[str, Any]:
    """Summarize current quality observations for records in an authorized query publication."""
    from ..graph.evidence import quality_views
    from ..search.fusion import group_returned_evidence
    from .symbol_eval import _scope

    runtime_root = root
    project_root, database = _query_runtime_roots(runtime_root)
    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
    payload = json.loads(initial)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    sources = [item["source"] for item in group_returned_evidence(payload["hits"])]
    snapshot = _published_query_snapshot(database, destination, publication_id)
    if snapshot.get("snapshot_id") != payload.get("snapshot_id"):
        raise PermissionError("query receipt and result snapshots differ")
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        decisions, _ = _scope(project_root, database, snapshot, store)
        _verify_returned_index_membership(store, snapshot, payload["hits"])
        results = quality_views(store, sources, decisions=decisions, include_history=include_history)
        _scope(project_root, database, snapshot, store)
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("quality view changed during inspection")
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during quality inspection")
    return {"schema": "newera-query-quality-view-v1", "publication_id": publication_id,
            "snapshot_id": snapshot["snapshot_id"], "scope": "returned_records_only", "results": results,
            "record_count": len(results), "training_authorization": "not_evaluated",
            "limitations": ["measurement is a recorded observation, not an approval or quality guarantee",
                            "evidence artifacts and external source authenticity are not checked"]}


def inspect_query_dossier(destination: Path, *, publication_id: str, include_history: bool = False,
                          root: Path | None = None) -> dict[str, Any]:
    """Combine returned evidence, source contracts, quality and route grants under one publication."""
    from ..search.fusion import group_returned_evidence
    from .symbol_eval import _scope

    if not isinstance(include_history, bool):
        raise ValueError("include_history must be boolean")
    runtime_root = root
    project_root, database = _query_runtime_roots(runtime_root)
    with GovernanceStore(database, read_only=True) as sentinel:
        version = sentinel.connection.execute("PRAGMA data_version").fetchone()[0]
        initial = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
        payload = json.loads(initial)
        if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
                or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
            raise ValueError("published result is not a scoped hybrid query")
        records = group_returned_evidence(payload["hits"])
        sources = inspect_query_source_contracts(destination, publication_id=publication_id, root=runtime_root)
        quality = inspect_query_quality(destination, publication_id=publication_id,
                                        include_history=include_history, root=runtime_root)
        snapshot = _published_query_snapshot(database, destination, publication_id)
        if (snapshot.get("snapshot_id") != payload.get("snapshot_id")
                or sources["snapshot_id"] != snapshot["snapshot_id"]
                or quality["snapshot_id"] != snapshot["snapshot_id"]):
            raise PermissionError("dossier components do not share a snapshot")
        source_by_id = {item["record_id"]: item for item in sources["results"]}
        quality_by_id = {item["record_id"]: item for item in quality["results"]}
        record_ids = {item["source"]["record_stable_id"] for item in records}
        if (len(source_by_id) != len(sources["results"]) or len(quality_by_id) != len(quality["results"])
                or set(source_by_id) != record_ids or set(quality_by_id) != record_ids):
            raise PermissionError("dossier components do not match returned records")
        purpose_values = sorted(purpose.value for purpose in ROUTE_BY_PURPOSE)
        route_evidence_by_id: dict[str, dict[str, Any]] = {}
        with GovernanceStore(database, read_only=True) as store:
            version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
            decisions, _ = _scope(project_root, database, snapshot, store)
            allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
            if not record_ids <= set(allowed):
                raise PermissionError("dossier records are outside the current audit scope")
            for record_id in sorted(record_ids):
                live = store.governance_record_metadata(record_id)
                if live["revoked"] or live["split"] != "train":
                    raise PermissionError("dossier training evidence requires a live train record")
                measurement = store.latest_quality_measurement(record_id)
                quality_qualifies = bool(
                    measurement is not None
                    and measurement["record_content_sha256"] == live["content_sha256"]
                    and store._quality_allows_training(measurement["measurement"], live["content_sha256"])
                    and quality_by_id[record_id].get("status") == "recorded"
                    and quality_by_id[record_id].get("measurement_sha256") == measurement["measurement_sha256"]
                )
                route_grants = live.get("route_use_grant_ids", {})
                uses = set(live.get("allowed_uses", []))
                route_evidence_by_id[record_id] = {}
                for purpose in purpose_values:
                    grant_ids = route_grants.get(purpose, [])
                    if not isinstance(grant_ids, list) or any(not isinstance(item, str) for item in grant_ids):
                        raise PermissionError("live route-use grant metadata is malformed")
                    grant_present = bool(grant_ids) and purpose in uses
                    missing = []
                    if not grant_present:
                        missing.append("live_route_use_grant")
                    if not quality_qualifies:
                        missing.append("current_qualifying_quality_measurement")
                    if source_by_id[record_id]["status"] != "consistent":
                        missing.append("consistent_source_policy_declaration")
                    route_evidence_by_id[record_id][purpose] = {
                        "route": ROUTE_BY_PURPOSE[Purpose(purpose)],
                        "grant_status": "present" if grant_present else "missing",
                        "grant_ids": sorted(grant_ids),
                        "grant_valid_until": live.get("purpose_valid_until", {}).get(purpose),
                        "quality_status": "qualifies_for_training" if quality_qualifies else "missing_or_nonqualifying",
                        "source_policy_status": source_by_id[record_id]["status"],
                        "decision": "candidate_evidence_complete" if not missing else "abstain",
                        "missing_components": missing,
                    }
            if (store.generation() != snapshot["governance_database"]["generation"]
                    or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version):
                raise PermissionError("training grant or quality state changed during dossier inspection")
        combined = []
        for item in records:
            record_id = item["source"]["record_stable_id"]
            source_contract = source_by_id[record_id]
            quality_measurement = quality_by_id[record_id]
            access_review = {"status": "revalidated", "purpose": "audit_content_review",
                             "training_authorization": "not_evaluated"}
            components = {
                "current_audit_access": access_review["status"] == "revalidated",
                "source_policy_declaration": source_contract["status"] == "consistent",
                "record_bound_quality_measurement": quality_measurement["status"] == "recorded",
            }
            missing = [name for name, present in components.items() if not present]
            combined.append({"source": item["source"], "best_chunk_rank": item["best_chunk_rank"],
                "evidence": item["evidence"], "access_review": access_review,
                "source_contract": source_contract, "quality": quality_measurement,
                "training_route_evidence": route_evidence_by_id[record_id],
                "governance_evidence_completeness": {"status": "complete" if not missing else "incomplete",
                    "components": components, "missing_components": missing}})
        complete_count = sum(item["governance_evidence_completeness"]["status"] == "complete" for item in combined)
        _scope(project_root, database, snapshot, sentinel)
        final = consume_scoped_query_result(destination, publication_id=publication_id, root=runtime_root)
        if (hashlib.sha256(initial).digest() != hashlib.sha256(final).digest()
                or sentinel.connection.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("dossier inputs changed during inspection")
    return {"schema": "newera-query-governance-dossier-v1", "publication_id": publication_id,
            "snapshot_id": snapshot["snapshot_id"], "record_count": len(combined), "records": combined,
            "governance_evidence_completeness": {"required_components": ["current_audit_access",
                "source_policy_declaration", "record_bound_quality_measurement"], "complete_records": complete_count,
                "incomplete_records": len(combined) - complete_count, "denominator": len(combined),
                "rate": complete_count / len(combined) if combined else None,
                "meaning": "current audit-access revalidation, local source-policy consistency, and record-bound quality-measurement presence only"},
            "training_route_evidence": {"purposes": purpose_values,
                "candidate_evidence_complete_counts": {
                    purpose: sum(route_evidence_by_id[record_id][purpose]["decision"] == "candidate_evidence_complete"
                                 for record_id in record_ids)
                    for purpose in purpose_values},
                "abstention_counts": {
                    purpose: sum(route_evidence_by_id[record_id][purpose]["decision"] == "abstain"
                                 for record_id in record_ids)
                    for purpose in purpose_values},
                "meaning": "per-purpose live route-use grant plus current qualifying quality and consistent local source declaration; this is evidence completeness only, not training eligibility"},
            "scope": "returned_records_only", "training_authorization": "not_evaluated",
            "limitations": ["source and quality checks describe local recorded declarations and observations",
                            "current audit access is not training authorization; completeness does not establish legal authorization, external source authenticity, or semantic support",
                            "source authenticity, evidence artifact validity and semantic support are not evaluated",
                            "candidate_evidence_complete does not authorize training; the trainer must independently revalidate all route, split, license, privacy, contamination, deduplication and snapshot gates"]}


def _candidate_manifest_from_dossier(dossier: dict[str, Any], created_at: str) -> dict[str, Any]:
    """Create deterministic metadata-only audit candidates from an already revalidated dossier."""
    candidates = []
    for item in dossier["records"]:
        source, contract, quality = item["source"], item["source_contract"], item["quality"]
        candidates.append({"record_id": source["record_stable_id"], "dataset_id": source["dataset_id"],
                           "upstream_record_id": source["record_id"], "upstream_revision": source["upstream_revision"],
                           "record_sha256": source["record_sha256"], "split": source["split"],
                           "best_chunk_rank": item["best_chunk_rank"], "evidence": item["evidence"],
                           "source_contract_status": contract["status"], "source_contract_reason": contract["reason"],
                           "quality_status": quality["status"], "quality_measurement_sha256": quality.get("measurement_sha256"),
                           "governance_evidence_completeness": item["governance_evidence_completeness"],
                           "selection_reason": "returned_by_authorized_audit_query"})
    core = {"schema": "newera-audit-candidate-manifest-v1", "publication_id": dossier["publication_id"],
            "snapshot_id": dossier["snapshot_id"], "created_at_utc": created_at,
            "purpose": "audit_content_review", "split": "train", "record_count": len(candidates),
            "candidates": candidates, "training_eligibility": "not_evaluated",
            "limitations": ["content-free audit candidates only; not permission to train",
                            "governance evidence completeness reflects revalidated audit access, local source-policy declaration, and quality measurement presence only",
                            "manifest identity is not a signature and external artifacts are not verified"]}
    return {**core, "manifest_id": stable_id("audit-candidate-manifest", core)}


def create_query_candidates(destination: Path, *, publication_id: str, root: Path | None = None) -> dict[str, Any]:
    """Build a content-free, record-deduplicated audit manifest from current returned evidence."""
    dossier = inspect_query_dossier(destination, publication_id=publication_id, root=root)
    return _candidate_manifest_from_dossier(dossier, datetime.now(UTC).isoformat(timespec="seconds"))


def verify_query_candidates(destination: Path, manifest_path: Path, *, root: Path | None = None) -> dict[str, Any]:
    """Rebuild an audit manifest under current authorization and compare every field."""
    from ..catalog.scoped_snapshot import _bounded_bytes

    raw = _bounded_bytes(manifest_path, 1024 * 1024)
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema") != "newera-audit-candidate-manifest-v1"
            or not isinstance(manifest.get("publication_id"), str) or not manifest["publication_id"]
            or not isinstance(manifest.get("created_at_utc"), str) or not manifest["created_at_utc"]):
        raise ValueError("invalid audit candidate manifest")
    try:
        created = datetime.fromisoformat(manifest["created_at_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid manifest creation time") from exc
    if created.tzinfo is None or created > datetime.now(UTC):
        raise ValueError("manifest creation time must be timezone-aware and not in the future")
    core = {key: value for key, value in manifest.items() if key != "manifest_id"}
    if manifest.get("manifest_id") != stable_id("audit-candidate-manifest", core):
        raise PermissionError("audit candidate manifest identity differs from its content")
    dossier = inspect_query_dossier(destination, publication_id=manifest["publication_id"], root=root)
    expected = _candidate_manifest_from_dossier(dossier, manifest["created_at_utc"])
    if canonical_json(manifest) != canonical_json(expected) or _bounded_bytes(manifest_path, 1024 * 1024) != raw:
        raise PermissionError("audit candidate manifest differs from current authorized evidence")
    return {"schema": "newera-audit-candidate-verification-v1", "status": "current",
            "manifest_id": manifest["manifest_id"], "publication_id": manifest["publication_id"],
            "snapshot_id": manifest["snapshot_id"], "record_count": manifest["record_count"],
            "training_eligibility": "not_evaluated", "manifest_authenticity": "not_authenticated"}


def _candidate_receipt_connection(database: Path) -> sqlite3.Connection:
    conn = _query_receipt_connection(database)
    conn.execute("""CREATE TABLE IF NOT EXISTS product_candidate_publications (
        id TEXT PRIMARY KEY, query_publication_id TEXT NOT NULL, query_path TEXT NOT NULL, output_path TEXT NOT NULL,
        staging_path TEXT NOT NULL, staging_dev INTEGER NOT NULL, staging_ino INTEGER NOT NULL,
        manifest_id TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('prepared','published','uncertain','invalidated')))""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS product_candidate_receipt_guard
        BEFORE UPDATE ON product_candidate_publications WHEN
        old.id IS NOT new.id OR old.query_publication_id IS NOT new.query_publication_id
        OR old.query_path IS NOT new.query_path OR old.output_path IS NOT new.output_path
        OR old.staging_path IS NOT new.staging_path OR old.staging_dev IS NOT new.staging_dev
        OR old.staging_ino IS NOT new.staging_ino OR old.manifest_id IS NOT new.manifest_id
        OR old.manifest_sha256 IS NOT new.manifest_sha256 OR old.created_at IS NOT new.created_at
        OR (old.state='invalidated' AND new.state!='invalidated')
        BEGIN SELECT RAISE(ABORT,'candidate receipt identity or terminal state is immutable'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS product_candidate_receipt_no_delete
        BEFORE DELETE ON product_candidate_publications BEGIN SELECT RAISE(ABORT,'candidate receipts are immutable'); END""")
    conn.commit()
    return conn


def reconcile_query_candidates(manifest_path: Path, *, receipt_id: str, root: Path | None = None) -> dict[str, Any]:
    """Reconcile a registered candidate output without overwriting it or restarting its publisher."""
    if not isinstance(receipt_id, str) or re.fullmatch(r"[0-9a-f]{32}", receipt_id) is None:
        raise ValueError("invalid candidate receipt ID")
    runtime_root = root
    _project_root, database = _query_runtime_roots(runtime_root)
    output = manifest_path.parent.resolve(strict=True) / manifest_path.name
    with closing(_candidate_receipt_connection(database)) as conn:
        row = conn.execute("SELECT query_path,output_path,staging_path,staging_dev,staging_ino,manifest_id,"
                           "manifest_sha256,state FROM product_candidate_publications WHERE id=? AND output_path=?",
                           (receipt_id, str(output))).fetchone()
        if row is None:
            raise ValueError("no candidate receipt for output")
        query_path, _, staging_name, dev, ino, manifest_id, expected_hash, old_state = row
        staging = Path(staging_name)
        if staging.parent != output.parent or not staging.name.startswith(".newera-candidates-"):
            raise PermissionError("candidate staging path differs from receipt")
        lock_fd = None
        try:
            try:
                lock_fd = os.open(staging, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                info = os.fstat(lock_fd)
                if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (dev, ino):
                    return {"receipt_id": receipt_id, "state": "uncertain", "reason": "staging_identity_changed"}
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"receipt_id": receipt_id, "state": "busy"}
            except FileNotFoundError:
                pass
            if old_state == "invalidated":
                state, reason = "invalidated", "previously_invalidated"
            else:
                try:
                    info = output.lstat()
                    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                            or (info.st_dev, info.st_ino) != (dev, ino) or _query_output_digest(output) != expected_hash):
                        raise PermissionError("candidate output differs from receipt")
                    verified = verify_query_candidates(Path(query_path), output, root=runtime_root)
                    if verified["manifest_id"] != manifest_id:
                        raise PermissionError("candidate manifest differs from receipt")
                    state, reason = "published", None
                except (FileNotFoundError, PermissionError, ValueError):
                    state, reason = "invalidated", "scope_or_artifact_invalid"
                except (OSError, sqlite3.Error):
                    state, reason = "uncertain", "verification_unavailable"
            if lock_fd is not None:
                try:
                    current = staging.lstat()
                    if (current.st_dev, current.st_ino) != (dev, ino):
                        raise PermissionError("candidate staging identity changed")
                    staging.unlink()
                    _fsync_directory(output.parent)
                except OSError:
                    if state != "invalidated":
                        state = "uncertain"
                    reason = "staging_cleanup_unavailable"
            changed = conn.execute("UPDATE product_candidate_publications SET state=? WHERE id=? AND state=?",
                                   (state, receipt_id, old_state)).rowcount
            if changed != 1:
                conn.rollback()
                return {"receipt_id": receipt_id, "state": "uncertain", "reason": "receipt_changed"}
            conn.commit()
            return {"receipt_id": receipt_id, "state": state, "reason": reason,
                    "training_eligibility": "not_evaluated"}
        finally:
            if lock_fd is not None:
                os.close(lock_fd)


def consume_query_candidates(manifest_path: Path, *, receipt_id: str, root: Path | None = None) -> bytes:
    """Return a published candidate after one full evidence check and a cheap live fence."""
    state = reconcile_query_candidates(manifest_path, receipt_id=receipt_id, root=root)["state"]
    if state in {"busy", "uncertain"}:
        raise OSError("candidate publication verification is unavailable")
    if state != "published":
        raise PermissionError("candidate publication is not currently valid")
    first, _first_digest = _read_query_output(manifest_path)
    if len(first) > 1024 * 1024:
        raise ValueError("candidate manifest exceeds its size budget")
    return verify_query_candidate_artifact_current(
        manifest_path, receipt_id=receipt_id, expected_bytes=first, root=root,
    )


def verify_query_candidate_artifact_current(
    manifest_path: Path, *, receipt_id: str, expected_bytes: bytes, root: Path | None = None,
) -> bytes:
    """Recheck immutable candidate bytes/receipt and the bound query's live authorization.

    Callers first use ``reconcile_query_candidates`` for complete source and quality verification.
    This fence avoids rebuilding that dossier a second time while still rejecting candidate-file,
    receipt, query-publication, or current-scope drift before returning the bytes.
    """
    if (not isinstance(receipt_id, str) or re.fullmatch(r"[0-9a-f]{32}", receipt_id) is None
            or not isinstance(expected_bytes, bytes) or len(expected_bytes) > 1024 * 1024):
        raise ValueError("invalid candidate artifact recheck request")
    runtime_root = root
    _project_root, database = _query_runtime_roots(runtime_root)
    output = Path(manifest_path).parent.resolve(strict=True) / Path(manifest_path).name

    def read_receipt() -> tuple[Any, ...]:
        if database.is_symlink() or not database.is_file():
            raise PermissionError("candidate receipt catalog is unavailable")
        uri = database.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
            row = connection.execute(
                "SELECT query_publication_id,query_path,output_path,manifest_id,manifest_sha256,state "
                "FROM product_candidate_publications WHERE id=?", (receipt_id,),
            ).fetchone()
        if row is None:
            raise PermissionError("candidate publication receipt is unavailable")
        return row

    initial = read_receipt()
    if initial[2] != str(output) or initial[5] != "published":
        raise PermissionError("candidate publication is not currently valid")
    first, first_digest = _read_query_output(output)
    if first != expected_bytes or first_digest != initial[4]:
        raise PermissionError("candidate manifest changed during reading")
    try:
        manifest = json.loads(first)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("candidate manifest is invalid") from error
    if (not isinstance(manifest, dict) or manifest.get("manifest_id") != initial[3]
            or manifest.get("publication_id") != initial[0]):
        raise PermissionError("candidate manifest identity differs from its receipt")

    query_bytes = consume_scoped_query_result(Path(initial[1]), publication_id=initial[0], root=runtime_root)
    try:
        query = json.loads(query_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("published query is invalid") from error
    if (not isinstance(query, dict) or query.get("publication_id") != initial[0]
            or query.get("snapshot_id") != manifest.get("snapshot_id")):
        raise PermissionError("candidate no longer matches its current query publication")

    second, second_digest = _read_query_output(output)
    if second != first or second_digest != first_digest or read_receipt() != initial:
        raise PermissionError("candidate receipt or manifest changed during reading")
    return second


def publish_query_candidates(destination: Path, manifest_path: Path, *, publication_id: str,
                             root: Path | None = None) -> dict[str, Any]:
    """Publish a private audit manifest without replacing an existing file.

    The persisted intent allows the original publication and file to be
    revalidated after interruption; no cross-resource atomicity is assumed.
    """
    if not manifest_path.name or manifest_path.name in {".", ".."}:
        raise ValueError("a candidate manifest filename is required")
    parent = manifest_path.parent.resolve(strict=True)
    if not parent.is_dir():
        raise ValueError("candidate manifest directory must exist")
    output = parent / manifest_path.name
    runtime_root = root
    _project_root, database = _query_runtime_roots(runtime_root)
    manifest = create_query_candidates(destination, publication_id=publication_id, root=runtime_root)
    data = canonical_json(manifest) + b"\n"
    if len(data) > 1024 * 1024:
        raise ValueError("candidate manifest exceeds its size budget")
    fd, staging_name = tempfile.mkstemp(prefix=".newera-candidates-", suffix=".tmp", dir=parent)
    staging = Path(staging_name)
    staged_stat = os.fstat(fd)
    identity = (staged_stat.st_dev, staged_stat.st_ino)
    lock_fd: int | None = None
    receipt_id = uuid.uuid4().hex
    linked = False
    reserved = False
    result = {"schema": "newera-audit-candidate-publication-v1", "state": "unconfirmed",
              "manifest_id": manifest["manifest_id"], "publication_id": publication_id, "receipt_id": receipt_id,
              "reason": "post_publish_revalidation_or_sync_failed", "training_eligibility": "not_evaluated"}
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        lock_fd = os.dup(fd)
        _fsync_directory(parent)
        query_path = destination.parent.resolve(strict=True) / destination.name
        with closing(_candidate_receipt_connection(database)) as conn:
            conn.execute("INSERT INTO product_candidate_publications VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                receipt_id, publication_id, str(query_path), str(output), str(staging), identity[0], identity[1],
                manifest["manifest_id"], hashlib.sha256(data).hexdigest(), datetime.now(UTC).isoformat(), "prepared"))
            conn.commit()
            reserved = True
        stream = os.fdopen(fd, "wb")
        fd = -1
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        verified = verify_query_candidates(destination, staging, root=runtime_root)
        os.link(staging, output, follow_symlinks=False)
        linked = True
        _fsync_directory(parent)
        published_stat = output.lstat()
        if (not stat.S_ISREG(published_stat.st_mode) or stat.S_IMODE(published_stat.st_mode) != 0o600
                or (published_stat.st_dev, published_stat.st_ino) != identity):
            raise PermissionError("candidate output identity or permissions changed")
        final_stat = output.lstat()
        if (not stat.S_ISREG(final_stat.st_mode) or stat.S_IMODE(final_stat.st_mode) != 0o600
                or (final_stat.st_dev, final_stat.st_ino) != identity):
            raise PermissionError("candidate output identity or permissions changed during verification")
        with closing(_candidate_receipt_connection(database)) as conn:
            if conn.execute("UPDATE product_candidate_publications SET state='published' WHERE id=? AND state='prepared'",
                            (receipt_id,)).rowcount != 1:
                raise PermissionError("candidate receipt changed before publication")
            conn.commit()
        verify_query_candidate_artifact_current(
            output, receipt_id=receipt_id, expected_bytes=data, root=runtime_root,
        )
        result = {"schema": "newera-audit-candidate-publication-v1", "state": "published",
                  "manifest_id": verified["manifest_id"], "publication_id": publication_id, "receipt_id": receipt_id,
                  "sha256": hashlib.sha256(data).hexdigest(), "record_count": verified["record_count"],
                  "training_eligibility": "not_evaluated"}
    except Exception:
        if not linked:
            if reserved:
                with closing(_candidate_receipt_connection(database)) as conn:
                    conn.execute("UPDATE product_candidate_publications SET state='invalidated' "
                                 "WHERE id=? AND state='prepared'", (receipt_id,))
                    conn.commit()
            raise
        if reserved:
            try:
                with closing(_candidate_receipt_connection(database)) as conn:
                    conn.execute("UPDATE product_candidate_publications SET state='uncertain' "
                                 "WHERE id=? AND state IN ('prepared','published')", (receipt_id,))
                    conn.commit()
            except (OSError, sqlite3.Error):
                pass
    finally:
        try:
            current = staging.lstat()
            if (current.st_dev, current.st_ino) != identity:
                raise PermissionError("candidate staging identity changed")
            staging.unlink()
            if linked:
                _fsync_directory(parent)
        except OSError:
            if not linked:
                raise
            result = {"schema": "newera-audit-candidate-publication-v1", "state": "unconfirmed",
                      "manifest_id": manifest["manifest_id"], "publication_id": publication_id, "receipt_id": receipt_id,
                      "reason": "staging_cleanup_or_sync_failed", "training_eligibility": "not_evaluated"}
            try:
                with closing(_candidate_receipt_connection(database)) as conn:
                    conn.execute("UPDATE product_candidate_publications SET state='uncertain' "
                                 "WHERE id=? AND state IN ('prepared','published')", (receipt_id,))
                    conn.commit()
            except (OSError, sqlite3.Error):
                pass
        finally:
            if fd >= 0:
                os.close(fd)
            if lock_fd is not None:
                os.close(lock_fd)
    return result


def inspect_scoped_record_activity(snapshot_path: Path, record_id: str, *, limit: int = 50,
                                   cursor: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """Page through historical activity under one current audit snapshot."""
    from ..graph.projection import registered_record_activity
    from .symbol_eval import _scope

    root = root if root is not None else _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or record_id not in snapshot.get("scope", {}).get("record_ids", []):
        raise PermissionError("record is outside the scoped snapshot")
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        decisions, _ = _scope(root, database, snapshot, store)
        activity = registered_record_activity(store, record_id, decisions=decisions, snapshot_id=snapshot["snapshot_id"],
                                              limit=limit, cursor=cursor)
        _scope(root, database, snapshot, store)
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("activity changed during snapshot verification")
    return {"schema": "newera-scoped-record-activity-v1", "snapshot_id": snapshot["snapshot_id"],
            "record_id": record_id, "activity": activity}


def inspect_scoped_record_index_impact(snapshot_path: Path, record_id: str, *, max_chunks: int = 100,
                                       max_hops: int = 3, max_nodes: int = 500, include_activity: bool = False,
                                       activity_limit: int = 50, cursor: str | None = None,
                                       root: Path | None = None) -> dict[str, Any]:
    """Inspect a bounded active index for an explicitly authorized record."""
    from ..graph.projection import find_impact, project_scoped_index_graph, registered_record_activity
    from .symbol_eval import _scope

    if (not isinstance(include_activity, bool) or isinstance(activity_limit, bool)
            or not isinstance(activity_limit, int) or not 1 <= activity_limit <= 50
            or not isinstance(record_id, str) or not record_id
            or any(isinstance(value, bool) or not isinstance(value, int) for value in (max_chunks, max_hops, max_nodes))
            or not 1 <= max_chunks <= 100 or not 1 <= max_hops <= 5 or not 1 <= max_nodes <= 500):
        raise ValueError("invalid record impact request or traversal budget")
    root = root if root is not None else _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("snapshot exceeds its size limit")
    snapshot = json.loads(raw)
    if not isinstance(snapshot, dict) or record_id not in snapshot.get("scope", {}).get("record_ids", []):
        raise PermissionError("record is outside the scoped snapshot")
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        decisions, _ = _scope(root, database, snapshot, store)
        row = store.connection.execute(
            "SELECT r.dataset_id,r.metadata_json,r.content_sha256,l.generation_id AS lexical,d.generation_id AS dense "
            "FROM records r JOIN product_lexical_active l ON l.record_id=r.id "
            "JOIN product_dense_active d ON d.record_id=r.id "
            "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
            "WHERE r.id=? AND r.revoked=0 AND r.split='train' AND g.state='active'", (record_id,)).fetchone()
        if row is None:
            raise PermissionError("record has no current authorized index pair")
        source = json.loads(row["metadata_json"])
        after = -1
        if cursor is not None:
            if not isinstance(cursor, str) or not 1 <= len(cursor) <= 8192:
                raise ValueError("invalid record impact cursor")
            try:
                cursor_data = json.loads(base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True))
            except (ValueError, UnicodeError, binascii.Error) as exc:
                raise ValueError("invalid record impact cursor") from exc
            if not isinstance(cursor_data, dict):
                raise ValueError("invalid record impact cursor")
            core = {key: value for key, value in cursor_data.items() if key != "cursor_id"}
            after = core.get("after_ordinal")
            if (set(core) != {"snapshot_id", "record_id", "lexical_generation", "after_ordinal"}
                    or cursor_data.get("cursor_id") != stable_id("record-impact-cursor", core)
                    or core["snapshot_id"] != snapshot["snapshot_id"] or core["record_id"] != record_id
                    or core["lexical_generation"] != row["lexical"] or isinstance(after, bool)
                    or not isinstance(after, int) or after < 0):
                raise PermissionError("record impact cursor does not match the current snapshot and index")
        chunks = store.connection.execute(
            "SELECT ordinal,id,start_char,end_char,content,content_sha256 FROM product_lexical_chunks "
            "WHERE generation_id=? AND ordinal>? ORDER BY ordinal LIMIT ?",
            (row["lexical"], after, max_chunks + 1)).fetchall()
        truncated = len(chunks) > max_chunks
        hits = []
        for chunk in chunks[:max_chunks]:
            # Blank chunks contain no searchable evidence and have no dense vector.
            if not chunk["content"].strip():
                continue
            citation = {"dataset_id": row["dataset_id"], "record_id": source.get("record_id"),
                        "record_stable_id": record_id, "source_url": source.get("source_url"),
                        "upstream_revision": source.get("upstream_revision"), "license": source.get("license"),
                        "license_url": source.get("license_url"), "split": "train",
                        "source_char_range": [chunk["start_char"], chunk["end_char"]],
                        "chunk_sha256": chunk["content_sha256"], "record_sha256": row["content_sha256"]}
            hits.append({**dict(chunk), "record_stable_id": record_id, "dataset_id": row["dataset_id"],
                         "split": "train", "citation": citation})
        impact = None
        if hits:
            graph = project_scoped_index_graph(store, hits, snapshot=snapshot, decisions=decisions)
            impact = find_impact(graph, stable_id("product-graph-record", record_id),
                                 max_hops=max_hops, max_nodes=max_nodes)
            impact["scope"] = "selected_record_active_index_chunks"
        activity = (registered_record_activity(store, record_id, decisions=decisions, snapshot_id=snapshot["snapshot_id"],
                                                limit=activity_limit)
                    if include_activity else None)
        _scope(root, database, snapshot, store)
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("record index changed during impact inspection")
        incomplete = impact is not None and (impact["node_limit_reached"] or impact["hop_limit_reached"])
        next_cursor = None
        if truncated and not incomplete:
            core = {"snapshot_id": snapshot["snapshot_id"], "record_id": record_id,
                    "lexical_generation": row["lexical"], "after_ordinal": chunks[max_chunks - 1]["ordinal"]}
            cursor_data = {**core, "cursor_id": stable_id("record-impact-cursor", core)}
            next_cursor = base64.urlsafe_b64encode(canonical_json(cursor_data)).decode("ascii")
    return {"schema": "newera-scoped-record-index-impact-v1", "snapshot_id": snapshot["snapshot_id"],
            "page_after_ordinal": after, "next_cursor": next_cursor, "continuation_blocked": incomplete,
            "record_id": record_id, "scanned_index_chunks": min(len(chunks), max_chunks),
            "projected_nonblank_chunks": len(hits), "chunk_limit_reached": truncated,
            "scope": "selected_record_active_index_chunks", "impact": impact, "registered_activity": activity,
            "external_copies": "not_evaluated", "training_effects": "not_evaluated"}


def build_scoped_code_graph(snapshot_path: Path, *, output_name: str, root: Path | None = None,
                            kgraph_root: Path = Path('kgraph'),
                            path_mode: str = 'record') -> dict[str, Any]:
    """Stage a private code index from at most ten currently authorized train records."""
    from ..catalog.scoped_snapshot import _bounded_bytes
    from ..graph.evidence import verify_record_digests
    from ..graph.projection import code_graph_record_path, code_graph_repository_claim
    from .symbol_eval import _scope

    if (not isinstance(output_name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.sqlite', output_name)
            or output_name == 'governance.sqlite' or not isinstance(path_mode, str)
            or path_mode not in {'record', 'repository_claim'}):
        raise ValueError('invalid code graph output name')
    root = Path(root if root is not None else _runtime_workspace_root()).resolve(strict=True)
    database = root / '.data/training_data_catalog/governance.sqlite'
    target = database.parent / output_name
    if target.exists() or target.is_symlink():
        raise FileExistsError('code graph output already exists')
    kgraph_root = Path(kgraph_root).resolve(strict=True)
    if not (kgraph_root / 'epsilongraph/code.py').is_file():
        raise ValueError('EpsilonGraph code builder is unavailable')
    raw = _bounded_bytes(Path(snapshot_path), 4 * 1024 * 1024)
    snapshot = json.loads(raw)
    with GovernanceStore(database, read_only=True) as store:
        decisions, ids = _scope(root, database, snapshot, store)
        if not 1 <= len(ids) <= 10:
            raise ValueError('code graph build requires 1–10 authorized records')
        generation = store.generation()
        version = store.connection.execute('PRAGMA data_version').fetchone()[0]
        allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
        evidence = verify_record_digests(store, [
            {'record_stable_id': rid, 'dataset_id': allowed[rid][0], 'split': 'train'} for rid in ids
        ], decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, generation=generation)
        proofs = {item['record_stable_id']: item for item in evidence}
        record_paths: dict[str, str] = {}
        repo_identity = None
        for rid in sorted(ids):
            if path_mode == 'record':
                record_paths[rid] = code_graph_record_path(rid)
                continue
            row = store.connection.execute('SELECT upstream_revision,metadata_json FROM records WHERE id=?', (rid,)).fetchone()
            metadata = json.loads(row['metadata_json']) if row is not None else None
            claim = code_graph_repository_claim(metadata.get('source_url') if isinstance(metadata, dict) else None,
                                                row['upstream_revision'] if row is not None else None)
            if claim is None or (repo_identity is not None and claim[:2] != repo_identity):
                raise ValueError('repository claim requires one GitHub repository and immutable revision')
            repo_identity = claim[:2]
            record_paths[rid] = claim[2]
        modules = [path[:-3].replace('/', '.').removesuffix('.__init__') for path in record_paths.values()]
        if len(set(record_paths.values())) != len(record_paths) or len(set(modules)) != len(modules):
            raise ValueError('repository claim paths or Python module names collide')
        with tempfile.TemporaryDirectory(prefix='.newera-code-graph-', dir=database.parent) as directory:
            private = Path(directory)
            source_dir = private / 'source'
            source_dir.mkdir(mode=0o700)
            expected: dict[str, str] = {}
            for rid in sorted(ids):
                _scope(root, database, snapshot, store)
                rows = store.connection.execute(
                    "SELECT start_char,end_char,content FROM chunks WHERE record_stable_id=? AND split='train' "
                    "AND revoked=0 ORDER BY start_char,id", (rid,),
                ).fetchall()
                pieces, covered = [], 0
                for start, end, content in rows:
                    if start > covered:
                        raise ValueError('record source contains a gap')
                    if end > covered:
                        pieces.append(content[max(0, covered - start):])
                        covered = end
                text = ''.join(pieces)
                if (len(text) != proofs[rid]['character_count']
                        or hashlib.sha256(text.encode('utf-8')).hexdigest() != proofs[rid]['record_sha256']):
                    raise PermissionError('record source changed during code graph preparation')
                relative = record_paths[rid]
                output = source_dir / relative
                output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
                    stream.write(text)
                    stream.flush()
                    os.fsync(stream.fileno())
                expected[relative] = proofs[rid]['record_sha256']
            candidate = private / 'candidate.sqlite'
            worker_code = ('import sys; sys.path.insert(0,sys.argv[1]); from epsilongraph import code; '
                           'code.build(sys.argv[2],sys.argv[3],incremental=False)')
            process = subprocess.Popen([sys.executable, '-I', '-c', worker_code, str(kgraph_root),
                                        str(source_dir), str(candidate)], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, cwd=private)
            deadline = time.monotonic() + 30
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('code graph build exceeded its time budget')
                    _scope(root, database, snapshot, store)
                    try:
                        process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode != 0:
                    raise ValueError('code graph builder failed; no index was staged')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            _scope(root, database, snapshot, store)
            if (store.generation() != generation or store.connection.execute('PRAGMA data_version').fetchone()[0] != version
                    or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
                    or _bounded_bytes(Path(snapshot_path), 4 * 1024 * 1024) != raw):
                raise PermissionError('authorization or snapshot changed during code graph build')
            candidate_info = candidate.lstat()
            if not stat.S_ISREG(candidate_info.st_mode) or candidate_info.st_size > 128 * 1024 * 1024:
                raise ValueError('code graph builder produced an invalid index')
            with closing(sqlite3.connect(candidate.as_uri() + '?mode=ro', uri=True)) as graph:
                if graph.execute("SELECT value FROM meta WHERE key='kind'").fetchone() != ('code',):
                    raise ValueError('code graph builder produced the wrong index kind')
                rows = graph.execute('SELECT rel,payload FROM extract ORDER BY rel').fetchall()
                if {row[0] for row in rows} != set(expected) or len(rows) != len(expected):
                    raise ValueError('code graph builder omitted or added source records')
                for path, payload in rows:
                    item = json.loads(payload)
                    if (item.get('rel') != path or not isinstance(item.get('src'), str)
                            or hashlib.sha256(item['src'].encode('utf-8')).hexdigest() != expected[path]):
                        raise ValueError('code graph builder changed a source record')
            os.chmod(candidate, 0o600)
            with candidate.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                os.fsync(stream.fileno())
            os.link(candidate, target, follow_symlinks=False)
            try:
                _fsync_directory(database.parent)
                _scope(root, database, snapshot, store)
                if (store.generation() != generation or store.connection.execute('PRAGMA data_version').fetchone()[0] != version
                        or _bounded_bytes(Path(snapshot_path), 4 * 1024 * 1024) != raw
                        or not os.path.samestat(candidate.stat(), target.stat(follow_symlinks=False))):
                    raise PermissionError('authorization or snapshot changed during code graph staging')
            except BaseException:
                try:
                    if os.path.samestat(candidate.stat(), target.stat(follow_symlinks=False)):
                        target.unlink()
                        _fsync_directory(database.parent)
                except FileNotFoundError:
                    pass
                raise
    return {'status': 'staged_unverified', 'records': len(expected), 'sha256': digest,
            'snapshot_id': snapshot['snapshot_id'], 'output_name': output_name,
            'record_modules': [{'record_id': rid, 'index_source_path': record_paths[rid],
                                'module': record_paths[rid][:-3].replace('/', '.').removesuffix('.__init__')}
                               for rid in sorted(ids)],
            'path_mode': path_mode, 'repository_claim': repo_identity,
            'builder_identity': 'not_evaluated', 'upstream_authenticity': 'not_evaluated',
            'training_eligibility': 'not_evaluated'}


def inspect_scoped_query_code_graph(destination: Path, bindings: list[dict[str, str]], *, publication_id: str,
                                    expected_projection_sha256: str | None = None,
                                    root: Path | None = None,
                                    graph_name: str = 'epsilongraph_code.sqlite',
                                    _discover_record_id: str | None = None, _prefix: str = '',
                                    _limit: int = 50) -> dict[str, Any]:
    """Inspect a fixed local code index only for records in a live published result."""
    from ..graph.projection import code_graph_record_path, code_graph_repository_claim, project_epsilongraph_code_edges
    from .symbol_eval import _scope

    if (not isinstance(bindings, list) or len(bindings) > 100
            or (_discover_record_id is None and not bindings)
            or (_discover_record_id is not None and (bindings or not isinstance(_discover_record_id, str)
                or not 1 <= len(_discover_record_id) <= 512))
            or not isinstance(_prefix, str) or len(_prefix) > 512
            or type(_limit) is not int or not 1 <= _limit <= 50
            or any(not isinstance(item, dict) or set(item) != {'symbol', 'record_id'}
                   or any(not isinstance(value, str) or not 1 <= len(value) <= 512 for value in item.values())
                   for item in bindings)
            or len({item['symbol'] for item in bindings}) != len(bindings)):
        raise ValueError('invalid code graph query bindings')
    if (not isinstance(graph_name, str)
            or re.fullmatch(r'(?:epsilongraph_code|candidate-code-graph-[A-Za-z0-9_-]{1,80})\.sqlite', graph_name) is None):
        raise ValueError('invalid code graph name')
    root = root if root is not None else _runtime_workspace_root()
    database = root / '.data/training_data_catalog/governance.sqlite'
    graph_path = root / '.data/training_data_catalog' / graph_name
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get('schema') != 'newera-published-hybrid-query-v1'
            or payload.get('publication_id') != publication_id or not isinstance(payload.get('hits'), list)):
        raise ValueError('published result is not a scoped hybrid query')
    returned: dict[str, tuple[str, str]] = {}
    for hit in payload['hits']:
        if not isinstance(hit, dict) or not isinstance(hit.get('citation'), dict):
            raise ValueError('published hit citation is invalid')
        citation = hit['citation']
        record_id, dataset, revision = hit.get('record_stable_id'), hit.get('dataset_id'), citation.get('upstream_revision')
        if (not all(isinstance(x, str) and x for x in (record_id, dataset, revision))
                or hit.get('split') != 'train' or citation.get('record_stable_id') != record_id
                or citation.get('dataset_id') != dataset or citation.get('split') != 'train'):
            raise ValueError('published hit citation is invalid')
        if record_id in returned and returned[record_id] != (dataset, revision):
            raise ValueError('published record citations disagree')
        returned[record_id] = (dataset, revision)
    if (any(item['record_id'] not in returned for item in bindings)
            or (_discover_record_id is not None and _discover_record_id not in returned)):
        raise PermissionError('code graph binding is not a returned record')
    mapped = [{'symbol': item['symbol'], 'record_id': item['record_id'],
               'dataset_id': returned[item['record_id']][0], 'revision': returned[item['record_id']][1]}
              for item in bindings]
    snapshot = _published_query_snapshot(database, destination, publication_id)
    if snapshot.get('snapshot_id') != payload.get('snapshot_id'):
        raise PermissionError('query snapshot identity changed')
    fd = os.open(graph_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        identity = os.fstat(fd)
        def recheck_graph_identity() -> None:
            current = os.stat(graph_path, follow_symlinks=False)
            if (not stat.S_ISREG(identity.st_mode) or not stat.S_ISREG(current.st_mode)
                    or (identity.st_dev, identity.st_ino) != (current.st_dev, current.st_ino)):
                raise PermissionError('code graph identity changed')
        recheck_graph_identity()
        with GovernanceStore(database, read_only=True) as store, \
                closing(sqlite3.connect(graph_path.as_uri() + '?mode=ro', uri=True, timeout=2)) as graph:
            graph.execute('PRAGMA query_only=ON')
            graph_version = graph.execute('PRAGMA data_version').fetchone()[0]
            recheck_graph_identity()
            decisions, _ = _scope(root, database, snapshot, store)
            truncated = False
            if _discover_record_id is not None:
                dataset, revision = returned[_discover_record_id]
                allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
                if allowed.get(_discover_record_id) != (dataset, 'train'):
                    raise PermissionError('code symbol discovery is outside current audit authorization')
                record = store.connection.execute('SELECT record_id,upstream_revision,metadata_json FROM records WHERE id=? AND revoked=0',
                                                  (_discover_record_id,)).fetchone()
                if record is None:
                    raise PermissionError('code symbol discovery record is unavailable')
                deadline = time.monotonic() + 3.0
                graph.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                try:
                    metadata = json.loads(record['metadata_json'])
                    claim = code_graph_repository_claim(metadata.get('source_url') if isinstance(metadata, dict) else None,
                                                        record['upstream_revision'])
                    names = graph.execute("SELECT path FROM notes WHERE layer IN (?,?,?) "
                        "AND status IN ('function','method','class') AND substr(path,1,length(?))=? "
                        "ORDER BY path LIMIT ?", (record['record_id'], code_graph_record_path(_discover_record_id),
                                                  claim[2] if claim else '', _prefix, _prefix, _limit + 1)).fetchall()
                except sqlite3.OperationalError as error:
                    if getattr(error, 'sqlite_errorcode', None) == sqlite3.SQLITE_INTERRUPT:
                        raise TimeoutError('code symbol discovery exceeded its time budget') from error
                    raise
                finally:
                    graph.set_progress_handler(None, 0)
                truncated = len(names) > _limit
                mapped = [{'symbol': row[0], 'record_id': _discover_record_id, 'dataset_id': dataset,
                           'revision': revision} for row in names[:_limit]]
            result = (project_epsilongraph_code_edges(store, graph, mapped, decisions=decisions,
                generation=store.generation(), expected_projection_sha256=expected_projection_sha256) if mapped else None)
            _scope(root, database, snapshot, store)
            final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
            recheck_graph_identity()
            if (hashlib.sha256(raw).digest() != hashlib.sha256(final).digest()
                    or graph.execute('PRAGMA data_version').fetchone()[0] != graph_version):
                raise PermissionError('query result or code graph changed during inspection')
    finally:
        os.close(fd)
    if _discover_record_id is not None:
        return {'schema': 'newera-scoped-query-code-symbols-v1', 'snapshot_id': snapshot['snapshot_id'],
                'publication_id': publication_id, 'graph_name': graph_name, 'record_id': _discover_record_id,
                'prefix': _prefix, 'symbols': [{'symbol': node['symbol'], 'record_id': _discover_record_id}
                                               for node in result['nodes']] if result else [],
                'truncated': truncated, 'projection_sha256': result['projection_sha256'] if result else None,
                'source_cache_integrity': result['source_cache_integrity'] if result else 'not_evaluated',
                'training_eligibility': 'not_evaluated'}
    return {'schema': 'newera-scoped-query-code-graph-v1', 'snapshot_id': snapshot['snapshot_id'],
            'publication_id': publication_id, 'graph_name': graph_name, 'graph': result}


def discover_scoped_query_code_symbols(destination: Path, record_id: str, *, publication_id: str,
                                       graph_name: str = 'epsilongraph_code.sqlite', prefix: str = '',
                                       limit: int = 50, root: Path | None = None) -> dict[str, Any]:
    """Find source-verified code definitions within one returned authorized record."""
    return inspect_scoped_query_code_graph(destination, [], publication_id=publication_id, graph_name=graph_name,
        root=root, _discover_record_id=record_id, _prefix=prefix, _limit=limit)


def inspect_scoped_query_python_relation(destination: Path, source_record_id: str, target_record_id: str, *,
                                         publication_id: str, source_symbol: str, target_symbol: str,
                                         root: Path | None = None,
                                         allow_scoped_target: bool = False) -> dict[str, Any]:
    """Compare a returned source with a returned or explicitly scoped target."""
    from ..graph.evidence import verify_python_import_fragment_relation
    from .symbol_eval import _scope

    if (any(not isinstance(value, str) or not 1 <= len(value) <= 512
            for value in (source_record_id, target_record_id, source_symbol, target_symbol))
            or source_record_id == target_record_id or not isinstance(allow_scoped_target, bool)):
        raise ValueError('invalid cross-record relation request')
    root = root if root is not None else _runtime_workspace_root()
    database = root / '.data/training_data_catalog/governance.sqlite'
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get('schema') != 'newera-published-hybrid-query-v1'
            or payload.get('publication_id') != publication_id or not isinstance(payload.get('hits'), list)):
        raise ValueError('published result is not a scoped hybrid query')
    citations: dict[str, tuple[str, str, str]] = {}
    for hit in payload['hits']:
        if (not isinstance(hit, dict) or not isinstance(hit.get('record_stable_id'), str)
                or hit['record_stable_id'] not in {source_record_id, target_record_id}):
            continue
        rid, citation = hit['record_stable_id'], hit.get('citation')
        if (not isinstance(citation, dict) or hit.get('split') != 'train'
                or not isinstance(hit.get('dataset_id'), str) or not hit['dataset_id']
                or citation.get('record_stable_id') != rid or citation.get('split') != 'train'
                or citation.get('dataset_id') != hit['dataset_id']
                or not isinstance(citation.get('record_sha256'), str)
                or not isinstance(citation.get('upstream_revision'), str)):
            raise ValueError('cross-record citation is invalid')
        identity = (hit['dataset_id'], citation['upstream_revision'], citation['record_sha256'])
        if rid in citations and citations[rid] != identity:
            raise ValueError('cross-record citations disagree')
        citations[rid] = identity
    if source_record_id not in citations or (target_record_id not in citations and not allow_scoped_target):
        raise PermissionError('cross-record relation requires a returned source and an eligible target')
    snapshot = _published_query_snapshot(database, destination, publication_id)
    if snapshot.get('snapshot_id') != payload.get('snapshot_id'):
        raise PermissionError('query snapshot identity changed')
    with GovernanceStore(database, read_only=True) as store:
        decisions, scope_ids = _scope(root, database, snapshot, store)
        generation = store.generation()
        target_origin = 'returned_evidence'
        if target_record_id not in citations:
            if target_record_id not in scope_ids:
                raise PermissionError('target is outside the authorized query snapshot')
            allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
            row = store.connection.execute('SELECT dataset_id,split,upstream_revision,content_sha256,revoked '
                                           'FROM records WHERE id=?', (target_record_id,)).fetchone()
            if (row is None or row['revoked'] or row['split'] != 'train'
                    or allowed.get(target_record_id) != (row['dataset_id'], 'train')):
                raise PermissionError('target is outside the authorized query snapshot')
            citations[target_record_id] = (row['dataset_id'], row['upstream_revision'], row['content_sha256'])
            target_origin = 'authorized_snapshot_scope'
        for rid, (dataset, revision, _) in citations.items():
            row = store.connection.execute('SELECT dataset_id,upstream_revision FROM records WHERE id=?', (rid,)).fetchone()
            if row is None or (row['dataset_id'], row['upstream_revision']) != (dataset, revision):
                raise PermissionError('cross-record citation revision changed')
        relation = verify_python_import_fragment_relation(store, source_record_id=source_record_id,
            target_record_id=target_record_id, source_symbol=source_symbol, target_symbol=target_symbol,
            decisions=decisions, generation=generation)
        if (relation['source_sha256'] != citations[source_record_id][2]
                or relation['target']['source_sha256'] != citations[target_record_id][2]):
            raise PermissionError('cross-record source digest differs from published citation')
        _scope(root, database, snapshot, store)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(raw).digest() != hashlib.sha256(final).digest():
        raise PermissionError('query result changed during cross-record inspection')
    return {'schema': 'newera-scoped-query-python-relation-v1', 'snapshot_id': snapshot['snapshot_id'],
            'publication_id': publication_id, 'target_origin': target_origin, 'relation': relation}


def inspect_scoped_query_python_fragments(destination: Path, record_id: str, *, publication_id: str,
                                          symbol: str | None = None, limit: int = 50,
                                          root: Path | None = None,
                                          allow_scoped_record: bool = False) -> dict[str, Any]:
    """Inspect definitions in returned evidence or an explicitly selected snapshot record."""
    from ..graph.evidence import verify_python_definition_fragments
    from ..graph.projection import code_graph_repository_claim
    from .symbol_eval import _scope

    if (not isinstance(record_id, str) or not 1 <= len(record_id) <= 512
            or not isinstance(allow_scoped_record, bool)):
        raise ValueError('a bounded returned record identity is required')
    root = root if root is not None else _runtime_workspace_root()
    database = root / '.data/training_data_catalog/governance.sqlite'
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get('schema') != 'newera-published-hybrid-query-v1'
            or payload.get('publication_id') != publication_id or not isinstance(payload.get('hits'), list)):
        raise ValueError('published result is not a scoped hybrid query')
    matching = [hit for hit in payload['hits'] if isinstance(hit, dict) and hit.get('record_stable_id') == record_id]
    if not matching and not allow_scoped_record:
        raise PermissionError('fragment record is not in returned evidence')
    citations = []
    for hit in matching:
        citation = hit.get('citation')
        if (not isinstance(citation, dict) or hit.get('split') != 'train'
                or not isinstance(hit.get('dataset_id'), str) or not hit['dataset_id']
                or citation.get('record_stable_id') != record_id or citation.get('split') != 'train'
                or citation.get('dataset_id') != hit.get('dataset_id')
                or not isinstance(citation.get('record_sha256'), str)
                or not isinstance(citation.get('upstream_revision'), str)):
            raise ValueError('fragment citation is invalid')
        citations.append((hit.get('dataset_id'), citation['upstream_revision'], citation['record_sha256']))
    if matching and (len(set(citations)) != 1 or not isinstance(citations[0][0], str)):
        raise ValueError('fragment citations disagree')
    snapshot = _published_query_snapshot(database, destination, publication_id)
    if snapshot.get('snapshot_id') != payload.get('snapshot_id'):
        raise PermissionError('query snapshot identity changed')
    with GovernanceStore(database, read_only=True) as store:
        decisions, scope_ids = _scope(root, database, snapshot, store)
        generation = store.generation()
        row = store.connection.execute('SELECT dataset_id,split,upstream_revision,content_sha256,revoked,metadata_json '
                                       'FROM records WHERE id=?', (record_id,)).fetchone()
        if not matching:
            allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
            if (record_id not in scope_ids or row is None or row['revoked'] or row['split'] != 'train'
                    or allowed.get(record_id) != (row['dataset_id'], 'train')):
                raise PermissionError('fragment record is outside the authorized query snapshot')
            dataset, revision, digest = row['dataset_id'], row['upstream_revision'], row['content_sha256']
        else:
            dataset, revision, digest = citations[0]
        if row is None or row['dataset_id'] != dataset or row['upstream_revision'] != revision:
            raise PermissionError('fragment record revision changed')
        fragment = verify_python_definition_fragments(store, record_id=record_id, dataset_id=dataset,
            decisions=decisions, generation=generation, symbol=symbol, limit=limit)
        if fragment['source_sha256'] != digest:
            raise PermissionError('fragment digest differs from published citation')
        metadata = json.loads(row['metadata_json'])
        claim = code_graph_repository_claim(metadata.get('source_url') if isinstance(metadata, dict) else None, revision)
        module = claim[2][:-3].replace('/', '.').removesuffix('.__init__') if claim else None
        qualified = [f"{module}.{item['observed_path']}" for item in fragment['definitions']] if module else []
        _scope(root, database, snapshot, store)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(raw).digest() != hashlib.sha256(final).digest():
        raise PermissionError('query result changed during fragment inspection')
    return {'schema': 'newera-scoped-query-python-fragments-v1', 'snapshot_id': snapshot['snapshot_id'],
            'publication_id': publication_id, 'record_origin': 'returned_evidence' if matching else 'authorized_snapshot_scope',
            'qualified_symbol_candidates': qualified, 'fragment': fragment}


def inspect_scoped_query_impact(destination: Path, record_id: str, *, publication_id: str,
                                max_hops: int = 3, max_nodes: int = 100, root: Path | None = None) -> dict[str, Any]:
    """Rebuild and traverse current returned-evidence lineage for one returned record."""
    from ..graph.projection import find_impact, project_scoped_index_graph
    from ..search.fusion import group_returned_evidence
    from .symbol_eval import _scope

    if not isinstance(record_id, str) or not record_id:
        raise ValueError("a returned record ID is required")
    root = root if root is not None else _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    grouped = group_returned_evidence(payload["hits"])
    if record_id not in {item["source"]["record_stable_id"] for item in grouped}:
        raise PermissionError("requested record is not in returned evidence")
    snapshot = _published_query_snapshot(database, destination, publication_id)
    with GovernanceStore(database, read_only=True) as store:
        decisions, _ = _scope(root, database, snapshot, store)
        graph = project_scoped_index_graph(store, payload["hits"], snapshot=snapshot, decisions=decisions)
        result = find_impact(graph, stable_id("product-graph-record", record_id),
                             max_hops=max_hops, max_nodes=max_nodes)
        _scope(root, database, snapshot, store)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(raw).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during impact inspection")
    return {"schema": "newera-scoped-query-impact-v1", "snapshot_id": snapshot["snapshot_id"],
            "publication_id": publication_id, "impact": result}


_CONTEXT_MAX_BYTES = 131072
_CONTEXT_MAX_CHUNK_BYTES = 65536


def _fit_context_rows(rows: list, center: int, *, max_bytes: int) -> list:
    """Select a contiguous window around the page center without reading content."""
    middle = next(i for i, row in enumerate(rows) if row["ordinal"] == center)
    if rows[middle]["bytes"] > _CONTEXT_MAX_CHUNK_BYTES or rows[middle]["bytes"] > max_bytes:
        raise ValueError("context center exceeds its bounded output budget")
    left = right = middle
    total = rows[middle]["bytes"]
    left_open = right_open = True
    while (left_open and left > 0) or (right_open and right + 1 < len(rows)):
        use_left = left_open and left > 0 and (not right_open or right + 1 >= len(rows)
                    or middle - left <= right - middle)
        candidate = rows[left - 1] if use_left else rows[right + 1]
        size = candidate["bytes"]
        if size > _CONTEXT_MAX_CHUNK_BYTES or total + size > max_bytes:
            if use_left:
                left_open = False
            else:
                right_open = False
        else:
            total += size
            if use_left:
                left -= 1
            else:
                right += 1
    return rows[left:right + 1]


def inspect_scoped_query_context(destination: Path, chunk_id: str, *, publication_id: str,
                                 radius: int = 1, offset: int = 0, root: Path | None = None,
                                 assemble: bool = False, definition_symbol: str | None = None,
                                 fit_budget: bool = False) -> dict[str, Any]:
    """Return one bounded, source-verified page in a published hit's record."""
    from ..graph.evidence import assemble_verified_context, verify_record_digests
    from ..search.symbol import is_symbol_literal
    from .symbol_eval import _scope

    if (not isinstance(chunk_id, str) or not chunk_id or len(chunk_id) > 512
            or isinstance(radius, bool) or not isinstance(radius, int) or not 0 <= radius <= 32
            or isinstance(offset, bool) or not isinstance(offset, int) or not -1_000_000 <= offset <= 1_000_000
            or not isinstance(assemble, bool) or not isinstance(fit_budget, bool)
            or (definition_symbol is not None and (not assemble or not is_symbol_literal(definition_symbol)))):
        raise ValueError("a returned chunk, radius in [0,32] and bounded integer offset are required")
    root = root if root is not None else _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    matches = [hit for hit in payload["hits"] if isinstance(hit, dict) and hit.get("id") == chunk_id]
    if len(matches) != 1:
        raise PermissionError("context anchor must be one unique returned chunk")
    hit = matches[0]
    record_id, dataset = hit.get("record_stable_id"), hit.get("dataset_id")
    citation = hit.get("citation")
    if (not isinstance(record_id, str) or not isinstance(dataset, str) or hit.get("split") != "train"
            or not isinstance(citation, dict) or citation.get("record_stable_id") != record_id
            or citation.get("dataset_id") != dataset or citation.get("split") != "train"):
        raise ValueError("returned chunk citation is invalid")
    snapshot = _published_query_snapshot(database, destination, publication_id)
    lexical = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
    dense = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
    if (lexical.get(record_id) != hit.get("index_generation_id")
            or dense.get(record_id) != hit.get("dense_generation_id") or lexical.get(record_id) is None
            or dense.get(record_id) is None):
        raise PermissionError("returned chunk index generation differs from snapshot")
    with GovernanceStore(database, read_only=True) as store:
        decisions, _ = _scope(root, database, snapshot, store)
        conn = store.connection
        version, generation = conn.execute("PRAGMA data_version").fetchone()[0], store.generation()
        allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
        if allowed.get(record_id) != (dataset, "train"):
            raise PermissionError("context record is outside current audit authorization")
        center = conn.execute("SELECT c.ordinal,c.start_char,c.end_char,c.content_sha256,lg.expected_count "
            "FROM product_lexical_active l JOIN product_lexical_chunks c ON c.generation_id=l.generation_id "
            "JOIN product_lexical_generations lg ON lg.id=l.generation_id AND lg.record_id=l.record_id "
            "JOIN product_dense_active d ON d.record_id=l.record_id "
            "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
            "WHERE l.record_id=? AND l.generation_id=? AND d.generation_id=? AND g.state='active' "
            f"AND lg.state='active' AND {catalog_generation_filter(conn, 'lg')} AND c.id=?",
            (record_id, lexical[record_id], dense[record_id], generation, chunk_id)).fetchone()
        if (center is None or center["start_char"] != hit.get("start_char") or center["end_char"] != hit.get("end_char")
                or center["content_sha256"] != hit.get("content_sha256")
                or citation.get("chunk_sha256") != hit.get("content_sha256")
                or citation.get("source_char_range") != [hit.get("start_char"), hit.get("end_char")]
                or not isinstance(hit.get("content"), str)
                or hashlib.sha256(hit["content"].encode("utf-8")).hexdigest() != center["content_sha256"]
                or not 0 <= center["ordinal"] < center["expected_count"]):
            raise PermissionError("context anchor differs from active indexed evidence")
        page_center = center["ordinal"] + offset
        if not 0 <= page_center < center["expected_count"]:
            raise ValueError("context offset is outside the record")
        lo = max(0, page_center - radius)
        hi = min(center["expected_count"] - 1, page_center + radius)
        rows = conn.execute("SELECT ordinal,id,start_char,end_char,content_sha256,length(CAST(content AS BLOB)) AS bytes "
            "FROM product_lexical_chunks WHERE generation_id=? AND ordinal BETWEEN ? AND ? ORDER BY ordinal",
            (lexical[record_id], lo, hi)).fetchall()
        expected = set(range(lo, hi + 1))
        if (not rows or {row["ordinal"] for row in rows} != expected or len(rows) > 65
                or any(type(row["bytes"]) is not int or row["bytes"] < 0 for row in rows)):
            raise ValueError("context has incomplete or invalid index rows")
        over_budget = (any(row["bytes"] > _CONTEXT_MAX_CHUNK_BYTES for row in rows)
                       or sum(row["bytes"] for row in rows) > _CONTEXT_MAX_BYTES)
        if over_budget and not fit_budget:
            raise ValueError("context exceeds its bounded output budget")
        if over_budget:
            rows = _fit_context_rows(rows, page_center, max_bytes=_CONTEXT_MAX_BYTES)
            lo, hi = rows[0]["ordinal"], rows[-1]["ordinal"]
        chunks = []
        for row in rows:
            source = conn.execute("SELECT c.content,r.content_sha256 AS record_sha256 "
                "FROM product_lexical_chunks c JOIN records r ON r.id=? "
                "WHERE c.generation_id=? AND c.id=? AND r.dataset_id=? AND r.split='train' AND r.revoked=0",
                (record_id, lexical[record_id], row["id"], dataset)).fetchone()
            if (source is None or not isinstance(source["content"], str) or row["start_char"] < 0
                    or row["end_char"] - row["start_char"] != len(source["content"])
                    or source["record_sha256"] != citation.get("record_sha256")
                    or hashlib.sha256(source["content"].encode("utf-8")).hexdigest() != row["content_sha256"]):
                raise PermissionError("context chunk differs from the current source record")
            if row["id"] == chunk_id and source["content"] != hit.get("content"):
                raise PermissionError("context anchor content differs from published evidence")
            chunks.append({"id": row["id"], "ordinal_offset": row["ordinal"] - center["ordinal"],
                           "content": source["content"], "content_sha256": row["content_sha256"],
                           "start_char": row["start_char"], "end_char": row["end_char"],
                           "citation": {**citation, "source_char_range": [row["start_char"], row["end_char"]],
                                        "chunk_sha256": row["content_sha256"]}})
        if lo <= center["ordinal"] <= hi and sum(item["id"] == chunk_id for item in chunks) != 1:
            raise PermissionError("context anchor is missing")
        proof = verify_record_digests(store, [{"record_stable_id": record_id, "dataset_id": dataset, "split": "train"}],
            decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, generation=generation,
            evidence_chunks=[{**item, "record_stable_id": record_id} for item in chunks])
        if len(proof) != 1 or proof[0]["record_sha256"] != citation.get("record_sha256"):
            raise PermissionError("context record digest differs from its citation")
        assembled = assemble_verified_context(chunks, anchor_id=chunk_id, definition_symbol=definition_symbol) if assemble else None
        _scope(root, database, snapshot, store)
        if (store.generation() != generation or conn.execute("PRAGMA data_version").fetchone()[0] != version
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value) != allowed
                or conn.execute("PRAGMA data_version").fetchone()[0] != version):
            raise PermissionError("context authorization or index changed")
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(raw).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during context inspection")
    result = {"schema": "newera-scoped-query-context-v1", "snapshot_id": snapshot["snapshot_id"],
            "publication_id": publication_id, "anchor_chunk_id": chunk_id, "radius": radius, "offset": offset,
            "previous_offset": max(0, lo - (1 if over_budget else radius + 1)) - center["ordinal"] if lo > 0 else None,
            "next_offset": min(center["expected_count"] - 1, hi + (1 if over_budget else radius + 1)) - center["ordinal"]
                if hi + 1 < center["expected_count"] else None,
            "chunks": chunks, "context_status": "source_slice_verified_unranked",
            "budget_truncated": over_budget,
            "semantic_support": "not_evaluated", "training_eligibility": "not_evaluated"}
    if assemble:
        result["assembled_context"] = assembled
        result["definition_symbol"] = definition_symbol
    return result


def _read_scoped_request_bytes(request_path: Path) -> bytes:
    with request_path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        data = stream.read(1024 * 1024 + 1)
        after = os.fstat(stream.fileno())
    current = request_path.stat()
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)  # noqa: E731
    if len(data) > 1024 * 1024:
        raise ValueError("query request exceeds its size limit")
    if identity(before) != identity(after) or identity(after) != identity(current) or len(data) != before.st_size:
        raise PermissionError("query request changed during verification")
    return data


def verify_scoped_query_request(destination: Path, request_path: Path, *, publication_id: str,
                                root: Path | None = None) -> dict[str, Any]:
    """Compare exact request bytes with a currently authorized published query."""

    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(initial)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id):
        raise ValueError("published result is not a scoped hybrid query")
    recorded = payload.get("request_sha256")
    if recorded is not None and (not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded)):
        raise ValueError("published request digest is invalid")
    request = _read_scoped_request_bytes(request_path)
    digest = hashlib.sha256(request).hexdigest()
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest() or _read_scoped_request_bytes(request_path) != request:
        raise PermissionError("query result or request changed during verification")
    return {"schema": "newera-scoped-request-verification-v1", "publication_id": publication_id,
            "snapshot_id": payload["snapshot_id"], "request_sha256": digest,
            "status": "unavailable" if recorded is None else "match" if digest == recorded else "mismatch",
            "verification_scope": "exact_request_bytes_and_current_publication",
            "semantic_correctness": "not_evaluated"}


def prepare_scoped_focus_request(destination: Path, request_path: Path, record_ids: list[str], *,
                                 publication_id: str, root: Path | None = None) -> dict[str, Any]:
    """Build a follow-up request only for records in a current, request-bound publication."""
    from ..search.symbol import validate_included_record_ids

    selected = validate_included_record_ids(record_ids)
    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(initial)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    returned = {hit["record_stable_id"] for hit in payload["hits"] if isinstance(hit, dict)
                and isinstance(hit.get("record_stable_id"), str)}
    if not set(selected).issubset(returned):
        raise PermissionError("selected records must be in the published query results")
    request_bytes = _read_scoped_request_bytes(request_path)
    if payload.get("request_sha256") != hashlib.sha256(request_bytes).hexdigest():
        raise PermissionError("original request does not match the published query")
    request = json.loads(request_bytes)
    if not isinstance(request, dict) or not isinstance(request.get("query"), str):
        raise ValueError("original query request is invalid")
    if set(selected).intersection(request.get("exclude_record_ids", [])):
        raise PermissionError("selected records conflict with the original exclusions")
    if not isinstance(payload.get("snapshot_id"), str) or not 1 <= len(payload["snapshot_id"]) <= 512:
        raise ValueError("published query has an invalid snapshot ID")
    focused = {**request, "include_record_ids": selected, "expected_snapshot_id": payload["snapshot_id"]}
    focused.pop("max_chunks_per_record", None)
    focused.pop("prefer_definition_headers", None)
    focused.pop("prefer_lexical_dense_consensus", None)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest() or _read_scoped_request_bytes(request_path) != request_bytes:
        raise PermissionError("query result or request changed during focus preparation")
    return focused


def prepare_scoped_exclusion_request(destination: Path, request_path: Path, record_ids: list[str], *,
                                     publication_id: str, root: Path | None = None) -> dict[str, Any]:
    """Prepare a same-snapshot follow-up that excludes explicitly selected returned records."""
    from ..search.symbol import validate_excluded_record_ids, validate_included_record_ids

    selected = validate_included_record_ids(record_ids)
    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(initial)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    returned = {hit["record_stable_id"] for hit in payload["hits"] if isinstance(hit, dict)
                and isinstance(hit.get("record_stable_id"), str)}
    if not set(selected).issubset(returned):
        raise PermissionError("selected records must be in the published query results")
    request_bytes = _read_scoped_request_bytes(request_path)
    if payload.get("request_sha256") != hashlib.sha256(request_bytes).hexdigest():
        raise PermissionError("original request does not match the published query")
    request = json.loads(request_bytes)
    if not isinstance(request, dict) or not isinstance(request.get("query"), str):
        raise ValueError("original query request is invalid")
    excluded = validate_excluded_record_ids(request.get("exclude_record_ids", []))
    if set(selected).intersection(excluded):
        raise PermissionError("returned record conflicts with original exclusions")
    combined = validate_excluded_record_ids([*excluded, *selected])
    if not isinstance(payload.get("snapshot_id"), str) or not 1 <= len(payload["snapshot_id"]) <= 512:
        raise ValueError("published query has an invalid snapshot ID")
    narrowed = {**request, "exclude_record_ids": combined, "expected_snapshot_id": payload["snapshot_id"]}
    if "include_record_ids" in request:
        included = validate_included_record_ids(request["include_record_ids"])
        if not set(selected).issubset(included):
            raise PermissionError("returned record exceeds the original included scope")
        remaining = [record_id for record_id in included if record_id not in selected]
        if not remaining:
            raise ValueError("exclusion would empty the explicitly included record scope")
        narrowed["include_record_ids"] = remaining
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest() or _read_scoped_request_bytes(request_path) != request_bytes:
        raise PermissionError("query result or request changed during exclusion preparation")
    return narrowed


def verify_scoped_query_records(destination: Path, record_ids: list[str], *, publication_id: str,
                                root: Path | None = None) -> dict[str, Any]:
    """Reconstruct returned records and bind their evidence chunks to source text."""
    from ..graph.evidence import verify_record_digests
    from ..search.fusion import group_returned_evidence
    from .symbol_eval import _scope

    if (not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 10
            or any(not isinstance(item, str) or not item for item in record_ids)
            or len(set(record_ids)) != len(record_ids)):
        raise ValueError("record verification requires 1-10 unique returned record IDs")
    project_root, database = _query_runtime_roots(root)
    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    grouped = group_returned_evidence(payload["hits"])
    by_id = {item["source"]["record_stable_id"]: item["source"] for item in grouped}
    if not set(record_ids) <= set(by_id):
        raise PermissionError("requested records are not all in returned evidence")
    selected = [{"record_stable_id": item, "dataset_id": by_id[item]["dataset_id"], "split": by_id[item]["split"]}
                for item in record_ids]
    chunks = [item for item in payload["hits"] if item["record_stable_id"] in set(record_ids)]
    snapshot = _published_query_snapshot(database, destination, publication_id)
    with GovernanceStore(database, read_only=True) as store:
        decisions, _ = _scope(project_root, database, snapshot, store)
        results = verify_record_digests(store, selected, decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW,
                                        generation=snapshot["governance_database"]["generation"], evidence_chunks=chunks)
        if any(item["record_sha256"] != by_id[item["record_stable_id"]].get("record_sha256") for item in results):
            raise ValueError("returned citation record digest differs from reconstructed source")
        _scope(project_root, database, snapshot, store)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(raw).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during record verification")
    return {"schema": "newera-scoped-record-verification-v1", "publication_id": publication_id,
            "snapshot_id": payload["snapshot_id"], "results": results,
            "verification_scope": "requested_returned_records_and_chunks",
            "semantic_support": "not_evaluated", "upstream_authenticity": "not_evaluated"}


def verify_scoped_query_spans(destination: Path, requests: list[dict[str, Any]], *, publication_id: str,
                              root: Path | None = None) -> dict[str, Any]:
    """Verify proposed exact spans against a currently authorized published result."""
    from ..graph.evidence import verify_spans
    from ..search.fusion import group_returned_evidence

    raw = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("schema") != "newera-published-hybrid-query-v1"
            or payload.get("publication_id") != publication_id or not isinstance(payload.get("hits"), list)):
        raise ValueError("published result is not a scoped hybrid query")
    hits = payload["hits"]
    group_returned_evidence(hits)
    results = verify_spans([{"evidence_hits": hits}], requests)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if not hashlib.sha256(raw).digest() == hashlib.sha256(final).digest():
        raise PermissionError("query result changed during span verification")
    return {"schema": "newera-scoped-span-verification-v1", "publication_id": publication_id,
            "snapshot_id": payload["snapshot_id"], "results": results,
            "verification_scope": "returned_chunks_only", "semantic_support": "not_evaluated",
            "upstream_authenticity": "not_evaluated"}


def verify_scoped_evidence_chain(destination: Path, requests: list[dict[str, Any]], *, publication_id: str,
                                 root: Path | None = None) -> dict[str, Any]:
    """Bind verified quotations to reconstructed stored records and one live publication."""
    initial = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    spans = verify_scoped_query_spans(destination, requests, publication_id=publication_id, root=root)
    record_ids = sorted({item["record_stable_id"] for item in spans["results"] if item["status"] == "verified_exact"})
    if len(record_ids) > 10:
        raise ValueError("evidence verification covers at most 10 distinct records")
    records = (verify_scoped_query_records(destination, record_ids, publication_id=publication_id, root=root)
               if record_ids else None)
    final = consume_scoped_query_result(destination, publication_id=publication_id, root=root)
    if hashlib.sha256(initial).digest() != hashlib.sha256(final).digest():
        raise PermissionError("query result changed during evidence chain verification")
    if records is not None and records["snapshot_id"] != spans["snapshot_id"]:
        raise PermissionError("evidence verification snapshots differ")
    by_record = {item["record_stable_id"]: item for item in records["results"]} if records else {}
    linked = []
    for span in spans["results"]:
        if span["status"] == "verified_exact":
            record = by_record[span["record_stable_id"]]
            linked.append({**span, "stored_record_status": record["status"], "record_sha256": record["record_sha256"]})
        else:
            linked.append({**span, "stored_record_status": "not_checked"})
    return {"schema": "newera-scoped-evidence-chain-v1", "snapshot_id": spans["snapshot_id"],
            "publication_id": publication_id, "results": linked, "verified_record_count": len(record_ids),
            "verification_scope": "returned_chunks_and_stored_record", "semantic_support": "not_evaluated",
            "upstream_authenticity": "not_evaluated"}


def evaluate_published_scope(snapshot_path: Path) -> dict[str, Any]:
    """Evaluate the frozen contextual development suite against active audit indexes."""
    from .symbol_eval import _scope, evaluate_published_hybrid

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    suite_path = root / ".data/diagnostics/rag_product_engineering_baseline/symbol-context-suite-20261115.json"
    with snapshot_path.open("rb") as stream:
        raw_snapshot = stream.read(4 * 1024 * 1024 + 1)
    with suite_path.open("rb") as stream:
        raw_suite = stream.read(1024 * 1024 + 1)
    if (len(raw_snapshot) > 4 * 1024 * 1024 or len(raw_suite) > 1024 * 1024
            or hashlib.sha256(raw_suite).hexdigest() != "94c9358637ad508fe4650b6883e8280d2d8b727af0b3ffb11ab09e65c2b105f8"):
        raise PermissionError("snapshot is oversized or the frozen development suite has changed")
    snapshot, suite = json.loads(raw_snapshot), json.loads(raw_suite)
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as store:
        _scope(root, database, snapshot, store)
        config_path = current_runtime_context().resolve_project_path("project/configs/data/governance_rag_models.json")
        config = json.loads(config_path.read_bytes())["embedding"]
        embedder = LocalE5Embedder(_snapshot_model_path(snapshot["model_path"]), model_revision=config["revision"],
                                   device="cuda:0", batch_size=2)
        embedder.enable_device_telemetry()
        torch.cuda.reset_peak_memory_stats(device)
        result = evaluate_published_hybrid(root, database, snapshot, suite, embedder)
        telemetry = embedder.device_execution_report()
        _scope(root, database, snapshot, store)
    return {**result, "suite_sha256": hashlib.sha256(raw_suite).hexdigest(),
            "snapshot_sha256": hashlib.sha256(raw_snapshot).hexdigest(), "telemetry": telemetry,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "training_eligibility": "not_evaluated"}


def evaluate_natural_scope(snapshot_path: Path, suite_path: Path, suite_sha256: str) -> dict[str, Any]:
    """Evaluate a caller-frozen development suite through the ROCm-only path."""
    from .symbol_eval import _load, _scope, evaluate_natural_language

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    snapshot, snapshot_digest = _load(snapshot_path)
    suite, suite_digest = _load(suite_path, limit=1024 * 1024)
    if not re.fullmatch(r"[0-9a-f]{64}", suite_sha256) or suite_digest != suite_sha256:
        raise PermissionError("development suite digest changed")
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as store:
        _scope(root, database, snapshot, store)
        config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
        embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                   device="cuda:0", batch_size=2)
        embedder.enable_device_telemetry()
        torch.cuda.reset_peak_memory_stats(device)
        result = evaluate_natural_language(root, database, snapshot, suite, embedder)
        telemetry = embedder.device_execution_report()
        _scope(root, database, snapshot, store)
    return {**result, "suite_sha256": suite_digest, "snapshot_sha256": snapshot_digest, "telemetry": telemetry,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "training_eligibility": "not_evaluated"}


def compare_real_blocked_scope(snapshot_path: Path, suite_path: Path, suite_sha256: str) -> dict[str, Any]:
    """Compare full and blocked GPU rankings on the same live-authorized dense scope."""
    from .symbol_eval import _load, _scope

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    snapshot, snapshot_digest = _load(snapshot_path)
    suite, digest = _load(suite_path, limit=1024 * 1024)
    queries = suite.get("queries")
    view_cases = suite.get("view_cases", [])
    if (digest != suite_sha256 or not re.fullmatch(r"[0-9a-f]{64}", suite_sha256)
            or suite.get("schema") != "newera-blocked-rank-development-v1" or suite.get("split") != "development-only"
            or not isinstance(queries, list) or not 1 <= len(queries) <= 4
            or any(not isinstance(q, str) or not q.strip() or len(q) > 512 for q in queries)
            or not isinstance(view_cases, list) or len(view_cases) > 4
            or any(not isinstance(item, dict) or set(item) != {"query", "alias"}
                   or any(not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > 512
                          for key in ("query", "alias")) or item["query"] == item["alias"] for item in view_cases)
            or len(set(queries)) != len(queries)):
        raise ValueError("invalid frozen blocked ranking suite")
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as store:
        decisions, ids = _scope(root, database, snapshot, store)
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        authorized = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
        lexical = {item["record_id"]: item["generation_id"] for item in snapshot["lexical_generations"]}
        dense = {item["record_id"]: item["generation_id"] for item in snapshot["dense_generations"]}
        config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
        embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                   device="cuda:0", batch_size=2)
        embedder.enable_device_telemetry()
        torch.cuda.reset_peak_memory_stats(device)
        rows: list[Any] = []
        row_records: list[str] = []
        content_bytes = 0
        for record_id in ids:
            if authorized.get(record_id) != (snapshot["scope"]["dataset_ids"][0], "train"):
                raise PermissionError("comparison record is not authorized audit/train")
            pair = store.connection.execute(
                "SELECT l.generation_id AS lexical,d.generation_id AS dense,g.model_revision,g.dimensions,"
                "g.expected_count,g.expected_ids_sha256 FROM product_lexical_active l "
                "JOIN product_dense_active d ON d.record_id=l.record_id "
                "JOIN product_dense_generations g ON g.id=d.generation_id AND g.lexical_generation_id=l.generation_id "
                "WHERE l.record_id=? AND g.state='active'", (record_id,)).fetchone()
            source = _lexical_row(store, lexical[record_id], decisions)
            record = store.connection.execute("SELECT content_sha256 FROM records WHERE id=? AND revoked=0",
                                              (record_id,)).fetchone()
            if (pair is None or pair["lexical"] != lexical[record_id] or pair["dense"] != dense[record_id]
                    or source["record_id"] != record_id or source["state"] != "active"
                    or record is None or record["content_sha256"] != source["source_sha256"]
                    or pair["model_revision"] != embedder.model_revision or pair["dimensions"] != 384
                    or len(rows) + pair["expected_count"] > 16384):
                raise PermissionError("comparison active index differs from snapshot or exceeds budget")
            current = store.connection.execute(
                "SELECT c.id,c.content,c.content_sha256,v.vector,v.vector_sha256 FROM product_lexical_chunks c "
                "JOIN product_dense_vectors v ON v.chunk_id=c.id "
                "WHERE c.generation_id=? AND v.generation_id=? ORDER BY c.ordinal LIMIT 4097",
                (pair["lexical"], pair["dense"])).fetchall()
            if (len(current) != pair["expected_count"] or _ids_digest([row["id"] for row in current]) != pair["expected_ids_sha256"]
                    or any(len(row["vector"]) != 1536 or hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]
                           or hashlib.sha256(row["content"].encode()).hexdigest() != row["content_sha256"]
                           or not np.isfinite(np.frombuffer(row["vector"], dtype="<f4")).all() for row in current)):
                raise ValueError("comparison dense inventory is inconsistent")
            content_bytes += sum(len(row["content"].encode()) for row in current)
            if content_bytes > 64 * 1024 * 1024:
                raise ValueError("comparison content exceeds 64 MiB")
            rows.extend(current)
            row_records.extend([record_id] * len(current))
        if not 4096 < len(rows) <= 16384:
            raise ValueError("comparison requires 4097-16384 real vectors")
        matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
        vectors = embedder.encode_queries_device(queries)
        if (not torch.is_tensor(vectors) or vectors.device != device or vectors.shape != (len(queries), 384)
                or not bool(torch.isfinite(vectors).all().item())
                or bool((torch.linalg.vector_norm(vectors.float(), dim=1) == 0).any().item())):
            raise RuntimeError("comparison query vectors must be finite nonzero ROCm vectors")
        vectors = torch.nn.functional.normalize(vectors.float(), dim=1)
        matrix_device = torch.as_tensor(matrix, dtype=torch.float32, device=device)
        cases = []
        for index, query in enumerate(queries):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            reference = matrix_device @ vectors[index]
            reference_positions = torch.argsort(reference, descending=True, stable=True)[:50]
            end.record()
            torch.cuda.synchronize(device)
            full_ms = float(start.elapsed_time(end))
            start.record()
            actual_scores, actual_positions = _blocked_single_vector_topk(vectors[index], matrix, limit=50)
            end.record()
            torch.cuda.synchronize(device)
            blocked_ms = float(start.elapsed_time(end))
            positions = actual_positions
            expected = reference_positions
            error = float(torch.max(torch.abs(actual_scores - reference[positions])).item())
            matching = bool(torch.equal(positions, expected))
            actual_list, expected_list = positions.tolist(), expected.tolist()
            overlap = len(set(actual_list).intersection(expected_list))
            mismatch_gaps = [abs(float(reference[actual].item()) - float(reference[wanted].item()))
                             for actual, wanted in zip(actual_list, expected_list, strict=True) if actual != wanted]
            start.record()
            legacy_scores, legacy_positions = _dense_block_topk(vectors[index:index + 1], matrix, limit=50, block_rows=4096)
            end.record()
            torch.cuda.synchronize(device)
            legacy_ms = float(start.elapsed_time(end))
            legacy_list = legacy_positions[0].tolist()
            legacy_gaps = [abs(float(reference[actual].item()) - float(reference[wanted].item()))
                           for actual, wanted in zip(legacy_list, expected_list, strict=True) if actual != wanted]
            rank_ids = [rows[int(position)]["id"] for position in positions.tolist()]
            cases.append({"query_sha256": hashlib.sha256(query.encode()).hexdigest(), "top50_match": matching,
                          "top50_set_overlap": overlap, "rank_mismatches": len(mismatch_gaps),
                          "max_mismatched_reference_score_gap": max(mismatch_gaps, default=0.0),
                          "max_absolute_score_error": error, "rank_ids_sha256": hashlib.sha256(canonical_json(rank_ids)).hexdigest(),
                          "full_gpu_event_ms": full_ms, "blocked_gpu_event_ms": blocked_ms,
                          "legacy_blocked_matmul": {"top50_match": bool(torch.equal(legacy_positions[0], expected)),
                              "top50_set_overlap": len(set(legacy_list).intersection(expected_list)),
                              "rank_mismatches": len(legacy_gaps),
                              "max_mismatched_reference_score_gap": max(legacy_gaps, default=0.0),
                              "max_absolute_score_error": float(torch.max(torch.abs(legacy_scores[0] - reference[legacy_positions[0]])).item()),
                              "gpu_event_ms": legacy_ms}})
        view_results = []
        for case in view_cases:
            query, alias = case["query"], case["alias"]
            domain_texts = _bounded_scoped_query_views(query, embedder._tokenizer)
            if len(domain_texts) != 2 or len(embedder._tokenizer("query: " + alias, truncation=False)["input_ids"]) > 512:
                raise ValueError("view comparison requires a bounded Han query and alias")
            encoded = embedder.encode_queries_device([*domain_texts, alias])
            if (not torch.is_tensor(encoded) or encoded.device != device or encoded.shape != (3, 384)
                    or not bool(torch.isfinite(encoded).all().item())
                    or bool((torch.linalg.vector_norm(encoded.float(), dim=1) == 0).any().item())):
                raise RuntimeError("view comparison requires finite nonzero ROCm vectors")
            domain_vector = encoded[:1] + 0.5 * encoded[1:2]
            if bool((torch.linalg.vector_norm(domain_vector.float(), dim=1) == 0).any().item()):
                raise RuntimeError("combined comparison query vector must be nonzero")
            original_scores = matrix_device @ torch.nn.functional.normalize(encoded[:1].float(), dim=1)[0]
            domain_scores = matrix_device @ torch.nn.functional.normalize(domain_vector.float(), dim=1)[0]
            reference_domain, reference_selection = _select_domain_scores(original_scores, domain_scores, row_records)
            expected_domain = torch.argsort(reference_domain, descending=True, stable=True)[:50].tolist()
            actual_domain, domain_values, _, _, actual_selection = _blocked_scoped_dense_ranks(
                matrix, encoded[:2], domain_vector, row_records, limit=50, domain_view=True, alias=False)
            alias_views = torch.cat((encoded[:1], encoded[2:3]), dim=0)
            actual_primary, primary_values, actual_alias, alias_values, alias_selection = _blocked_scoped_dense_ranks(
                matrix, alias_views, encoded[:1], row_records, limit=50, domain_view=False, alias=True)
            alias_scores = matrix_device @ torch.nn.functional.normalize(encoded[2:3].float(), dim=1)[0]
            expected_primary = torch.argsort(original_scores, descending=True, stable=True)[:50].tolist()
            expected_alias = torch.argsort(alias_scores, descending=True, stable=True)[:50].tolist()
            max_error = max(
                max((abs(domain_values[pos] - float(reference_domain[pos].item())) for pos in actual_domain), default=0.0),
                max((abs(primary_values[pos] - float(original_scores[pos].item())) for pos in actual_primary), default=0.0),
                max((abs(alias_values[pos] - float(alias_scores[pos].item())) for pos in actual_alias), default=0.0),
            )
            view_results.append({"query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                                 "alias_sha256": hashlib.sha256(alias.encode()).hexdigest(),
                                 "domain_top50_match": actual_domain == expected_domain,
                                 "domain_selection": actual_selection,
                                 "domain_selection_match": actual_selection == reference_selection,
                                 "alias_primary_top50_match": actual_primary == expected_primary,
                                 "alias_top50_match": actual_alias == expected_alias,
                                 "alias_selection_match": alias_selection == "independent_alias_fusion",
                                 "max_absolute_score_error": max_error})
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != version:
            raise PermissionError("governance database changed during comparison")
        _scope(root, database, snapshot, store)
        telemetry = embedder.device_execution_report()
    return {"schema": "newera-real-blocked-rank-comparison-v1",
            "status": "pass" if (all(c["top50_match"] and c["max_absolute_score_error"] <= 1e-5 for c in cases)
                                 and all(v["domain_top50_match"] and v["domain_selection_match"]
                                         and v["alias_primary_top50_match"] and v["alias_top50_match"]
                                         and v["alias_selection_match"] and v["max_absolute_score_error"] <= 1e-5
                                         for v in view_results)) else "failed",
            "status_scope": "ranking_mechanics_only", "snapshot_sha256": snapshot_digest, "suite_sha256": digest,
            "record_count": len(ids), "vector_count": len(rows), "content_bytes": content_bytes,
            "device": str(device), "hip": str(torch.version.hip), "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "telemetry": telemetry, "cases": cases, "view_cases": view_results, "training_eligibility": "not_evaluated"}


def probe_grounded_answers(snapshot_path: Path, suite_path: Path, suite_sha256: str) -> dict[str, Any]:
    """Compare answer modes on fixed authorized chunks; outputs are development evidence only."""
    from ...provenance.snapshot import sha256_file
    from ...runtime.generation import LocalEvidenceGenerator
    from ...runtime.retrieval import local_model_fingerprint
    from ..catalog.scoped_snapshot import _relative_file
    from .symbol_eval import _load, _scope

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    snapshot, snapshot_digest = _load(snapshot_path)
    suite, digest = _load(suite_path, limit=1024 * 1024)
    cases = suite.get("cases")
    prompt_profile = suite.get("prompt_profile", "baseline")
    max_new_tokens = suite.get("max_new_tokens", 128)
    if (digest != suite_sha256 or not re.fullmatch(r"[0-9a-f]{64}", suite_sha256)
            or suite.get("schema") != "newera-answer-development-v1" or suite.get("split") != "development-only"
            or not isinstance(prompt_profile, str) or prompt_profile not in {"baseline", "compact_ids", "compact_no_example", "indexed_quotes", "indexed_token", "quote_fallback"}
            or isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 16 <= max_new_tokens <= 256
            or (prompt_profile == "quote_fallback" and max_new_tokens > 128)
            or not isinstance(cases, list) or not 1 <= len(cases) <= 8):
        raise ValueError("invalid frozen development answer suite")
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {"question", "chunk_ids"}
                or not isinstance(case["question"], str) or not 1 <= len(case["question"].strip()) <= 512
                or not isinstance(case["chunk_ids"], list) or not 1 <= len(case["chunk_ids"]) <= 3
                or any(not isinstance(item, str) or not item or len(item) > 256 for item in case["chunk_ids"])
                or len(set(case["chunk_ids"])) != len(case["chunk_ids"])):
            raise ValueError("invalid development answer case")
    config_path = root / "project/configs/data/governance_rag_models.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)["generation"]
    model = _relative_file(root, config["local_path"])
    if (not isinstance(config.get("revision"), str) or not isinstance(config.get("weight_sha256"), str)
            or config.get("remote_calls") is not False or config.get("trust_remote_code") is not False
            or sha256_file(model / "model.safetensors") != config["weight_sha256"]):
        raise PermissionError("local answer model contract does not match pinned weights")
    fingerprint = local_model_fingerprint(model)
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.25, device)
    torch.cuda.reset_peak_memory_stats(device)
    with GovernanceStore(database, read_only=True) as store:
        decisions, record_ids = _scope(root, database, snapshot, store)
        store._set_authorized_scope(store._authorized_record_ids(decisions, "audit_content_review"))
        data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        fixed = []
        for case in cases:
            evidence = []
            for chunk_id in case["chunk_ids"]:
                rows = store.connection.execute(
                    "SELECT c.id,c.content,c.content_sha256,g.record_id AS record_stable_id "
                    "FROM product_lexical_chunks c JOIN product_lexical_generations g ON g.id=c.generation_id "
                    "JOIN records r ON r.id=g.record_id AND r.dataset_id=g.dataset_id "
                    "JOIN governance_authorized_scope s ON s.record_id=r.id "
                    "AND s.dataset_id=r.dataset_id AND s.split=r.split "
                    "WHERE c.id=? AND g.state='active' AND r.revoked=0", (chunk_id,)
                ).fetchall()
                row = rows[0] if len(rows) == 1 else None
                if (row is None or row["record_stable_id"] not in record_ids or not isinstance(row["content"], str)
                        or not 1 <= len(row["content"]) <= 8192
                        or hashlib.sha256(row["content"].encode()).hexdigest() != row["content_sha256"]):
                    raise PermissionError("answer evidence is absent, unauthorized, oversized or corrupt")
                evidence.append({"id": row["id"], "content": row["content"]})
            fixed.append((case["question"], evidence))
        generator = LocalEvidenceGenerator(model, model_revision=config["revision"])
        results = []
        for question, evidence in fixed:
            modes = {}
            for mode in (("extractive",) if prompt_profile in {"indexed_quotes", "indexed_token", "quote_fallback"}
                         else ("membership", "extractive")):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                response = (generator.answer_with_quote_fallback(question, tool_decision={"scope": "audit_only"},
                                                                 evidence=evidence, max_new_tokens=max_new_tokens)
                            if prompt_profile == "quote_fallback" else
                            generator.answer(question, tool_decision={"scope": "audit_only"}, evidence=evidence,
                                             max_new_tokens=max_new_tokens, citation_mode=mode,
                                             prompt_profile=prompt_profile))
                end.record()
                torch.cuda.synchronize(device)
                modes[mode] = {**response, "gpu_event_ms": float(start.elapsed_time(end))}
            results.append({"question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                            "chunk_ids": [item["id"] for item in evidence], "modes": modes})
        if store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version:
            raise PermissionError("governance database changed during answer probe")
        _scope(root, database, snapshot, store)
    if config_path.read_bytes() != config_bytes or local_model_fingerprint(model) != fingerprint:
        raise PermissionError("answer model or configuration changed during probe")
    return {"schema": "newera-answer-probe-v1", "status": "pass", "status_scope": "execution_only",
            "suite_sha256": digest, "snapshot_sha256": snapshot_digest, "model_revision": config["revision"],
            "prompt_profile": prompt_profile, "max_new_tokens": max_new_tokens,
            "model_fingerprint": fingerprint, "device": str(device), "hip": str(torch.version.hip),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "cases": results,
            "semantic_support": "not_evaluated", "training_eligibility": "not_evaluated"}


def probe_query_rewrites(snapshot_path: Path, suite_path: Path, suite_sha256: str) -> dict[str, Any]:
    """Evaluate only local query translations, without using them for retrieval or decisions."""
    from ...provenance.snapshot import sha256_file
    from ...runtime.generation import LocalQueryRewriter, _REWRITE_PROMPTS
    from ...runtime.retrieval import local_model_fingerprint
    from ..catalog.scoped_snapshot import _relative_file
    from .symbol_eval import _load, _scope

    root = _runtime_workspace_root()
    database = root / ".data/training_data_catalog/governance.sqlite"
    snapshot, snapshot_digest = _load(snapshot_path)
    suite, digest = _load(suite_path, limit=1024 * 1024)
    queries = suite.get("queries")
    prompt_profile = suite.get("prompt_profile", "baseline")
    if (digest != suite_sha256 or not re.fullmatch(r"[0-9a-f]{64}", suite_sha256)
            or suite.get("schema") != "newera-query-rewrite-development-v1" or suite.get("split") != "development-only"
            or not isinstance(queries, list) or not 1 <= len(queries) <= 16
            or any(not isinstance(q, str) or not q.strip() or len(q) > 512 for q in queries)
            or len(set(queries)) != len(queries) or not isinstance(prompt_profile, str)
            or prompt_profile not in _REWRITE_PROMPTS):
        raise ValueError("invalid frozen development rewrite suite")
    config_path = root / "project/configs/data/governance_rag_models.json"
    config_bytes = config_path.read_bytes()
    profile = suite.get("probe_model", "qwen_0_5b")
    protocol_path = root / "project/configs/data/rag7/llm_rag_agent_model_scale_v1/qwen25_3b_aotriton_protocol.json"
    protocol_bytes = None
    if profile == "qwen_0_5b":
        config = json.loads(config_bytes)["generation"]
        model = _relative_file(root, config["local_path"])
        if (not isinstance(config.get("revision"), str) or not isinstance(config.get("weight_sha256"), str)
                or config.get("remote_calls") is not False or config.get("trust_remote_code") is not False
                or sha256_file(model / "model.safetensors") != config["weight_sha256"]):
            raise PermissionError("local generation model contract does not match pinned weights")
        license_scope = "apache-2.0 local probe"
    elif profile == "qwen_3b_research":
        protocol_bytes = protocol_path.read_bytes()
        if hashlib.sha256(protocol_bytes).hexdigest() != suite.get("model_protocol_sha256"):
            raise PermissionError("frozen research model protocol changed")
        config = json.loads(protocol_bytes)["model"]
        if (config.get("repo_id") != "Qwen/Qwen2.5-3B-Instruct"
                or config.get("revision") != "aa8e72537993ba99e69dfaafa59ed015b17504d1"
                or config.get("license_id") != "qwen-research"):
            raise PermissionError("unrecognized research model contract")
        model = _relative_file(root, config["local_path"])
        expected = config.get("model_file_manifest")
        if (not isinstance(expected, dict) or not expected
                or any(not isinstance(name, str) or Path(name).name != name or not isinstance(value, str)
                       or not re.fullmatch(r"[0-9a-f]{64}", value) for name, value in expected.items())
                or hashlib.sha256(canonical_json(expected)).hexdigest() != config.get("manifest_sha256")
                or any(sha256_file(model / name) != value for name, value in expected.items())):
            raise PermissionError("research model files do not match the pinned manifest")
        license_scope = "qwen-research non-commercial local research/evaluation only"
    else:
        raise ValueError("unsupported rewrite model profile")
    fingerprint = local_model_fingerprint(model)
    device = require_rocm_cuda0(torch, "cuda:0")
    attention = suite.get("attention_profile", "default")
    if attention == "aotriton_flash_only":
        if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") != "1":
            raise RuntimeError("AOTriton probe requires its registered environment")
        backend = torch.backends.cuda
        backend.preferred_rocm_fa_library("aotriton")
        backend.enable_flash_sdp(True)
        backend.enable_mem_efficient_sdp(False)
        backend.enable_math_sdp(False)
        backend.enable_cudnn_sdp(False)
        if (backend.flash_sdp_enabled(), backend.mem_efficient_sdp_enabled(), backend.math_sdp_enabled(),
                backend.cudnn_sdp_enabled()) != (True, False, False, False):
            raise RuntimeError("AOTriton flash-only backend gate did not hold")
    elif attention != "default" or profile == "qwen_3b_research":
        raise ValueError("research 3B probe requires AOTriton flash-only attention")
    torch.cuda.set_per_process_memory_fraction(0.50 if profile == "qwen_3b_research" else 0.10, device)
    torch.cuda.reset_peak_memory_stats(device)
    with GovernanceStore(database, read_only=True) as store:
        _scope(root, database, snapshot, store)
        rewriter = LocalQueryRewriter(model, model_revision=config["revision"], prompt_profile=prompt_profile)
        results = [rewriter.rewrite(query) for query in queries]
        _scope(root, database, snapshot, store)
    if (config_path.read_bytes() != config_bytes or local_model_fingerprint(model) != fingerprint
            or (protocol_bytes is not None and protocol_path.read_bytes() != protocol_bytes)):
        raise PermissionError("rewrite model or configuration changed during probe")
    return {"schema": "newera-query-rewrite-probe-v1", "status": "pass", "status_scope": "execution_only",
            "suite_sha256": digest, "snapshot_sha256": snapshot_digest, "model_revision": config["revision"],
            "model_fingerprint": fingerprint, "device": str(device), "hip": str(torch.version.hip),
            "probe_model": profile, "license_scope": license_scope, "attention_profile": attention,
            "prompt_profile": prompt_profile, "prompt_sha256": hashlib.sha256(_REWRITE_PROMPTS[prompt_profile].encode()).hexdigest(),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "cases": results,
            "retrieval_used": False, "semantic_equivalence": "not_evaluated", "training_eligibility": "not_evaluated"}


def evaluate_collision_scope(snapshot_path: Path) -> dict[str, Any]:
    """Run the frozen TorchRec AST-collision development cases on live audit indexes."""
    from .symbol_eval import _scope, evaluate_ast_collisions

    root = _runtime_workspace_root()
    folder = root / ".data/diagnostics/rag_product_engineering_baseline"
    database = root / ".data/training_data_catalog/governance.sqlite"
    files = [snapshot_path, folder / "torchrec-collision-discovery-snapshot-20261115-v1.json",
             folder / "torchrec-context-collision-suite-20261115-v1.json"]
    inputs = []
    for path in files:
        with path.open("rb") as stream:
            data = stream.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("collision evaluation input exceeds its limit")
        inputs.append(data)
    if hashlib.sha256(inputs[2]).hexdigest() != "9e330577e371aa34f3f731f45d5f578ce80e05cc43f910350aad27aee9b94d3c":
        raise PermissionError("frozen AST collision suite changed")
    snapshot, discovery, suite = (json.loads(data) for data in inputs)
    device = require_rocm_cuda0(torch, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.10, device)
    with GovernanceStore(database, read_only=True) as store:
        _scope(root, database, snapshot, store)
        config = json.loads((root / "project/configs/data/governance_rag_models.json").read_bytes())["embedding"]
        embedder = LocalE5Embedder(root / snapshot["model_path"], model_revision=config["revision"],
                                   device="cuda:0", batch_size=2)
        embedder.enable_device_telemetry()
        torch.cuda.reset_peak_memory_stats(device)
        result = evaluate_ast_collisions(root, database, snapshot, discovery, suite, embedder)
        telemetry = embedder.device_execution_report()
        _scope(root, database, snapshot, store)
    return {**result, "suite_sha256": hashlib.sha256(inputs[2]).hexdigest(),
            "snapshot_sha256": hashlib.sha256(inputs[0]).hexdigest(), "telemetry": telemetry,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "training_eligibility": "not_evaluated"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path)
    outputs.add_argument("--generation-output", type=Path)
    parser.add_argument("--scoped-snapshot", type=Path)
    parser.add_argument("--publish-scoped", action="store_true")
    parser.add_argument("--publish-input-sha256", help="bound source snapshot SHA-256 for publication")
    parser.add_argument("--publish-job-id")
    parser.add_argument("--publish-intent-sha256")
    parser.add_argument("--publish-journal", type=Path)
    parser.add_argument("--query-scoped", type=Path)
    parser.add_argument("--input-sha256", help="bound request and snapshot SHA-256 digests for a resumed query")
    parser.add_argument("--evaluate-scoped", action="store_true")
    parser.add_argument("--collision-evaluate", action="store_true")
    parser.add_argument("--batch-evaluate", action="store_true")
    parser.add_argument("--natural-evaluate", type=Path)
    parser.add_argument("--rewrite-probe", type=Path)
    parser.add_argument("--answer-probe", type=Path)
    parser.add_argument("--blocked-compare", type=Path)
    parser.add_argument("--suite-sha256")
    args = parser.parse_args()
    if args.publish_input_sha256 is not None and (not args.publish_scoped
            or not re.fullmatch(r"[0-9a-f]{64}", args.publish_input_sha256)):
        parser.error("--publish-input-sha256 requires a publication and a valid snapshot digest")
    publish_intent_args = (args.publish_job_id, args.publish_intent_sha256, args.publish_journal)
    if any(value is not None for value in publish_intent_args) and (
            any(value is None for value in publish_intent_args) or args.publish_input_sha256 is None
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.publish_job_id)
            or not re.fullmatch(r"[0-9a-f]{64}", args.publish_intent_sha256)
            or not args.publish_journal.is_absolute()):
        parser.error("publication job binding requires all intent fields and snapshot digest")
    if args.input_sha256 is not None and (args.query_scoped is None
            or not re.fullmatch(r"[0-9a-f]{64}:[0-9a-f]{64}", args.input_sha256)):
        parser.error("--input-sha256 requires a query and two valid digests")
    if args.batch_evaluate and (args.scoped_snapshot is None or args.generation_output is None
                                or args.publish_scoped or args.query_scoped or args.evaluate_scoped
                                or args.collision_evaluate or args.natural_evaluate or args.suite_sha256):
        parser.error("--batch-evaluate requires only a snapshot and output")
    if args.scoped_snapshot is not None and args.generation_output is None:
        parser.error("--scoped-snapshot requires --generation-output")
    if args.publish_scoped and (args.scoped_snapshot is None or args.generation_output is None):
        parser.error("--publish-scoped requires --scoped-snapshot and --generation-output")
    if args.query_scoped is not None and (args.scoped_snapshot is None or args.generation_output is None
                                          or args.publish_scoped or args.evaluate_scoped or args.collision_evaluate):
        parser.error("--query-scoped requires a snapshot and output and cannot publish")
    if args.evaluate_scoped and (args.scoped_snapshot is None or args.generation_output is None
                                 or args.publish_scoped or args.collision_evaluate):
        parser.error("--evaluate-scoped requires a snapshot and output and cannot publish")
    if args.collision_evaluate and (args.scoped_snapshot is None or args.generation_output is None or args.publish_scoped):
        parser.error("--collision-evaluate requires a snapshot and output and cannot publish")
    suite_operations = [args.natural_evaluate, args.rewrite_probe, args.answer_probe, args.blocked_compare]
    if bool(any(suite_operations)) != bool(args.suite_sha256) or sum(value is not None for value in suite_operations) > 1 or (any(suite_operations) and (
            args.scoped_snapshot is None or args.generation_output is None or args.publish_scoped
            or args.query_scoped or args.evaluate_scoped or args.collision_evaluate or args.batch_evaluate)):
        parser.error("--natural-evaluate requires a snapshot, output and suite SHA-256, without another operation")
    publication_binding = None
    publication_check = None
    if args.publish_job_id is not None:
        from ..jobs.store import verify_index_publication_worker

        def check_publication_worker() -> dict[str, str]:
            return verify_index_publication_worker(journal_path=args.publish_journal, run_id=args.publish_job_id,
                intent_sha256=args.publish_intent_sha256, snapshot_path=args.scoped_snapshot,
                output_path=args.generation_output, snapshot_sha256=args.publish_input_sha256)
        publication_binding = check_publication_worker()
        def publication_check() -> None:
            if check_publication_worker() != publication_binding:
                raise PermissionError("publication intent changed before commit")
    result = (compare_real_blocked_scope(args.scoped_snapshot, args.blocked_compare, args.suite_sha256) if args.blocked_compare else
              probe_grounded_answers(args.scoped_snapshot, args.answer_probe, args.suite_sha256) if args.answer_probe else
              probe_query_rewrites(args.scoped_snapshot, args.rewrite_probe, args.suite_sha256) if args.rewrite_probe else
              compare_scoped_batch(args.scoped_snapshot) if args.batch_evaluate else
              evaluate_natural_scope(args.scoped_snapshot, args.natural_evaluate, args.suite_sha256)
              if args.natural_evaluate else evaluate_collision_scope(args.scoped_snapshot) if args.collision_evaluate else
              evaluate_published_scope(args.scoped_snapshot) if args.evaluate_scoped else
              query_published_scope(args.scoped_snapshot, args.query_scoped,
                                    **({"input_digests": args.input_sha256} if args.input_sha256 is not None else {}))
              if args.query_scoped is not None else
              publish_scoped_generations(args.scoped_snapshot, expected_snapshot_sha256=args.publish_input_sha256,
                                         publication_binding=publication_binding, publication_check=publication_check) if args.publish_scoped else
              compare_scoped_generation(args.scoped_snapshot) if args.scoped_snapshot is not None else
              compare_generation() if args.generation_output is not None else compare())
    destination = args.generation_output if args.generation_output is not None else args.output
    if args.query_scoped is not None:
        publication_id = publish_scoped_query_result(destination, result, args.scoped_snapshot)
    else:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(destination, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    if args.query_scoped is not None:
        print(json.dumps({"status": result["status"], "snapshot_id": result["snapshot_id"],
                          "hits": len(result["hits"]), "query_sha256": result["query_sha256"],
                          "publication_id": publication_id}))
    elif args.rewrite_probe is not None:
        print(json.dumps({"status": result["status"], "queries": len(result["cases"]),
                          "suite_sha256": result["suite_sha256"]}))
    else:
        print(json.dumps(result))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
