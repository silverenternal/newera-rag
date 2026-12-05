"""Bounded FTS5 external-content integrity checks."""

from __future__ import annotations

import hashlib
import io
import itertools
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
from typing import Any, Mapping

from ...policy.contract import AccessDecision, Purpose
from ...provenance.identity import canonical_json, stable_id
from ...runtime.store import GovernanceStore
from ..graph.evidence import verify_record_digests
from .code_chunker import chunker_identity, preview_authorized_record

MAX_INDEXED_CHUNKS_PER_RECORD = 256


def _ids_digest(ids: list[str]) -> str:
    return hashlib.sha256(canonical_json(ids)).hexdigest()


def _generation_fts(generation_id: str) -> str:
    match = re.fullmatch(r"urn:newera:product-lexical-generation:([0-9a-f]{64})", generation_id)
    if match is None:
        raise ValueError("invalid lexical generation identity")
    return "product_lexical_fts_g" + match.group(1)


def _scope_binding_available(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name='product_lexical_scope_bindings'").fetchone() is not None


def catalog_generation_filter(conn: sqlite3.Connection, alias: str) -> str:
    """An original partition or an immutable authorization binding for this catalog."""
    if not _scope_binding_available(conn):
        return f"{alias}.source_generation=?"
    return (f"? IN (SELECT {alias}.source_generation UNION ALL "
            "SELECT catalog_generation FROM product_lexical_scope_bindings "
            f"WHERE generation_id={alias}.id)")


def _bound_to_catalog(store: GovernanceStore, row: sqlite3.Row, generation: int) -> bool:
    if row["source_generation"] == generation:
        return True
    return store.connection.execute(
        "SELECT 1 FROM product_lexical_generations g WHERE g.id=? AND "
        + catalog_generation_filter(store.connection, "g"), (row["id"], generation),
    ).fetchone() is not None


def _build_spec(language: str, tokenizer_fingerprint: str, max_tokens: int, overlap_chars: int) -> str:
    chunker, grammar = chunker_identity(language)
    if (not isinstance(tokenizer_fingerprint, str) or not tokenizer_fingerprint.strip()
            or type(max_tokens) is not int or max_tokens < 1
            or type(overlap_chars) is not int or not 0 <= overlap_chars <= 4096):
        raise ValueError("invalid lexical build specification")
    return hashlib.sha256(canonical_json({
        "language": language, "chunker": chunker, "grammar": grammar,
        "tokenizer": tokenizer_fingerprint, "max_tokens": max_tokens, "overlap_chars": overlap_chars,
    })).hexdigest()


def _reusable_generation(conn: sqlite3.Connection, record_id: str, dataset_id: str,
                         spec: str) -> sqlite3.Row | None:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='product_lexical_build_specs'").fetchone():
        return None
    return conn.execute(
        "SELECT g.* FROM product_lexical_build_specs s "
        "JOIN product_lexical_generations g ON g.id=s.generation_id "
        "JOIN records r ON r.id=g.record_id AND r.dataset_id=g.dataset_id AND r.content_sha256=g.source_sha256 "
        "WHERE s.spec_sha256=? AND r.id=? AND r.dataset_id=? AND r.split='train' AND r.revoked=0 "
        "AND g.state IN ('verified','active','retired') "
        "ORDER BY g.state='active' DESC,g.source_generation DESC,g.id LIMIT 1",
        (spec, record_id, dataset_id),
    ).fetchone()


def reusable_code_partition(
    store: GovernanceStore, *, record_id: str, dataset_id: str, language: str,
    tokenizer_fingerprint: str, max_tokens: int, overlap_chars: int,
    decisions: list[AccessDecision],
) -> dict[str, Any] | None:
    """Reuse chunk counts in preflight only after checking current source authority."""
    spec = _build_spec(language, tokenizer_fingerprint, max_tokens, overlap_chars)
    prior = _reusable_generation(store.connection, record_id, dataset_id, spec)
    if prior is None:
        return None
    generation = store.generation()
    verified = verify_record_digests(store, [{"record_stable_id": record_id, "dataset_id": dataset_id,
                                             "split": "train"}], decisions=decisions,
                                     purpose=Purpose.AUDIT_CONTENT_REVIEW.value, generation=generation)[0]
    chunks = store.connection.execute(
        "SELECT content FROM product_lexical_chunks WHERE generation_id=? ORDER BY ordinal LIMIT ?",
        (prior["id"], MAX_INDEXED_CHUNKS_PER_RECORD + 1),
    ).fetchall()
    if (len(chunks) != prior["expected_count"] or len(chunks) > MAX_INDEXED_CHUNKS_PER_RECORD
            or verified["record_sha256"] != prior["source_sha256"]):
        raise ValueError("reusable partition differs from preflight inventory")
    return {"chunks": chunks, "source_sha256": verified["record_sha256"]}


def verify_generation_postings(connection: sqlite3.Connection, generation_id: str,
                               chunks: list[sqlite3.Row], *, max_instances: int = 100_000) -> int:
    """Compare selected FTS5 postings with a bounded in-memory reconstruction.

    The caller must authorize all chunks, check their content and bound their
    total size, install a deadline, and own this connection's temporary schema.
    No persistent index is modified. Failures and resource limits are not clean.
    """
    table = _generation_fts(generation_id)
    schema = connection.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if schema is None or schema[0] != f"CREATE VIRTUAL TABLE {table} USING fts5(content)":
        raise ValueError("unsupported generation FTS schema")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("SAVEPOINT newera_fts_postings_check")
    try:
        connection.execute("CREATE VIRTUAL TABLE temp.newera_expected_fts USING fts5(content)")
        connection.executemany("INSERT INTO temp.newera_expected_fts(rowid,content) VALUES(?,?)", [
            (chunk["ordinal"] + 1, chunk["content"]) for chunk in chunks
        ])
        connection.execute("CREATE VIRTUAL TABLE temp.newera_expected_vocab "
                           "USING fts5vocab(temp, 'newera_expected_fts', 'instance')")
        connection.execute(f"CREATE VIRTUAL TABLE temp.newera_actual_vocab USING fts5vocab(main, '{table}', 'instance')")
        query = "SELECT term,doc,col,offset FROM temp.{} ORDER BY term,doc,col,offset LIMIT ?"
        actual = connection.execute(query.format("newera_actual_vocab"), (max_instances + 1,))
        expected = connection.execute(query.format("newera_expected_vocab"), (max_instances + 1,))
        count = 0
        for left, right in itertools.zip_longest(actual, expected):
            count += 1
            if count > max_instances:
                raise ValueError("generation FTS postings exceed verification bounds")
            if left is None or right is None or tuple(left) != tuple(right):
                raise ValueError("generation FTS postings differ from reconstructed content")
        return count
    finally:
        connection.execute("ROLLBACK TO newera_fts_postings_check")
        connection.execute("RELEASE newera_fts_postings_check")


@dataclass(frozen=True)
class _ScopedAuthorizationContext:
    """Operation-local authorization proof for repeated FTS reads in one scoped query."""

    store: GovernanceStore
    decisions: tuple[AccessDecision, ...]
    authorized: Mapping[str, tuple[str, str]]
    generation: int
    data_version: int
    rebound: frozenset[str] = frozenset()

    def includes_partition(self, row: sqlite3.Row) -> bool:
        return row["source_generation"] == self.generation or bool(self.rebound and row["id"] in self.rebound)

    @classmethod
    def from_validated_scope(
        cls, store: GovernanceStore, decisions: list[AccessDecision],
        authorized: Mapping[str, tuple[str, str]], *, generation: int, data_version: int,
    ) -> "_ScopedAuthorizationContext":
        if (store.generation() != generation
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
            raise PermissionError("governance scope changed before scoped FTS reads")
        conn = store.connection
        rebound = frozenset(row[0] for row in conn.execute(
            "SELECT generation_id FROM product_lexical_scope_bindings WHERE catalog_generation=?", (generation,),
        )) if _scope_binding_available(conn) else frozenset()
        if int(conn.execute("PRAGMA data_version").fetchone()[0]) != data_version:
            raise PermissionError("governance scope changed while reading partition bindings")
        return cls(store, tuple(decisions), MappingProxyType(dict(authorized)), generation, data_version, rebound)

    def authorize_generation(
        self, store: GovernanceStore, row: sqlite3.Row, decisions: list[AccessDecision],
    ) -> None:
        current_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        if (self.store is not store or self.decisions != tuple(decisions)
                or self.generation != store.generation()
                or not self.includes_partition(row)
                or self.data_version != current_version
                or self.authorized.get(row["record_id"]) != (row["dataset_id"], "train")):
            raise PermissionError("scoped FTS authorization context is stale")

    def authorize_generation_within_query(
        self, store: GovernanceStore, row: sqlite3.Row, decisions: list[AccessDecision],
    ) -> None:
        # This context is created only after the scoped query has validated the
        # complete authorization set and captured the database version. The
        # query's postflight rechecks data_version, generation, authorization,
        # and every active pair before returning any hits. Repeating those
        # database reads for every isolated FTS table made a 512-record query
        # issue thousands of redundant SQLite statements.
        if (self.store is not store or self.decisions != tuple(decisions)
                or not self.includes_partition(row)
                or self.authorized.get(row["record_id"]) != (row["dataset_id"], "train")):
            raise PermissionError("scoped FTS authorization context is stale")


def _authorize_generation(
    store: GovernanceStore, row: sqlite3.Row, decisions: list[AccessDecision], *,
    authorization_context: _ScopedAuthorizationContext | None = None,
    staging_retained: bool = False,
) -> None:
    if authorization_context is not None:
        authorization_context.authorize_generation(store, row, decisions)
        return
    if ((not staging_retained and not _bound_to_catalog(store, row, store.generation()))
            or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(row["record_id"])
            != (row["dataset_id"], "train")):
        raise PermissionError("index generation source or authorization is stale")


def stage_code_generation(
    store: GovernanceStore, *, record_id: str, dataset_id: str, decisions: list[AccessDecision],
    language: str, count_tokens: Callable[[str], int], tokenizer_fingerprint: str,
    max_tokens: int = 512, overlap_chars: int = 120, on_reuse: Callable[[], None] | None = None,
    stage_retained: bool = False,
) -> str:
    """Atomically stage one authorized record's lexical chunks, never activate them."""
    if store.read_only:
        raise PermissionError("a writable store is required")
    if not callable(count_tokens):
        raise ValueError("a token counter is required")
    spec = _build_spec(language, tokenizer_fingerprint, max_tokens, overlap_chars)
    conn = store.connection
    generation = store.generation()
    try:
        conn.execute("BEGIN IMMEDIATE")
        previous = _reusable_generation(conn, record_id, dataset_id, spec)
        if previous is not None and (stage_retained or _bound_to_catalog(store, previous, generation)):
            verified = verify_record_digests(
                store, [{"record_stable_id": record_id, "dataset_id": dataset_id, "split": "train"}],
                decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW.value, generation=generation,
            )[0]
            if verified["record_sha256"] != previous["source_sha256"]:
                raise PermissionError("retained partition content differs from current authorization")
            _verify_generation_locked(store, previous["id"], decisions, staging_retained=stage_retained)
            conn.commit()
            if on_reuse:
                on_reuse()
            return previous["id"]
        conn.rollback()
    except BaseException:
        conn.rollback()
        raise
    result = preview_authorized_record(
        store, record_id=record_id, dataset_id=dataset_id, decisions=decisions, language=language,
        count_tokens=count_tokens, tokenizer_fingerprint=tokenizer_fingerprint,
        max_tokens=max_tokens, overlap_chars=overlap_chars,
    )
    chunks = result["chunks"]
    expected_ids = _ids_digest([chunk["id"] for chunk in chunks])
    generation_id = stable_id("product-lexical-generation", {
        "record_id": record_id, "dataset_id": dataset_id, "source_generation": result["store_generation"],
        "source_sha256": result["source_sha256"], "chunker_version": result["chunker_version"],
        "tokenizer_fingerprint": tokenizer_fingerprint, "expected_ids_sha256": expected_ids,
        "index_format": "generation-scoped-fts5-v1",
    })
    try:
        conn.execute("BEGIN IMMEDIATE")
        if (store.generation() != result["store_generation"]
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(record_id)
                != (dataset_id, "train")):
            raise PermissionError("authorization changed before staging")
        existing = conn.execute("SELECT id FROM product_lexical_generations WHERE id=?", (generation_id,)).fetchone()
        if existing:
            _verify_generation_locked(store, generation_id, decisions)
            conn.execute("INSERT OR IGNORE INTO product_lexical_build_specs VALUES(?,?)", (generation_id, spec))
            conn.commit()
            if on_reuse:
                on_reuse()
            return generation_id
        conn.execute("INSERT INTO product_lexical_generations VALUES(?,?,?,?,?,?,?,?,?,?)", (
            generation_id, record_id, dataset_id, result["store_generation"], result["source_sha256"],
            result["chunker_version"], tokenizer_fingerprint, expected_ids, len(chunks), "building",
        ))
        conn.executemany("INSERT INTO product_lexical_chunks VALUES(?,?,?,?,?,?,?)", [
            (generation_id, index, chunk["id"], chunk["start_char"], chunk["end_char"],
             chunk["content_sha256"], chunk["content"]) for index, chunk in enumerate(chunks)
        ])
        index_table = _generation_fts(generation_id)
        conn.execute(f"CREATE VIRTUAL TABLE {index_table} USING fts5(content)")
        conn.executemany(f"INSERT INTO {index_table}(rowid,content) VALUES(?,?)", [
            (index + 1, chunk["content"]) for index, chunk in enumerate(chunks)
        ])
        conn.execute("INSERT INTO product_lexical_build_specs VALUES(?,?)", (generation_id, spec))
        if (store.generation() != result["store_generation"]
                or store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value).get(record_id)
                != (dataset_id, "train")):
            raise PermissionError("authorization changed during staging")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return generation_id


def _verify_generation_locked(store: GovernanceStore, generation_id: str,
                              decisions: list[AccessDecision], *, staging_retained: bool = False) -> sqlite3.Row:
    conn = store.connection
    row = conn.execute("SELECT * FROM product_lexical_generations WHERE id=?", (generation_id,)).fetchone()
    if row is None:
        raise ValueError("unknown index generation")
    _authorize_generation(store, row, decisions, staging_retained=staging_retained)
    source = conn.execute("SELECT content_sha256 FROM records WHERE id=? AND dataset_id=? AND split='train' "
                          "AND revoked=0", (row["record_id"], row["dataset_id"])).fetchone()
    if source is None or source[0] != row["source_sha256"]:
        raise PermissionError("generation source record is missing or changed")
    chunks = conn.execute("SELECT ordinal,id,start_char,end_char,content_sha256,content "
                          "FROM product_lexical_chunks WHERE generation_id=? ORDER BY ordinal", (generation_id,)).fetchall()
    if len(chunks) != row["expected_count"] or _ids_digest([chunk["id"] for chunk in chunks]) != row["expected_ids_sha256"]:
        raise ValueError("index generation chunk inventory differs from its manifest")
    assembled = io.StringIO()
    length = 0
    for ordinal, chunk in enumerate(chunks):
        start, end, content = chunk["start_char"], chunk["end_char"], chunk["content"]
        if (chunk["ordinal"] != ordinal or start < 0 or end <= start or end - start != len(content)
                or start > length or end <= length
                or hashlib.sha256(content.encode("utf-8")).hexdigest() != chunk["content_sha256"]):
            raise ValueError("index generation has invalid content, overlap or offsets")
        overlap = length - start
        assembled.seek(start)
        if assembled.read(overlap) != content[:overlap]:
            raise ValueError("index generation has inconsistent overlap")
        assembled.seek(0, io.SEEK_END)
        assembled.write(content[overlap:])
        length = end
    if not chunks or hashlib.sha256(assembled.getvalue().encode("utf-8")).hexdigest() != row["source_sha256"]:
        raise ValueError("index generation does not reconstruct its source record")
    index_table = _generation_fts(generation_id)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (index_table,)).fetchone() is None:
        raise ValueError("generation-scoped FTS index is missing; rebuild this generation")
    indexed = conn.execute(f"SELECT rowid,content FROM {index_table} ORDER BY rowid").fetchall()
    if len(indexed) != len(chunks) or any(
        item["rowid"] != chunk["ordinal"] + 1 or item["content"] != chunk["content"]
        for item, chunk in zip(indexed, chunks)
    ):
        raise ValueError("generation-scoped FTS content differs from its manifest")
    conn.execute(f"INSERT INTO {index_table}({index_table}) VALUES('integrity-check')")
    _authorize_generation(store, row, decisions, staging_retained=staging_retained)
    return row


def verify_code_generation(store: GovernanceStore, generation_id: str, *, decisions: list[AccessDecision]) -> None:
    """Independently reconstruct and verify a staged generation before activation."""
    conn = store.connection
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = _verify_generation_locked(store, generation_id, decisions)
        if row["state"] != "building":
            raise ValueError("only a building generation can be verified")
        conn.execute("UPDATE product_lexical_generations SET state='verified' WHERE id=?", (generation_id,))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def activate_code_generation(store: GovernanceStore, generation_id: str, *, decisions: list[AccessDecision]) -> None:
    """Reverify and atomically activate a verified or retired lexical generation."""
    conn = store.connection
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = _verify_generation_locked(store, generation_id, decisions)
        if row["state"] not in {"verified", "retired"}:
            raise ValueError("only a verified or retired generation can be activated")
        current = conn.execute("SELECT generation_id FROM product_lexical_active WHERE record_id=?",
                               (row["record_id"],)).fetchone()
        if current:
            conn.execute("UPDATE product_lexical_generations SET state='retired' WHERE id=? AND state='active'",
                         (current["generation_id"],))
        dense = conn.execute(
            "SELECT d.id,d.lexical_generation_id FROM product_dense_active a "
            "JOIN product_dense_generations d ON d.id=a.generation_id WHERE a.record_id=?", (row["record_id"],)
        ).fetchone()
        if dense is not None and dense["lexical_generation_id"] != generation_id:
            conn.execute("UPDATE product_dense_generations SET state='retired' WHERE id=? AND state='active'", (dense["id"],))
            conn.execute("DELETE FROM product_dense_active WHERE record_id=?", (row["record_id"],))
        conn.execute("UPDATE product_lexical_generations SET state='active' WHERE id=?", (generation_id,))
        conn.execute("INSERT INTO product_lexical_active(record_id,generation_id) VALUES(?,?) "
                     "ON CONFLICT(record_id) DO UPDATE SET generation_id=excluded.generation_id",
                     (row["record_id"], generation_id))
        _authorize_generation(store, row, decisions)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def search_active_code_generation(store: GovernanceStore, record_id: str, query: str, *,
                                  decisions: list[AccessDecision], limit: int = 10,
                                  _authorization_context: _ScopedAuthorizationContext | None = None
                                  ) -> list[dict[str, Any]]:
    """Search only the active generation of one live-authorized audit/train record."""
    if (not isinstance(query, str) or not query.strip() or isinstance(limit, bool)
            or not isinstance(limit, int) or not 1 <= limit <= 100):
        raise ValueError("query and limit are invalid")
    conn = store.connection
    if (_authorization_context is not None
            and (_authorization_context.store is not store
                 or _authorization_context.decisions != tuple(decisions))):
        raise PermissionError("scoped FTS authorization context does not match the caller")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='product_lexical_active'").fetchone() is None:
        # Read-only stores created before this optional index exists retain the
        # legacy retrieval path and have no product lexical generation.
        return []
    data_version = conn.execute("PRAGMA data_version").fetchone()[0]
    row = conn.execute("SELECT g.* FROM product_lexical_active a JOIN product_lexical_generations g "
                       "ON g.id=a.generation_id WHERE a.record_id=? AND g.state='active'", (record_id,)).fetchone()
    if row is None:
        return []
    _authorize_generation(store, row, decisions, authorization_context=_authorization_context)
    match = store._fts_query(query)
    if not match:
        return []
    index_table = _generation_fts(row["id"])
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (index_table,)).fetchone() is None:
        raise PermissionError("active generation lacks a scope-isolated index; rebuild it")
    hits = [dict(item) for item in conn.execute(
        f"SELECT c.id,c.start_char,c.end_char,c.content_sha256,c.content,bm25({index_table}) AS score "
        f"FROM {index_table} JOIN product_lexical_chunks c ON c.ordinal={index_table}.rowid-1 "
        f"WHERE {index_table} MATCH ? AND c.generation_id=? ORDER BY score,c.ordinal LIMIT ?",
        (match, row["id"], limit),
    ).fetchall()]
    _authorize_generation(store, row, decisions, authorization_context=_authorization_context)
    current = conn.execute("SELECT generation_id FROM product_lexical_active WHERE record_id=?", (record_id,)).fetchone()
    if (current is None or current[0] != row["id"]
            or conn.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("active generation changed during retrieval")
    return [{**hit, "record_stable_id": record_id, "dataset_id": row["dataset_id"], "split": "train",
             "index_generation_id": row["id"], "source_sha256": row["source_sha256"]} for hit in hits]


def _search_scoped_active_generation(
    store: GovernanceStore, row: sqlite3.Row, query: str, *, decisions: list[AccessDecision],
    authorization_context: _ScopedAuthorizationContext, limit: int,
) -> list[dict[str, Any]]:
    """Search a generation already checked against the scoped query's active pair.

    This operation-local path deliberately does not re-read the active pointer,
    data_version, or sqlite_master for every isolated record. The scoped caller
    checks each lexical+dense pair before use and rechecks authorization,
    data_version, governance generation, and all active pairs before returning.
    """
    if (not isinstance(query, str) or not query.strip() or isinstance(limit, bool)
            or not isinstance(limit, int) or not 1 <= limit <= 100
            or row["state"] != "active"):
        raise ValueError("an active generation, query and bounded limit are required")
    authorization_context.authorize_generation_within_query(store, row, decisions)
    match = store._fts_query(query)
    if not match:
        return []
    index_table = _generation_fts(row["id"])
    hits = [dict(item) for item in store.connection.execute(
        f"SELECT c.id,c.start_char,c.end_char,c.content_sha256,c.content,bm25({index_table}) AS score "
        f"FROM {index_table} JOIN product_lexical_chunks c ON c.ordinal={index_table}.rowid-1 "
        f"WHERE {index_table} MATCH ? AND c.generation_id=? ORDER BY score,c.ordinal LIMIT ?",
        (match, row["id"], limit),
    ).fetchall()]
    return [{**hit, "record_stable_id": row["record_id"], "dataset_id": row["dataset_id"], "split": "train",
             "index_generation_id": row["id"], "source_sha256": row["source_sha256"]} for hit in hits]


def check_fts_integrity(
    database: Path | str,
    *,
    budget_seconds: float = 10,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Compare FTS5 with its external content in an independent rolled-back transaction.

    FTS5 requires a special INSERT even for integrity checking: this opens the
    existing database read-write and briefly takes a reserved writer lock. It
    never commits. It refuses databases containing sealed or unknown split
    labels, because FTS5 checks the entire external-content table. The progress
    handler cannot guarantee immediate interruption of a filesystem I/O wait.
    Do not treat a failed/interrupted check as clean.
    """
    if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 60:
        raise ValueError("budget_seconds must be in (0, 60]")
    deadline = time.monotonic() + budget_seconds
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=rw", uri=True,
                                     timeout=min(budget_seconds, 1.0), isolation_level=None)
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline or bool(cancelled and cancelled())), 1000)
        if time.monotonic() >= deadline or (cancelled and cancelled()):
            return {"status": "interrupted", "method": "fts5_external_content_rank_1"}
        connection.execute("BEGIN IMMEDIATE")
        generation_row = connection.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if generation_row is None:
            return {"status": "failed", "reason": "generation_missing", "method": "fts5_external_content_rank_1"}
        generation = str(generation_row[0])
        for table in ("records", "chunks"):
            if connection.execute(
                f"SELECT 1 FROM {table} WHERE split IS NULL OR split NOT IN ('train','validation') LIMIT 1"
            ).fetchone() is not None:
                return {"status": "blocked", "reason": "sealed_or_unknown_split", "generation": generation,
                        "method": "fts5_external_content_rank_1"}
        if time.monotonic() >= deadline or (cancelled and cancelled()):
            return {"status": "interrupted", "generation": generation, "method": "fts5_external_content_rank_1"}
        connection.execute("INSERT INTO chunk_fts(chunk_fts, rank) VALUES('integrity-check', 1)")
        if time.monotonic() >= deadline or (cancelled and cancelled()):
            return {"status": "interrupted", "generation": generation, "method": "fts5_external_content_rank_1"}
        return {"status": "ok", "generation": generation, "method": "fts5_external_content_rank_1"}
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        primary_code = code & 0xff if isinstance(code, int) else None
        if primary_code == sqlite3.SQLITE_CORRUPT:
            status = "inconsistent"
        elif primary_code == sqlite3.SQLITE_INTERRUPT:
            status = "interrupted"
        elif primary_code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            status = "busy"
        else:
            status = "failed"
        return {"status": status, "sqlite_errorcode": code, "method": "fts5_external_content_rank_1"}
    finally:
        if connection is not None:
            connection.set_progress_handler(None, 0)
            if connection.in_transaction:
                connection.rollback()
            connection.close()
