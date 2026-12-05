#!/usr/bin/env python3
"""Stream source JSONL into the isolated governance review store, or verify its indexes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    Purpose, decide_access, local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.records import (  # noqa: E402
    chunk_record,
    validate_record,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.store import (  # noqa: E402
    GovernanceStore,
)

DEFAULT_DB = ROOT / ".data/training_data_catalog/governance.sqlite"


def _sha256(path: Path, *, guard: Callable[[], None] | None = None) -> str:
    digest = hashlib.sha256()
    if guard:
        guard()
    with path.open("rb") as stream:
        while True:
            if guard:
                guard()
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _iter_source_records(source: Path) -> Iterator[tuple[int, Any, str | None]]:
    if source.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise RuntimeError("Parquet ingestion requires pyarrow; JSONL ingestion remains dependency-free") from error
        parquet_file = parquet.ParquetFile(source)
        row_number = 0
        for batch in parquet_file.iter_batches(batch_size=256):
            for record in batch.to_pylist():
                row_number += 1
                yield row_number, record, None
        return
    if source.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise ValueError("source must be JSONL/NDJSON or Parquet")
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line), None
            except json.JSONDecodeError as error:
                yield line_number, None, f"invalid JSON: {error.msg}"


def ingest_jsonl(source: Path, grant_path: Path, db_path: Path, *, reviewer_id: str,
                 kind: str, max_chars: int, overlap_chars: int, dry_run: bool = False,
                 synchronous_normal: bool = False, split_code_symbols: bool = True) -> dict[str, Any]:
    grant_path = grant_path.resolve(strict=True)
    with grant_path.open("rb") as stream:
        grant_bytes = stream.read(1024 * 1024 + 1)
    if len(grant_bytes) > 1024 * 1024:
        raise ValueError("grant document exceeds 1 MiB")
    grant = json.loads(grant_bytes)
    if not isinstance(grant, dict):
        raise ValueError("grant document must be an object")
    required = ("dataset_id", "content_access", "access_valid_until", "grant_evidence")
    if not all(isinstance(grant.get(key), str) and grant[key] for key in required):
        raise ValueError(f"grant document must provide nonempty fields: {required}")
    if grant.get("content_access") != "local_review_only" or grant.get("allowed_purposes") != [
        Purpose.AUDIT_CONTENT_REVIEW.value
    ]:
        raise PermissionError("this ingestion path accepts audit-content-review-only grants")
    if reviewer_id != local_reviewer_id():
        raise PermissionError("reviewer ID must match the authenticated POSIX account")
    grant_hash = hashlib.sha256(grant_bytes).hexdigest()

    def check_grant() -> None:
        with grant_path.open("rb") as stream:
            current = stream.read(1024 * 1024 + 1)
        if hashlib.sha256(current).hexdigest() != grant_hash:
            raise PermissionError("source grant changed during ingestion")
        decide_access(grant, {}, Purpose.AUDIT_CONTENT_REVIEW, reviewer_id=reviewer_id).require()

    check_grant()
    source = source.resolve(strict=True)
    if source.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Parquet ingestion requires pyarrow; JSONL ingestion remains dependency-free") from error
    elif source.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise ValueError("source must be JSONL/NDJSON or Parquet")
    input_hash = _sha256(source, guard=check_grant)
    ingested = skipped = 0
    failures = []
    store_context = None if dry_run else GovernanceStore(db_path)
    if store_context is not None and synchronous_normal:
        # This derived index is reproducible from frozen source files. NORMAL
        # keeps each small record transaction atomic while avoiding a full
        # hardware flush per row; source data and manifests remain the durable copy.
        store_context.connection.execute("PRAGMA synchronous=NORMAL")
    try:
        source_records = iter(_iter_source_records(source))
        while True:
            try:
                check_grant()
                line_number, record, parse_error = next(source_records)
            except StopIteration:
                break
            except PermissionError as error:
                failures.append({"line": None, "error": str(error)})
                break
            if parse_error:
                failures.append({"line": line_number, "error": parse_error})
                break
            try:
                if not isinstance(record, dict):
                    raise ValueError("each source row must be an object")
                if record.get("dataset_id") != grant["dataset_id"]:
                    raise PermissionError("row dataset_id does not match this source grant")
                record["source_grant_evidence"] = grant["grant_evidence"]
                record["source_grant_sha256"] = grant_hash
                record["content_access"] = grant["content_access"]
                record["access_valid_until"] = grant["access_valid_until"]
                record["dataset_access_valid_until"] = grant["access_valid_until"]
                chunk_kind = record.get("chunk_kind", kind)
                if chunk_kind == "code" and not split_code_symbols:
                    record["chunking_method"] = "code_line_boundaries"
                validate_record(record)
                scoped = {**record, "content_access": grant["content_access"],
                          "dataset_access_valid_until": grant["access_valid_until"]}
                decision = decide_access(scoped, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                         split=record["split"], reviewer_id=reviewer_id)
                decision.require()
                if store_context is not None:
                    existing = store_context.connection.execute(
                        "SELECT content_sha256,metadata_json,revoked FROM records WHERE id=?",
                        (record["id"],),
                    ).fetchone()
                    if existing is not None:
                        expected_metadata = {key: value for key, value in record.items() if key != "content"}
                        actual_metadata = json.loads(existing["metadata_json"])
                        if (existing["revoked"] or existing["content_sha256"] != record["content_sha256"]
                                or actual_metadata != expected_metadata):
                            raise ValueError("existing immutable record differs from the source grant or content")
                        skipped += 1
                        continue
                chunks = chunk_record(record, kind=chunk_kind, max_chars=max_chars, overlap_chars=overlap_chars,
                                      split_code_symbols=split_code_symbols)
                if not dry_run:
                    assert store_context is not None
                    before = store_context.connection.total_changes
                    store_context.ingest_record(record, decision, chunks)
                    ingested += int(store_context.connection.total_changes > before)
                    skipped += int(store_context.connection.total_changes == before)
                else:
                    ingested += 1
            except (ValueError, TypeError, KeyError, PermissionError, json.JSONDecodeError) as error:
                failures.append({"line": line_number, "error": str(error)})
                break
    finally:
        if store_context is not None:
            store_context.close()
    return {
        "status": "failed" if failures else ("validated" if dry_run else "ingested"),
        "source_sha256": input_hash, "grant_sha256": grant_hash,
        "dataset_id": grant["dataset_id"], "reviewer_uid": reviewer_id,
        "lines_committed_or_validated": ingested, "idempotent_rows_skipped": skipped,
        "failure": failures[0] if failures else None,
        "resumable": True,
        "scope": "local audit-content review index only; this does not qualify records for training",
    }


def verify_store(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {"status": "missing_store", "path": str(db_path),
                "record_count": None, "chunk_count": None, "errors": []}
    errors = []
    with GovernanceStore(db_path) as store:
        foreign_key_errors = [tuple(row) for row in store.connection.execute("PRAGMA foreign_key_check")]
        if foreign_key_errors:
            errors.extend({"error": "foreign-key constraint violation", "row": list(row)}
                          for row in foreign_key_errors[:100])
        records = store.connection.execute(
            "SELECT id,dataset_id,split,content_sha256,metadata_json,revoked FROM records ORDER BY id"
        ).fetchall()
        chunk_count = 0
        for record in records:
            chunks = store.connection.execute(
                "SELECT id,start_char,end_char,content,content_sha256 FROM chunks "
                "WHERE record_stable_id=? ORDER BY start_char,id", (record["id"],)
            ).fetchall()
            text_parts: list[str] = []
            last = 0
            for index, chunk in enumerate(chunks):
                body = chunk["content"]
                if (index == 0 and chunk["start_char"] != 0
                        or chunk["start_char"] > last
                        or chunk["end_char"] <= chunk["start_char"]
                        or hashlib.sha256(body.encode()).hexdigest() != chunk["content_sha256"]):
                    errors.append({"record_id": record["id"], "chunk_id": chunk["id"],
                                   "error": "invalid chunk range or digest"})
                    continue
                if chunk["start_char"] <= last:
                    text_parts.append(body[max(0, last - chunk["start_char"]):])
                else:
                    text_parts.append(body)
                last = chunk["end_char"]
            chunk_count += len(chunks)
            reconstructed = "".join(text_parts)
            if (not chunks or last <= 0
                    or hashlib.sha256(reconstructed.encode("utf-8")).hexdigest() != record["content_sha256"]):
                errors.append({"record_id": record["id"],
                               "error": "chunk coverage or reconstructed source digest mismatch"})
        fts_bad = store.connection.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('integrity-check')")
        del fts_bad
        grant_counts = {
            "grants": store.connection.execute("SELECT count(*) FROM route_use_grants").fetchone()[0],
            "record_links": store.connection.execute("SELECT count(*) FROM route_use_grant_records").fetchone()[0],
            "revocations": store.connection.execute(
                "SELECT count(*) FROM route_use_grant_revocations"
            ).fetchone()[0],
        }
        return {"status": "pass" if not errors else "failed", "path": str(db_path),
                "generation": store.generation(), "record_count": len(records),
                "chunk_count": chunk_count, "route_use_grants": grant_counts, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest")
    ingest.add_argument("--input", type=Path, required=True,
                        help="streaming JSONL/NDJSON source records or optional Parquet")
    ingest.add_argument("--grant", type=Path, required=True,
                        help="source-level review grant JSON with dataset ID and expiry")
    ingest.add_argument("--db", type=Path, default=DEFAULT_DB)
    ingest.add_argument("--reviewer-id", default=local_reviewer_id())
    ingest.add_argument("--kind", choices=("document", "python", "code"), default="document")
    ingest.add_argument("--max-chars", type=int, default=2400)
    ingest.add_argument("--overlap-chars", type=int, default=240)
    ingest.add_argument("--dry-run", action="store_true")
    ingest.add_argument("--synchronous-normal", action="store_true",
                        help="use NORMAL sync for this rebuildable local index; source records remain durable")
    ingest.add_argument("--report-output", type=Path,
                        help="optional path for the machine-readable ingestion result")
    verify = sub.add_parser("verify")
    verify.add_argument("--db", type=Path, default=DEFAULT_DB)
    verify.add_argument("--report-output", type=Path,
                        help="optional path for the machine-readable verification result")
    args = parser.parse_args()
    db_path = args.db if args.db.is_absolute() else ROOT / args.db
    if args.command == "verify":
        result = verify_store(db_path)
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.report_output:
            output_path = args.report_output if args.report_output.is_absolute() else ROOT / args.report_output
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0 if result["status"] in {"pass", "missing_store"} else 1
    source = args.input if args.input.is_absolute() else ROOT / args.input
    grant_path = args.grant if args.grant.is_absolute() else ROOT / args.grant
    result = ingest_jsonl(source, grant_path, db_path, reviewer_id=args.reviewer_id,
                          kind=args.kind, max_chars=args.max_chars,
                          overlap_chars=args.overlap_chars, dry_run=args.dry_run,
                          synchronous_normal=args.synchronous_normal)
    result["completed_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report_output:
        output_path = args.report_output if args.report_output.is_absolute() else ROOT / args.report_output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
