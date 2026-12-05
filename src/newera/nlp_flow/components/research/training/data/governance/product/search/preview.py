"""CPU evidence preview over an explicitly selected live audit scope."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
from collections import defaultdict
from contextlib import contextmanager
from time import monotonic
from pathlib import Path
from typing import Any

from ...provenance.identity import canonical_json
from ...policy.contract import Purpose, decide_access, local_reviewer_id
from ...runtime.store import GovernanceStore
from ..catalog.scoped_snapshot import scoped_catalog
from ..catalog.table_layout import adjacent_sections
from . import preview_ranking
from .symbol import validate_included_record_ids

_MAX_CHUNKS = 2048
_MAX_BYTES = 8 * 1024 * 1024


@contextmanager
def authorized_chunks(root: Path, database: Path, dataset: str, record_ids: list[str]):
    """Expose the live audit scope and check it again after all retrieval work."""
    inventory, _ = scoped_catalog(root, [dataset])
    catalog = inventory["datasets"][0]
    purpose = Purpose.AUDIT_CONTENT_REVIEW
    with GovernanceStore(database, read_only=True) as store:
        version = store.connection.execute("PRAGMA data_version").fetchone()[0]
        generation = store.generation()
        records = store.searchable_records({dataset}, record_ids=record_ids)
        if {record["id"] for record in records} != set(record_ids):
            raise PermissionError("a selected record is outside the current audit catalog")
        grant = catalog.get("local_review_grant")
        if grant and any(record.get("source_grant_sha256") != grant["sha256"] for record in records):
            raise PermissionError("record source grant differs from its dataset grant")
        decisions = [decide_access({**record, "content_access": catalog["content_access"],
                                    "dataset_access_valid_until": catalog["access_valid_until"]},
                                   {}, purpose, split="train", reviewer_id=local_reviewer_id())
                     for record in records]
        allowed = store._authorized_record_ids(decisions, purpose.value)
        if set(allowed) != set(record_ids):
            raise PermissionError("all selected records must be currently authorized for audit")
        store._set_authorized_scope(allowed)
        refs = store.connection.execute(
            "SELECT c.id,length(CAST(c.content AS BLOB)) AS bytes FROM chunks c "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split "
            "WHERE c.revoked=0 ORDER BY c.id LIMIT ?", (_MAX_CHUNKS + 1,),
        ).fetchall()
        if len(refs) > _MAX_CHUNKS or sum(row["bytes"] for row in refs) > _MAX_BYTES:
            raise ValueError("preview scope exceeds 2048 chunks or 8 MiB; select fewer records")
        chunks = (store.read_authorized_chunk_batch([row["id"] for row in refs], decisions=decisions,
                                                    purpose=purpose, include_citation=True, limit=_MAX_CHUNKS)
                  if refs else [])
        if any(hashlib.sha256(row["content"].encode()).hexdigest() != row["content_sha256"] for row in chunks):
            raise PermissionError("a stored excerpt failed its content digest check")
        scope = preview_ranking.digest([inventory["registry_scope_sha256"], generation,
                                        sorted((row["id"], row["content_sha256"]) for row in chunks),
                                        sorted(record_ids)])
        yield store, generation, chunks, scope
        current_inventory, _ = scoped_catalog(root, [dataset])
        if (current_inventory != inventory or store.generation() != generation
                or store.connection.execute("PRAGMA data_version").fetchone()[0] != version
                or store._authorized_record_ids(decisions, purpose.value) != allowed):
            raise PermissionError("audit scope changed during CPU preview")


def _complex_source(source: dict) -> bool:
    return source.get("method") == "scan_grid" and bool(source.get("layout") or source.get("deskew_degrees"))


def search(root: Path, database: Path, request: dict[str, Any]) -> dict:
    start = monotonic()
    if set(request) - {"dataset_id", "record_ids", "query", "limit", "tantivy_recall", "lookup_mode", "fuzzy_lookup", "include_context",
                       "contextual_index", "query_aliases", "max_per_record", "suppress_overlap", "bm25s_recall", "evidence_budget", "document_kind"}:
        raise ValueError("unknown CPU preview field")
    dataset = request.get("dataset_id")
    query, limit = request.get("query"), request.get("limit", 10)
    use_tantivy = request.get("tantivy_recall", False)
    bm25s_recall = request.get("bm25s_recall", False)
    evidence_budget = request.get("evidence_budget")
    document_kind = request.get("document_kind", "all")
    mode, fuzzy = request.get("lookup_mode", "text"), request.get("fuzzy_lookup", False)
    include_context = request.get("include_context", False)
    contextual = request.get("contextual_index", False)
    aliases = request.get("query_aliases", [])
    per_record = request.get("max_per_record")
    suppress_overlap = request.get("suppress_overlap", False)
    if (document_kind not in ("all", "pdf_text", "tesseract", "pdfplumber", "scan_grid", "table", "complex_scan")
            or type(contextual) is not bool or type(suppress_overlap) is not bool
            or (per_record is not None and (type(per_record) is not int or not 1 <= per_record <= 25))
            or not isinstance(aliases, list) or len(aliases) > 3
            or any(not isinstance(alias, str) or not alias.strip() or len(alias) > 128 for alias in aliases)):
        raise ValueError("invalid preview ranking options")
    record_ids = validate_included_record_ids(request.get("record_ids"))
    if (not isinstance(dataset, str) or not 1 <= len(dataset) <= 256
            or not isinstance(query, str) or not query.strip() or len(query) > 512
            or type(limit) is not int or not 1 <= limit <= 25 or type(use_tantivy) is not bool
            or not isinstance(mode, str) or mode not in {"text", "path", "symbol"} or type(fuzzy) is not bool
            or type(include_context) is not bool or type(bm25s_recall) is not bool
            or (evidence_budget is not None and (type(evidence_budget) is not int or not 256 <= evidence_budget <= 8192))
            or (mode == "text" and fuzzy) or (mode != "text" and (use_tantivy or bm25s_recall or contextual or aliases))):
        raise ValueError("invalid CPU preview scope, query or result limit")

    queries = list(dict.fromkeys(text.strip() for text in [query, *aliases]))
    depth = min(len(record_ids) * 25, 100) if per_record is not None or suppress_overlap else limit
    depth = max(depth, limit)
    with authorized_chunks(root, database, dataset, record_ids) as (store, generation, chunks, scope):
        if document_kind != "all":
            methods = {"pdfplumber", "scan_grid"} if document_kind == "table" else {document_kind}
            if document_kind == "complex_scan":
                chunks = [row for row in chunks if _complex_source(row["citation"].get("document_source", {}))]
            else:
                chunks = [row for row in chunks if row["citation"].get("document_source", {}).get("method") in methods]
        supplemental = None
        matches: dict[str, dict] = {}
        if mode == "text":
            ranks = preview_ranking.sqlite_ranks(store, queries, chunks, depth, contextual=contextual)
        else:
            from .lookup import files, symbols

            lookup = files if mode == "path" else symbols
            matches = {item["chunk_id"]: item for item in lookup(query.strip(), chunks, fuzzy=fuzzy, limit=depth)}
            ranks = {f"{mode}_lookup": list(matches)}
        if use_tantivy:
            from ..index.tantivy_recall import search as sparse_search

            ranks["tantivy_sparse"], supplemental = sparse_search(
                query, [(row["id"], row["content"]) for row in chunks], limit=depth,
            )
        engine_receipts = []
        if bm25s_recall:
            from ..index.bm25s_recall import search_batch

            sparse_ranks, receipt = search_batch(queries, chunks, depth)
            engine_receipts.append(receipt)
            for index, rank in enumerate(sparse_ranks):
                ranks["bm25s" if index == 0 else f"bm25s_alias_{index}"] = rank
        by_id = {row["id"]: row for row in chunks}
        branch_ranks: dict[str, dict[str, int]] = {}
        for branch, ids in ranks.items():
            if len(set(ids)) != len(ids) or any(key not in by_id for key in ids):
                raise PermissionError("preview engine returned invalid chunk identities")
            for rank, key in enumerate(ids, 1):
                branch_ranks.setdefault(key, {})[branch] = rank
        scores = {key: sum((0.5 if "_alias_" in branch else 1.0) / (60 + rank)
                           for branch, rank in terms.items()) for key, terms in branch_ranks.items()}
        ordered = sorted(scores, key=lambda key: (-scores[key], key))
        keys, suppressed = preview_ranking.select(ordered, by_id, limit, per_record=per_record,
                                                   suppress_overlap=suppress_overlap)
        contexts: dict[str, list[dict]] = {}
        if include_context:
            by_record = defaultdict(list)
            for chunk in sorted(chunks, key=lambda row: (row["start_char"], row["end_char"], row["id"])):
                by_record[chunk["record_stable_id"]].append(chunk)
            for key in keys:
                record = by_record[by_id[key]["record_stable_id"]]
                offset = next(index for index, part in enumerate(record) if part["id"] == key)
                context = [part for part in record[max(0, offset - 1):offset + 2] if part["id"] != key]
                contexts[key] = [part for part in context if len(part["content"].encode()) <= 48 * 1024]
        pack = None
        if evidence_budget is not None:
            from .evidence_pack import build

            pack = build([by_id[key] for key in keys], queries, scope, evidence_budget, portable=True)
        return {"schema": "newera-cpu-evidence-preview-v1", "catalog_generation": generation,
                "dataset_id": dataset, "selected_records": len(record_ids), "searched_chunks": len(chunks),
                "supplemental_retrieval": supplemental, "engine_receipts": engine_receipts,
                "evidence_pack": pack, "lookup_mode": mode,
                "retrieval_receipt": {"scope_sha256": scope,
                    "query_sha256": preview_ranking.digest(queries), "contextual_index": contextual,
                    "query_count": len(queries), "candidate_depth": depth, "document_kind": document_kind,
                    "branch_counts": {branch: len(ids) for branch, ids in ranks.items()},
                    "suppressed": suppressed, "elapsed_ms": round((monotonic() - start) * 1000, 2)},
                "hits": [{**by_id[key], "branch_ranks": branch_ranks[key],
                          **({"lookup": matches[key]} if key in matches else {}),
                          **({"context": contexts[key]} if key in contexts else {})} for key in keys]}


def reconstruct_table(store, dataset: str, record_id: str, chunks: list[dict]) -> dict:
    """Reconstruct one authorized table from the original, overlapping chunks."""
    chunks.sort(key=lambda row: row["start_char"])
    source = chunks[0]["citation"].get("document_source", {}) if chunks else {}
    if source.get("method") not in {"pdfplumber", "scan_grid"} or "table" not in source:
        raise ValueError("record is not an extracted table")
    text = ""
    for row in chunks:
        start, end = row["start_char"], row["end_char"]
        if start > len(text) or end - start != len(row["content"]):
            raise PermissionError("table source does not form a contiguous record")
        overlap = min(len(text), end) - start
        if text[start:start + overlap] != row["content"][:overlap]:
            raise PermissionError("table chunk overlap does not match the record")
        text += row["content"][overlap:]
    manifest, = store.searchable_records({dataset}, record_ids=[record_id])
    sha = hashlib.sha256(text.encode()).hexdigest()
    if sha != manifest["content_sha256"] or len(text.encode()) > 16 * 1024:
        raise PermissionError("table content does not match the source digest")
    rows = list(csv.reader(StringIO(text, newline="")))
    if len(rows) != source["rows"] or max(map(len, rows), default=0) != source["columns"]:
        raise PermissionError("table structure does not match the source")
    locations = manifest.get("table_cells")
    layout_sha = source.get("cell_layout_sha256")
    if locations is not None or layout_sha is not None:
        if (not isinstance(locations, list) or len(locations) != len(rows)
                or any(not isinstance(line, list) or len(line) != len(row)
                       for line, row in zip(locations, rows))
                or hashlib.sha256(canonical_json(locations)).hexdigest() != layout_sha):
            raise PermissionError("table cell geometry does not match the source")
    return {"schema": "newera-table-evidence-v1", "source": source, "cell_locations": locations,
            "citation": chunks[0]["citation"], "rows": rows, "content_sha256": sha}


def _table_document(citation: dict) -> str:
    return (citation.get("record_id") or "").rsplit("#page=", 1)[0]


def _continuations(store, dataset: str, target: dict, record_id: str, chunks: list[dict]) -> list[dict]:
    """Find plausible adjacent scanned sections without joining their records."""
    source = target["source"]
    if source.get("bbox_units") != "page_fraction" or not target["rows"]:
        return []
    groups = defaultdict(list)
    for chunk in chunks:
        citation = chunk["citation"]
        candidate = citation.get("document_source", {})
        if (chunk["record_stable_id"] != record_id and _table_document(citation) == _table_document(target["citation"])
                and candidate.get("method") == "scan_grid" and candidate.get("bbox_units") == "page_fraction"
                and candidate.get("columns") == source["columns"] and len(candidate.get("bbox", [])) == 4
                and abs(candidate["page"] - source["page"]) == 1):
            groups[chunk["record_stable_id"]].append(chunk)
    matches = defaultdict(list)
    for candidate_id, candidates in sorted(groups.items()):
        neighbor = candidates[0]["citation"]["document_source"]
        before, after = sorted((source, neighbor), key=lambda item: item["page"])
        if (before["bbox"][3] < 0.72 or after["bbox"][1] > 0.28
                or any(abs(source["bbox"][i] - neighbor["bbox"][i]) > 0.07 for i in (0, 2))):
            continue
        table = reconstruct_table(store, dataset, candidate_id, candidates)
        previous, following = (target, table) if source["page"] < neighbor["page"] else (table, target)
        if adjacent_sections(previous["source"], previous["rows"][0], previous["cell_locations"],
                             following["source"], following["rows"][0], following["cell_locations"]):
            matches[neighbor["page"]].append({"record_id": candidate_id, "page": neighbor["page"],
                                              "table": neighbor["table"], "basis": "adjacent_page_repeated_header"})
    return [candidates[0] for _, candidates in sorted(matches.items()) if len(candidates) == 1]


def read_table(root: Path, database: Path, body: dict[str, Any]) -> dict:
    if (set(body) - {"dataset_id", "record_id", "record_ids"}
            or not isinstance(body.get("dataset_id"), str)):
        raise ValueError("provide a dataset and table record ID")
    dataset, record_id = body["dataset_id"], body.get("record_id")
    requested = validate_included_record_ids([record_id])
    selection = validate_included_record_ids(body["record_ids"]) if "record_ids" in body else requested
    if record_id not in selection:
        raise ValueError("table is outside the selected scope")
    with authorized_chunks(root, database, dataset, selection) as (store, _, chunks, _):
        table = reconstruct_table(store, dataset, record_id, [row for row in chunks if row["record_stable_id"] == record_id])
        if "record_ids" in body:
            table["continuations"] = _continuations(store, dataset, table, record_id, chunks)
        return table


def search_table_rows(root: Path, database: Path, body: dict[str, Any]) -> dict:
    """Match literal terms or find exact named numeric alternatives within authorized rows."""
    import re

    if set(body) - {"dataset_id", "record_ids", "query", "parameter", "value_kind", "limit"}:
        raise ValueError("unknown table row lookup field")
    dataset, query, parameter = body.get("dataset_id"), body.get("query"), body.get("parameter")
    record_ids = validate_included_record_ids(body.get("record_ids"))
    limit = body.get("limit", 12)
    value_kind = body.get("value_kind", "number")
    if (value_kind not in ("number", "boolean") or ("value_kind" in body and parameter is None)
            or not isinstance(dataset, str) or not 1 <= len(dataset) <= 256
            or type(limit) is not int or not 1 <= limit <= 25
            or (parameter is not None and (query is not None or not isinstance(parameter, str)
                                          or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,95}", parameter)))
            or (parameter is None and (not isinstance(query, str) or not 1 <= len(query.strip()) <= 256))):
        raise ValueError("provide a table query or an exact parameter name")
    def tokenize(text):
        return set(re.findall(r"[^\W_]+", text.casefold()))

    terms = tokenize(query) if parameter is None else set()
    if parameter is None and not 1 <= len(terms) <= 24:
        raise ValueError("provide up to 24 search terms")
    literal = re.compile(r"[+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?")
    with authorized_chunks(root, database, dataset, record_ids) as (store, _, chunks, scope):
        grouped = defaultdict(list)
        for chunk in chunks:
            if "table" in chunk["citation"].get("document_source", {}):
                grouped[chunk["record_stable_id"]].append(chunk)
        results, total = [], 0
        for key, group in sorted(grouped.items(), key=lambda entry: (entry[1][0]["citation"]["record_id"], entry[0])):
            table = reconstruct_table(store, dataset, key, group)
            for number, row in enumerate(table["rows"], 1):
                row_ref = {"record_id": key, "source": table["source"],
                           "label": table["citation"]["record_id"], "row": number}
                if parameter is not None:
                    keys = [column for column, value in enumerate(row, 1) if value.strip() == parameter]
                    if len(keys) != 1:
                        continue
                    for column, value in enumerate(row, 1):
                        value = value.strip()
                        if value_kind == "number":
                            if len(value) > 40 or not literal.fullmatch(value):
                                continue
                        elif value.casefold() in {"true", "false"}:
                            value = value.casefold()
                        else:
                            continue
                        total += 1
                        if len(results) < limit:
                            results.append({**row_ref, "value": value,
                                            "coordinates": [[number, keys[0]], [number, column]],
                                            "column_label": table["rows"][0][column - 1][:128]
                                            if number != 1 and column <= len(table["rows"][0]) else None})
                elif terms.issubset(tokenize(" ".join(row))):
                    total += 1
                    if len(results) < limit:
                        cells = [{"row": number, "column": index, "text": value[:512], "truncated": len(value) > 512}
                                 for index, value in enumerate(row, 1) if value.strip()]
                        results.append({**row_ref, "cells": cells})
        metadata = {"dataset_id": dataset, "scope_sha256": scope,
                    "searched_tables": len(grouped), "total_matches": total}
        if parameter is not None:
            return {"schema": "newera-table-parameter-options-v1", **metadata,
                    "parameter": parameter, "value_kind": value_kind, "options": results}
        return {"schema": "newera-table-row-results-v1", **metadata, "rows": results}
