"""Build and verify bounded packages of exact, cited original excerpts."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .preview_ranking import digest
from .symbol import validate_included_record_ids

_SCHEMA = "newera-evidence-pack-v1"
_PORTABLE_SCHEMA = "newera-evidence-pack-v2"
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _citation(row: dict) -> dict:
    citation = {key: row["citation"].get(key) for key in ("record_id", "source_url", "upstream_revision", "license")}
    if "document_source" in row["citation"]:
        citation["document_source"] = row["citation"]["document_source"]
    return citation


def _span(row: dict, excerpt: str, offset: int) -> dict:
    return {"chunk_id": row["id"], "record_stable_id": row["record_stable_id"],
            "chunk_sha256": row["content_sha256"], "start_char": row["start_char"] + offset,
            "end_char": row["start_char"] + offset + len(excerpt), "excerpt": excerpt,
            "excerpt_sha256": _hash(excerpt), "citation": _citation(row)}


def _assemble(spans: list[dict], scope: str, queries: list[str], *, portable: bool = False) -> dict:
    source_groups: dict[str, list[str]] = {}
    for span in spans:
        source_groups.setdefault(span["record_stable_id"], []).append(span["chunk_id"])
    if portable:
        scope = digest(sorted((span["record_stable_id"], span["chunk_id"], span["chunk_sha256"]) for span in spans))
    content = {"schema": _PORTABLE_SCHEMA if portable else _SCHEMA, "scope_sha256": scope, "query_sha256": digest(queries),
               "spans": spans, "source_groups": source_groups,
               "excerpt_bytes": sum(len(span["excerpt"].encode()) for span in spans)}
    return {**content, "pack_sha256": digest(content)}


def build(rows: list[dict], queries: list[str], scope: str, budget: int, *, portable: bool = False) -> dict:
    """Distribute the excerpt budget across sources before taking extra anchors."""
    primary, remaining, seen = [], [], set()
    for row in rows:
        record = row["record_stable_id"]
        (remaining if record in seen else primary).append(row)
        seen.add(record)
    spans, available = [], budget
    terms = sorted({term for query in queries for term in re.findall(r"[^\W_]+", query)
                    if 3 <= len(term) <= 64}, key=lambda word: (-len(word), word))[:32]
    pattern = re.compile("|".join(re.escape(term) for term in terms), flags=re.IGNORECASE) if terms else None
    for index, row in enumerate([*primary, *remaining]):
        if available == 0:
            break
        quota = min(768, available // max(1, len(primary) - index))
        text = row["content"]
        hit = pattern.search(text) if pattern else None
        offset = max(0, hit.start() - quota // 8) if hit else 0
        excerpt = text[offset:].encode()[:quota].decode("utf-8", errors="ignore")
        if excerpt:
            spans.append(_span(row, excerpt, offset))
            available -= len(excerpt.encode())
    return _assemble(spans, scope, queries, portable=portable)


def verify(root, database, body: dict[str, Any]) -> dict:
    from .preview import authorized_chunks

    if set(body) != {"dataset_id", "record_ids", "pack"}:
        raise ValueError("provide the original selection and evidence package")
    dataset, pack = body["dataset_id"], body["pack"]
    records = validate_included_record_ids(body["record_ids"])
    if isinstance(pack, dict):
        from .table_evidence import CELL_PACK_SCHEMA, verify_cells

        if pack.get("schema") == CELL_PACK_SCHEMA:
            if pack.get("dataset_id") != dataset or pack.get("record_stable_id") not in records:
                raise PermissionError("cell evidence is outside the submitted selection")
            return verify_cells(root, database, pack)
    if (not isinstance(dataset, str) or not 1 <= len(dataset) <= 256 or not isinstance(pack, dict)
            or pack.get("schema") not in (_SCHEMA, _PORTABLE_SCHEMA) or not isinstance(pack.get("spans"), list)
            or not 1 <= len(pack["spans"]) <= 25 or not isinstance(pack.get("query_sha256"), str)
            or not _DIGEST.fullmatch(pack["query_sha256"])):
        raise ValueError("invalid evidence package")
    portable = pack["schema"] == _PORTABLE_SCHEMA
    if portable:
        cited = []
        for span in pack["spans"]:
            if not isinstance(span, dict) or not isinstance(span.get("record_stable_id"), str):
                raise ValueError("invalid evidence span")
            cited.append(span["record_stable_id"])
        if not set(cited).issubset(records):
            raise PermissionError("evidence includes records outside the submitted selection")
        records = sorted(set(cited))
    with authorized_chunks(root, database, dataset, records) as (_, _, chunks, scope):
        by_id = {row["id"]: row for row in chunks}
        if not portable and scope != pack.get("scope_sha256"):
            raise PermissionError("evidence scope changed; rebuild the package")
        spans = []
        for submitted in pack["spans"]:
            if not isinstance(submitted, dict) or not isinstance(submitted.get("chunk_id"), str):
                raise ValueError("invalid evidence span")
            row = by_id.get(submitted["chunk_id"])
            excerpt = submitted.get("excerpt")
            start = submitted.get("start_char")
            if row is None or not isinstance(excerpt, str) or not excerpt or type(start) is not int:
                raise PermissionError("evidence excerpt is outside the current authorized source")
            offset = start - row["start_char"]
            if not 0 <= offset < len(row["content"]) or row["content"][offset:offset + len(excerpt)] != excerpt:
                raise PermissionError("evidence excerpt is outside the current authorized source")
            expected = _span(row, excerpt, offset)
            if submitted != expected:
                raise PermissionError("evidence citation or digest changed")
            spans.append(expected)
        if len({span["chunk_id"] for span in spans}) != len(spans):
            raise ValueError("duplicate evidence chunk")
        expected = _assemble(spans, scope, [], portable=portable)
        expected["query_sha256"] = pack["query_sha256"]
        expected["pack_sha256"] = digest({key: value for key, value in expected.items() if key != "pack_sha256"})
        if expected != pack or expected["excerpt_bytes"] > 8192:
            raise PermissionError("evidence package does not match its content hash")
        return {"schema": "newera-evidence-verification-v1", "status": "verified",
                "pack_sha256": expected["pack_sha256"], "verified_spans": len(spans)}
