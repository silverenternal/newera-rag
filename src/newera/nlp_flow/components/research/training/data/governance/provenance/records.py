"""Stable envelopes and offset-preserving document/code chunking."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .identity import stable_id

REQUIRED = ("dataset_id", "record_id", "source_url", "upstream_revision", "license",
            "license_url", "split", "domain", "task", "source_grant_evidence",
            "source_grant_sha256", "allowed_uses", "content")

# Optional, controlled source-level labels used by typed training-demand routing.
# `source_window` is implicit for every retrieved chunk and is intentionally not
# a record annotation: a more specific label must be explicitly attested.
TRAINING_DATA_SHAPES = frozenset({
    "api_usage_example",
    "call_site",
    "migration_note",
    "minimal_example",
    "official_api_doc",
    "prerequisite_concept",
    "release_note",
    "symbol_definition",
    "test_case",
    "unit_test",
})


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_record(record: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED if key not in record]
    if missing:
        raise ValueError(f"record misses required lineage fields: {missing}")
    for key in REQUIRED[:-2]:
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"record field {key} must be a nonempty string")
    if not isinstance(record["allowed_uses"], list) or not all(
        isinstance(item, str) and item for item in record["allowed_uses"]
    ):
        raise ValueError("allowed_uses must be an explicit string list; empty denies")
    if not re.fullmatch(r"[0-9a-f]{64}", record["source_grant_sha256"]):
        raise ValueError("source_grant_sha256 must be a lowercase SHA-256 digest")
    shape = record.get("training_data_shape")
    if shape is not None and (not isinstance(shape, str) or shape not in TRAINING_DATA_SHAPES):
        raise ValueError("training_data_shape must use the registered controlled taxonomy")
    if record["split"] not in {"train", "validation", "test", "test_final_only", "evaluation_only"}:
        raise ValueError("unrecognized record split")
    if not isinstance(record["content"], str) or not record["content"].strip():
        raise ValueError("record content must be nonempty text")
    recorded = record.get("content_sha256")
    actual = content_hash(record["content"])
    if recorded is not None and recorded != actual:
        raise ValueError("record content hash mismatch")
    record["content_sha256"] = actual
    record["id"] = stable_id("record", {"dataset_id": record["dataset_id"],
                                      "record_id": record["record_id"],
                                      "upstream_revision": record["upstream_revision"]})


def _boundaries(text: str, kind: str) -> list[int]:
    pattern = (r"(?m)^(?=\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_]\w*)" if kind == "python"
               else r"(?m)^(?=\s*(?:(?:pub|async|unsafe|inline|static|virtual|constexpr)\s+)*(?:fn|func|function|class|struct|enum|trait)\s+[A-Za-z_]\w*)")
    return [match.start() for match in re.finditer(pattern, text)]


def chunk_record(record: dict[str, Any], *, kind: str = "document", max_chars: int = 2400,
                 overlap_chars: int = 240, chunker_version: str = "line-boundary-v1",
                 split_code_symbols: bool = True) -> list[dict[str, Any]]:
    """Chunk on headings/symbols, then line boundaries; retain exact char offsets."""
    validate_record(record)
    if max_chars < 128 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("invalid chunk size or overlap")
    content = record["content"]
    if kind not in {"document", "python", "code"}:
        raise ValueError("kind must be document, python, or code")
    boundary_starts = _boundaries(content, kind) if kind == "python" or (kind == "code" and split_code_symbols) else []
    if kind == "code" and not split_code_symbols:
        chunker_version += "-no-symbol-split"
    if kind == "document":
        boundary_starts = [m.start() for m in re.finditer(r"(?m)^#{1,6}\s+", content)]
    points = [0] + [p for p in boundary_starts if p > 0] + [len(content)]
    spans: list[tuple[int, int]] = []
    for section_start, section_end in zip(points, points[1:]):
        cursor = section_start
        while cursor < section_end:
            end = min(cursor + max_chars, section_end)
            if end < section_end:
                newline = content.rfind("\n", cursor, end)
                if newline > cursor:
                    end = newline + 1
            if end <= cursor:
                end = min(cursor + max_chars, section_end)
            spans.append((cursor, end))
            if end == section_end:
                break
            next_start = max(cursor + 1, end - overlap_chars)
            next_newline = content.find("\n", next_start, end)
            cursor = next_newline + 1 if next_newline >= 0 else next_start
    chunks = []
    for start, end in spans:
        text = content[start:end]
        chunk = {key: record[key] for key in REQUIRED if key != "content"}
        chunk.update({"record_stable_id": record["id"], "content": text,
                      "content_sha256": content_hash(text), "start_char": start,
                      "end_char": end, "kind": kind, "chunker_version": chunker_version,
                      "id": stable_id("chunk", {"record_id": record["id"], "start": start,
                                                   "end": end, "sha256": content_hash(text),
                                                   "chunker": chunker_version})})
        chunks.append(chunk)
    if not chunks or chunks[0]["start_char"] != 0 or chunks[-1]["end_char"] != len(content):
        raise RuntimeError("chunker failed to cover source record")
    if any(a["start_char"] >= b["start_char"] for a, b in zip(chunks, chunks[1:])):
        raise RuntimeError("chunk ranges must advance even when contextual overlap exists")
    return chunks
