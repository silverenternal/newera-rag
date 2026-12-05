"""Ranking helpers for the bounded, already authorized CPU preview."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import re
import sqlite3

from ...runtime.store import GovernanceStore


def sqlite_ranks(store: GovernanceStore, queries: list[str], chunks: list[dict], limit: int,
                 *, contextual: bool) -> dict[str, list[str]]:
    with closing(sqlite3.connect(":memory:")) as index:
        index.execute("CREATE VIRTUAL TABLE preview USING fts5(chunk_id UNINDEXED, content, source_context)")
        def source_terms(row: dict) -> str:
            citation = row["citation"]
            source = " ".join(str(citation.get(key) or "") for key in ("record_id", "source_family"))
            return re.sub(r"[/_:.\\-]+", " ", source)[:1024]
        index.executemany("INSERT INTO preview VALUES (?, ?, ?)",
                          ((row["id"], row["content"], source_terms(row) if contextual else "") for row in chunks))
        ranks = {}
        for number, query in enumerate(queries):
            name = "sqlite_fts" if number == 0 else f"sqlite_alias_{number}"
            match = store._fts_query(query)
            ranks[name] = [item[0] for item in index.execute(
                "SELECT chunk_id FROM preview WHERE preview MATCH ? "
                "ORDER BY bm25(preview,0,1,0.25),chunk_id LIMIT ?", (match, limit),
            )] if match else []
        return ranks


def select(ordered: list[str], chunks: dict[str, dict], limit: int,
           *, per_record: int | None, suppress_overlap: bool) -> tuple[list[str], dict]:
    accepted: dict[str, list[dict]] = defaultdict(list)
    removed: Counter = Counter()
    result = []
    for key in ordered:
        row = chunks[key]
        record = accepted[row["record_stable_id"]]
        if per_record is not None and len(record) >= per_record:
            removed["per_record"] += 1
            continue
        if suppress_overlap and any(_overlaps(row, previous) for previous in record):
            removed["overlap"] += 1
            continue
        record.append(row)
        result.append(key)
        if len(result) == limit:
            break
    return result, dict(removed)


def _overlaps(left: dict, right: dict) -> bool:
    overlap = min(left["end_char"], right["end_char"]) - max(left["start_char"], right["start_char"])
    shorter = min(left["end_char"] - left["start_char"], right["end_char"] - right["start_char"])
    return shorter > 0 and overlap * 5 >= shorter * 4


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()
