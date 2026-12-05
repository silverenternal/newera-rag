"""Typed capability-coverage contracts for retention-aware batch proposals."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def normalize_floors(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("protected capability floors must be a list")
    floors: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in value:
        if not isinstance(row, dict) or set(row) != {
            "capability_id", "metric_id", "minimum_records",
        }:
            raise ValueError("each protected capability floor requires capability, metric, and minimum_records")
        capability_id = row["capability_id"]
        metric_id = row["metric_id"]
        minimum_records = row["minimum_records"]
        if (not isinstance(capability_id, str) or not capability_id
                or not isinstance(metric_id, str) or not metric_id
                or isinstance(minimum_records, bool) or not isinstance(minimum_records, int)
                or minimum_records < 1):
            raise ValueError("protected capability floor identity or minimum_records is invalid")
        key = (capability_id, metric_id)
        if key in seen:
            raise ValueError("protected capability floor identity or minimum_records is invalid")
        seen.add(key)
        floors.append({
            "capability_id": capability_id,
            "metric_id": metric_id,
            "minimum_records": minimum_records,
        })
    return sorted(floors, key=lambda item: (item["capability_id"], item["metric_id"]))


def normalize_candidate_support(
    candidate_ids: list[str],
    floors: list[dict[str, Any]],
    support: Any,
) -> list[dict[str, Any]] | None:
    if not floors:
        if support is not None:
            raise ValueError("candidate capability support requires at least one protected floor")
        return None
    if not isinstance(support, dict) or set(support) != set(candidate_ids):
        raise ValueError("candidate capability support must cover the exact candidate pool")
    allowed = {(row["capability_id"], row["metric_id"]) for row in floors}
    normalized: list[dict[str, Any]] = []
    for record_id in sorted(candidate_ids):
        rows = support[record_id]
        if not isinstance(rows, list):
            raise ValueError("candidate capability support rows must be lists")
        seen: set[tuple[str, str]] = set()
        capabilities: list[dict[str, str]] = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"capability_id", "metric_id"}:
                raise ValueError("candidate capability support requires capability/metric identities")
            capability_id = row["capability_id"]
            metric_id = row["metric_id"]
            if (not isinstance(capability_id, str) or not capability_id
                    or not isinstance(metric_id, str) or not metric_id):
                raise ValueError("candidate capability support is duplicated or outside the protected floors")
            key = (capability_id, metric_id)
            if key in seen or key not in allowed:
                raise ValueError("candidate capability support is duplicated or outside the protected floors")
            seen.add(key)
            capabilities.append({"capability_id": key[0], "metric_id": key[1]})
        normalized.append({
            "record_id": record_id,
            "capabilities": sorted(capabilities, key=lambda item: (item["capability_id"], item["metric_id"])),
        })
    return normalized


def support_receipt_digest(support_rows: list[dict[str, Any]] | None) -> str | None:
    return digest(support_rows) if support_rows is not None else None


def request_protected_pairs(request: Any) -> set[tuple[str, str]]:
    if not isinstance(request, dict) or request.get("request_mode") != "strengthen":
        raise ValueError("protected sample-coverage floors require a strengthen capability request")
    rows = request.get("protected_capabilities")
    if not isinstance(rows, list):
        raise ValueError("capability request protected_capabilities must be a list")
    pairs: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("capability request contains a malformed protected capability")
        capability_id = row.get("capability_id")
        metric_id = row.get("metric_id")
        if (not isinstance(capability_id, str) or not capability_id
                or not isinstance(metric_id, str) or not metric_id):
            raise ValueError("capability request contains a malformed protected capability")
        pair = (capability_id, metric_id)
        if pair in pairs:
            raise ValueError("capability request repeats a protected capability/metric")
        pairs.add(pair)
    return pairs


def coverage_rows(
    selected_ids: list[str],
    floors: list[dict[str, Any]],
    support_rows: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not floors:
        return []
    assert support_rows is not None
    support_by_id = {
        row["record_id"]: {(item["capability_id"], item["metric_id"]) for item in row["capabilities"]}
        for row in support_rows
    }
    selected = set(selected_ids)
    return [
        {
            **floor,
            "selected_records": sum(
                (floor["capability_id"], floor["metric_id"]) in support_by_id.get(record_id, set())
                for record_id in selected
            ),
        }
        for floor in floors
    ]
