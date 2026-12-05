"""Aggregate append-only record-quality measurement coverage from a governance store."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _canonical_digest(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _has_versioned_legacy_quality(metadata_json: str) -> bool:
    try:
        metadata = json.loads(metadata_json)
    except (TypeError, json.JSONDecodeError):
        return False
    quality = metadata.get("quality_measurement") if isinstance(metadata, dict) else None
    return (
        isinstance(quality, dict)
        and isinstance(quality.get("measurement_rule_version"), str)
        and bool(quality["measurement_rule_version"])
        and isinstance(quality.get("measurement_rule_sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", quality["measurement_rule_sha256"]) is not None
        and isinstance(quality.get("measurements"), dict)
    )


def _evidence_file_matches(repository_root: Path, relative_path: Any, expected_sha256: Any) -> bool:
    if (not isinstance(relative_path, str) or not relative_path
            or Path(relative_path).is_absolute()
            or not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None):
        return False
    try:
        root = repository_root.resolve()
        evidence_path = (root / relative_path).resolve()
        evidence_path.relative_to(root)
        if not evidence_path.is_file():
            return False
        digest = hashlib.sha256()
        with evidence_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except (OSError, RuntimeError, ValueError):
        return False
    return digest.hexdigest() == expected_sha256


def summarize_quality_measurements(
    connection: sqlite3.Connection, *, evidence_root: Path | None = None,
) -> dict[str, Any]:
    """Report effective measurement coverage and ledger integrity without source text.

    A current append-only measurement takes precedence over legacy quality metadata.
    If its hash or record bindings fail, an older embedded measurement is not used
    as a fallback.
    """
    table_names = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not {"records", "quality_measurements"} <= table_names:
        return {"status": "schema_missing", "missing_tables": sorted(
            {"records", "quality_measurements"} - table_names
        )}

    active_rows = connection.execute(
        "SELECT id,dataset_id,record_id,split,content_sha256,metadata_json "
        "FROM records WHERE revoked=0 ORDER BY dataset_id,id"
    ).fetchall()
    active = {row["id"]: row for row in active_rows}
    history_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in connection.execute(
        "SELECT dataset_id,rule_version,count(*) AS count FROM quality_measurements "
        "GROUP BY dataset_id,rule_version ORDER BY dataset_id,rule_version"
    ):
        history_counts[row["dataset_id"]][row["rule_version"]] = int(row["count"])

    latest_rows = connection.execute(
        "SELECT q.id,q.record_stable_id,q.dataset_id,q.record_content_sha256,q.measurement_sha256,"
        "q.rule_version,q.rule_sha256,q.measurement_json,q.evidence_path,q.evidence_sha256,"
        "r.dataset_id AS record_dataset_id,"
        "r.record_id,r.split,r.content_sha256 "
        "FROM quality_measurements q JOIN records r ON r.id=q.record_stable_id "
        "WHERE r.revoked=0 AND NOT EXISTS ("
        "SELECT 1 FROM quality_measurements newer WHERE newer.record_stable_id=q.record_stable_id "
        "AND (newer.generation>q.generation OR (newer.generation=q.generation AND newer.id>q.id))) "
        "ORDER BY q.dataset_id,q.record_stable_id"
    ).fetchall()
    latest_by_record = {row["record_stable_id"]: row for row in latest_rows}
    latest_counts: dict[str, Counter[str]] = defaultdict(Counter)
    integrity_failures: Counter[str] = Counter()
    evidence_integrity_failures: Counter[str] = Counter()
    valid_latest_ids: set[str] = set()
    evidence_file_results: dict[tuple[str, str], bool] = {}

    for row in latest_rows:
        dataset_id = row["dataset_id"]
        latest_counts[dataset_id][row["rule_version"]] += 1
        evidence_valid = True
        if evidence_root is not None:
            evidence_key = (row["evidence_path"], row["evidence_sha256"])
            if evidence_key not in evidence_file_results:
                evidence_file_results[evidence_key] = _evidence_file_matches(
                    evidence_root, row["evidence_path"], row["evidence_sha256"]
                )
            evidence_valid = evidence_file_results[evidence_key]
            if not evidence_valid:
                evidence_integrity_failures[dataset_id] += 1
        try:
            measurement = json.loads(row["measurement_json"])
        except (TypeError, json.JSONDecodeError):
            integrity_failures[dataset_id] += 1
            continue
        if not isinstance(measurement, dict):
            integrity_failures[dataset_id] += 1
            continue
        valid = (
            row["dataset_id"] == row["record_dataset_id"]
            and row["record_content_sha256"] == row["content_sha256"]
            and measurement.get("record_id") == row["record_id"]
            and measurement.get("dataset_id") == row["record_dataset_id"]
            and measurement.get("split") == row["split"]
            and measurement.get("content_sha256") == row["content_sha256"]
            and measurement.get("measurement_rule_version") == row["rule_version"]
            and measurement.get("measurement_rule_sha256") == row["rule_sha256"]
            and _canonical_digest(measurement) == row["measurement_sha256"]
        )
        if valid and evidence_valid:
            valid_latest_ids.add(row["record_stable_id"])
        elif not valid:
            integrity_failures[dataset_id] += 1

    active_by_dataset: Counter[str] = Counter(row["dataset_id"] for row in active_rows)
    legacy_fallback_by_dataset: Counter[str] = Counter()
    valid_measurement_by_dataset: Counter[str] = Counter()
    for record_id, row in active.items():
        if record_id in latest_by_record:
            if record_id in valid_latest_ids:
                valid_measurement_by_dataset[row["dataset_id"]] += 1
            continue
        if _has_versioned_legacy_quality(row["metadata_json"]):
            legacy_fallback_by_dataset[row["dataset_id"]] += 1
            valid_measurement_by_dataset[row["dataset_id"]] += 1

    dataset_ids = set(active_by_dataset) | set(history_counts) | set(latest_counts)
    by_dataset = {}
    for dataset_id in sorted(dataset_ids):
        total = active_by_dataset[dataset_id]
        covered = valid_measurement_by_dataset[dataset_id]
        persistent = sum(latest_counts[dataset_id].values())
        by_dataset[dataset_id] = {
            "active_records": total,
            "history_measurement_count": sum(history_counts[dataset_id].values()),
            "history_measurements_by_rule": dict(sorted(history_counts[dataset_id].items())),
            "records_with_latest_persistent_measurement": persistent,
            "latest_measurements_by_rule": dict(sorted(latest_counts[dataset_id].items())),
            "legacy_fallback_records": legacy_fallback_by_dataset[dataset_id],
            "records_with_versioned_quality_measurements": covered,
            "measurement_coverage": covered / total if total else None,
            "unknown_or_missing_measurement_count": total - covered,
            "latest_measurement_integrity_failures": integrity_failures[dataset_id],
            "evidence_artifact_integrity_failures": evidence_integrity_failures[dataset_id],
        }

    total_records = len(active_rows)
    latest_persistent = sum(sum(values.values()) for values in latest_counts.values())
    covered_records = sum(valid_measurement_by_dataset.values())
    all_history = connection.execute("SELECT count(*) FROM quality_measurements").fetchone()[0]
    return {
        "status": "pass" if not (sum(integrity_failures.values())
                                   or sum(evidence_integrity_failures.values())) else "integrity_failure",
        "evidence_artifact_check": (
            "not_requested" if evidence_root is None else
            "pass" if not sum(evidence_integrity_failures.values()) else "integrity_failure"
        ),
        "active_records": total_records,
        "history_measurement_count": int(all_history),
        "history_measurements_by_rule": {
            version: sum(counts[version] for counts in history_counts.values())
            for version in sorted({version for counts in history_counts.values() for version in counts})
        },
        "records_with_latest_persistent_measurement": latest_persistent,
        "latest_measurements_by_rule": {
            version: sum(counts[version] for counts in latest_counts.values())
            for version in sorted({version for counts in latest_counts.values() for version in counts})
        },
        "legacy_fallback_records": sum(legacy_fallback_by_dataset.values()),
        "records_with_versioned_quality_measurements": covered_records,
        "measurement_coverage": covered_records / total_records if total_records else None,
        "persistent_measurement_coverage": latest_persistent / total_records if total_records else None,
        "unknown_or_missing_measurement_count": total_records - covered_records,
        "latest_measurement_integrity_failures": sum(integrity_failures.values()),
        "evidence_artifact_integrity_failures": sum(evidence_integrity_failures.values()),
        "by_dataset": by_dataset,
    }
