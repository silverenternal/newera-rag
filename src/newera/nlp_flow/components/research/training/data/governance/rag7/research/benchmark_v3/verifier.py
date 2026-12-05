"""Independent open-split verifier for compositional RAG7 benchmark v3.

This verifier parses and rechecks only train and validation. For final it uses
filesystem metadata only: no payload bytes, digest, or private seed are read.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from ...core.events import RAG7Event
from ...recovery.impact import DependencyGraph
from ...recovery.recovery_oracle import oracle_recovery, relational_sql_closure

from .generator import SCHEMA_VERSION, _sha256


def _safe_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("benchmark artifact path escapes the registered root")
    unresolved = root / candidate
    if unresolved.is_symlink():
        raise ValueError("benchmark artifacts cannot be symbolic links")
    resolved = unresolved.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise ValueError("benchmark artifact must be a regular file under its registered root")
    return resolved


def _canonical_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("benchmark timestamps must carry a timezone")
    return parsed


def _independent_temporal_status(event: dict[str, Any], knowledge_time: str, valid_time: str) -> str:
    known_at = _canonical_utc(knowledge_time)
    valid_at = _canonical_utc(valid_time)
    recorded = _canonical_utc(event["recorded_at_utc"])
    if recorded > known_at:
        return "not_yet_observed"
    valid_from = event.get("valid_from_utc")
    valid_until = event.get("valid_until_utc")
    if valid_from is None and valid_until is None:
        return "valid_time_unspecified"
    if valid_from is None:
        return "validity_unknown_start"
    if valid_at < _canonical_utc(valid_from):
        return "not_yet_valid"
    if valid_until is not None and valid_at >= _canonical_utc(valid_until):
        return "expired"
    return "valid"


def _eligibility(state: dict[str, Any], binding: dict[str, str]) -> tuple[str, list[str]]:
    grant = state["grant"]
    now = _canonical_utc(binding["now_utc"])
    target = binding["record_id"]
    grant_matches = (
        target in grant["record_ids"]
        and grant["purpose"] == binding["purpose"]
        and grant["split"] == binding["split"]
        and _canonical_utc(grant["valid_from_utc"]) <= now
        and now < _canonical_utc(grant["valid_until_utc"])
        and (grant["revoked_at_utc"] is None or now < _canonical_utc(grant["revoked_at_utc"]))
    )
    quality = {
        item["record_id"]: item["status"]
        for item in state["quality_by_record"]
    }.get(target, "unknown")
    reasons: list[str] = []
    if binding["split"] != state["training_split"]:
        reasons.append("non_train_split")
    if not grant_matches:
        reasons.append("grant_scope_or_time_denied")
    if quality != "pass":
        reasons.append("quality_not_pass")
    return ("eligible" if not reasons else "denied",
            ["all_gates_pass"] if not reasons else reasons)


def _verify_task(row: dict[str, Any]) -> None:
    if row.get("schema_version") != "newera-rag7-task-v3":
        raise ValueError("open split contains an unsupported task schema")
    graph_data = row["graph"]
    kinds = graph_data["node_kinds"]
    edges = tuple(tuple(edge) for edge in graph_data["edges"])
    graph = DependencyGraph(edges, tuple(sorted(kinds.items())))
    binding = row["query_binding"]
    records = {node_id for node_id, kind in kinds.items() if kind == "record"}
    authorization = row["authorization_state"]
    grant = authorization["grant"]
    if grant["grant_id"] not in kinds or kinds[grant["grant_id"]] != "authorization_grant":
        raise ValueError("eligibility context references a missing authorization-grant node")
    if (not grant["record_ids"] or not set(grant["record_ids"]) <= records
            or grant["record_ids"] != sorted(set(grant["record_ids"]))):
        raise ValueError("grant record scope is malformed or outside the registered graph")
    quality_records = [item["record_id"] for item in authorization["quality_by_record"]]
    if sorted(quality_records) != sorted(records) or len(quality_records) != len(set(quality_records)):
        raise ValueError("quality state must cover each graph record exactly once")

    event_rows = row["events"]
    rebuilt_events: dict[str, RAG7Event] = {}
    for event_row in event_rows:
        event = RAG7Event(
            event_type=event_row["event_type"],
            subject_id=event_row["subject_id"],
            trace_id=event_row["trace_id"],
            actor=event_row["actor"],
            recorded_at_utc=event_row["recorded_at_utc"],
            payload=event_row["payload"],
            valid_from_utc=event_row["valid_from_utc"],
            valid_until_utc=event_row["valid_until_utc"],
        )
        if event.event_id != event_row.get("event_id") or event.payload_sha256 != event_row.get("payload_sha256"):
            raise ValueError("event identity or payload digest does not recompute")
        if event.subject_id not in kinds:
            raise ValueError("event subject is not a node in the task graph")
        rebuilt_events[event.event_id] = event
    event = rebuilt_events.get(binding["event_id"])
    if event is None:
        raise ValueError("query binding does not identify an event in the supplied ledger")
    task_type = row["task_type"]
    if task_type != "training_eligibility" and binding["event_id"] not in row["question"]:
        raise ValueError("surface question omits its registered event reference")

    expected = row["expected"]
    changed = {event.subject_id}
    sql_closure = relational_sql_closure(changed, edges)
    if graph.descendants(changed) != sql_closure:
        raise ValueError("production graph traversal disagrees with SQLite closure")
    task_identity = "urn:newera:rag7:v3:task:" + hashlib.sha256(json.dumps(
        [row["trajectory_id"], task_type, row["question"]], ensure_ascii=False,
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    if row.get("task_id") != task_identity:
        raise ValueError("task identity does not bind its trajectory, task type, and question")
    if task_type == "temporal_status":
        actual = _independent_temporal_status(
            event.to_dict(), binding["knowledge_time_utc"], binding["valid_time_utc"],
        )
        if expected != {"event_id": event.event_id, "status": actual}:
            raise ValueError("temporal label disagrees with the independent interval evaluator")
    elif task_type == "impact_closure":
        actual = sorted(sql_closure)
        if expected != {"event_id": event.event_id, "affected_ids": actual}:
            raise ValueError("impact label disagrees with independent SQLite closure")
    elif task_type == "recovery_plan":
        actual = oracle_recovery(kinds, edges, changed, boundary=binding["boundary"])
        expected_plan = dict(expected)
        if expected_plan.pop("event_id", None) != event.event_id or expected_plan != actual:
            raise ValueError("recovery label disagrees with independent recovery oracle")
    elif task_type == "training_eligibility":
        if binding["record_id"] not in row["question"]:
            raise ValueError("eligibility question omits its registered record reference")
        decision, reasons = _eligibility(row["authorization_state"], binding)
        if expected != {"record_id": binding["record_id"], "decision": decision, "reason_codes": reasons}:
            raise ValueError("training-eligibility label disagrees with independent authorization evaluator")
    else:
        raise ValueError("open split contains an unknown task type")


def verify_open_benchmark_v3(root: Path, *, min_trajectories: int = 2000,
                             min_source_families: int = 50) -> dict[str, Any]:
    """Audit train/validation semantics and only stat the sealed final artifacts."""
    base = root.resolve(strict=True)
    manifest_path = _safe_path(base, "benchmark_manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported compositional benchmark manifest")
    if manifest.get("trajectory_count", 0) < min_trajectories:
        raise ValueError("benchmark does not meet the required trajectory count")
    if manifest.get("source_family_count", 0) < min_source_families:
        raise ValueError("benchmark does not meet the source-family count")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "final"}:
        raise ValueError("benchmark manifest lacks the registered train/validation/final split set")
    split_families = manifest.get("open_split_families")
    if not isinstance(split_families, dict) or set(split_families) != {"train", "validation"}:
        raise ValueError("manifest must expose only open split family identities")
    if set(split_families["train"]) & set(split_families["validation"]):
        raise ValueError("train and validation source families overlap")
    commitments = manifest.get("family_commitments")
    if not isinstance(commitments, dict) or set(commitments) != {"train", "validation", "final"}:
        raise ValueError("manifest lacks family commitment sets")
    expected_commitments = {
        split: sorted(_sha256(family.encode("utf-8")) for family in split_families[split])
        for split in ("train", "validation")
    }
    if any(commitments[split] != expected_commitments[split] for split in expected_commitments):
        raise ValueError("open family IDs disagree with their registered commitments")
    declared_family_counts = manifest.get("split_family_counts")
    if not isinstance(declared_family_counts, dict):
        raise ValueError("manifest lacks declared source-family counts")
    for split in ("train", "validation", "final"):
        if (len(commitments[split]) != declared_family_counts.get(split)
                or len(set(commitments[split])) != len(commitments[split])):
            raise ValueError("source-family commitment count or uniqueness check failed")
    family_commitments = [set(commitments[split]) for split in ("train", "validation", "final")]
    if any(family_commitments[left] & family_commitments[right]
           for left, right in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("source-family commitments overlap across splits")

    checked: dict[str, dict[str, Any]] = {}
    task_ids: set[str] = set()
    task_counts: Counter[str] = Counter()
    for split in ("train", "validation"):
        spec = splits[split]
        payload_path = _safe_path(base, spec["payload_path"])
        payload = payload_path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != spec.get("sha256"):
            raise ValueError(f"{split} payload digest mismatch")
        families: set[str] = set()
        rows = 0
        type_counts: Counter[str] = Counter()
        trajectory_ids: set[str] = set()
        for line_number, line in enumerate(payload.splitlines(), 1):
            row = json.loads(line)
            if row.get("split") != split or row.get("source_family") not in split_families[split]:
                raise ValueError(f"{split} row has a mislabeled split or undeclared family at line {line_number}")
            if row.get("task_id") in task_ids:
                raise ValueError("duplicate task ID across open benchmark splits")
            task_ids.add(row["task_id"])
            trajectory_id = row.get("trajectory_id")
            if not isinstance(trajectory_id, str) or trajectory_id in trajectory_ids:
                raise ValueError("open split contains a missing or duplicate trajectory ID")
            trajectory_ids.add(trajectory_id)
            families.add(row["source_family"])
            _verify_task(row)
            task_counts[row["task_type"]] += 1
            type_counts[row["task_type"]] += 1
            rows += 1
        if (rows != spec.get("task_count") or rows != spec.get("trajectory_count")
                or len(payload) != spec.get("bytes")):
            raise ValueError(f"{split} row count differs from its manifest")
        if families != set(split_families[split]) or len(families) != spec.get("source_family_count"):
            raise ValueError(f"{split} payload does not cover its registered family partition")
        if dict(sorted(type_counts.items())) != spec.get("task_type_counts"):
            raise ValueError(f"{split} task-type counts differ from its manifest")
        checked[split] = {
            "rows": rows,
            "source_families": len(families),
            "sha256": digest,
            "independent_semantic_checks": rows,
            "content_parsed": True,
        }

    if set(task_counts) != set(manifest.get("task_types", [])):
        raise ValueError("open splits do not cover every registered task type")

    final_spec = splits["final"]
    final_path = _safe_path(base, final_spec["payload_path"])
    seed_path = _safe_path(base, manifest["final_generation_seed_path"])
    for path in (final_path, seed_path):
        if os.stat(path).st_mode & 0o777 != 0o600:
            raise PermissionError("sealed final payload and generation seed must be owner-only")
    if not final_spec.get("sealed") or final_spec.get("payload_returned") is not False:
        raise ValueError("final split is not sealed")
    if (os.stat(final_path).st_size != final_spec.get("bytes")
            or os.stat(seed_path).st_size != 32
            or re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("final_generation_seed_sha256", ""))) is None
            or final_spec.get("family_commitments") != commitments["final"]):
        raise ValueError("sealed final metadata does not match its declared identity")
    if manifest.get("final_payload_parsed_after_write") is not False:
        raise ValueError("builder does not attest that final content remained unparsed")
    checked["final"] = {
        "rows_declared": final_spec["task_count"],
        "family_count_declared": final_spec["source_family_count"],
        "payload_stat_only": True,
        "payload_opened": False,
        "payload_hashed": False,
        "seed_opened": False,
    }
    if sum(spec["task_count"] for spec in splits.values()) != manifest["task_count"]:
        raise ValueError("split task totals disagree with the registered benchmark total")
    return {
        "status": "pass",
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).with_name("generator.py").read_bytes()).hexdigest(),
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checked_splits": checked,
        "open_task_type_counts": dict(sorted(task_counts.items())),
        "task_type_coverage_complete": set(task_counts) == set(manifest["task_types"]),
        "final_payload_opened": False,
        "final_payload_hashed": False,
        "final_seed_opened": False,
        "blind_semantic_review": "not_performed; generated tasks remain development-only",
    }
