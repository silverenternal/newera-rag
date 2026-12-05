"""Read-only migration of historical RAG5 ledger facts into an isolated RAG7 event DB."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from ...rag5.contracts import canonical_json, sha256
from ..core.events import RAG7Event, RAG7EventLedger
from ..core.projection import project_rag7_events


_CHANGE_TYPES = {
    "quality_measurements_appended": "quality_measurement_observed",
    "route_use_granted": "grant_issued",
    "local_route_use_granted": "grant_issued",
    "route_use_grant_revoked": "grant_revoked",
    "record_ingested": "source_revision_observed",
    "revoked": "source_revision_observed",
    "revoked_content_purged": "source_revision_observed",
    "embeddings_updated": "derived_artifact_invalidated",
}
_RECEIPT_TYPES = {
    "reserved": "batch_reserved",
    "read": "batch_read",
    "update_started": "optimizer_update_started",
    "update_committed": "optimizer_update_committed",
    "checkpoint_saved": "checkpoint_saved",
    "released": "recovery_action_recorded",
    "uncertain": "recovery_action_recorded",
    "recovered": "recovery_action_recorded",
}


def _safe_ids(value: Any) -> list[str]:
    return sorted({item for item in value if isinstance(item, str)}) if isinstance(value, list) else []


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def backfill_rag5_events(source_db: Path, target_db: Path) -> dict[str, Any]:
    """Copy hashes, identifiers and receipts; leave the authoritative DB read-only."""
    source_path = source_db.resolve(strict=True)
    target_path = target_db.resolve()
    if source_path == target_path:
        raise ValueError("RAG7 backfill target must be separate from the authoritative RAG5 database")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    target = sqlite3.connect(target_path)
    target.row_factory = sqlite3.Row
    ledger = RAG7EventLedger(target)
    target.execute("BEGIN IMMEDIATE")
    counts: Counter[str] = Counter()
    actual_gpu_updates: dict[tuple[str, str], tuple[str, ...]] = {}
    try:
        required_tables = {row[0] for row in source.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        for required in ("rag5_changes", "rag5_objects", "rag5_receipts"):
            if required not in required_tables:
                raise ValueError(f"RAG5 source DB lacks table {required}")

        for row in source.execute(
            "SELECT event_id,dependency_key,prior_version,new_version,change_kind,"
            "created_at_utc,generation FROM rag5_changes ORDER BY generation,event_id"
        ):
            event = RAG7Event(
                event_type=_CHANGE_TYPES.get(row["change_kind"], "derived_artifact_invalidated"),
                subject_id=row["dependency_key"],
                trace_id=row["event_id"],
                actor="rag5-readonly-backfill",
                recorded_at_utc=row["created_at_utc"],
                payload={
                    "source_rag5_event_id": row["event_id"],
                    "dependency_key": row["dependency_key"],
                    "prior_version_sha256": row["prior_version"],
                    "new_version_sha256": row["new_version"],
                    "change_kind": row["change_kind"],
                    "store_generation": row["generation"],
                    "backfill_scope": "historical dependency change; impact closure not reconstructed",
                },
            )
            ledger.append(event)
            counts[event.event_type] += 1

        for row in source.execute(
            "SELECT object_id,object_kind,payload_json,payload_sha256,created_at_utc "
            "FROM rag5_objects ORDER BY created_at_utc,object_id"
        ):
            payload = json.loads(row["payload_json"])
            encoded_payload = canonical_json(payload)
            if hashlib.sha256(encoded_payload).hexdigest() != row["payload_sha256"]:
                raise ValueError("RAG5 object payload hash mismatch during read-only backfill")
            event_type = {
                "evidence_bundle": "retrieval_published",
                "training_plan": "plan_compiled",
                "checkpoint": "checkpoint_saved",
            }.get(row["object_kind"])
            if event_type is None:
                continue
            referenced = set(_safe_ids(payload.get("record_ids")))
            referenced.update(_safe_ids(payload.get("selected_record_ids")))
            evidence = payload.get("evidence", [])
            if isinstance(evidence, list):
                referenced.update(
                    item["record_id"] for item in evidence
                    if isinstance(item, dict) and isinstance(item.get("record_id"), str)
                )
            event_payload: dict[str, Any] = {
                "object_id": row["object_id"],
                "object_kind": row["object_kind"],
                "object_sha256": row["payload_sha256"],
                "dependency_keys": sorted(item[0] for item in source.execute(
                    "SELECT dependency_key FROM rag5_object_dependencies WHERE object_id=?",
                    (row["object_id"],),
                )),
                "referenced_ids": sorted(referenced),
                "backfill_scope": "historical RAG5 object metadata; raw source content omitted",
            }
            for key in ("plan_id", "batch_id", "checkpoint_sha256", "parent_checkpoint_sha256",
                        "step", "actual_device"):
                if key in payload:
                    event_payload[key] = payload[key]
            event_subject = row["object_id"]
            if row["object_kind"] == "checkpoint" and payload.get("checkpoint_sha256"):
                event_subject = "urn:newera:rag7:checkpoint:" + payload["checkpoint_sha256"]
            event = RAG7Event(
                event_type=event_type,
                subject_id=event_subject,
                trace_id=str(payload.get("plan_id") or row["object_id"]),
                actor="rag5-readonly-backfill",
                recorded_at_utc=row["created_at_utc"],
                payload=event_payload,
            )
            ledger.append(event)
            counts[event_type] += 1

        for row in source.execute(
            "SELECT receipt_id,plan_id,batch_id,sequence,state,payload_json,payload_sha256,created_at_utc "
            "FROM rag5_receipts ORDER BY plan_id,batch_id,sequence"
        ):
            payload = json.loads(row["payload_json"])
            if hashlib.sha256(canonical_json(payload)).hexdigest() != row["payload_sha256"]:
                raise ValueError("RAG5 receipt payload hash mismatch during read-only backfill")
            state = row["state"]
            event_type = _RECEIPT_TYPES.get(state)
            if event_type is None:
                raise ValueError("RAG5 receipt has an unrecognized lifecycle state")
            if state in {"update_started", "update_committed"}:
                subject_id = "urn:newera:rag7:optimizer-update:" + sha256(
                    {"plan_id": row["plan_id"], "batch_id": row["batch_id"]}
                )
            elif state == "checkpoint_saved" and payload.get("checkpoint_sha256"):
                subject_id = "urn:newera:rag7:checkpoint:" + payload["checkpoint_sha256"]
            elif state in {"released", "uncertain", "recovered"}:
                subject_id = "urn:newera:rag7:recovery-action:" + sha256({"receipt_id": row["receipt_id"]})
            else:
                subject_id = row["batch_id"]
            event_payload = {
                "receipt_id": row["receipt_id"],
                "receipt_sequence": row["sequence"],
                "state": state,
                "plan_id": row["plan_id"],
                "batch_id": row["batch_id"],
                "record_ids": _safe_ids(payload.get("record_ids")),
                "effective_targets": payload.get("effective_targets", 0),
                "actual_device": payload.get("actual_device"),
                "model_sha256": payload.get("model_sha256"),
                "optimizer_sha256": payload.get("optimizer_sha256"),
                "rng_sha256": payload.get("rng_sha256"),
                "checkpoint_sha256": payload.get("checkpoint_sha256"),
                "step": payload.get("step"),
                "source_rag5_receipt_sha256": row["payload_sha256"],
                "backfilled": True,
            }
            if payload.get("parent_checkpoint_sha256") is not None:
                event_payload["parent_checkpoint_sha256"] = payload["parent_checkpoint_sha256"]
            event = RAG7Event(
                event_type=event_type,
                subject_id=subject_id,
                trace_id=row["plan_id"],
                actor="rag5-readonly-backfill",
                recorded_at_utc=row["created_at_utc"],
                payload=event_payload,
            )
            ledger.append(event)
            counts[event_type] += 1
            if state == "update_committed" and payload.get("actual_device") == "cuda:0":
                actual_gpu_updates[(row["plan_id"], row["batch_id"])] = tuple(
                    _safe_ids(payload.get("record_ids"))
                )

        target.commit()
        graph = project_rag7_events(target)
        graph_path = target_path.with_suffix(".graph.json")
        graph_path.write_bytes(canonical_json(graph) + b"\n")
        checkpoint_edges = [
            edge for edge in graph["edges"] if edge["predicate"] == "committed_as_checkpoint"
        ]
        if actual_gpu_updates and not checkpoint_edges:
            raise ValueError("GPU update receipts did not project to checkpoint ancestry")
        edge_facts = {
            (edge["source"], edge["predicate"], edge["target"])
            for edge in graph["edges"]
        }
        checkpoint_subjects: dict[tuple[str, str], set[str]] = {}
        for row in target.execute(
            "SELECT subject_id,payload_json FROM rag7_events WHERE event_type='checkpoint_saved'"
        ):
            payload = json.loads(row["payload_json"])
            if isinstance(payload.get("plan_id"), str) and isinstance(payload.get("batch_id"), str):
                checkpoint_subjects.setdefault(
                    (payload["plan_id"], payload["batch_id"]), set(),
                ).add(row["subject_id"])
        verified_paths: list[tuple[str, str, str]] = []
        for (plan_id, batch_id), record_ids in sorted(actual_gpu_updates.items()):
            update_id = "urn:newera:rag7:optimizer-update:" + sha256(
                {"plan_id": plan_id, "batch_id": batch_id}
            )
            checkpoints = checkpoint_subjects.get((plan_id, batch_id), set())
            if not checkpoints:
                raise ValueError("GPU update has no matching checkpoint receipt")
            for record_id in record_ids:
                if (record_id, "influences_optimizer_update", update_id) not in edge_facts:
                    raise ValueError("GPU update is missing a source-record lineage edge")
                for checkpoint_id in checkpoints:
                    if (update_id, "committed_as_checkpoint", checkpoint_id) not in edge_facts:
                        raise ValueError("GPU update is missing its checkpoint ancestry edge")
                    verified_paths.append((record_id, update_id, checkpoint_id))
        path_digest = hashlib.sha256(_canonical(sorted(verified_paths))).hexdigest()
        return {
            "status": "pass",
            "source_db": source_path.as_posix(),
            "target_db": target_path.as_posix(),
            "graph_path": graph_path.as_posix(),
            "event_count": sum(counts.values()),
            "event_counts": dict(sorted(counts.items())),
            "actual_cuda0_update_count": len(actual_gpu_updates),
            "checkpoint_ancestry_edge_count": len(checkpoint_edges),
            "verified_source_to_checkpoint_path_count": len(verified_paths),
            "verified_path_set_sha256": path_digest,
            "graph_node_count": graph["node_count"],
            "graph_edge_count": graph["edge_count"],
            "graph_sha256": graph["graph_sha256"],
            "source_db_opened_read_only": True,
            "raw_source_text_copied": False,
            "historical_change_impact_reconstructed": False,
        }
    finally:
        source.close()
        target.close()
