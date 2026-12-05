"""Rebuild a typed bitemporal graph projection from the append-only event ledger."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from .events import RAG7Event


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


_SUBJECT_KINDS = {
    "source_revision_observed": "source_revision",
    "quality_measurement_observed": "quality_measurement",
    "grant_issued": "authorization_grant",
    "grant_expired": "authorization_grant",
    "grant_revoked": "authorization_grant",
    "retrieval_published": "evidence_bundle",
    "plan_compiled": "training_plan",
    "batch_reserved": "batch",
    "batch_read": "batch",
    "optimizer_update_started": "optimizer_update",
    "optimizer_update_committed": "optimizer_update",
    "checkpoint_saved": "checkpoint",
    "evaluation_completed": "evaluation",
    "derived_artifact_invalidated": "derived_artifact",
    "recovery_action_recorded": "recovery_action",
    "prompt_injection_detected": "untrusted_content_event",
    "evidence_conflict_detected": "evidence_conflict",
    "randomized_batch_selected": "randomized_training_selection",
}


def project_rag7_events(connection: sqlite3.Connection) -> dict[str, Any]:
    """Build event and dependency nodes without reading any source text or granting access."""
    cursor = connection.execute(
        "SELECT event_id,event_type,subject_id,trace_id,actor,recorded_at_utc,"
        "valid_from_utc,valid_until_utc,payload_json,payload_sha256 "
        "FROM rag7_events ORDER BY recorded_at_utc,event_id"
    )
    column_names = [item[0] for item in cursor.description]
    rows = [dict(zip(column_names, row, strict=True)) for row in cursor.fetchall()]
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def add_node(node_id: str, kind: str, **fields: Any) -> None:
        candidate = {"id": node_id, "kind": kind, **fields}
        current = nodes.get(node_id)
        if current is not None and current["kind"] != kind:
            if current["kind"] == "governance_object":
                return
            if kind == "governance_object":
                return
            raise ValueError(f"RAG7 projection node kind conflict for {node_id}")
        if current is None:
            nodes[node_id] = candidate
        elif current != candidate:
            # Event-derived snapshots can have different payloads over time. Keep
            # stable node identity and collect state on event nodes instead.
            if current["kind"] != "event":
                return
            raise ValueError(f"RAG7 event identity collision for {node_id}")

    def add_edge(source: str, predicate: str, target: str,
                 event_id: str, event_sha256: str) -> None:
        if source == target:
            raise ValueError("RAG7 projection refuses self-referential edges")
        key = (source, predicate, target, event_id)
        edges[key] = {
            "source": source,
            "predicate": predicate,
            "target": target,
            "event_id": event_id,
            "event_sha256": event_sha256,
        }

    event_subject: dict[str, str] = {}
    batch_to_update: dict[tuple[str, str], str] = {}
    parsed: list[dict[str, Any]] = []

    for row in rows:
        payload = json.loads(row["payload_json"])
        payload_hash = hashlib.sha256(_canonical(payload)).hexdigest()
        if payload_hash != row["payload_sha256"]:
            raise ValueError("RAG7 graph projection found a payload hash mismatch")
        rebuilt_event = RAG7Event(
            event_type=row["event_type"], subject_id=row["subject_id"], trace_id=row["trace_id"],
            actor=row["actor"], recorded_at_utc=row["recorded_at_utc"], payload=payload,
            valid_from_utc=row["valid_from_utc"], valid_until_utc=row["valid_until_utc"],
        )
        if rebuilt_event.event_id != row["event_id"]:
            raise ValueError("RAG7 graph projection found an event identity mismatch")
        event = {
            "event_id": row["event_id"],
            "event_type": row["event_type"],
            "subject_id": row["subject_id"],
            "trace_id": row["trace_id"],
            "actor": row["actor"],
            "recorded_at_utc": row["recorded_at_utc"],
            "valid_from_utc": row["valid_from_utc"],
            "valid_until_utc": row["valid_until_utc"],
            "payload": payload,
            "payload_sha256": row["payload_sha256"],
        }
        parsed.append(event)
        event_id = row["event_id"]
        event_node = "urn:newera:rag7:event-node:" + event_id.rsplit(":", 1)[-1]
        subject_id = row["subject_id"]
        subject_kind = _SUBJECT_KINDS[row["event_type"]]
        if row["event_type"] == "recovery_action_recorded" and subject_id == payload.get("batch_id"):
            # Historical receipts used the batch ID as the recovery-action subject.
            # Preserve those events while assigning the subject its existing batch identity.
            subject_kind = "batch"
        add_node(
            event_node, "event", event_id=event_id, event_type=row["event_type"],
            trace_id=row["trace_id"], actor=row["actor"],
            recorded_at_utc=row["recorded_at_utc"],
            valid_from_utc=row["valid_from_utc"], valid_until_utc=row["valid_until_utc"],
            payload_sha256=row["payload_sha256"],
            **{
                key: payload[key]
                for key in ("plan_id", "batch_id", "receipt_sequence", "state", "actual_device",
                            "effective_targets", "step", "checkpoint_sha256",
                            "parent_checkpoint_sha256", "object_kind", "change_kind")
                if key in payload and (
                    isinstance(payload[key], (str, int, float, bool)) or payload[key] is None
                )
            },
        )
        add_node(subject_id, subject_kind)
        event_subject[event_id] = event_node
        add_edge(event_node, "asserts_subject", subject_id, event_id, row["payload_sha256"])

    for event in parsed:
        if event["event_type"] in {"optimizer_update_started", "optimizer_update_committed"}:
            payload = event["payload"]
            if isinstance(payload.get("plan_id"), str) and isinstance(payload.get("batch_id"), str):
                batch_to_update[(payload["plan_id"], payload["batch_id"])] = event["subject_id"]

    for event in parsed:
        event_id = event["event_id"]
        event_node = event_subject[event_id]
        subject_id = event["subject_id"]
        event_type = event["event_type"]
        payload = event["payload"]
        digest = event["payload_sha256"]

        if event_type == "recovery_action_recorded":
            receipt_id = payload.get("receipt_id")
            batch_id = payload.get("batch_id")
            if isinstance(receipt_id, str) and isinstance(batch_id, str):
                action_id = "urn:newera:rag7:recovery-action:" + hashlib.sha256(
                    _canonical({"receipt_id": receipt_id})
                ).hexdigest()
                add_node(action_id, "recovery_action")
                add_node(batch_id, "batch")
                add_edge(batch_id, "declares_recovery_action", action_id, event_id, digest)

        dependency_key = payload.get("dependency_key")
        if isinstance(dependency_key, str):
            prefix, _, subject = dependency_key.partition(":")
            if prefix == "record_use":
                purpose, separator, record_id = subject.partition(":")
                if separator and purpose and record_id:
                    add_node(record_id, "source_record")
                    relation = ("invalidates" if event_type == "derived_artifact_invalidated"
                                else "has_historical_use_state")
                    add_edge(record_id, relation, subject_id, event_id, digest)
            elif prefix in {"record_content", "record_quality"} and subject:
                add_node(subject, "source_record")
                if event_type == "derived_artifact_invalidated":
                    relation = "invalidates"
                else:
                    relation = "has_source_revision" if prefix == "record_content" else "has_quality_state"
                add_edge(subject, relation, subject_id, event_id, digest)

        affected_objects = payload.get("affected_object_ids", [])
        if isinstance(affected_objects, list):
            for object_id in affected_objects:
                if isinstance(object_id, str):
                    add_node(object_id, "governance_object")
                    add_edge(subject_id, "invalidates", object_id, event_id, digest)

        referenced_ids = payload.get("referenced_ids", [])
        if isinstance(referenced_ids, list):
            for reference in referenced_ids:
                if isinstance(reference, str):
                    add_node(reference, "source_record")
                    add_edge(reference, "included_in", subject_id, event_id, digest)

        record_ids = payload.get("record_ids", [])
        if not isinstance(record_ids, list):
            record_ids = []
        for record_id in record_ids:
            if isinstance(record_id, str):
                add_node(record_id, "source_record")

        source_revision_bindings = payload.get("source_revision_bindings", [])
        revisions_by_record: dict[str, str] = {}
        if isinstance(source_revision_bindings, list):
            for binding in source_revision_bindings:
                record_id = binding["record_id"]
                revision_id = binding["source_revision_id"]
                revisions_by_record[record_id] = revision_id
                add_node(
                    revision_id,
                    "source_revision",
                    record_id=record_id,
                    dataset_id=binding["dataset_id"],
                    split=binding["split"],
                    upstream_revision=binding["upstream_revision"],
                    content_sha256=binding["content_sha256"],
                )
                add_edge(record_id, "has_source_revision", revision_id, event_id, digest)

        plan_id = payload.get("plan_id")
        batch_id = payload.get("batch_id")
        if event_type in {"batch_reserved", "batch_read"}:
            if isinstance(plan_id, str):
                add_node(plan_id, "training_plan")
                add_edge(plan_id, "contains_batch", subject_id, event_id, digest)
            if event_type == "batch_read":
                for record_id in record_ids:
                    add_edge(record_id, "consumed_by", subject_id, event_id, digest)
                    revision_id = revisions_by_record.get(record_id)
                    if revision_id is not None:
                        add_edge(revision_id, "consumed_by", subject_id, event_id, digest)
        elif event_type in {"optimizer_update_started", "optimizer_update_committed"}:
            if isinstance(batch_id, str):
                add_node(batch_id, "batch")
                add_edge(batch_id, "feeds_optimizer_update", subject_id, event_id, digest)
            for record_id in record_ids:
                add_edge(record_id, "influences_optimizer_update", subject_id, event_id, digest)
                revision_id = revisions_by_record.get(record_id)
                if revision_id is not None:
                    add_edge(revision_id, "influences_optimizer_update", subject_id, event_id, digest)
        elif event_type == "checkpoint_saved":
            if isinstance(batch_id, str):
                update_id = batch_to_update.get((str(plan_id), batch_id))
                if update_id is not None:
                    add_edge(update_id, "committed_as_checkpoint", subject_id, event_id, digest)
                else:
                    add_node(batch_id, "batch")
                    add_edge(batch_id, "checkpointed_as", subject_id, event_id, digest)
            checkpoint_sha256 = payload.get("checkpoint_sha256")
            parent_sha256 = payload.get("parent_checkpoint_sha256")
            if checkpoint_sha256 is not None:
                if (not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64
                        or any(char not in "0123456789abcdef" for char in checkpoint_sha256)
                        or subject_id != "urn:newera:rag7:checkpoint:" + checkpoint_sha256):
                    raise ValueError("checkpoint event subject/digest binding is invalid")
            for record_id in record_ids:
                revision_id = revisions_by_record.get(record_id)
                if revision_id is not None:
                    add_edge(revision_id, "influences_checkpoint", subject_id, event_id, digest)
            if parent_sha256 is not None:
                if (not isinstance(parent_sha256, str) or len(parent_sha256) != 64
                        or any(char not in "0123456789abcdef" for char in parent_sha256)
                        or parent_sha256 == checkpoint_sha256):
                    raise ValueError("checkpoint parent digest is invalid or self-referential")
                parent_id = "urn:newera:rag7:checkpoint:" + parent_sha256
                add_node(parent_id, "checkpoint")
                add_edge(parent_id, "precedes_checkpoint", subject_id, event_id, digest)
        elif event_type == "evaluation_completed":
            evaluation_id = payload.get("evaluation_id")
            checkpoint_sha256 = payload.get("checkpoint_sha256")
            if (not isinstance(evaluation_id, str) or not evaluation_id
                    or subject_id != "urn:newera:rag7:evaluation:" + evaluation_id
                    or not isinstance(checkpoint_sha256, str)
                    or len(checkpoint_sha256) != 64
                    or any(char not in "0123456789abcdef" for char in checkpoint_sha256)):
                raise ValueError("evaluation event identity or checkpoint digest is invalid")
            checkpoint_id = "urn:newera:rag7:checkpoint:" + checkpoint_sha256
            add_node(checkpoint_id, "checkpoint")
            add_edge(checkpoint_id, "evaluated_as", subject_id, event_id, digest)
        elif event_type == "randomized_batch_selected":
            assignment_id = payload["assignment_id"]
            assignment_node = "urn:newera:rag7:randomized-assignment:" + assignment_id
            plan_id = payload["plan_id"]
            batch_id = payload["batch_id"]
            add_node(assignment_node, "randomized_assignment")
            add_node(plan_id, "training_plan")
            add_node(batch_id, "batch")
            add_edge(assignment_node, "selects_for_training", subject_id, event_id, digest)
            add_edge(subject_id, "binds_training_plan", plan_id, event_id, digest)
            add_edge(plan_id, "contains_batch", batch_id, event_id, digest)
            for binding in payload["selected_record_bindings"]:
                record_id = binding["record_id"]
                add_node(record_id, "source_record")
                add_edge(record_id, "selected_by_randomized_policy", subject_id, event_id, digest)

        if event_type == "plan_compiled":
            for reference in payload.get("referenced_ids", []):
                if isinstance(reference, str):
                    add_node(reference, "source_record")
                    add_edge(reference, "included_in", subject_id, event_id, digest)
        if event_type == "retrieval_published":
            for reference in payload.get("referenced_ids", []):
                if isinstance(reference, str):
                    add_node(reference, "source_record")
                    add_edge(reference, "supports", subject_id, event_id, digest)

    checkpoint_events: dict[str, list[dict[str, Any]]] = {}
    for event in parsed:
        if event["event_type"] == "checkpoint_saved":
            checkpoint_sha256 = event["payload"].get("checkpoint_sha256")
            if isinstance(checkpoint_sha256, str):
                checkpoint_events.setdefault(checkpoint_sha256, []).append(event)
    for event in parsed:
        if event["event_type"] != "checkpoint_saved":
            continue
        payload = event["payload"]
        parent_sha256 = payload.get("parent_checkpoint_sha256")
        if not isinstance(parent_sha256, str):
            continue
        parents = checkpoint_events.get(parent_sha256, [])
        if not parents:
            raise ValueError("checkpoint parent has no matching checkpoint_saved event")
        child_step = payload.get("step")
        valid_parents = []
        for parent in parents:
            parent_step = parent["payload"].get("step")
            steps_are_ordered = (
                isinstance(child_step, int) and not isinstance(child_step, bool)
                and isinstance(parent_step, int) and not isinstance(parent_step, bool)
                and parent_step == child_step - 1
            )
            recorded_in_order = parent["recorded_at_utc"] < event["recorded_at_utc"]
            same_time_but_step_ordered = (
                parent["recorded_at_utc"] == event["recorded_at_utc"] and steps_are_ordered
            )
            if steps_are_ordered and (recorded_in_order or same_time_but_step_ordered):
                valid_parents.append(parent)
        if not valid_parents:
            raise ValueError("checkpoint parent must be recorded before its child at the preceding step")

    for event in parsed:
        if event["event_type"] != "evaluation_completed":
            continue
        payload = event["payload"]
        checkpoint_sha256 = payload["checkpoint_sha256"]
        checkpoint_step = payload["checkpoint_step"]
        candidates = checkpoint_events.get(checkpoint_sha256, [])
        if not any(
                candidate["recorded_at_utc"] <= event["recorded_at_utc"]
                and isinstance(candidate["payload"].get("step"), int)
                and not isinstance(candidate["payload"].get("step"), bool)
                and candidate["payload"].get("step") == checkpoint_step
                for candidate in candidates):
            raise ValueError("evaluation event must follow its exact checkpoint step")

    dangling = [edge for edge in edges.values()
                if edge["source"] not in nodes or edge["target"] not in nodes]
    if dangling:
        raise ValueError("RAG7 projection contains edges with undeclared nodes")
    node_list = sorted(nodes.values(), key=lambda item: item["id"])
    edge_list = sorted(edges.values(), key=lambda item: (
        item["source"], item["predicate"], item["target"], item["event_id"],
    ))
    identity = {"nodes": node_list, "edges": edge_list}
    return {
        "schema_version": "newera-rag7-event-graph-v2",
        "node_count": len(node_list),
        "edge_count": len(edge_list),
        "event_count": len(parsed),
        "graph_sha256": hashlib.sha256(_canonical(identity)).hexdigest(),
        "nodes": node_list,
        "edges": edge_list,
        "authority": "append-only SQLite events; projection is read-only and cannot authorize use",
    }
