"""Independent SQL/graph audit of the RAG5-to-RAG7 receipt backfill."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _update_id(plan_id: str, batch_id: str) -> str:
    payload = _canonical({"plan_id": plan_id, "batch_id": batch_id})
    return "urn:newera:rag7:optimizer-update:" + hashlib.sha256(payload).hexdigest()


def _contains_raw_text_key(value: Any) -> bool:
    forbidden = {"text", "raw_text", "source_text", "source_content", "content", "body", "query"}
    if isinstance(value, dict):
        return any(str(key).lower() in forbidden or _contains_raw_text_key(child)
                   for key, child in value.items())
    if isinstance(value, list):
        return any(_contains_raw_text_key(child) for child in value)
    return False


def verify_backfill_independently(source_db: Path, target_db: Path,
                                  graph_path: Path | None = None) -> dict[str, Any]:
    """Recompute RAG5 receipt identities and lineage reachability with independent SQL."""
    source_path = source_db.resolve(strict=True)
    target_path = target_db.resolve(strict=True)
    graph_file = (graph_path or target_path.with_suffix(".graph.json")).resolve(strict=True)
    source = sqlite3.connect(f"file:{source_path.as_posix()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    target = sqlite3.connect(f"file:{target_path.as_posix()}?mode=ro", uri=True)
    target.row_factory = sqlite3.Row
    try:
        integrity = target.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError("RAG7 event database failed SQLite integrity_check")

        changes = list(source.execute(
            "SELECT event_id,dependency_key,prior_version,new_version,change_kind,"
            "created_at_utc,generation FROM rag5_changes ORDER BY generation,event_id"
        ))
        change_events = list(target.execute(
            "SELECT trace_id,payload_json,event_type FROM rag7_events "
            "WHERE actor='rag5-readonly-backfill'"
        ))
        by_change = {
            json.loads(row["payload_json"]).get("source_rag5_event_id"): row
            for row in change_events
            if json.loads(row["payload_json"]).get("source_rag5_event_id") is not None
        }
        if len(by_change) != len(changes):
            raise ValueError("RAG5 change event count does not match RAG7 backfill")
        for row in changes:
            mapped = by_change.get(row["event_id"])
            if mapped is None or mapped["trace_id"] != row["event_id"]:
                raise ValueError("RAG5 dependency change is missing from RAG7 event history")

        receipts = list(source.execute(
            "SELECT receipt_id,plan_id,batch_id,sequence,state,payload_json,payload_sha256 "
            "FROM rag5_receipts ORDER BY plan_id,batch_id,sequence"
        ))
        receipt_events = list(target.execute(
            "SELECT event_type,payload_json,payload_sha256 FROM rag7_events "
            "WHERE actor='rag5-readonly-backfill' AND json_extract(payload_json,'$.backfilled')=1"
        ))
        backfilled: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for row in receipt_events:
            payload = json.loads(row["payload_json"])
            identity = (payload["plan_id"], payload["batch_id"],
                        payload["receipt_sequence"], payload["state"])
            if identity in backfilled:
                raise ValueError("duplicate RAG7 backfilled receipt identity")
            if hashlib.sha256(_canonical(payload)).hexdigest() != row["payload_sha256"]:
                raise ValueError("RAG7 receipt event payload digest mismatch")
            backfilled[identity] = payload
        if len(backfilled) != len(receipts):
            raise ValueError("RAG5 and RAG7 receipt counts differ")

        gpu_updates: list[tuple[str, str, tuple[str, ...], str | None]] = []
        for row in receipts:
            key = (row["plan_id"], row["batch_id"], row["sequence"], row["state"])
            event = backfilled.get(key)
            if event is None:
                raise ValueError("RAG5 receipt is missing from RAG7 backfill")
            raw_digest = hashlib.sha256(row["payload_json"].encode("utf-8")).hexdigest()
            if event["source_rag5_receipt_sha256"] != raw_digest:
                raise ValueError("RAG7 receipt does not bind the source RAG5 payload")
            if row["state"] == "update_committed" and event["actual_device"] == "cuda:0":
                if not all(event.get(key) for key in ("model_sha256", "optimizer_sha256",
                                                       "rng_sha256", "checkpoint_sha256")):
                    raise ValueError("ROCm optimizer receipt lacks checkpoint-state hashes")
                gpu_updates.append((row["plan_id"], row["batch_id"],
                                    tuple(event["record_ids"]), event.get("checkpoint_sha256")))

        graph = json.loads(graph_file.read_text(encoding="utf-8"))
        if _contains_raw_text_key(graph):
            raise ValueError("RAG7 graph contains a forbidden raw-text field")
        identity = {"nodes": graph["nodes"], "edges": graph["edges"]}
        graph_digest = hashlib.sha256(_canonical(identity)).hexdigest()
        if graph_digest != graph.get("graph_sha256"):
            raise ValueError("serialized RAG7 graph digest mismatch")
        if graph["node_count"] != len(graph["nodes"]) or graph["edge_count"] != len(graph["edges"]):
            raise ValueError("serialized RAG7 graph counts mismatch")

        sql = sqlite3.connect(":memory:")
        sql.executescript(
            "CREATE TABLE edges(source TEXT NOT NULL,target TEXT NOT NULL);"
            "CREATE INDEX edges_source ON edges(source);"
        )
        sql.executemany("INSERT INTO edges VALUES(?,?)", [
            (edge["source"], edge["target"]) for edge in graph["edges"]
        ])
        sql.commit()
        verified_path_count = 0
        for plan_id, batch_id, record_ids, checkpoint_digest in gpu_updates:
            checkpoint_id = "urn:newera:rag7:checkpoint:" + str(checkpoint_digest)
            update_id = _update_id(plan_id, batch_id)
            checkpoint_found = False
            for record_id in record_ids:
                reaches_update = sql.execute(
                    "WITH RECURSIVE reachable(node) AS ("
                    "SELECT ? UNION SELECT e.target FROM edges e "
                    "JOIN reachable r ON e.source=r.node) "
                    "SELECT 1 FROM reachable WHERE node=? LIMIT 1",
                    (record_id, update_id),
                ).fetchone()
                reaches_checkpoint = sql.execute(
                    "WITH RECURSIVE reachable(node) AS ("
                    "SELECT ? UNION SELECT e.target FROM edges e "
                    "JOIN reachable r ON e.source=r.node) "
                    "SELECT 1 FROM reachable WHERE node=? LIMIT 1",
                    (update_id, checkpoint_id),
                ).fetchone()
                if reaches_update is None or reaches_checkpoint is None:
                    raise ValueError("independent SQL reachability cannot find full source-to-checkpoint path")
                verified_path_count += 1
                checkpoint_found = True
            if not checkpoint_found:
                raise ValueError("ROCm update receipt has no governed source records")
            if not plan_id or not batch_id or not _update_id(plan_id, batch_id):
                raise ValueError("invalid optimizer update identity")
        sql.close()

        return {
            "status": "pass",
            "source_change_count": len(changes),
            "source_receipt_count": len(receipts),
            "source_cuda0_update_count": len(gpu_updates),
            "independently_verified_source_to_checkpoint_path_count": verified_path_count,
            "graph_node_count": graph["node_count"],
            "graph_edge_count": graph["edge_count"],
            "graph_sha256": graph_digest,
            "sqlite_integrity": integrity,
            "source_opened_read_only": True,
            "raw_text_field_scan": "pass",
            "sealed_final_read": False,
        }
    finally:
        source.close()
        target.close()
