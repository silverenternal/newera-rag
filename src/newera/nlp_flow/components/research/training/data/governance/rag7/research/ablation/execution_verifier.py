"""Read-only cross-ledger verification for RAG7 randomized-pilot outcomes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Mapping

from ....rag5.contracts import canonical_json, sha256
from ....rag5.ledger import checkpoint_recovery_status
from ...core.events import RAG7Event
from ...core.evaluation import _stable_file_sha256
from .randomized_training import load_verified_assignment


def _event(row: sqlite3.Row) -> RAG7Event:
    payload = json.loads(row["payload_json"])
    if hashlib.sha256(canonical_json(payload)).hexdigest() != row["payload_sha256"]:
        raise ValueError("RAG7 event payload hash mismatch")
    event = RAG7Event(
        event_type=row["event_type"], subject_id=row["subject_id"], trace_id=row["trace_id"],
        actor=row["actor"], recorded_at_utc=row["recorded_at_utc"],
        valid_from_utc=row["valid_from_utc"], valid_until_utc=row["valid_until_utc"],
        payload=payload,
    )
    if event.event_id != row["event_id"]:
        raise ValueError("RAG7 event identity mismatch")
    return event


def _metric_value(metrics: Any, metric_name: str) -> Any:
    """Resolve one unambiguous metric by dotted path or exact key."""
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError("outcome verification requires a metric name")
    value: Any = metrics
    path_found = True
    for part in metric_name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            path_found = False
            break
        value = value[part]
    if not path_found:
        matches: list[Any] = []

        def visit(item: Any) -> None:
            if isinstance(item, Mapping):
                for key, child in item.items():
                    if key == metric_name:
                        matches.append(child)
                    visit(child)
            elif isinstance(item, list):
                for child in item:
                    visit(child)

        visit(metrics)
        if len(matches) != 1:
            raise ValueError("metrics artifact does not contain one unambiguous named outcome")
        value = matches[0]
    return value


def authoritative_execution_verifier_implementation_sha256() -> str:
    """Return the source digest that a frozen assignment should authorize."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def make_authoritative_execution_verifier(
    *,
    assignment_ledger_path: Path,
    sqlite_path: Path,
    checkpoint_root: Path,
    evaluation_artifacts: Mapping[str, Mapping[str, Path]],
):
    """Build a verifier that reopens RAG5/RAG7 ledgers and bound artifacts read-only.

    ``evaluation_artifacts`` maps evaluation event IDs to ``suite``, ``config``,
    and ``metrics`` files. The preregistered utility, risk, GPU-cost, and HIP
    fields are resolved from the hash-bound JSON metrics file. GPU timing method
    remains a declared measurement protocol, not a hardware attestation.
    """
    if sqlite_path.is_symlink():
        raise PermissionError("authoritative governance database cannot be a symbolic link")
    if assignment_ledger_path.is_symlink():
        raise PermissionError("randomized assignment ledger cannot be a symbolic link")
    assignment_ledger = assignment_ledger_path.resolve(strict=True)
    if not assignment_ledger.is_file():
        raise PermissionError("randomized assignment ledger must be a regular file")
    database = sqlite_path.resolve(strict=True)
    if not database.is_file():
        raise PermissionError("authoritative governance database must be a regular file")
    if checkpoint_root.is_symlink():
        raise PermissionError("checkpoint root cannot be a symbolic link")
    checkpoints = checkpoint_root.resolve(strict=True)
    if not checkpoints.is_dir():
        raise ValueError("checkpoint root must be an existing directory")

    def verify(evidence: Mapping[str, Any]) -> dict[str, Any]:
        assignment_id = evidence.get("assignment_id")
        assignment_event_sha = evidence.get("assignment_event_sha256")
        if not isinstance(assignment_id, str) or not isinstance(assignment_event_sha, str):
            raise ValueError("execution evidence lacks a verified randomized assignment reference")
        assignment = load_verified_assignment(assignment_ledger, assignment_id, assignment_event_sha)
        if (assignment.get("assigned_action") != evidence.get("assigned_action")
                or assignment.get("governance_snapshot_id") != evidence.get("governance_snapshot_id")
                or assignment.get("initial_state_sha256") != evidence.get("initial_state_sha256")
                or assignment.get("eligible_record_set_sha256") != evidence.get("eligible_record_set_sha256")):
            raise PermissionError("execution evidence differs from the verified randomized assignment")
        receipt_id = evidence.get("training_receipt_id")
        checkpoint_sha = evidence.get("checkpoint_sha256")
        evaluation_id = evidence.get("evaluation_event_id")
        if not isinstance(receipt_id, str) or not isinstance(checkpoint_sha, str):
            raise ValueError("RAG5 execution evidence lacks receipt/checkpoint identity")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("RAG7 execution evidence lacks evaluation event identity")

        connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        try:
            receipt_row = connection.execute(
                "SELECT receipt_id,plan_id,batch_id,sequence,state,payload_json,payload_sha256 "
                "FROM rag5_receipts WHERE receipt_id=?",
                (receipt_id,),
            ).fetchone()
            if receipt_row is None:
                raise PermissionError("RAG5 receipt is absent from the authoritative ledger")
            receipt = json.loads(receipt_row["payload_json"])
            receipt_bytes = canonical_json(receipt)
            receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
            receipt_identity = dict(receipt)
            sequence = receipt_identity.pop("sequence", None)
            receipt_identity.pop("receipt_id", None)
            # The ledger producer first hashes the base receipt, then adds its
            # sequence and hashes again while that first receipt_id is still in
            # the object. Reconstruct both stages to verify the persisted ID.
            initial_receipt_id = "urn:newera:rag5:receipt:" + sha256(receipt_identity)
            receipt_identity["sequence"] = sequence
            receipt_identity["receipt_id"] = initial_receipt_id
            expected_receipt_id = "urn:newera:rag5:receipt:" + sha256(receipt_identity)
            if (receipt_sha != receipt_row["payload_sha256"]
                    or receipt.get("receipt_id") != receipt_id
                    or receipt_id != expected_receipt_id
                    or receipt.get("plan_id") != receipt_row["plan_id"]
                    or receipt.get("batch_id") != receipt_row["batch_id"]
                    or receipt.get("sequence") != receipt_row["sequence"]
                    or receipt_row["state"] != "checkpoint_saved"
                    or receipt.get("state") != "checkpoint_saved"
                    or receipt.get("plan_id") != evidence.get("training_run_id")
                    or receipt.get("checkpoint_sha256") != checkpoint_sha
                    or receipt.get("actual_device") != "cuda:0"
                    or receipt.get("step") != evidence.get("checkpoint_step")
                    or receipt.get("effective_targets") != evidence.get("effective_tokens")):
                raise PermissionError("RAG5 receipt hash, state, GPU, token, or checkpoint binding failed")

            latest = connection.execute(
                "SELECT sequence,state FROM rag5_receipts WHERE plan_id=? AND batch_id=? "
                "ORDER BY sequence DESC LIMIT 1",
                (receipt_row["plan_id"], receipt_row["batch_id"]),
            ).fetchone()
            if latest is None or latest["sequence"] != receipt_row["sequence"] or latest["state"] != "checkpoint_saved":
                raise PermissionError("RAG5 batch is no longer in the committed checkpoint state")
            update_count = connection.execute(
                "SELECT COUNT(*) FROM rag5_receipts WHERE plan_id=? AND batch_id=? AND state='update_committed'",
                (receipt_row["plan_id"], receipt_row["batch_id"]),
            ).fetchone()[0]
            if update_count != evidence.get("optimizer_updates") or update_count < 1:
                raise PermissionError("RAG5 optimizer receipt count differs from the recorded outcome")

            selection_id = evidence.get("randomized_selection_event_id")
            if not isinstance(selection_id, str) or not selection_id:
                raise PermissionError("execution evidence does not identify its fenced randomized batch")
            selection_rows = connection.execute(
                "SELECT event_id,event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,"
                "valid_until_utc,payload_json,payload_sha256 FROM rag7_events WHERE event_id=?",
                (selection_id,),
            ).fetchall()
            if len(selection_rows) != 1:
                raise PermissionError("randomized batch selection event is absent or ambiguous")
            selection_event = _event(selection_rows[0])
            selection = selection_event.payload
            plan_row = connection.execute(
                "SELECT payload_json,payload_sha256,status FROM rag5_objects "
                "WHERE object_id=? AND object_kind='training_plan'",
                (receipt_row["plan_id"],),
            ).fetchone()
            if plan_row is None:
                raise PermissionError("RAG5 training plan object is absent")
            plan = json.loads(plan_row["payload_json"])
            plan_sha = hashlib.sha256(canonical_json(plan)).hexdigest()
            batch = next((item for item in plan.get("batches", [])
                          if item.get("batch_id") == receipt_row["batch_id"]), None)
            attempts = connection.execute(
                "SELECT assignment_id,plan_id,batch_id FROM rag5_randomized_selection_attempts "
                "WHERE selection_event_id=?", (selection_id,),
            ).fetchall()
            selected = evidence.get("selected_record_bindings")
            if not isinstance(selected, list):
                raise PermissionError("randomized execution evidence lacks selected source bindings")
            selected_sorted = sorted(selected, key=lambda item: str(item.get("record_id")))
            candidate_bindings = {
                item["record_id"]: item for item in assignment.get("candidate_content_bindings", [])
            }
            selection_is_assigned = all(
                item.get("record_id") in candidate_bindings
                and candidate_bindings[item["record_id"]].get("content_sha256") == item.get("content_sha256")
                and candidate_bindings[item["record_id"]].get("effective_tokens") == item.get("effective_tokens")
                for item in selected_sorted
            )
            expected_action_sha = assignment.get("preregistration", {}).get(
                "action_implementation_sha256", {},
            ).get(assignment.get("assigned_action"))
            fence_checks = {
                "event_type": selection_event.event_type == "randomized_batch_selected",
                "event_trace": selection_event.trace_id == receipt_row["plan_id"],
                "assignment_id": selection.get("assignment_id") == assignment_id,
                "assignment_hash": selection.get("assignment_event_sha256") == assignment_event_sha,
                "action": selection.get("assigned_action") == assignment.get("assigned_action"),
                "action_implementation": selection.get("action_implementation_sha256") == expected_action_sha,
                "initial_state": selection.get("initial_state_sha256") == assignment.get("initial_state_sha256"),
                "eligible_pool": selection.get("eligible_record_set_sha256")
                == assignment.get("eligible_record_set_sha256"),
                "pool_id": selection.get("pool_id") == assignment.get("pool_id"),
                "snapshot": selection.get("governance_snapshot_id")
                == assignment.get("governance_snapshot_id"),
                "plan_id": selection.get("plan_id") == receipt_row["plan_id"],
                "plan_hash": selection.get("plan_sha256") == plan_sha == plan_row["payload_sha256"],
                "batch_id": selection.get("batch_id") == receipt_row["batch_id"],
                "route": selection.get("route") == plan.get("route"),
                "train_split": selection.get("split") == "train",
                "budget": selection.get("token_budget") == assignment.get("token_budget"),
                "selected_bindings": selection.get("selected_record_bindings") == selected_sorted,
                "selected_pool_membership": selection_is_assigned,
                "token_count": selection.get("effective_tokens") == evidence.get("effective_tokens"),
                "plan_status": plan_row["status"] == "current",
                "plan_snapshot": plan.get("snapshot_id") == assignment.get("governance_snapshot_id"),
                "plan_records": plan.get("record_ids") == [row.get("record_id") for row in selected_sorted],
                "plan_budget": plan.get("max_tokens", 0) >= evidence.get("effective_tokens", 0),
                "plan_batch_records": (batch is not None
                                       and batch.get("record_ids") == [row.get("record_id") for row in selected]),
                "one_fence_attempt": (len(attempts) == 1 and attempts[0]["assignment_id"] == assignment_id
                                      and attempts[0]["plan_id"] == receipt_row["plan_id"]
                                      and attempts[0]["batch_id"] == receipt_row["batch_id"]),
            }
            if not all(fence_checks.values()):
                failed = sorted(key for key, passed in fence_checks.items() if not passed)
                raise PermissionError(
                    "RAG5 checkpoint lacks its exact assignment-bound randomized selection fence: "
                    + ", ".join(failed)
                )

            selected = evidence.get("selected_record_bindings")
            if not isinstance(selected, list) or [row.get("record_id") for row in selected] != receipt.get("record_ids"):
                raise PermissionError("RAG5 committed receipt records differ from selected randomized records")
            binding_rows = connection.execute(
                "SELECT checkpoint_path,sidecar_sha256 FROM rag5_checkpoint_bindings "
                "WHERE plan_id=? AND batch_id=? AND checkpoint_sha256=?",
                (receipt_row["plan_id"], receipt_row["batch_id"], checkpoint_sha),
            ).fetchall()
            if len(binding_rows) != 1:
                raise PermissionError("RAG5 checkpoint must have one exact durable binding")
            checkpoint_binding_path = Path(binding_rows[0]["checkpoint_path"])
            if checkpoint_binding_path.is_symlink():
                raise PermissionError("committed checkpoint path cannot be a symbolic link")
            checkpoint_path = checkpoint_binding_path.resolve(strict=True)
            if not checkpoint_path.is_relative_to(checkpoints):
                raise PermissionError("committed checkpoint path is outside the configured artifact root")
            recovery = checkpoint_recovery_status(connection, checkpoint_path, quarantine=False)
            if recovery.get("committed") is not True or recovery.get("checkpoint_sha256") != checkpoint_sha:
                raise PermissionError("RAG5 checkpoint object, sidecar, and durable binding do not agree")

            checkpoint_event_rows = connection.execute(
                "SELECT event_id,event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,"
                "valid_until_utc,payload_json,payload_sha256 FROM rag7_events "
                "WHERE event_type='checkpoint_saved' AND subject_id=?",
                ("urn:newera:rag7:checkpoint:" + checkpoint_sha,),
            ).fetchall()
            checkpoint_events = [_event(row) for row in checkpoint_event_rows]
            linked_checkpoint_events = [
                event for event in checkpoint_events
                if event.payload.get("receipt_id") == receipt_id
                and event.trace_id == receipt_row["plan_id"]
            ]
            if len(linked_checkpoint_events) != 1:
                raise PermissionError("RAG7 must have one checkpoint event linked to the exact RAG5 receipt")
            checkpoint_event = linked_checkpoint_events[0]
            source_bindings = checkpoint_event.payload.get("source_revision_bindings")
            selected_by_id = {row["record_id"]: row for row in selected}
            if (not isinstance(source_bindings, list)
                    or {row.get("record_id"): row.get("content_sha256") for row in source_bindings}
                    != {key: row.get("content_sha256") for key, row in selected_by_id.items()}
                    or any(row.get("split") != "train" for row in source_bindings)):
                raise PermissionError("RAG7 checkpoint event does not bind exact train source revisions")

            evaluation_rows = connection.execute(
                "SELECT event_id,event_type,subject_id,trace_id,actor,recorded_at_utc,valid_from_utc,"
                "valid_until_utc,payload_json,payload_sha256 FROM rag7_events WHERE event_id=?",
                (evaluation_id,),
            ).fetchall()
            if len(evaluation_rows) != 1:
                raise PermissionError("RAG7 evaluation event is absent or ambiguous")
            evaluation = _event(evaluation_rows[0])
            payload = evaluation.payload
            if (evaluation.event_type != "evaluation_completed"
                    or payload.get("checkpoint_sha256") != checkpoint_sha
                    or payload.get("checkpoint_step") != evidence.get("checkpoint_step")
                    or payload.get("split") != evidence.get("evaluation_split")
                    or payload.get("evaluation_suite_sha256") != evidence.get("evaluation_suite_sha256")
                    or payload.get("evaluation_config_sha256") != evidence.get("evaluation_config_sha256")
                    or payload.get("metrics_sha256") != evidence.get("evaluation_metrics_sha256")
                    or evaluation.recorded_at_utc < checkpoint_event.recorded_at_utc):
                raise PermissionError("RAG7 evaluation event does not bind the committed non-final checkpoint")
            artifacts = evaluation_artifacts.get(evaluation_id)
            if not isinstance(artifacts, Mapping) or set(artifacts) != {"suite", "config", "metrics"}:
                raise PermissionError("evaluation verifier needs the exact suite, config, and metrics artifacts")
            artifact_hashes = {
                key: _stable_file_sha256(Path(path)) for key, path in artifacts.items()
            }
            if (artifact_hashes["suite"] != payload["evaluation_suite_sha256"]
                    or artifact_hashes["config"] != payload["evaluation_config_sha256"]
                    or artifact_hashes["metrics"] != payload["metrics_sha256"]):
                raise PermissionError("evaluation artifact bytes do not match the immutable RAG7 event")
            metrics = json.loads(Path(artifacts["metrics"]).read_text(encoding="utf-8"))
            outcome_metric = _metric_value(metrics, str(evidence.get("metric_name")))
            if (isinstance(outcome_metric, bool) or not isinstance(outcome_metric, (int, float))
                    or float(outcome_metric) != float(evidence["metric_value"])):
                raise PermissionError("recorded metric value differs from the hash-bound metrics artifact")
            risk_metric = _metric_value(metrics, str(evidence["risk_metric_name"]))
            cost_metric = _metric_value(metrics, str(evidence["gpu_cost_metric_name"]))
            hip_metric = _metric_value(metrics, str(evidence["hip_version_metric_name"]))
            if (risk_metric is not evidence["risk_observed"]
                    or isinstance(cost_metric, bool) or not isinstance(cost_metric, (int, float))
                    or not math.isfinite(float(cost_metric))
                    or float(cost_metric) != float(evidence["gpu_cost_ms"])
                    or hip_metric != evidence["hip_version"]):
                raise PermissionError("risk, GPU-cost, or HIP value differs from the hash-bound metrics artifact")
        finally:
            connection.close()

        implementation_sha = authoritative_execution_verifier_implementation_sha256()
        binding = {
            "assignment_id": evidence.get("assignment_id"),
            "execution_evidence_sha256": hashlib.sha256(canonical_json(evidence)).hexdigest(),
            "training_receipt_sha256": receipt_sha,
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_event_id": checkpoint_event.event_id,
            "evaluation_event_id": evaluation_id,
            "evaluation_payload_sha256": evaluation.payload_sha256,
            "evaluation_artifact_sha256": artifact_hashes,
            "source_revision_count": len(source_bindings),
            "optimizer_updates": update_count,
        }
        return {
            "status": "pass",
            "assignment_id": evidence.get("assignment_id"),
            "execution_evidence_sha256": hashlib.sha256(canonical_json(evidence)).hexdigest(),
            "training_receipt_sha256": receipt_sha,
            "checkpoint_sha256": checkpoint_sha,
            "evaluation_event_id": evaluation_id,
            "verification_binding_sha256": hashlib.sha256(canonical_json(binding)).hexdigest(),
            "verifier_implementation_sha256": implementation_sha,
            "verification_scope": "RAG5 receipt/checkpoint and RAG7 source/evaluation/artifact replay",
            "risk_and_gpu_cost_metrics_verified": True,
            "gpu_cost_measurement_method": evidence["gpu_cost_measurement_method"],
        }

    return verify


__all__ = [
    "authoritative_execution_verifier_implementation_sha256", "make_authoritative_execution_verifier",
]
