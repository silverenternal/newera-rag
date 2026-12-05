"""Bidirectional capability-to-training evidence projection for RAG7-21."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from typing import Any

from ...events import RAG7EventLedger
from ...projection import project_rag7_events
from ..delivery.bridge import _valid_gpu_execution_telemetry
from ..capability_request import verify_capability_request
from ..compiler import verify_training_need_plan


_RAW_KEYS = frozenset({
    "text", "raw_text", "source_text", "source_content", "content", "body",
    "query", "query_text", "document_text",
})


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _reject_raw_content(value: Any, path: str = "retrieval_report") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in _RAW_KEYS:
                raise ValueError(f"{path} must be content-minimized; found field {key!r}")
            _reject_raw_content(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_raw_content(child, f"{path}[{index}]")


def _utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(UTC)


def _event_precedes(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Require receipt order in transaction time and, when explicit, valid time."""
    if left["recorded_at_utc"] > right["recorded_at_utc"]:
        return False
    left_status = left.get("temporal_status")
    right_status = right.get("temporal_status")
    if left_status == right_status == "valid_time_unspecified":
        return True
    if left_status == right_status == "valid":
        left_from = left.get("valid_from_utc")
        right_from = right.get("valid_from_utc")
        if not isinstance(left_from, str) or not isinstance(right_from, str):
            return False
        return _utc(left_from, "valid_from_utc") <= _utc(right_from, "valid_from_utc")
    return False


def _evaluation_event(
    visible_events: list[dict[str, Any]], training_need_plan: dict[str, Any],
) -> dict[str, Any]:
    binding = training_need_plan["evaluation_binding"]
    matches = [event for event in visible_events if event["event_id"] == binding["evaluation_event_id"]]
    if len(matches) != 1:
        raise PermissionError("capability lineage requires its exact visible evaluation event")
    event = matches[0]
    payload = event["payload"]
    if (event["event_type"] != "evaluation_completed"
            or event["payload_sha256"] != binding["evaluation_event_sha256"]
            or payload.get("evaluation_id") != binding["evaluation_id"]
            or payload.get("checkpoint_sha256") != binding["checkpoint_sha256"]
            or payload.get("checkpoint_step") != binding["checkpoint_step"]
            or payload.get("evaluation_suite_id") != binding["suite_id"]
            or payload.get("evaluation_suite_sha256") != binding["suite_sha256"]
            or payload.get("evaluation_config_sha256") != binding["config_sha256"]
            or payload.get("metrics_sha256") != binding["metrics_sha256"]
            or payload.get("split") != binding["evaluation_split"]):
        raise PermissionError("capability lineage evaluation event differs from the compiled state binding")
    if payload.get("split") not in {"development", "validation"}:
        raise PermissionError("capability lineage cannot use test or final evaluation evidence")
    if event.get("temporal_status") not in {"valid", "valid_time_unspecified"}:
        raise PermissionError("capability evaluation is not valid at the requested valid time")
    return event


def _retrieval_candidates(
    report: dict[str, Any] | None,
    *,
    training_need_plan: dict[str, Any],
    capability_id: str,
    metric_id: str,
    request: dict[str, Any],
    evaluation_event: dict[str, Any],
    knowledge_time_utc: str,
) -> tuple[list[dict[str, Any]], str | None]:
    if report is None:
        return [], None
    if (request.get("request_mode") != "strengthen"
            or request.get("training_candidate_retrieval_allowed") is not True):
        raise PermissionError("only an eligible strengthen request may bind a retrieval report")
    if not isinstance(report, dict):
        raise ValueError("retrieval report must be an object")
    claimed_digest = report.get("retrieval_report_sha256")
    body = dict(report)
    body.pop("retrieval_report_sha256", None)
    if not isinstance(claimed_digest, str) or _digest(body) != claimed_digest:
        raise PermissionError("retrieval report content does not match its self-digest")
    _reject_raw_content(body)
    schema_version = report.get("schema_version")
    if (type(schema_version) is not int or schema_version != 3
            or report.get("retrieval_type") != "state_conditioned_governed_candidates"
            or report.get("training_need_plan_sha256") != training_need_plan["plan_sha256"]
            or report.get("training_split") != "train"
            or report.get("training_purpose") != training_need_plan.get("training_purpose")
            or report.get("training_route") != training_need_plan.get("training_route")
            or report.get("execution") != "candidate_retrieval_only"
            or report.get("semantic_support") != "not_verified_by_retrieval_rank"
            or report.get("candidate_authorization") != (
                "rechecked_by_policy_scoped_hybrid_retrieval; must be rechecked before read and optimizer commit"
            )):
        raise PermissionError("retrieval report is detached from the train-only capability demand")
    retrieved_at = _utc(report.get("retrieved_at_utc"), "retrieved_at_utc")
    known_at = _utc(knowledge_time_utc, "knowledge_time_utc")
    evaluated_at = _utc(evaluation_event["recorded_at_utc"], "evaluation recorded_at_utc")
    if retrieved_at > known_at or retrieved_at < evaluated_at:
        raise PermissionError("retrieval report falls outside the evaluation-to-knowledge-time interval")
    gpu = report.get("gpu_execution")
    expected_queries = sum(
        demand.get("budget_state") == "allocated"
        for demand in training_need_plan.get("demands", [])
    )
    if (not isinstance(gpu, dict)
            or not _valid_gpu_execution_telemetry(report, min_forward_examples=expected_queries)):
        raise RuntimeError("retrieval report lacks ROCm cuda:0 encoder telemetry")

    matching_demands = [
        demand for demand in training_need_plan.get("demands", [])
        if demand.get("capability_id") == capability_id and demand.get("metric_id") == metric_id
        and demand.get("budget_state") == "allocated"
    ]
    if len(matching_demands) != 1:
        raise PermissionError("capability has no unique allocated retrieval demand")
    expected_query_hash = hashlib.sha256(matching_demands[0]["query_text"].encode("utf-8")).hexdigest()
    candidates = report.get("candidates")
    if (not isinstance(candidates, list)
            or isinstance(report.get("candidate_count"), bool)
            or report.get("candidate_count") != len(candidates)):
        raise ValueError("retrieval candidate count does not match its report")
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("retrieval candidate must be an object")
        record_id = candidate.get("record_id")
        family = candidate.get("source_family")
        dataset_id = candidate.get("dataset_id")
        supports = candidate.get("supporting_demands")
        if (not isinstance(record_id, str) or not record_id or record_id in seen
                or not isinstance(family, str) or not family
                or not isinstance(dataset_id, str) or not dataset_id
                or candidate.get("split") != "train"
                or candidate.get("semantic_support") != "unverified"
                or candidate.get("evidence_obligations_state") != "pending"
                or not isinstance(supports, list)):
            raise ValueError("retrieval candidate identity, split, or evidence state is malformed")
        seen.add(record_id)
        matching = [
            item for item in supports
            if isinstance(item, dict)
            and item.get("capability_id") == capability_id
            and item.get("metric_id") == metric_id
            and item.get("query_sha256") == expected_query_hash
        ]
        if matching:
            candidate_chunks = candidate.get("evidence_chunks")
            chunk_hashes = {
                item.get("chunk_id"): item.get("chunk_sha256")
                for item in candidate_chunks if isinstance(item, dict)
            } if isinstance(candidate_chunks, list) else {}
            matching_chunks = matching[0].get("evidence_chunks")
            if not isinstance(matching_chunks, list) or not matching_chunks:
                raise PermissionError("schema-v3 demand association has no exact retrieval chunk")
            for chunk in matching_chunks:
                if (not isinstance(chunk, dict) or not isinstance(chunk.get("chunk_id"), str)
                        or not isinstance(chunk.get("chunk_sha256"), str)
                        or chunk_hashes.get(chunk["chunk_id"]) != chunk["chunk_sha256"]):
                    raise PermissionError("demand lineage chunk is detached from its retrieval candidate")
            output.append({
                "record_id": record_id,
                "dataset_id": dataset_id,
                "source_family": family,
                "upstream_revision": candidate.get("upstream_revision"),
                "retrieval_report_sha256": claimed_digest,
                "supporting_demand": {"capability_id": capability_id, "metric_id": metric_id,
                                      "query_sha256": expected_query_hash,
                                      "evidence_chunks": matching_chunks},
                "semantic_support": "unverified_by_retrieval_rank",
                "evidence_class": "retrieval_candidate",
                "authorization_state": "must_be_rechecked_at_use_boundary",
            })
    return output, claimed_digest


def _consumed_records(
    visible_events: list[dict[str, Any]], evaluation_event: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    checkpoint_events: dict[str, list[dict[str, Any]]] = {}
    for event in visible_events:
        if event["event_type"] == "checkpoint_saved":
            digest = event["payload"].get("checkpoint_sha256")
            if isinstance(digest, str):
                checkpoint_events.setdefault(digest, []).append(event)
    current_sha = evaluation_event["payload"]["checkpoint_sha256"]
    expected_step = evaluation_event["payload"]["checkpoint_step"]
    current_time = evaluation_event["recorded_at_utc"]
    seen_checkpoints: set[str] = set()
    chain: list[dict[str, Any]] = []
    unknown_closure: list[dict[str, Any]] = []
    for _ in range(10000):
        if current_sha in seen_checkpoints:
            raise ValueError("checkpoint ancestry contains a cycle")
        seen_checkpoints.add(current_sha)
        matching = [
            event for event in checkpoint_events.get(current_sha, [])
            if event["recorded_at_utc"] <= current_time
            and event["payload"].get("step") == expected_step
            and event.get("temporal_status") in {"valid", "valid_time_unspecified"}
        ]
        if not matching:
            unknown_closure.append({
                "checkpoint_sha256": current_sha,
                "state": "checkpoint_event_missing_at_as_of_cutoff",
            })
            break
        checkpoint = max(matching, key=lambda event: (event["recorded_at_utc"], event["event_id"]))
        chain.append(checkpoint)
        parent = checkpoint["payload"].get("parent_checkpoint_sha256")
        if not isinstance(parent, str):
            break
        current_sha = parent
        expected_step -= 1
    else:
        raise ValueError("checkpoint ancestry exceeds the registered 10,000-step limit")

    facts: dict[str, dict[str, Any]] = {}
    for checkpoint in chain:
        checkpoint_payload = checkpoint["payload"]
        plan_id = checkpoint_payload.get("plan_id")
        batch_id = checkpoint_payload.get("batch_id")
        if not isinstance(plan_id, str) or not isinstance(batch_id, str):
            unknown_closure.append({
                "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
                "state": "checkpoint_receipt_has_no_batch_binding",
            })
            continue
        updates = [
            event for event in visible_events
            if event["event_type"] == "optimizer_update_committed"
            and event["payload"].get("plan_id") == plan_id
            and event["payload"].get("batch_id") == batch_id
            and event["recorded_at_utc"] <= checkpoint["recorded_at_utc"]
            and event.get("temporal_status") in {"valid", "valid_time_unspecified"}
        ]
        reads = [
            event for event in visible_events
            if event["event_type"] == "batch_read"
            and event["payload"].get("plan_id") == plan_id
            and event["payload"].get("batch_id") == batch_id
            and event["recorded_at_utc"] <= checkpoint["recorded_at_utc"]
            and event.get("temporal_status") in {"valid", "valid_time_unspecified"}
        ]
        if len(updates) != 1 or len(reads) != 1:
            unknown_closure.append({
                "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
                "state": "read_or_committed_update_receipt_missing_or_ambiguous",
            })
            continue
        update, read = updates[0], reads[0]
        if not _event_precedes(read, update):
            record_ids = read["payload"].get("record_ids")
            unknown_closure.append({
                "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
                "state": "batch_read_receipt_not_before_optimizer_update",
                "record_ids": sorted({item for item in record_ids if isinstance(item, str)})
                if isinstance(record_ids, list) else [],
            })
            continue
        if not _event_precedes(update, checkpoint):
            record_ids = read["payload"].get("record_ids")
            unknown_closure.append({
                "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
                "state": "optimizer_update_receipt_not_before_checkpoint",
                "record_ids": sorted({item for item in record_ids if isinstance(item, str)})
                if isinstance(record_ids, list) else [],
            })
            continue
        read_ids = read["payload"].get("record_ids")
        if (not isinstance(read_ids, list) or not read_ids
                or read_ids != update["payload"].get("record_ids")
                or read_ids != checkpoint_payload.get("record_ids")):
            unknown_closure.append({
                "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
                "state": "receipt_record_scopes_disagree",
            })
            continue
        bindings = {
            binding["record_id"]: binding
            for binding in read["payload"].get("source_revision_bindings", [])
            if isinstance(binding, dict) and isinstance(binding.get("record_id"), str)
        }
        for record_id in read_ids:
            fact = facts.setdefault(record_id, {
                "record_id": record_id,
                "evidence_class": "loader_consumption_fact",
                "exposure_class": "receipt_scoped_optimizer_and_checkpoint_ancestry",
                "source_revision_binding": bindings.get(record_id),
                "event_ids": [],
                "record_level_causal_attribution": "not_established",
            })
            fact["event_ids"].extend([read["event_id"], update["event_id"], checkpoint["event_id"]])
    return list(facts.values()), chain, unknown_closure


def compile_capability_lineage_view(
    ledger: RAG7EventLedger,
    training_need_plan: dict[str, Any],
    capability_request: dict[str, Any],
    *,
    capability_id: str,
    metric_id: str,
    knowledge_time_utc: str,
    valid_time_utc: str,
    retrieval_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a bitemporal, evidence-classed capability/data lineage view.

    The view binds retrieval candidates, receipt-backed consumed rows, and the
    checkpoint evaluation state while keeping record-level causal effects
    explicitly unknown. It is read-only and never authorizes data use.
    """
    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    if not verify_capability_request(capability_request):
        raise PermissionError("capability request integrity check failed")
    if (capability_request.get("source_training_need_plan_sha256") != training_need_plan.get("plan_sha256")
            or capability_request.get("evaluation_binding") != training_need_plan.get("evaluation_binding")):
        raise PermissionError("capability request is detached from its training-need evaluation")
    if not isinstance(capability_id, str) or not capability_id or not isinstance(metric_id, str) or not metric_id:
        raise ValueError("capability lineage requires registered capability and metric IDs")
    key = (capability_id, metric_id)
    request_role = None
    if any((row.get("capability_id"), row.get("metric_id")) == key
           for row in capability_request.get("targets", [])):
        request_role = "target"
    elif any((row.get("capability_id"), row.get("metric_id")) == key
             for row in capability_request.get("protected_capabilities", [])):
        request_role = "protected"
    if request_role is None:
        raise PermissionError("requested capability/metric is not bound by this change request")
    state_rows = [
        row for row in training_need_plan.get("capability_state", [])
        if (row.get("capability_id"), row.get("metric_id")) == key
    ]
    if len(state_rows) != 1:
        raise PermissionError("capability state does not uniquely resolve in the bound evaluation")

    visible_events = ledger.events_as_of(
        knowledge_time_utc=knowledge_time_utc,
        valid_time_utc=valid_time_utc,
    )
    evaluation = _evaluation_event(visible_events, training_need_plan)
    # Rebuild the typed projection as a ledger integrity/orphan-edge check before
    # deriving the temporal subset used by this answer.
    project_rag7_events(ledger.connection)
    consumed, checkpoint_chain, unknown_closure = _consumed_records(visible_events, evaluation)
    candidates, report_sha256 = _retrieval_candidates(
        retrieval_report,
        training_need_plan=training_need_plan,
        capability_id=capability_id,
        metric_id=metric_id,
        request=capability_request,
        evaluation_event=evaluation,
        knowledge_time_utc=knowledge_time_utc,
    )
    unresolved_record_ids = {
        record_id
        for closure in unknown_closure
        for record_id in closure.get("record_ids", [])
        if isinstance(record_id, str) and record_id
    }
    record_ids = sorted(
        {row["record_id"] for row in consumed}
        | {row["record_id"] for row in candidates}
        | unresolved_record_ids
    )
    unknown_links = [
        {
            "capability_id": capability_id,
            "metric_id": metric_id,
            "record_id": record_id,
            "relation": "causal_contribution_to_capability",
            "state": "unknown",
            "reason": (
                "receipt closure is unresolved; consumption and causal contribution are unknown"
                if record_id in unresolved_record_ids
                else "receipt exposure and retrieval rank do not identify per-record parameter effect"
            ),
        }
        for record_id in record_ids
    ]
    if not unknown_links:
        unknown_links.append({
            "capability_id": capability_id,
            "metric_id": metric_id,
            "record_id": None,
            "relation": "causal_contribution_to_capability",
            "state": "unknown",
            "reason": "no receipt-backed record-level causal attribution is available",
        })

    body = {
        "schema_version": 1,
        "view": "capability_training_lineage",
        "capability": {"capability_id": capability_id, "metric_id": metric_id, "request_role": request_role},
        "request_id": capability_request["request_id"],
        "request_mode": capability_request["request_mode"],
        "knowledge_time_utc": knowledge_time_utc,
        "valid_time_utc": valid_time_utc,
        "training_need_plan_sha256": training_need_plan["plan_sha256"],
        "capability_request_sha256": capability_request["request_sha256"],
        "retrieval_report_sha256": report_sha256,
        "evaluation_state": {
            **state_rows[0],
            "evidence_class": "checkpoint_evaluation_fact",
            "evaluation_event_id": evaluation["event_id"],
            "evaluation_event_sha256": evaluation["payload_sha256"],
        },
        "evidence_classes": {
            "recorded_fact": sorted(consumed, key=lambda item: item["record_id"]),
            "retrieval_candidate": sorted(candidates, key=lambda item: item["record_id"]),
            "estimated_effect": [],
            "unknown": unknown_links,
        },
        "checkpoint_ancestry": [
            {
                "checkpoint_sha256": event["payload"]["checkpoint_sha256"],
                "step": event["payload"].get("step"),
                "event_id": event["event_id"],
                "payload_sha256": event["payload_sha256"],
            }
            for event in checkpoint_chain
        ],
        "lineage_completeness": {
            "event_sink": "visible_events_as_of_bitemporal_cutoffs",
            "checkpoint_closure": "receipt_scoped; missing edges are enumerated",
            "unresolved_closure": unknown_closure,
            "record_level_causal_attribution": "not_established",
        },
        "authorization_state": "authoritative_live_recheck_required",
        "execution": "read_only_evidence_projection",
    }
    return {**body, "view_sha256": _digest(body)}
