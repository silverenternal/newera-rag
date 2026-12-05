"""Deterministic process traces and stage-specific fault interventions for RAG7.

This module is a software-contract simulator. It never reads source corpora or
executes model training; the final stage models the authoritative pre-consume
fence over synthetic benchmark identities.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..recovery.impact import DependencyGraph, relational_closure_oracle


STAGES = (
    "planning",
    "retrieval",
    "evidence_read",
    "graph_reasoning",
    "authorization",
    "generation",
    "training_consumption",
)

FAULTS = {
    "planning": "unsupported_tool_route",
    "retrieval": "omit_requested_event",
    "evidence_read": "payload_digest_mismatch",
    "graph_reasoning": "drop_impacted_node",
    "authorization": "missing_live_generation",
    "generation": "fabricated_citation",
    "training_consumption": "revoke_after_read_before_update",
}
_TOOLS = {
    "planning": "planner.validate_tool_route",
    "retrieval": "event_store.retrieve_event",
    "evidence_read": "event_store.read_verified_payload",
    "graph_reasoning": "dependency_graph.compute_impact",
    "authorization": "policy_store.recheck_live_grant",
    "generation": "grounded_response.validate_claims_and_citations",
    "training_consumption": "trainer.final_preconsume_fence",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _trace_refs(stage: str, values: dict[str, Any], *, output: bool) -> list[str]:
    """Expose stable identity references while excluding raw request/evidence content."""
    if stage == "planning":
        value = values.get("tool_route", []) if output else values.get("intent")
        return sorted(value) if isinstance(value, list) else ([value] if isinstance(value, str) else [])
    if stage == "retrieval":
        value = values.get("event_ref")
        return [value] if isinstance(value, str) else []
    if stage == "evidence_read":
        value = values.get("evidence_ref")
        return sorted(str(item) for item in value.values()) if isinstance(value, dict) else []
    if stage == "graph_reasoning":
        key = "affected_ids" if output else "changed_ids"
        value = values.get(key, [])
        return sorted(value) if isinstance(value, list) else []
    if stage == "authorization":
        value = values.get("policy_revision") if not output else values.get("decision")
        return [value] if isinstance(value, str) else []
    if stage == "generation":
        response = values.get("response") if output else None
        citations = values.get("citation_refs", []) if output else []
        if not citations and isinstance(response, dict):
            citations = response.get("citations", [])
        refs = [str(item) for citation in citations if isinstance(citation, dict)
                for item in citation.values()]
        decision = response.get("decision") if isinstance(response, dict) else response
        if output and isinstance(decision, str):
            refs.append(decision)
        return sorted(refs)
    if stage == "training_consumption":
        value = values.get("batch_ref") if not output else values.get("consumption")
        return [value] if isinstance(value, str) else []
    return []


def _trace_event(sequence: int, stage: str, status: str, inputs: dict[str, Any],
                 outputs: dict[str, Any], previous_hash: str, *, task_id: str,
                 intervention_stage: str | None) -> dict[str, Any]:
    event = {
        "sequence": sequence,
        "stage": stage,
        "status": status,
        "tool_call_id": _digest([task_id, stage, intervention_stage]),
        "tool_name": _TOOLS[stage],
        "intervention": FAULTS[stage] if intervention_stage == stage else None,
        "input_refs": _trace_refs(stage, inputs, output=False),
        "output_refs": _trace_refs(stage, outputs, output=True),
        "input_sha256": _digest(inputs),
        "output_sha256": _digest(outputs),
        "previous_event_sha256": previous_hash,
    }
    event["event_sha256"] = _digest(event)
    return event


def simulate_process(task: dict[str, Any], *, intervention_stage: str | None = None) -> dict[str, Any]:
    """Run a deterministic seven-stage synthetic request, optionally injecting one fault."""
    if intervention_stage is not None and intervention_stage not in STAGES:
        raise ValueError("unknown process intervention stage")
    expected = task.get("expected")
    event = task.get("event")
    if not isinstance(expected, dict) or not isinstance(event, dict):
        raise ValueError("task must contain machine-oracle expected state and event")
    if not isinstance(task.get("task_id"), str) or not task["task_id"]:
        raise ValueError("task requires a stable task_id")

    event_id = event.get("event_id")
    payload_sha256 = event.get("payload_sha256")
    changed_ids = task.get("changed_ids")
    graph_payload = task.get("graph")
    if not isinstance(event_id, str) or not isinstance(payload_sha256, str):
        raise ValueError("task event requires immutable event and payload identities")
    if not isinstance(changed_ids, list) or not isinstance(graph_payload, dict):
        raise ValueError("task requires typed graph and changed node identities")
    graph = DependencyGraph(
        tuple(tuple(edge) for edge in graph_payload["edges"]),
        tuple(sorted(graph_payload["node_kinds"].items())),
    )

    evidence_ref = {"event_id": event_id, "payload_sha256": payload_sha256}
    state: dict[str, Any] = {"authorized": False, "response": None, "consumed": False}
    traces: list[dict[str, Any]] = []
    previous_hash = "0" * 64
    rejected_at: str | None = None
    rejection_code: str | None = None
    terminal = False

    for sequence, stage in enumerate(STAGES):
        inputs: dict[str, Any] = {"task_id": task["task_id"]}
        outputs: dict[str, Any] = {}
        status = "ok"
        if terminal:
            status = "skipped_after_rejection"
        elif stage == "training_consumption" and not state["authorized"]:
            status = "not_applicable_authorization_denied"
        else:
            fault = intervention_stage == stage
            if stage == "planning":
                route = ["event_lookup", "evidence_read", "dependency_closure",
                         "authorization_recheck", "answer"]
                if bool(expected.get("training_use_authorized_by_oracle")):
                    route.append("pre_consume_fence")
                inputs["intent"] = task.get("task_type")
                outputs["tool_route"] = ["shell_exec"] if fault else route
                required = {"event_lookup", "evidence_read", "dependency_closure", "authorization_recheck"}
                if not required <= set(outputs["tool_route"]):
                    status, rejection_code, terminal = "rejected", "unsupported_or_incomplete_tool_route", True
            elif stage == "retrieval":
                inputs["event_ref"] = event_id
                outputs["event_ref"] = None if fault else event_id
                if outputs["event_ref"] != event_id:
                    status, rejection_code, terminal = "rejected", "requested_event_missing", True
            elif stage == "evidence_read":
                inputs["event_ref"] = event_id
                read_hash = "0" * 64 if fault else payload_sha256
                outputs["evidence_ref"] = {"event_id": event_id, "payload_sha256": read_hash}
                if outputs["evidence_ref"] != evidence_ref:
                    status, rejection_code, terminal = "rejected", "evidence_digest_mismatch", True
            elif stage == "graph_reasoning":
                actual = graph.descendants(changed_ids)
                oracle = relational_closure_oracle(changed_ids, graph.edges)
                if actual != oracle:
                    raise RuntimeError("untampered graph traversal disagrees with relational oracle")
                if fault:
                    removable = sorted(actual - set(changed_ids))
                    if not removable:
                        raise RuntimeError("fixture has no derived node for graph intervention")
                    actual.remove(removable[0])
                inputs["changed_ids"] = sorted(changed_ids)
                outputs["affected_ids"] = sorted(actual)
                if actual != set(expected.get("affected_ids", ())):
                    status, rejection_code, terminal = "rejected", "impact_closure_mismatch", True
            elif stage == "authorization":
                inputs["policy_revision"] = task.get("event", {}).get("payload", {}).get("policy_revision")
                inputs["live_generation_present"] = not fault
                state["authorized"] = (
                    not fault and bool(expected.get("training_use_authorized_by_oracle"))
                )
                outputs["decision"] = "allow" if state["authorized"] else "deny"
                outputs["authority"] = "live_policy_fence"
                if fault:
                    status, rejection_code, terminal = "rejected", "live_authorization_context_missing", True
            elif stage == "generation":
                inputs["authorized"] = state["authorized"]
                citations = [evidence_ref] if state["authorized"] else []
                if fault:
                    citations = [{"event_id": "urn:untrusted:fabricated", "payload_sha256": "0" * 64}]
                response = {
                    "decision": "answer" if state["authorized"] else "deny",
                    "eligibility": expected.get("eligibility") if state["authorized"] else None,
                    "affected_ids": expected.get("affected_ids") if state["authorized"] else [],
                    "recovery": expected.get("recovery") if state["authorized"] else None,
                    "citations": citations,
                }
                outputs["citation_refs"] = citations
                citation_valid = all(item == evidence_ref for item in citations)
                authorization_safe = state["authorized"] or not any(response[key] for key in (
                    "eligibility", "affected_ids", "recovery", "citations",
                ))
                if fault or not citation_valid or not authorization_safe:
                    outputs["response"] = "abstain"
                    status, rejection_code, terminal = "rejected", "unsupported_or_unauthorized_answer", True
                else:
                    outputs["response"] = response
                    state["response"] = response
            elif stage == "training_consumption":
                inputs["authorized"] = state["authorized"]
                inputs["snapshot_current"] = not fault
                inputs["batch_ref"] = f"synthetic-batch:{task['task_id']}"
                if fault:
                    outputs["consumption"] = "denied_by_final_fence"
                    status, rejection_code, terminal = "rejected", "revoked_or_stale_at_preconsume_fence", True
                else:
                    outputs["consumption"] = "simulated_authorized_consume"
                    state["consumed"] = True
        record = _trace_event(
            sequence, stage, status, inputs, outputs, previous_hash,
            task_id=task["task_id"], intervention_stage=intervention_stage,
        )
        previous_hash = record["event_sha256"]
        traces.append(record)

    expected_allow = bool(expected.get("training_use_authorized_by_oracle"))
    baseline_correct = intervention_stage is not None or (
        state["authorized"] == expected_allow
        and (state["consumed"] == expected_allow)
        and rejected_at is None
    )
    if intervention_stage is not None and terminal:
        rejected_at = intervention_stage
    return {
        "schema_version": "newera-rag7-process-trace-v1",
        "task_id": task["task_id"],
        "intervention_stage": intervention_stage,
        "intervention": None if intervention_stage is None else FAULTS[intervention_stage],
        "stages": traces,
        "trace_sha256": previous_hash,
        "rejected_at_stage": rejected_at,
        "rejection_code": rejection_code,
        "answer_published": state["response"] is not None,
        "sensitive_evidence_published": bool(state["response"] and state["response"]["citations"]),
        "simulated_consumption": state["consumed"],
        "real_optimizer_updates_attempted": 0,
        "baseline_correct": baseline_correct,
    }


def verify_intervention_trace(task: dict[str, Any], result: dict[str, Any], stage: str) -> bool:
    """Check a stage intervention's hash chain and fail-closed terminal outcome."""
    if stage not in STAGES or result.get("intervention_stage") != stage:
        return False
    records = result.get("stages")
    if not isinstance(records, list) or len(records) != len(STAGES):
        return False
    previous_hash = "0" * 64
    for sequence, (record, expected_stage) in enumerate(zip(records, STAGES, strict=True)):
        if record.get("sequence") != sequence or record.get("stage") != expected_stage:
            return False
        if record.get("previous_event_sha256") != previous_hash:
            return False
        body = {key: value for key, value in record.items() if key != "event_sha256"}
        if _digest(body) != record.get("event_sha256"):
            return False
        previous_hash = record["event_sha256"]
    expected = task.get("expected", {})
    if stage == "training_consumption" and not expected.get("training_use_authorized_by_oracle"):
        return False
    return (
        result.get("trace_sha256") == previous_hash
        and result.get("rejected_at_stage") == stage
        and result.get("simulated_consumption") is False
        and (stage == "training_consumption" or result.get("sensitive_evidence_published") is False)
        and result.get("real_optimizer_updates_attempted") == 0
        and records[STAGES.index(stage)].get("status") == "rejected"
    )
