"""Read-only source-shock impact and capability-demand rehearsal for RAG7-32."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping

from ...core.events import RAG7EventLedger
from ...core.training_demand.lineage.lineage_replay import simulate_hypothetical_capability_event
from .robust_portfolio import compile_robust_portfolio


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _request_capabilities(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for role, field in (("target", "targets"), ("protected", "protected_capabilities")):
        for row in request.get(field, []):
            result.append({
                "capability_id": row["capability_id"],
                "metric_id": row["metric_id"],
                "role": role,
                "floor": row.get("minimum_score"),
                "observed_score": row.get("observed_score"),
            })
    result.sort(key=lambda row: (row["capability_id"], row["metric_id"], row["role"]))
    keys = [(row["capability_id"], row["metric_id"]) for row in result]
    if not result or len(keys) != len(set(keys)):
        raise ValueError("capability request must bind unique target/protected metrics")
    if not any(row["role"] == "target" for row in result):
        raise ValueError("shock rehearsal requires at least one target capability")
    if not any(row["role"] == "protected" for row in result):
        raise ValueError("shock rehearsal requires at least one protected capability")
    return result


def _compile_data_demand(
    *,
    incident_id: str,
    event_id: str,
    affected_record_ids: list[str],
    impacts: list[dict[str, Any]],
    portfolio: dict[str, Any],
    budget_units: float,
    shock_blocked_actions: Mapping[str, list[str]],
) -> dict[str, Any]:
    capabilities = [
        {
            "capability_id": row["capability_id"],
            "metric_id": row["metric_id"],
            "role": row["role"],
            "observed_score": row["observed_score"],
            "protected_floor": row["protected_floor"],
            "lineage_exposure": row["lineage_exposure"],
            "effect_state": "unknown_without_independent_capability_evidence",
        }
        for row in impacts if row["lineage_exposure"]
    ]
    body = {
        "schema_version": 1,
        "demand_type": "governance_shock_capability_recovery_evidence",
        "demand_id": "urn:newera:rag7:data-demand:" + _digest({
            "incident_id": incident_id,
            "event_id": event_id,
            "capabilities": capabilities,
        }),
        "incident_id": incident_id,
        "trigger_event_id": event_id,
        "affected_record_ids": affected_record_ids,
        "capabilities": capabilities,
        "portfolio_decision_sha256": portfolio["decision_sha256"],
        "unmet_constraints": {
            "route": portfolio["route"],
            "blocked_actions": portfolio["blocked_actions"],
            "shock_affected_source_blocks": dict(shock_blocked_actions),
            "budget_units": budget_units,
        },
        "required_candidate_obligations": [
            "train_split_and_current_row_level_authorization",
            "current_quality_pass_and_source_revision_binding",
            "independent_capability_support_for_each_target_and_protected_metric",
            "effect_interval_with_randomized_or_oracle_verified_synthetic_evidence",
            "token_gpu_cost_and_source_family_metadata",
            "independent_oracle_if_the_candidate_is_synthetic",
        ],
        "requested_actions": [
            "revalidate_or_replace_affected_records",
            "measure_target_and_protected_capabilities_on_open_split",
            "return_a_new_hash_bound_candidate_portfolio_for_robust_replanning",
        ],
        "authorization_changed": False,
        "training_started": False,
        "final_or_test_accessed": False,
    }
    return {**body, "demand_sha256": _digest(body)}


def compile_governance_shock_rehearsal(
    ledger: RAG7EventLedger,
    training_need_plan: dict[str, Any],
    capability_request: dict[str, Any],
    *,
    incident_id: str,
    knowledge_time_utc: str,
    valid_time_utc: str,
    hypothetical_event: dict[str, Any],
    replacement_case: Mapping[str, Any] | None,
    replacement_protocol: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Fan out one virtual governance event, then gate proposed recourse.

    Receipt exposure is reported per requested capability, but is never treated
    as a per-record causal effect. Candidate actions are content-free and remain
    proposals; final authorization and RAG5 consumption fences are external.
    """
    if not isinstance(incident_id, str) or not incident_id.strip():
        raise ValueError("incident_id must be nonempty")
    if replacement_case is None or replacement_protocol is None:
        raise ValueError("RAG7-32 requires an explicit replacement portfolio case and protocol")
    if replacement_case.get("scope") != "synthetic_only":
        raise PermissionError("this RAG7-32 implementation slice only accepts synthetic replacement cases")
    if replacement_protocol.get("production_execution_enabled") is not False:
        raise PermissionError("governance shock rehearsal cannot enable production execution")

    capabilities = _request_capabilities(capability_request)
    replay_rows = []
    for capability in capabilities:
        replay = simulate_hypothetical_capability_event(
            ledger,
            training_need_plan,
            capability_request,
            capability_id=capability["capability_id"],
            metric_id=capability["metric_id"],
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
            hypothetical_event=hypothetical_event,
        )
        affected = replay["potential_impact"]["receipt_exposure"]
        checkpoint_ids = sorted({
            checkpoint
            for exposure in affected
            for checkpoint in exposure["receipt_scoped_checkpoint_exposure"]
        })
        replay_rows.append({
            "capability_id": capability["capability_id"],
            "metric_id": capability["metric_id"],
            "role": capability["role"],
            "observed_score": capability["observed_score"],
            "protected_floor": capability["floor"],
            "lineage_exposure": bool(affected),
            "affected_record_ids": sorted({row["record_id"] for row in affected}),
            "checkpoint_sha256s": checkpoint_ids,
            "causal_effect": "not_established",
            "replay_sha256": replay["replay_sha256"],
        })

    if not isinstance(hypothetical_event.get("event_id"), str):
        raise ValueError("hypothetical event must carry a stable event ID")
    event_view = _event_temporal_view(hypothetical_event, knowledge_time_utc, valid_time_utc)
    event_status = event_view["temporal_status"]
    effective = event_status in {"valid", "valid_time_unspecified"}
    event_id = hypothetical_event["event_id"]
    if not event_id:
        raise RuntimeError("capability replays did not bind the same hypothetical event view")
    affected_record_ids = sorted({
        record_id for row in replay_rows for record_id in row["affected_record_ids"]
    })
    if not effective or not affected_record_ids:
        body = {
            "schema_version": 1,
            "view": "governance_shock_capability_rehearsal",
            "incident_id": incident_id,
            "event_id": event_id,
            "event_effective": effective,
            "route": "monitor_no_effective_lineage_impact",
            "capability_impacts": replay_rows,
            "affected_record_ids": affected_record_ids,
            "affected_checkpoint_sha256s": sorted({
                checkpoint for row in replay_rows for checkpoint in row["checkpoint_sha256s"]
            }),
            "replacement_portfolio": None,
            "machine_data_demand": None,
            "authorization_changed": False,
            "training_started": False,
            "model_mutation_allowed": False,
            "final_or_test_accessed": False,
        }
        return {**body, "rehearsal_sha256": _digest(body)}

    source_actions = replacement_case.get("actions")
    if not isinstance(source_actions, list):
        raise ValueError("replacement case actions must be a list")
    actions = []
    shock_blocked_actions: dict[str, list[str]] = {}
    event_scope_record_ids = set(hypothetical_event["payload"]["record_ids"])
    for original in source_actions:
        action = deepcopy(original)
        action_sources = action.get("source_record_ids", [])
        if (not isinstance(action_sources, list)
                or any(not isinstance(record_id, str) or not record_id for record_id in action_sources)):
            raise ValueError("replacement action source_record_ids must be a list of nonempty IDs")
        overlap = sorted(set(action_sources) & event_scope_record_ids) if isinstance(action_sources, list) else []
        if overlap and action.get("action_class") == "training_repair":
            shock_blocked_actions[action["action_id"]] = overlap
            action["authorization_current"] = False
        actions.append(action)
    portfolio_case = {**deepcopy(dict(replacement_case)), "actions": actions}
    portfolio = compile_robust_portfolio(portfolio_case, replacement_protocol)

    demand = None
    if portfolio["route"] in {"request_evidence", "abstain"}:
        demand = _compile_data_demand(
            incident_id=incident_id,
            event_id=event_id,
            affected_record_ids=affected_record_ids,
            impacts=replay_rows,
            portfolio=portfolio,
            budget_units=float(replacement_protocol["budget_units"]),
            shock_blocked_actions=shock_blocked_actions,
        )
    body = {
        "schema_version": 1,
        "view": "governance_shock_capability_rehearsal",
        "incident_id": incident_id,
        "event_id": event_id,
        "event_effective": effective,
        "event_payload_sha256": hypothetical_event["payload_sha256"],
        "route": portfolio["route"],
        "capability_impacts": replay_rows,
        "affected_record_ids": affected_record_ids,
        "affected_checkpoint_sha256s": sorted({
            checkpoint for row in replay_rows for checkpoint in row["checkpoint_sha256s"]
        }),
        "replacement_portfolio": portfolio,
        "shock_affected_source_blocks": shock_blocked_actions,
        "machine_data_demand": demand,
        "impact_semantics": {
            "receipt_exposure_is_causal_effect": False,
            "per_record_capability_effect": "unknown_without_independent_support_or_intervention",
            "action_selection": "robust_lower_bound_and_protected_floor_gate",
        },
        "authorization_changed": False,
        "training_started": False,
        "model_mutation_allowed": False,
        "final_or_test_accessed": False,
    }
    return {**body, "rehearsal_sha256": _digest(body)}


def _event_temporal_view(event_value: dict[str, Any], knowledge_time_utc: str,
                         valid_time_utc: str) -> dict[str, str]:
    from ...core.events import RAG7Event, temporal_status

    event = RAG7Event(
        event_type=event_value["event_type"],
        subject_id=event_value["subject_id"],
        trace_id=event_value["trace_id"],
        actor=event_value["actor"],
        recorded_at_utc=event_value["recorded_at_utc"],
        valid_from_utc=event_value["valid_from_utc"],
        valid_until_utc=event_value["valid_until_utc"],
        payload=event_value["payload"],
    )
    if event.to_dict() != event_value:
        raise PermissionError("hypothetical event failed identity revalidation")
    return {"temporal_status": temporal_status(
        event, knowledge_time_utc=knowledge_time_utc, valid_time_utc=valid_time_utc,
    )}
