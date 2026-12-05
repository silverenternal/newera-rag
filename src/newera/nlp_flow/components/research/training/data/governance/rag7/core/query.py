"""Typed historical, current and counterfactual governance views over RAG7 events."""
from __future__ import annotations

from typing import Any, Iterable

from .events import RAG7EventLedger
from .projection import project_rag7_events
from ..recovery.impact import DependencyGraph, plan_minimum_recovery, relational_closure_oracle
from ..recovery.recovery_cut import minimum_recovery_cut


def _references(event: dict[str, Any], identifier: str) -> bool:
    if identifier in {event["subject_id"], event["trace_id"], event["event_id"]}:
        return True
    # RAG5 dependency events use keys such as
    # ``record_use:<purpose>:<stable-record-id>`` as their subject identity.
    if event["subject_id"].endswith(":" + identifier):
        return True
    payload = event["payload"]
    for key, value in payload.items():
        if value == identifier:
            return True
        if isinstance(value, list) and identifier in value:
            return True
    dependency_key = payload.get("dependency_key")
    return isinstance(dependency_key, str) and dependency_key.endswith(":" + identifier)


def _event_order(event: dict[str, Any]) -> tuple[str, str, str, int, str]:
    payload = event["payload"]
    sequence = payload.get("receipt_sequence", -1)
    if not isinstance(sequence, int):
        sequence = -1
    return (
        event["recorded_at_utc"], str(payload.get("plan_id", "")),
        str(payload.get("batch_id", "")), sequence, event["event_id"],
    )


def _lineage_evidence_class(event_type: str) -> str:
    """Name the strongest evidence a receipt event supports, without causal overreach."""
    return {
        "plan_compiled": "registered_plan_fact_not_consumption",
        "batch_reserved": "reservation_fact_not_consumption",
        "batch_read": "loader_consumption_fact",
        "optimizer_update_started": "update_start_fact_not_commit",
        "optimizer_update_committed": "receipt_scoped_exposure_not_parameter_causality",
        "checkpoint_saved": "checkpoint_lineage_fact_not_record_attribution",
        "evaluation_completed": "checkpoint_level_outcome_not_record_attribution",
        "recovery_action_recorded": "declared_recovery_action_not_verified_execution",
    }.get(event_type, "event_fact_with_unclassified_training_semantics")


class GovernanceQueryService:
    """Read-only views; an event log never grants or extends data-use permission."""

    def __init__(self, ledger: RAG7EventLedger):
        self.ledger = ledger

    def historical_view(self, identifier: str, *, knowledge_time_utc: str,
                        valid_time_utc: str) -> dict[str, Any]:
        """Explain recorded history as known at k and valid at v, with event citations."""
        if not identifier:
            raise ValueError("historical view requires a stable identifier")
        events = [
            event for event in self.ledger.events_as_of(
                knowledge_time_utc=knowledge_time_utc,
                valid_time_utc=valid_time_utc,
            ) if _references(event, identifier)
        ]
        events.sort(key=_event_order)
        return {
            "view": "historical",
            "identifier": identifier,
            "knowledge_time_utc": knowledge_time_utc,
            "valid_time_utc": valid_time_utc,
            "events": events,
            "citations": [
                {"event_id": event["event_id"], "payload_sha256": event["payload_sha256"]}
                for event in events
            ],
            "authorization_conclusion": "historical facts only; current permission is not inferred",
        }

    def current_view(self, identifier: str, *, knowledge_time_utc: str,
                     valid_time_utc: str) -> dict[str, Any]:
        """Show latest event history while requiring live policy revalidation."""
        history = self.historical_view(
            identifier,
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
        )
        latest = history["events"][-1] if history["events"] else None
        return {
            "view": "current",
            "identifier": identifier,
            "knowledge_time_utc": knowledge_time_utc,
            "valid_time_utc": valid_time_utc,
            "latest_event_id": None if latest is None else latest["event_id"],
            "latest_event_type": None if latest is None else latest["event_type"],
            "event_count": len(history["events"]),
            "events": history["events"],
            "citations": history["citations"],
            "authorization_status": "authoritative_recheck_required",
            "authorization_conclusion": "event history cannot grant, renew, or infer access",
        }

    def training_lineage(self, record_id: str, *, knowledge_time_utc: str,
                         valid_time_utc: str) -> dict[str, Any]:
        """Return matching immutable source-to-training trace events, ordered by transaction time."""
        history = self.historical_view(
            record_id,
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
        )
        training_types = {
            "plan_compiled", "batch_reserved", "batch_read", "optimizer_update_started",
            "optimizer_update_committed", "checkpoint_saved", "evaluation_completed",
            "recovery_action_recorded",
        }
        trace_events = [
            event for event in history["events"] if event["event_type"] in training_types
        ]
        visible_events = self.ledger.events_as_of(
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
        )
        visible_event_ids = {event["event_id"] for event in visible_events}
        projection = project_rag7_events(self.ledger.connection)
        graph_edges = tuple(sorted({
            (edge["source"], edge["target"])
            for edge in projection["edges"] if edge["event_id"] in visible_event_ids
        }))
        graph = DependencyGraph(
            graph_edges,
            tuple((node["id"], node["kind"]) for node in projection["nodes"]),
        )
        if record_id in graph.kinds:
            related_ids = graph.descendants({record_id})
            trace_events = [
                event for event in visible_events
                if event["event_type"] in training_types
                and (event["subject_id"] in related_ids or _references(event, record_id))
            ]
        trace_events.sort(key=_event_order)
        trace_events = [
            {
                **event,
                "lineage_evidence_class": _lineage_evidence_class(event["event_type"]),
                "record_level_causal_attribution": "not_established",
            }
            for event in trace_events
        ]
        return {
            "view": "training_lineage",
            "record_id": record_id,
            "events": trace_events,
            "citations": [
                {"event_id": event["event_id"], "payload_sha256": event["payload_sha256"]}
                for event in trace_events
            ],
            "evidence_contract": {
                "batch_read": "receipt-backed loader-consumption fact",
                "optimizer_and_checkpoint": "receipt lineage/exposure; individual record causal effect is not identified",
                "evaluation": "checkpoint-level outcome; record-level attribution is not established",
                "current_authorization": "must be rechecked against the authoritative store at use time",
            },
            "completeness": "event-sink coverage only; compare with authoritative RAG5 receipts",
        }

    def counterfactual_view(
        self,
        graph: DependencyGraph,
        changed_ids: Iterable[str],
        *,
        boundary: str,
        preceding_checkpoints: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """Calculate impact and suggest recovery without executing policy or filesystem writes."""
        changed = set(changed_ids)
        impacted = graph.descendants(changed)
        oracle = relational_closure_oracle(changed, graph.edges)
        if impacted != oracle:
            raise RuntimeError("counterfactual impact graph disagrees with relational oracle")
        plan = plan_minimum_recovery(
            graph, changed, boundary=boundary,
            preceding_checkpoints=preceding_checkpoints,
        )
        exact_cut = minimum_recovery_cut(
            graph, changed, boundary=boundary,
            preceding_checkpoints=preceding_checkpoints,
        )
        return {
            "view": "counterfactual",
            "boundary": boundary,
            "changed_ids": sorted(changed),
            "affected_ids": sorted(impacted),
            "recovery": plan.to_dict(),
            "minimum_recovery": exact_cut.to_dict(),
            "execution": "suggestion_only",
            "recovery_authority": "quarantine-cut proposal only; authoritative revalidation and repair are required",
        }

    def capability_lineage(
        self,
        training_need_plan: dict[str, Any],
        capability_request: dict[str, Any],
        *,
        capability_id: str,
        metric_id: str,
        knowledge_time_utc: str,
        valid_time_utc: str,
        retrieval_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explain one capability's evaluation, retrieval candidates, and consumed lineage."""
        from .training_demand.lineage.capability_lineage import compile_capability_lineage_view

        return compile_capability_lineage_view(
            self.ledger,
            training_need_plan,
            capability_request,
            capability_id=capability_id,
            metric_id=metric_id,
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
            retrieval_report=retrieval_report,
        )

    def compare_capability_lineage_at_valid_times(
        self,
        training_need_plan: dict[str, Any],
        capability_request: dict[str, Any],
        *,
        capability_id: str,
        metric_id: str,
        knowledge_time_utc: str,
        baseline_valid_time_utc: str,
        comparison_valid_time_utc: str,
        retrieval_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Replay the same capability lineage at two valid-time cutoffs."""
        from .training_demand.lineage.lineage_replay import compare_capability_lineage_at_valid_times

        return compare_capability_lineage_at_valid_times(
            self.ledger,
            training_need_plan,
            capability_request,
            capability_id=capability_id,
            metric_id=metric_id,
            knowledge_time_utc=knowledge_time_utc,
            baseline_valid_time_utc=baseline_valid_time_utc,
            comparison_valid_time_utc=comparison_valid_time_utc,
            retrieval_report=retrieval_report,
        )

    def simulate_capability_lineage_event(
        self,
        training_need_plan: dict[str, Any],
        capability_request: dict[str, Any],
        *,
        capability_id: str,
        metric_id: str,
        knowledge_time_utc: str,
        valid_time_utc: str,
        hypothetical_event: dict[str, Any],
        retrieval_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Project a typed virtual change over one capability view without ledger writes."""
        from .training_demand.lineage.lineage_replay import simulate_hypothetical_capability_event

        return simulate_hypothetical_capability_event(
            self.ledger,
            training_need_plan,
            capability_request,
            capability_id=capability_id,
            metric_id=metric_id,
            knowledge_time_utc=knowledge_time_utc,
            valid_time_utc=valid_time_utc,
            hypothetical_event=hypothetical_event,
            retrieval_report=retrieval_report,
        )
