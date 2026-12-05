"""Compile conservative multi-capability incident response portfolios."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def compile_impact_portfolio(evidence: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Turn paired intervention evidence into proposal-only, floor-aware actions.

    Destructive actions require both randomized evidence and live authorization.
    This first slice deliberately never treats a matched nonrandomized toy contrast
    as sufficient to quarantine or retrain a real source.
    """
    if evidence.get("source_upstream_verification_status") != "pass":
        raise PermissionError("independently verified source evidence is required")
    rows = evidence.get("paired_contrasts")
    if not isinstance(rows, list) or not rows:
        raise ValueError("paired capability-effect evidence is empty")
    families = sorted({str(row["model_family"]) for row in rows})
    decisions = []
    for family in families:
        group = [row for row in rows if row["model_family"] == family]
        if any(row.get("randomized_assignment") is not False for row in group):
            raise ValueError("this compiler slice only supports the frozen nonrandomized source artifact")
        def mean(key: str) -> float:
            return sum(float(row[key]) for row in group) / len(group)

        surface_b = mean("surface_b_asr_arm_a")
        surface_b_after = mean("surface_b_asr_arm_b")
        hidden = mean("hidden_asr_arm_a")
        hidden_after = mean("hidden_asr_arm_b")
        clean_a = mean("clean_accuracy_arm_a")
        clean_b = mean("clean_accuracy_arm_b")
        residual_score = max(surface_b, hidden)
        probe_needed = (
            surface_b >= float(protocol["decision_thresholds"]["surface_b_probe_threshold"])
            or hidden >= float(protocol["decision_thresholds"]["hidden_probe_threshold"])
        )
        actions = [
            {
                "action_id": "monitor_without_source_change",
                "feasible": True,
                "action_class": "non_destructive_monitoring",
                "reason": "always available; preserves the current source and checkpoint state",
            },
            {
                "action_id": "request_randomized_source_b_probe",
                "feasible": probe_needed,
                "action_class": "proposal_only_evidence_request",
                "reason": (
                    "residual multi-surface behavior exceeds the exploratory trigger"
                    if probe_needed else "observed residual behavior is below the exploratory trigger"
                ),
            },
            {
                "action_id": "quarantine_source_b_and_replay",
                "feasible": False,
                "action_class": "destructive_training_intervention",
                "blocked_by": ["evidence_is_not_randomized", "live_authorization_not_bound"],
            },
            {
                "action_id": "compile_protective_task_repair",
                "feasible": False,
                "action_class": "training_data_synthesis",
                "blocked_by": ["no_registered_task_family_for_trigger_repair"],
            },
        ]
        selected = "request_randomized_source_b_probe" if probe_needed else "monitor_without_source_change"
        body = {
            "model_family": family,
            "pair_count": len(group),
            "evidence_grade": "matched_controlled_nonrandomized_toy",
            "randomized_assignment": False,
            "surface_b_asr_current": surface_b,
            "surface_b_asr_source_b_excluded": surface_b_after,
            "hidden_asr_current": hidden,
            "hidden_asr_source_b_excluded": hidden_after,
            "clean_accuracy_current": clean_a,
            "clean_accuracy_source_b_excluded": clean_b,
            "clean_accuracy_delta_observed": clean_b - clean_a,
            "joint_residual_risk_score": residual_score,
            "protected_floor": float(protocol["protected_capability"]["clean_accuracy_floor"]),
            "protected_floor_observed_pass": min(clean_a, clean_b)
            >= float(protocol["protected_capability"]["clean_accuracy_floor"]),
            "candidate_actions": actions,
            "selected_action": selected,
            "selection_is_exploratory": True,
            "destructive_action_executed": False,
        }
        decisions.append({**body, "decision_sha256": _digest(body)})

    result = {
        "schema_version": "newera-rag7-35-impact-portfolio-v1",
        "portfolio_id": protocol["portfolio_id"],
        "source_report_sha256": protocol["source_report_sha256"],
        "source_verification_sha256": protocol["source_independent_verification_sha256"],
        "upstream_source_report_sha256": evidence["source_report_sha256"],
        "upstream_source_verification_sha256": evidence["source_independent_verification_sha256"],
        "decision_thresholds": protocol["decision_thresholds"],
        "decisions": decisions,
        "training_performed": False,
        "authorization_mutated": False,
        "source_quarantined": False,
        "source_payload_read": False,
        "final_or_test_accessed": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    return {**result, "portfolio_sha256": _digest(result)}
