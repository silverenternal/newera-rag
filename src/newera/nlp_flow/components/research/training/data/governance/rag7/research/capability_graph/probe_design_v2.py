"""Improve no-go evidence demands for governed intervention probe designs."""
from __future__ import annotations

from typing import Any

from .probe_design import compile_intervention_probe_design


def compile_intervention_probe_design_v2(**kwargs: Any) -> dict[str, Any]:
    """Return design-specific ambiguity when all safe probes miss a gate.

    v1 unions unresolved hypothesis pairs across every candidate, including
    deliberately weak controls. v2 binds the demand to the best feasible safe
    design so it does not imply that a pair is unresolved under every design.
    """
    result = compile_intervention_probe_design(**kwargs)
    result["schema_version"] = "newera-rag7-governed-intervention-probe-v2"
    if result["status"] == "request_more_evidence":
        scored = result["scored_designs"]
        if scored:
            best = min(scored, key=lambda row: (
                -row["minimum_pairwise_bhattacharyya_distance"],
                -row["expected_information_gain_nats"] / max(row["estimated_gpu_seconds"], 1e-12),
                row["estimated_gpu_seconds"],
                row["design_id"],
            ))
            demand = result["evidence_demand"]
            demand["best_feasible_design_id"] = best["design_id"]
            demand["best_feasible_minimum_pairwise_separation"] = (
                best["minimum_pairwise_bhattacharyya_distance"]
            )
            demand["best_feasible_expected_information_gain_nats"] = (
                best["expected_information_gain_nats"]
            )
            demand["unresolved_hypothesis_pairs"] = [
                {"hypothesis_a": row["hypothesis_a"], "hypothesis_b": row["hypothesis_b"]}
                for row in best["least_separable_hypothesis_pairs"]
            ]
        else:
            result["evidence_demand"]["best_feasible_design_id"] = None
            result["evidence_demand"]["best_feasible_minimum_pairwise_separation"] = None
            result["evidence_demand"]["best_feasible_expected_information_gain_nats"] = None
            result["evidence_demand"]["unresolved_hypothesis_pairs"] = []
    return result
