"""Route an experiment design using independently simulated power evidence."""
from __future__ import annotations

from typing import Any, Mapping


def compile_power_calibration_route(
    calibration: Mapping[str, Any],
    *,
    target_power: float,
    alpha: float,
    type_i_tolerance: float,
    protected_precision_probability: float,
    maximum_half_width: float,
    maximum_units_per_cell: int,
    gpu_seconds_budget: float,
    gpu_seconds_per_unit: float,
) -> dict[str, Any]:
    """Fail closed when nominal sample-size assumptions fail stress calibration.

    A passing synthetic calibration only certifies the frozen generator grid. It
    never authenticates a real variance estimate, candidate pool, or GPU grant.
    """
    if calibration.get("schema_version") != "newera-rag7-power-calibration-input-v1":
        raise ValueError("unsupported power-calibration input")
    power_scenarios = calibration.get("power_scenarios")
    null_rows = calibration.get("null_scenarios")
    precision_rows = calibration.get("protected_precision")
    if not isinstance(power_scenarios, list) or not power_scenarios:
        raise ValueError("power calibration requires nonempty alternative worlds")
    if not isinstance(null_rows, list) or not null_rows:
        raise ValueError("power calibration requires a null world")
    if not isinstance(precision_rows, list) or not precision_rows:
        raise ValueError("power calibration requires protected-metric precision results")

    candidates = sorted({int(row["units_per_cell"]) for row in power_scenarios})
    required: int | None = None
    statistically_adequate: int | None = None
    candidate_audits = []
    for units in candidates:
        alternatives = [row for row in power_scenarios if row["units_per_cell"] == units]
        nulls = [row for row in null_rows if row["units_per_cell"] == units]
        precision = next((row for row in precision_rows if row["units_per_cell"] == units), None)
        worst_power_lower = min(float(row["power_ci95"][0]) for row in alternatives)
        worst_type_i_upper = max(float(row["type_i_ci95"][1]) for row in nulls)
        precision_lower = float(precision["success_ci95"][0]) if precision else 0.0
        precision_p90 = float(precision["maximum_half_width_p90"]) if precision else float("inf")
        estimated_gpu_seconds = units * gpu_seconds_per_unit
        checks = {
            "power_lower_bound": worst_power_lower >= target_power,
            "type_i_upper_bound": worst_type_i_upper <= alpha + type_i_tolerance,
            "protected_precision_probability": precision_lower >= protected_precision_probability,
            "protected_half_width": precision_p90 <= maximum_half_width,
            "candidate_capacity": units <= maximum_units_per_cell,
            "gpu_budget": estimated_gpu_seconds <= gpu_seconds_budget,
        }
        statistical_gates = all(checks[key] for key in (
            "power_lower_bound", "type_i_upper_bound", "protected_precision_probability", "protected_half_width",
        ))
        if statistical_gates and statistically_adequate is None:
            statistically_adequate = units
        candidate_audits.append({
            "units_per_cell": units,
            "worst_power_lower_ci95": worst_power_lower,
            "worst_type_i_upper_ci95": worst_type_i_upper,
            "protected_precision_success_lower_ci95": precision_lower,
            "maximum_protected_half_width_p90": precision_p90,
            "estimated_gpu_seconds": estimated_gpu_seconds,
            "checks": checks,
            "feasible": all(checks.values()),
        })
        if all(checks.values()) and required is None:
            required = units

    if required is None:
        largest = candidate_audits[-1]
        suggested_units = statistically_adequate or max(maximum_units_per_cell + 1, int(largest["units_per_cell"]))
        required_gpu_seconds = suggested_units * gpu_seconds_per_unit
        route = "request_variance_capacity_and_gpu_evidence"
        capacity_shortfall = max(0, suggested_units - maximum_units_per_cell)
        gpu_shortfall = max(0.0, required_gpu_seconds - gpu_seconds_budget)
        reason = "no tested design is operationally feasible under current candidate capacity and GPU budget"
        if statistically_adequate is None:
            reason = "no tested design meets all statistical calibration gates; collect variance/evaluation evidence or extend the tested grid"
        demand = {
            "minimum_candidate_units_per_cell_to_evaluate": suggested_units,
            "current_candidate_capacity_per_cell": maximum_units_per_cell,
            "additional_units_per_cell": capacity_shortfall,
            "estimated_gpu_seconds_at_requested_capacity": required_gpu_seconds,
            "additional_gpu_seconds_over_budget": gpu_shortfall,
            "variance_evidence_required": True,
            "reason": reason,
        }
    else:
        route = "synthetic_calibration_pass_requires_live_evidence_recheck"
        demand = None
    return {
        "schema_version": "newera-rag7-power-calibration-route-v1",
        "route": route,
        "required_units_per_cell": required,
        "target_power": target_power,
        "familywise_alpha": alpha,
        "candidate_audits": candidate_audits,
        "demand": demand,
        "synthetic_only": True,
        "live_execution_authorized": False,
    }
