"""Open-world demand/supply diagnostics and calibrated abstention summaries."""

from .cards import (
    build_demand_supply_cards,
    build_demand_supply_cards_from_snapshot,
    risk_coverage_curve,
    verify_demand_supply_recovery_plan,
)
from .program_oracle import (
    evaluate_python_window_task_support,
    registered_python_task_functions,
    verify_python_window_task_support_receipt,
)
from .graph_teaching import assemble_graph_teaching_inputs

__all__ = [
    "build_demand_supply_cards",
    "build_demand_supply_cards_from_snapshot",
    "risk_coverage_curve",
    "verify_demand_supply_recovery_plan",
    "evaluate_python_window_task_support",
    "registered_python_task_functions",
    "verify_python_window_task_support_receipt",
    "assemble_graph_teaching_inputs",
]
