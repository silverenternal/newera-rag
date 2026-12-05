"""Compile hash-bound model evaluations into governed data-retrieval needs."""

from .compiler import compile_training_need, verify_training_need_plan
from .capability_request import compile_capability_request, verify_capability_request
from .metrics import MetricObservation, MetricSpec
from .hf_observer import (
    evaluate_and_record_hf_causal_lm,
    evaluate_hf_causal_lm,
    write_hf_evaluation_metrics,
)
from .hf_batch import collate_governed_hf_batch
from .requests import compile_failure_signatures, verify_training_data_request
from .scoring import score_training_windows
from .selection import select_budgeted_teaching_bundles
from .state_events import (
    TrainingStateEvent,
    validate_training_state_history,
    verify_state_event_plan_binding,
)
from .supply import (
    build_demand_supply_cards,
    build_demand_supply_cards_from_snapshot,
    evaluate_python_window_task_support,
    risk_coverage_curve,
    verify_demand_supply_recovery_plan,
    verify_python_window_task_support_receipt,
)
from .delivery import (
    compile_state_conditioned_training_snapshot,
    compile_state_conditioned_training_snapshot_from_state_history,
    register_state_conditioned_training_plan,
    verify_demand_snapshot_binding,
)
from .retrieval import retrieve_training_demand_candidates
from .support_eval import score_task_support_rankings, score_teaching_evidence_bundles
from .lineage import compile_capability_lineage_view, compare_capability_lineage_at_valid_times

__all__ = [
    "compile_state_conditioned_training_snapshot",
    "compile_state_conditioned_training_snapshot_from_state_history",
    "compile_capability_request",
    "compile_capability_lineage_view",
    "compare_capability_lineage_at_valid_times",
    "compile_training_need",
    "MetricObservation",
    "MetricSpec",
    "evaluate_hf_causal_lm",
    "collate_governed_hf_batch",
    "evaluate_and_record_hf_causal_lm",
    "write_hf_evaluation_metrics",
    "compile_failure_signatures",
    "score_training_windows",
    "select_budgeted_teaching_bundles",
    "TrainingStateEvent",
    "validate_training_state_history",
    "verify_state_event_plan_binding",
    "build_demand_supply_cards",
    "build_demand_supply_cards_from_snapshot",
    "risk_coverage_curve",
    "verify_demand_supply_recovery_plan",
    "evaluate_python_window_task_support",
    "verify_python_window_task_support_receipt",
    "register_state_conditioned_training_plan",
    "retrieve_training_demand_candidates",
    "score_task_support_rankings",
    "score_teaching_evidence_bundles",
    "verify_demand_snapshot_binding",
    "verify_capability_request",
    "verify_training_need_plan",
    "verify_training_data_request",
]
