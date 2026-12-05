"""Evidence-aligned, content-addressed windows for governed training."""

from .compiler import TrainingWindow, build_training_windows
from .delivery import (
    SELECTION_POLICY,
    compile_budgeted_teaching_delivery,
    compile_train_delivery,
    preview_budgeted_teaching_delivery,
    preview_graph_guided_teaching_delivery,
    verify_train_delivery,
)
from .rag5_adapter import RAG5WindowDelivery, RAG5WindowLease

__all__ = [
    "SELECTION_POLICY", "TrainingWindow", "build_training_windows",
    "RAG5WindowDelivery", "RAG5WindowLease", "compile_budgeted_teaching_delivery", "compile_train_delivery",
    "preview_budgeted_teaching_delivery",
    "preview_graph_guided_teaching_delivery",
    "verify_train_delivery",
]
