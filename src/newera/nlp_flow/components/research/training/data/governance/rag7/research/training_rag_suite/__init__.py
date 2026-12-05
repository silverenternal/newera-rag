"""Versioned registration contracts for training-data RAG capability suites."""

from .contract import TrainingRAGSuiteRegistration, validate_training_rag_suite

__all__ = ["TrainingRAGSuiteRegistration", "validate_training_rag_suite"]
