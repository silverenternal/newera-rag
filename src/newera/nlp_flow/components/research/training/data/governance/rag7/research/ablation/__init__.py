"""Matched GPU-only model ablations for the RAG7 research controller."""

from .models import RAG7OrdinaryTransformerBaseline, build_gpu_ordinary_transformer_baseline

__all__ = ["RAG7OrdinaryTransformerBaseline", "build_gpu_ordinary_transformer_baseline"]
