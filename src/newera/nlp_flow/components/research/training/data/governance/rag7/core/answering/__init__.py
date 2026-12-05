"""Claim-aligned, deterministic answer rendering for governed RAG."""

from .rendering import render_grounded_answer, verify_rendered_answer

__all__ = ["render_grounded_answer", "verify_rendered_answer"]
