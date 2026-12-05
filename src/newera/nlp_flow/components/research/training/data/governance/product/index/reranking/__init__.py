"""Optional, explicitly selected local GPU rerankers for governed candidates."""

from .cross_encoder import LocalCrossEncoderReranker

__all__ = ["LocalCrossEncoderReranker"]
