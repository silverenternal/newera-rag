"""A pinned English DeBERTa reranker using the same evidence path as MiniLM."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from .....runtime.training_snapshot import artifact_sha256
from ..cross_encoder import LocalCrossEncoderReranker

MODEL_ID = "mixedbread-ai/mxbai-rerank-xsmall-v1"
MODEL_REVISION = "b5c6e9da73abc3711f593f705371cdbe9e0fe422"
MODEL_TREE_SHA256 = "3cc6f7f024585bf049e236b591376fda55e0048ee0b21caced67d5266a509201"


class MixedbreadCrossEncoderReranker(LocalCrossEncoderReranker):
    """Score the same bounded evidence pairs with a verified DeBERTa artifact."""

    def __init__(
        self, model_directory: Path, *, batch_size: int = 16, max_candidates: int = 100,
        timeout_seconds: float = 15.0,
    ) -> None:
        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise ValueError("Mixedbread batch size must be an integer in [1,16]")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
            raise ValueError("Mixedbread candidate limit must be an integer in [1,100]")
        if (type(timeout_seconds) not in {int, float} or not math.isfinite(float(timeout_seconds))
                or not 0 < timeout_seconds <= 15):
            raise ValueError("Mixedbread timeout must be in (0,15] seconds")
        model_directory = Path(model_directory)
        if model_directory.is_symlink() or not model_directory.is_dir():
            raise ValueError("Mixedbread requires a local non-symlink model directory")
        if artifact_sha256(model_directory) != MODEL_TREE_SHA256:
            raise PermissionError("Mixedbread artifact differs from the fixed model and tokenizer tree")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = require_rocm_cuda0(torch, "cuda:0")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float16,
        ).to(self.device).eval()
        if self.model.config.model_type != "deberta-v2" or self.model.config.num_labels != 1:
            raise ValueError("Mixedbread must expose the registered DeBERTa relevance logit")
        require_model_on_rocm_cuda0(torch, self.model, name="Mixedbread cross-encoder")
        if any(parameter.dtype != torch.float16 for parameter in self.model.parameters()):
            raise RuntimeError("Mixedbread must load the registered FP16 parameters")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_directory, local_files_only=True, trust_remote_code=False,
        )
        if artifact_sha256(model_directory) != MODEL_TREE_SHA256:
            raise PermissionError("Mixedbread artifact changed while loading")
        self.model_directory = model_directory.resolve(strict=True)
        self.model_id = MODEL_ID
        self.revision = MODEL_REVISION
        self.model_tree_sha256 = MODEL_TREE_SHA256
        self.batch_size = batch_size
        self.max_sequence_length = 512
        self.max_candidates = max_candidates
        self.timeout_seconds = float(timeout_seconds)
        self.score_semantics = "raw_mxbai_xsmall_fp16_relevance_logit_higher_is_better"
        self.supported_query_languages = ("en",)

    @classmethod
    def from_registration(
        cls, model_directory: Path, registration_path: Path,
    ) -> "MixedbreadCrossEncoderReranker":
        """Load the candidate only from a matching explicit reranker registration."""
        if registration_path.is_symlink() or not registration_path.is_file():
            raise ValueError("Mixedbread registration must be a regular file")
        config = json.loads(registration_path.read_bytes())
        if (config.get("schema") != "newera-mxbai-xsmall-reranker-v1" or config.get("status") != "enabled"
                or config.get("model_id") != MODEL_ID or config.get("revision") != MODEL_REVISION
                or config.get("model_tree_sha256") != MODEL_TREE_SHA256 or config.get("device") != "cuda:0"
                or config.get("cpu_fallback") is not False):
            raise PermissionError("Mixedbread registration does not enable the exact ROCm model")
        return cls(model_directory)

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language not in self.supported_query_languages:
            raise PermissionError("the registered Mixedbread reranker supports English queries only")
        pairs = self._pairs(query, candidates, self.max_candidates)
        # Group similar lengths so short pairs avoid padding to the longest evidence.
        positions = sorted(range(len(pairs)), key=lambda index: len(pairs[index][1]))
        return super().score_query_candidates(query, [candidates[index] for index in positions],
                                              query_language=query_language)
