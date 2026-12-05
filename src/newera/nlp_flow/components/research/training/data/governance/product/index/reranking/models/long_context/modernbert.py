"""Pinned ModernBERT cross-encoder for scoreable long evidence."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ......runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ......runtime.training_snapshot import artifact_sha256
from ...cross_encoder import LocalCrossEncoderReranker

MODEL_ID = "Alibaba-NLP/gte-reranker-modernbert-base"
MODEL_REVISION = "f7481e6055501a30fb19d090657df9ec1f79ab2c"
MODEL_TREE_SHA256 = "7d87cd3701bffc122eca4a1f8e0e358b16d130e35e7dd2deb45bc8bcd6feddf6"
LONG_SEQUENCE_TOKENS = 1024


class ModernBertCrossEncoderReranker(LocalCrossEncoderReranker):
    """Score the existing admitted evidence pairs with a larger context budget."""

    def __init__(
        self, model_directory: Path, *, batch_size: int = 8, max_candidates: int = 24,
        timeout_seconds: float = 15.0,
    ) -> None:
        if type(batch_size) is not int or not 1 <= batch_size <= 8:
            raise ValueError("ModernBERT batch size must be an integer in [1,8]")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 24:
            raise ValueError("ModernBERT candidate limit must be an integer in [1,24]")
        if (type(timeout_seconds) not in {int, float} or not math.isfinite(float(timeout_seconds))
                or not 0 < timeout_seconds <= 15):
            raise ValueError("ModernBERT timeout must be in (0,15] seconds")
        model_directory = Path(model_directory)
        if model_directory.is_symlink() or not model_directory.is_dir():
            raise ValueError("ModernBERT requires a local non-symlink model directory")
        if artifact_sha256(model_directory) != MODEL_TREE_SHA256:
            raise PermissionError("ModernBERT requires the exact registered weight and tokenizer tree")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = require_rocm_cuda0(torch, "cuda:0")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", reference_compile=False,
        ).to(self.device).eval()
        model_config = self.model.config
        if (model_config.model_type != "modernbert" or model_config.num_labels != 1
                or model_config.max_position_embeddings < LONG_SEQUENCE_TOKENS):
            raise ValueError("ModernBERT must expose one relevance logit over the registered context")
        require_model_on_rocm_cuda0(torch, self.model, name="ModernBERT cross-encoder")
        if any(parameter.dtype != torch.bfloat16 for parameter in self.model.parameters()):
            raise RuntimeError("ModernBERT must load the registered BF16 parameters")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_directory, local_files_only=True, trust_remote_code=False,
        )
        if artifact_sha256(model_directory) != MODEL_TREE_SHA256:
            raise PermissionError("ModernBERT artifact changed while loading")
        self.model_directory = model_directory.resolve(strict=True)
        self.model_id = MODEL_ID
        self.revision = MODEL_REVISION
        self.model_tree_sha256 = MODEL_TREE_SHA256
        self.batch_size = batch_size
        self.max_sequence_length = LONG_SEQUENCE_TOKENS
        self.max_candidates = max_candidates
        self.timeout_seconds = float(timeout_seconds)
        self.score_semantics = "raw_gte_modernbert_bf16_1024_relevance_logit_higher_is_better"
        self.supported_query_languages = ("en",)

    @classmethod
    def from_registration(
        cls, model_directory: Path, registration_path: Path,
    ) -> "ModernBertCrossEncoderReranker":
        import json

        if registration_path.is_symlink() or not registration_path.is_file():
            raise ValueError("ModernBERT registration must be a regular file")
        config = json.loads(registration_path.read_bytes())
        if (config.get("schema") != "newera-gte-modernbert-reranker-v1" or config.get("status") != "enabled"
                or config.get("model_id") != MODEL_ID or config.get("revision") != MODEL_REVISION
                or config.get("model_tree_sha256") != MODEL_TREE_SHA256 or config.get("device") != "cuda:0"
                or config.get("max_sequence_tokens") != LONG_SEQUENCE_TOKENS or config.get("cpu_fallback") is not False):
            raise PermissionError("registration must enable the exact ROCm ModernBERT profile")
        return cls(model_directory)

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        if query_language != "en":
            raise PermissionError("the registered ModernBERT reranker supports English queries only")
        pairs = self._pairs(query, candidates, self.max_candidates)
        positions = sorted(range(len(pairs)), key=lambda index: len(pairs[index][1]))
        return super().score_query_candidates(
            query, [candidates[index] for index in positions], query_language=query_language,
        )
