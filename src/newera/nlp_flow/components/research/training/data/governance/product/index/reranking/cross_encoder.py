"""Hash-pinned local Transformers cross-encoder with a hard ROCm-only route."""
from __future__ import annotations

import math
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

from ....runtime.training_snapshot import artifact_sha256
from ....runtime.gpu import require_model_on_rocm_cuda0


_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
_MODEL_REVISION = "f130f2b05c9b70e021b4833afe43c6993e2c7563"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class LocalCrossEncoderReranker:
    """Score at most 100 already-authorized record candidates on ROCm cuda:0.

    Scores are raw MS MARCO relevance logits. They are meaningful for ordering
    candidates within one query and must not be interpreted as probabilities or
    compared across unrelated queries.
    """

    def __init__(
        self,
        model_directory: Path,
        *,
        expected_tree_sha256: str,
        model_id: str = _MODEL_ID,
        revision: str = _MODEL_REVISION,
        batch_size: int = 8,
        max_sequence_length: int = 512,
        max_candidates: int = 100,
        timeout_seconds: float = 15.0,
    ) -> None:
        if model_id != _MODEL_ID or revision != _MODEL_REVISION:
            raise PermissionError("reranker must use the registered MiniLM-L6-v2 model and immutable revision")
        if not isinstance(expected_tree_sha256, str) or _SHA256.fullmatch(expected_tree_sha256) is None:
            raise ValueError("reranker model tree requires a lowercase SHA-256 digest")
        for field, value, upper in (("batch_size", batch_size, 16),
                                    ("max_sequence_length", max_sequence_length, 512),
                                    ("max_candidates", max_candidates, 100)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
                raise ValueError(f"{field} must be an integer in [1,{upper}]")
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(float(timeout_seconds)) or not 0 < timeout_seconds <= 120):
            raise ValueError("timeout_seconds must be finite and in (0,120]")
        model_directory = Path(model_directory)
        if model_directory.is_symlink() or not model_directory.is_dir():
            raise ValueError("reranker must be loaded from a local non-symlink model directory")
        observed = artifact_sha256(model_directory)
        if observed != expected_tree_sha256:
            raise PermissionError("local reranker bytes differ from the registered model tree SHA-256")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if torch.version.hip is None or not torch.cuda.is_available():
            raise RuntimeError("reranking requires the installed ROCm PyTorch runtime; CPU fallback is disabled")
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_directory), local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_directory), local_files_only=True, trust_remote_code=False,
            use_safetensors=True,
        )
        if int(getattr(self.model.config, "num_labels", 0)) != 1:
            raise ValueError("registered MiniLM reranker must expose exactly one relevance logit")
        self.model.to(self.device)
        require_model_on_rocm_cuda0(torch, self.model, name="local cross-encoder reranker")
        if artifact_sha256(model_directory) != expected_tree_sha256:
            raise RuntimeError("reranker model directory changed while loading")
        self.model_directory = model_directory.resolve(strict=True)
        self.model_id = model_id
        self.revision = revision
        self.model_tree_sha256 = observed
        self.batch_size = batch_size
        self.max_sequence_length = max_sequence_length
        self.max_candidates = max_candidates
        self.timeout_seconds = float(timeout_seconds)
        self.score_semantics = "raw_ms_marco_relevance_logit_higher_is_better"
        self.supported_query_languages = ("en",)

    @classmethod
    def from_registration(cls, model_directory: Path, registration_path: Path) -> "LocalCrossEncoderReranker":
        """Load only an explicitly enabled registration bound to exact model bytes.

        A disabled registration is rejected before importing Torch, loading
        model files, or initializing a GPU. Enabling remains a reviewed product
        decision after the registered development evaluation has passed.
        """
        registration_path = Path(registration_path)
        if registration_path.is_symlink() or not registration_path.is_file():
            raise ValueError("reranker registration must be a regular non-symlink file")
        try:
            registration = json.loads(registration_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("reranker registration must contain readable UTF-8 JSON") from error
        if not isinstance(registration, dict) or set(registration) != {
            "schema_version", "registration_id", "status", "model", "limits", "research_basis",
        }:
            raise ValueError("reranker registration does not match the versioned product contract")
        if registration["schema_version"] != "newera-local-reranker-registration-v1":
            raise ValueError("unsupported reranker registration schema")
        if registration["status"] != "enabled":
            raise PermissionError("reranker registration is disabled pending local artifact and development evaluation")
        model = registration["model"]
        expected_model_fields = {
            "model_id", "revision", "license", "architecture", "expected_num_labels", "score_semantics",
            "supported_query_languages", "local_files_only", "trust_remote_code", "use_safetensors",
            "device", "cpu_fallback", "local_tree_sha256",
        }
        if not isinstance(model, dict) or set(model) != expected_model_fields:
            raise ValueError("reranker model registration is incomplete")
        if (model["model_id"] != _MODEL_ID or model["revision"] != _MODEL_REVISION
                or model["license"] != "apache-2.0"
                or model["architecture"] != "AutoModelForSequenceClassification"
                or model["expected_num_labels"] != 1
                or model["score_semantics"] != "raw_ms_marco_relevance_logit_higher_is_better"
                or model["supported_query_languages"] != ["en"]
                or model["local_files_only"] is not True
                or model["trust_remote_code"] is not False
                or model["use_safetensors"] is not True
                or model["device"] != "ROCm cuda:0"
                or model["cpu_fallback"] is not False):
            raise PermissionError("reranker registration differs from the pinned model/device contract")
        expected_tree = model["local_tree_sha256"]
        if not isinstance(expected_tree, str) or _SHA256.fullmatch(expected_tree) is None:
            raise PermissionError("enabled reranker registration must bind its local model tree SHA-256")
        model_directory = Path(model_directory)
        if model_directory.is_symlink() or not model_directory.is_dir():
            raise ValueError("reranker must be loaded from a local non-symlink model directory")
        if artifact_sha256(model_directory) != expected_tree:
            raise PermissionError("enabled reranker model tree SHA-256 does not match the registration")
        limits = registration["limits"]
        limit_fields = {
            "maximum_candidates", "maximum_batch_size", "maximum_sequence_length", "maximum_query_characters",
            "maximum_evidence_chunks_per_record", "maximum_characters_per_evidence_chunk",
            "query_timeout_seconds",
        }
        if not isinstance(limits, dict) or set(limits) != limit_fields:
            raise ValueError("reranker resource registration is incomplete")
        if (limits["maximum_candidates"] != 100 or limits["maximum_batch_size"] > 16
                or limits["maximum_sequence_length"] > 512 or limits["maximum_query_characters"] != 16384
                or limits["maximum_evidence_chunks_per_record"] != 3
                or limits["maximum_characters_per_evidence_chunk"] != 4096
                or not isinstance(limits["query_timeout_seconds"], (int, float))
                or not 0 < limits["query_timeout_seconds"] <= 15):
            raise PermissionError("reranker limits exceed the reviewed local resource envelope")
        return cls(
            model_directory,
            expected_tree_sha256=expected_tree,
            model_id=model["model_id"],
            revision=model["revision"],
            batch_size=limits["maximum_batch_size"],
            max_sequence_length=limits["maximum_sequence_length"],
            max_candidates=limits["maximum_candidates"],
            timeout_seconds=float(limits["query_timeout_seconds"]),
        )

    @staticmethod
    def _pairs(query: str, candidates: Sequence[Mapping[str, Any]], maximum: int) -> list[tuple[str, str]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 16_384:
            raise ValueError("reranker query must be nonempty and at most 16384 characters")
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            raise TypeError("reranker candidates must be a sequence")
        if len(candidates) > maximum:
            raise ValueError("reranker candidate set exceeds its registered top-100 bound")
        seen: set[str] = set()
        pairs: list[tuple[str, str]] = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise TypeError("reranker candidate must be a mapping")
            record_id = candidate.get("record_stable_id")
            evidence = candidate.get("evidence_hits")
            if not isinstance(record_id, str) or not record_id or record_id in seen:
                raise ValueError("reranker candidates require unique stable record identities")
            if not isinstance(evidence, list) or not evidence:
                raise PermissionError("reranker candidate requires source-bound evidence text")
            seen.add(record_id)
            chunks = []
            for hit in evidence[:3]:
                content = hit.get("content") if isinstance(hit, Mapping) else None
                if not isinstance(content, str) or not content:
                    raise PermissionError("reranker evidence hit is missing source text")
                chunks.append(content[:4096])
            pairs.append((query, "\n\n".join(chunks)))
        return pairs

    def score_query_candidates(
        self, query: str, candidates: Sequence[Mapping[str, Any]], *, query_language: str,
    ) -> list[dict[str, Any]]:
        """Return a scored permutation; failures propagate and never switch device/model."""
        import torch

        if query_language not in self.supported_query_languages:
            raise PermissionError("the registered MS MARCO reranker supports English queries only")
        pairs = self._pairs(query, candidates, self.max_candidates)
        if not pairs:
            return []
        device = require_model_on_rocm_cuda0(torch, self.model, name="local cross-encoder reranker")
        output: list[tuple[float, dict[str, Any]]] = []
        started = time.monotonic()
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.inference_mode():
                for offset in range(0, len(pairs), self.batch_size):
                    batch_pairs = pairs[offset:offset + self.batch_size]
                    encoded = self.tokenizer(
                        [pair[0] for pair in batch_pairs], [pair[1] for pair in batch_pairs],
                        padding=True, truncation=True, max_length=self.max_sequence_length,
                        return_tensors="pt",
                    )
                    encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                    if any(tensor.device != device for tensor in encoded.values()):
                        raise RuntimeError("reranker input tensors escaped ROCm cuda:0")
                    logits = self.model(**encoded).logits
                    if (not torch.is_tensor(logits) or logits.device != device
                            or logits.ndim != 2 or logits.shape != (len(batch_pairs), 1)):
                        raise RuntimeError("reranker must return one relevance logit per candidate on cuda:0")
                    scores = logits[:, 0].float()
                    if not bool(torch.isfinite(scores).all().item()):
                        raise FloatingPointError("reranker produced nonfinite relevance scores")
                    torch.cuda.synchronize(device)
                    elapsed = time.monotonic() - started
                    if elapsed > self.timeout_seconds:
                        raise TimeoutError("reranker exceeded its registered query latency budget")
                    for score, candidate in zip(scores.detach().cpu().tolist(),
                                                candidates[offset:offset + self.batch_size], strict=True):
                        output.append((float(score), dict(candidate)))
        finally:
            self.model.train(was_training)
        if time.monotonic() - started > self.timeout_seconds:
            raise TimeoutError("reranker exceeded its registered query latency budget")
        output.sort(key=lambda row: (-row[0], row[1]["record_stable_id"]))
        return [
            {**candidate, "reranker_score": score, "reranker_rank": rank,
             "reranker_model_id": self.model_id, "reranker_revision": self.revision,
             "reranker_model_tree_sha256": self.model_tree_sha256,
             "reranker_score_semantics": self.score_semantics,
             "reranker_supported_query_languages": "en"}
            for rank, (score, candidate) in enumerate(output, start=1)
        ]

    @property
    def receipt_binding(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "model_tree_sha256": self.model_tree_sha256,
            "score_semantics": self.score_semantics,
            "supported_query_languages": "en",
        }
