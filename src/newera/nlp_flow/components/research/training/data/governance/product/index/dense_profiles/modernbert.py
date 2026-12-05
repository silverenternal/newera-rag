"""Pinned, local GTE ModernBERT encoder for the governed record index."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ....runtime.retrieval import LocalE5Embedder
from ....runtime.training_snapshot import artifact_sha256

MODEL_REVISION = "e7f32e3c00f91d699e8c43b53106206bcc72bb22"
MODEL_TREE_SHA256 = "ee72b968ec14f7a9f99a91688cda8cf45b9e39300fd2e4b3f0468d50dbe723b5"
ENCODER_REVISION = f"gte-modernbert-{MODEL_REVISION}+sha256:{MODEL_TREE_SHA256}+cls-bf16-fp32-unit-v1"
DIMENSIONS = 768
MAX_SEQUENCE_TOKENS = 8192
MAX_PADDED_BATCH_TOKENS = 4096


class ModernBertEmbedder(LocalE5Embedder):
    """Use the governed device/host embedding interface with native unprefixed GTE CLS pooling."""

    def __init__(self, model_path: Path, *, device: str = "cuda:0", batch_size: int = 16):
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("ModernBERT embedding batch size must be an integer in [1,64]")
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("ModernBERT embeddings require the pinned local weight and tokenizer tree")

        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = require_rocm_cuda0(torch, device)
        self.batch_size = batch_size
        self.model_revision = ENCODER_REVISION
        self._model = AutoModel.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", reference_compile=False,
        ).to(self.device).eval()
        config = self._model.config
        if (config.model_type, config.hidden_size, config.max_position_embeddings) != (
            "modernbert", DIMENSIONS, MAX_SEQUENCE_TOKENS,
        ):
            raise ValueError("ModernBERT embedding model configuration differs from the pinned profile")
        require_model_on_rocm_cuda0(torch, self._model, name="ModernBERT embeddings")
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("ModernBERT embedding artifact changed while loading")
        self._forward_events: list[tuple[Any, Any]] = []
        self.enable_device_telemetry()
        self._track_device_events = False

    def encode_queries_device(self, texts: list[str]) -> Any:
        return self._encode_device(texts)

    def encode_passages_device(self, texts: list[str]) -> Any:
        return self._encode_device(texts)

    def _encode_device(self, texts: list[str]) -> Any:
        torch = self._torch
        if not texts:
            return torch.empty((0, DIMENSIONS), dtype=torch.float32, device=self.device)
        require_model_on_rocm_cuda0(torch, self._model, name="ModernBERT embeddings")
        if any(not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 8 * 1024 * 1024
               for text in texts):
            raise ValueError("embedding text must contain 1..8 MiB of UTF-8 text")
        encoded = self._tokenizer(texts, padding=False, truncation=False, verbose=False)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        if max(lengths) > MAX_SEQUENCE_TOKENS:
            raise ValueError("text exceeds the registered ModernBERT context; split the source before encoding")
        order = sorted(range(len(texts)), key=lengths.__getitem__)
        vectors = torch.empty((len(texts), DIMENSIONS), dtype=torch.float32, device=self.device)
        offset = 0
        while offset < len(order):
            end = offset + 1
            while (end < len(order) and end - offset < self.batch_size
                   and (end - offset + 1) * lengths[order[end]] <= MAX_PADDED_BATCH_TOKENS):
                end += 1
            positions = order[offset:end]
            batch = [{name: values[index] for name, values in encoded.items()} for index in positions]
            inputs = self._tokenizer.pad(batch, padding=True, return_tensors="pt").to(self.device)
            if any(value.device != self.device for value in inputs.values()):
                raise RuntimeError("ModernBERT embedding inputs left mandatory ROCm cuda:0")
            events = None
            if self._track_device_events:
                events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
                events[0].record()
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state
                pooled = torch.nn.functional.normalize(hidden[:, 0].float(), p=2, dim=1)
                if pooled.device != self.device:
                    raise RuntimeError("ModernBERT embeddings left mandatory ROCm cuda:0")
                vectors.index_copy_(0, torch.tensor(positions, device=self.device), pooled)
            if events is not None:
                events[1].record()
                self._forward_events.append(events)
            self._forward_batches += 1
            self._forward_tokens += sum(lengths[index] for index in positions)
            offset = end
        if not bool(torch.isfinite(vectors).all().item()):
            raise RuntimeError("ModernBERT embeddings contained non-finite values")
        self._forward_windows += len(texts)
        self._forward_examples += len(texts)
        return vectors
