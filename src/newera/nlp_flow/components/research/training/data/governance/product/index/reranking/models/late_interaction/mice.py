"""Pinned MICE-P adapter with independent document and query caches on ROCm."""

from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from ......runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ......runtime.training_snapshot import artifact_sha256

MODEL_REVISION = "8a91ae7638b7f2d047687345b434491904234e41"
MODEL_TREE_SHA256 = "94b313a93fae7c8d6b2ee747fa7c5682714d04892213515a5a022467de036d1d"
DIMENSIONS = 128
DOCUMENT_WINDOW = 768
QUERY_CONTEXT = 512


class CachedMiceReranker:
    """Use the publisher's pinned contextualization and interaction modules."""

    def __init__(self, model_path: Path, *, device: str = "cuda:0"):
        import torch
        import transformers
        from transformers import AutoTokenizer

        self.device = require_rocm_cuda0(torch, device)
        if transformers.__version__ != "5.8.1":
            raise RuntimeError("MICE-P requires the isolated Transformers 5.8.1 runtime")
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("MICE-P requires the exact local weight, tokenizer, and implementation tree")
        name = f"_newera_mice_{MODEL_REVISION}"
        module = sys.modules.get(name)
        if module is None:
            implementation = model_path / "modernbert_hf.py"
            module = ModuleType(name)
            module.__file__ = str(implementation)
            sys.modules[name] = module
            try:
                exec(compile(implementation.read_bytes(), str(implementation), "exec"), vars(module))
            except BaseException:
                del sys.modules[name]
                raise
        self._module = module
        self.model = module.ModernBertMiceForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(self.device).eval()
        if (self.model.config.doc_bottleneck_dim != DIMENSIONS or not self.model.config.use_cross_attn
                or len(self.model.top_layers) != 4 or self.model.adapter is not None):
            raise RuntimeError("MICE-P checkpoint does not support the registered cache semantics")
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        require_model_on_rocm_cuda0(torch, self.model, name="MICE-P")
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("MICE-P snapshot changed during initialization")

    def encode_documents(self, texts: list[str]) -> tuple[list[list[np.ndarray]], float]:
        """Contextualize every document window once and store only compressed token states."""
        import torch

        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("MICE-P requires complete nonempty evidence")
        encoded = self._tokenizer(
            texts, truncation=True, max_length=DOCUMENT_WINDOW, stride=96, return_overflowing_tokens=True,
        )
        inputs = encoded["input_ids"]
        owners = encoded["overflow_to_sample_mapping"]
        order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
        windows = [[] for _ in texts]
        gpu_ms = 0.0
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for offset in range(0, len(order), 16):
            indices = order[offset:offset + 16]
            batch = self._tokenizer.pad([{"input_ids": inputs[index]} for index in indices],
                                        padding=True, return_tensors="pt").to(self.device)
            start.record()
            with torch.inference_mode():
                hidden, _ = self.model.encode_documents(batch.input_ids, batch.attention_mask)
            stop.record()
            if hidden.device != self.device or hidden.shape[2] != DIMENSIONS:
                raise RuntimeError("MICE-P document cache left its mandatory ROCm bottleneck")
            stored = hidden.to(torch.float16).cpu().numpy()
            stop.synchronize()
            gpu_ms += start.elapsed_time(stop)
            for position, index in enumerate(indices):
                windows[owners[index]].append(stored[position, :len(inputs[index])].copy())
        if gpu_ms <= 0 or any(not group for group in windows):
            raise RuntimeError("MICE-P document indexing did not cover every chunk on ROCm")
        return windows, gpu_ms

    def score_query(self, query: str, windows: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """Reuse one encoded query across all cached evidence windows."""
        import torch

        batch = self._tokenizer([query], truncation=False, return_tensors="pt").to(self.device)
        if not 1 <= batch.input_ids.shape[1] <= QUERY_CONTEXT or not windows:
            raise ValueError("MICE-P requires a bounded query and an admitted document bank")
        if any(item.ndim != 2 or item.shape[1] != DIMENSIONS or item.dtype != np.float16
               or not 1 <= len(item) <= DOCUMENT_WINDOW for item in windows):
            raise ValueError("MICE-P cache has invalid token dimensions")
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            query_hidden, positions = self.model._forward_bottom(batch.input_ids, mask=batch.attention_mask)
            query_attn = self._module.create_bidirectional_mask(
                config=self.model.config, inputs_embeds=query_hidden, attention_mask=batch.attention_mask,
            )
            local_attn = self._module.create_sliding_window_mask(
                query_mask=batch.attention_mask, local_attention=self.model.config.local_attention,
            )
            order = sorted(range(len(windows)), key=lambda index: len(windows[index]))
            scores = torch.empty(len(windows), dtype=torch.float32, device=self.device)
            for offset in range(0, len(order), 32):
                indices = order[offset:offset + 32]
                lengths = [len(windows[index]) for index in indices]
                padded = np.zeros((len(indices), max(lengths), DIMENSIONS), dtype=np.float16)
                for row, index in enumerate(indices):
                    padded[row, :lengths[row]] = windows[index]
                compressed = torch.from_numpy(padded).to(self.device, dtype=torch.bfloat16)
                document = self.model.doc_decompress(compressed)
                document_mask = (torch.arange(padded.shape[1], device=self.device)[None, :]
                                 < torch.tensor(lengths, device=self.device)[:, None])
                hidden = query_hidden.expand(len(indices), -1, -1)
                query_mask = batch.attention_mask.expand(len(indices), -1)
                for layer_no, layer in enumerate(self.model.top_layers):
                    hidden = layer(
                        hidden, document, q_mask=query_mask, d_mask=document_mask.long(),
                        q_attn_mask=query_attn, q_sw_attn_mask=local_attn,
                        q_position_embeddings=positions, is_last_layer=(layer_no == 3),
                    )
                output = self.model.output_modules({"sentence_embedding": hidden[:, 0]})["scores"]
                if output.device != self.device or output.numel() != len(indices):
                    raise RuntimeError("MICE-P interaction logits left mandatory ROCm")
                scores.index_copy_(0, torch.tensor(indices, device=self.device), output.reshape(-1).float())
        stop.record()
        stop.synchronize()
        elapsed = start.elapsed_time(stop)
        if elapsed <= 0 or not bool(torch.isfinite(scores).all().item()):
            raise RuntimeError("MICE-P produced nonfinite scores or no measured GPU execution")
        return scores.cpu().numpy(), elapsed
