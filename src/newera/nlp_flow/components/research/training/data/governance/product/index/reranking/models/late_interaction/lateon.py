"""Pinned LateOn token encoder and bounded exact ROCm MaxSim."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ......runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ......runtime.retrieval import _window_spans
from ......runtime.training_snapshot import artifact_sha256

MODEL_REVISION = "62911e105059585d244384c7d17826e35f669c17"
MODEL_TREE_SHA256 = "d7fe6eb85c58fcc2ae68fbc97ccac54fccb4331bd813671f6fc4d4d84b5cbca0"
TOKEN_DIMENSIONS = 128
MAX_CONTEXT_TOKENS = 2048
MAX_PADDED_TOKENS = 4096
MAX_INPUT_TOKENS = 8192
MAX_PACKED_TOKENS = 16384


class LateOnEncoder:
    """Run the published ModernBERT backbone and three residual projections offline."""

    def __init__(self, model_path: Path, *, device: str = "cuda:0"):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = require_rocm_cuda0(torch, device)
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("LateOn requires the pinned model and projection weights")
        self._model = AutoModel.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa", reference_compile=False,
        ).to(self.device).eval()
        require_model_on_rocm_cuda0(torch, self._model, name="LateOn backbone")
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        config = json.loads((model_path / "config_sentence_transformers.json").read_bytes())
        self._prefix = {
            kind: self._tokenizer.convert_tokens_to_ids(config[f"{kind}_prefix"])
            for kind in ("query", "document")
        }
        if len(set(self._prefix.values())) != 2 or self._tokenizer.unk_token_id in self._prefix.values():
            raise ValueError("LateOn requires separate known query and document prefix tokens")
        self._skip_ids = torch.tensor(
            self._tokenizer.convert_tokens_to_ids(config["skiplist_words"]), device=self.device,
        )
        self._projections = []
        for number, dimensions in enumerate(((768, 1536), (1536, 768), (768, TOKEN_DIMENSIONS)), 1):
            width_in, width_out = dimensions
            weights = load_file(model_path / f"{number}_Dense" / "model.safetensors")
            expected = {"linear.weight"} | ({"residual.weight"} if number < 3 else set())
            if weights.keys() != expected or any(weight.shape != (width_out, width_in)
                                                 for weight in weights.values()):
                raise ValueError("LateOn projection does not match the pinned architecture")
            self._projections.append((weights["linear.weight"].to(self.device, dtype=torch.bfloat16),
                                      weights["residual.weight"].to(self.device, dtype=torch.bfloat16)
                                      if number < 3 else None))
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("LateOn snapshot changed during initialization")

    def encode(self, texts: list[str], *, kind: str) -> tuple[list[Any], float]:
        """Encode complete chunks, returning ragged ROCm tensors and measured forward time."""
        torch = self._torch
        if kind not in self._prefix or not texts or any(
            not isinstance(text, str) or not text.strip() or len(text) > 16384 for text in texts
        ):
            raise ValueError("LateOn requires bounded, nonempty query or document text")
        require_model_on_rocm_cuda0(torch, self._model, name="LateOn backbone")
        tokens = self._tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        limit = MAX_CONTEXT_TOKENS if kind == "query" else MAX_INPUT_TOKENS
        if max(map(len, tokens)) + 1 > limit:
            raise ValueError(f"LateOn {kind} exceeds {limit} input tokens")
        prefix = self._prefix[kind]
        windows = []
        for owner, ids in enumerate(tokens):
            body = ids[1:-1]
            for start, end in _window_spans(len(body), MAX_CONTEXT_TOKENS - 3, 128):
                windows.append((owner, [ids[0], prefix, *body[start:end], ids[-1]]))
        lengths = [len(window) for _, window in windows]
        order = sorted(range(len(windows)), key=lengths.__getitem__)
        result = [None] * len(windows)
        timings = []
        offset = 0
        while offset < len(order):
            end = offset + 1
            while (end < len(order) and end - offset < 32
                   and (end - offset + 1) * lengths[order[end]] <= MAX_PADDED_TOKENS):
                end += 1
            positions = order[offset:end]
            batch = [{"input_ids": windows[index][1]} for index in positions]
            inputs = self._tokenizer.pad(batch, return_attention_mask=True, padding=True,
                                         return_tensors="pt").to(self.device)
            if any(value.device != self.device for value in inputs.values()):
                raise RuntimeError("LateOn inputs left mandatory ROCm")
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.inference_mode():
                vectors = self._model(**inputs).last_hidden_state
                for weight, residual in self._projections:
                    projected = torch.nn.functional.linear(vectors, weight)
                    vectors = projected if residual is None else projected + torch.nn.functional.linear(vectors, residual)
                vectors = torch.nn.functional.normalize(vectors.float(), dim=-1).half()
                mask = inputs["attention_mask"].bool()
                if kind == "document":
                    mask &= ~torch.isin(inputs["input_ids"], self._skip_ids)
                packed = vectors[mask]
            stop.record()
            if packed.device != self.device:
                raise RuntimeError("LateOn projected vectors left mandatory ROCm")
            counts = mask.sum(dim=1).tolist()
            for index, vector in zip(positions, packed.split(counts), strict=True):
                result[index] = vector
            timings.append((start, stop))
            offset = end
        torch.cuda.synchronize(self.device)
        elapsed = sum(start.elapsed_time(stop) for start, stop in timings)
        if elapsed <= 0 or any(vector is None or not vector.size(0) for vector in result):
            raise RuntimeError("LateOn produced empty vectors or no measurable GPU work")
        by_owner = [[] for _ in texts]
        for (owner, _), vector in zip(windows, result, strict=True):
            by_owner[owner].append(vector)
        return [vectors[0] if len(vectors) == 1 else torch.cat(vectors) for vectors in by_owner], elapsed


def rank_token_evidence(query: Any, chunks: list[np.ndarray], owners: list[int],
                        record_count: int) -> tuple[list[int], list[int], float]:
    """Compute per-token MaxSim, rank distinct records and return winning evidence indices."""
    import torch

    device = require_rocm_cuda0(torch, "cuda:0")
    if (query.device != device or query.dtype != torch.float16 or query.ndim != 2
            or query.size(1) != TOKEN_DIMENSIONS or not 1 <= query.size(0) <= MAX_CONTEXT_TOKENS):
        raise ValueError("LateOn query must be a nonempty FP16 ROCm token matrix")
    if not chunks or len(chunks) != len(owners) or set(owners) != set(range(record_count)):
        raise ValueError("every admitted record must own at least one evidence chunk")
    if any(chunk.ndim != 2 or chunk.shape[1] != TOKEN_DIMENSIONS or chunk.dtype != np.float16
           or not 1 <= len(chunk) <= MAX_PACKED_TOKENS for chunk in chunks):
        raise ValueError("LateOn requires bounded, nonempty evidence token matrices")
    scores = torch.empty(len(chunks), dtype=torch.float32, device=device)
    ordered = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    offset = 0
    while offset < len(ordered):
        end = offset + 1
        while (end < len(ordered) and end - offset < 32
               and (end - offset + 1) * len(chunks[ordered[end]]) * query.size(0) <= 4_000_000):
            end += 1
        positions = ordered[offset:end]
        lengths = [len(chunks[index]) for index in positions]
        padded = np.zeros((len(positions), max(lengths), TOKEN_DIMENSIONS), dtype=np.float16)
        for row, index in enumerate(positions):
            padded[row, :lengths[row]] = chunks[index]
        vectors = torch.from_numpy(padded).to(device)
        mask = torch.arange(padded.shape[1], device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        similarities = (vectors @ query.T).masked_fill(~mask.unsqueeze(-1), -torch.inf)
        values = similarities.amax(dim=1).sum(dim=1, dtype=torch.float32)
        scores.index_copy_(0, torch.tensor(positions, device=device), values)
        offset = end
    owner = torch.tensor(owners, device=device)
    best = torch.full((record_count,), -torch.inf, device=device).scatter_reduce_(0, owner, scores, reduce="amax")
    indices = torch.arange(len(chunks), device=device)
    winners = torch.full((record_count,), len(chunks), device=device, dtype=torch.long).scatter_reduce_(
        0, owner, torch.where(scores == best[owner], indices, len(chunks)), reduce="amin",
    )
    ranking = torch.argsort(best, descending=True, stable=True)
    stop.record()
    stop.synchronize()
    if not bool(torch.isfinite(best).all().item()) or start.elapsed_time(stop) <= 0:
        raise RuntimeError("LateOn rank produced nonfinite values or no measured GPU execution")
    return ranking.tolist(), winners[ranking].tolist(), start.elapsed_time(stop)
