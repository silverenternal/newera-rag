"""Compare hard token maxima with support from several document tokens."""

from __future__ import annotations

from typing import Any

import numpy as np

from .......runtime.gpu import require_rocm_cuda0
from ..lateon import MAX_CONTEXT_TOKENS, MAX_PACKED_TOKENS, TOKEN_DIMENSIONS

SUPPORT_WEIGHTS = {"control": 0.0, "support15": 0.15, "support40": 0.40}


def rank_supported_evidence(query: Any, chunks: list[np.ndarray], owners: list[int],
                            record_count: int) -> tuple[dict[str, list[int]], float]:
    """Score the same evidence under three aggregation rules in one GPU pass."""
    import torch

    device = require_rocm_cuda0(torch, "cuda:0")
    if (query.device != device or query.dtype != torch.float16 or query.ndim != 2
            or query.size(1) != TOKEN_DIMENSIONS or not 1 <= query.size(0) <= MAX_CONTEXT_TOKENS
            or not chunks or len(chunks) != len(owners) or set(owners) != set(range(record_count))
            or any(chunk.ndim != 2 or chunk.shape[1] != TOKEN_DIMENSIONS or chunk.dtype != np.float16
                   or not 1 <= len(chunk) <= MAX_PACKED_TOKENS for chunk in chunks)):
        raise ValueError("token support requires complete bounded ROCm evidence")
    scores = torch.empty((len(SUPPORT_WEIGHTS), len(chunks)), dtype=torch.float32, device=device)
    ordered = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
    coefficients = torch.tensor(list(SUPPORT_WEIGHTS.values()), device=device)[:, None]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    offset = 0
    while offset < len(ordered):
        stop = offset + 1
        while (stop < len(ordered) and stop - offset < 32
               and (stop - offset + 1) * len(chunks[ordered[stop]]) * query.size(0) <= 4_000_000):
            stop += 1
        positions = ordered[offset:stop]
        lengths = [len(chunks[index]) for index in positions]
        padded = np.zeros((len(positions), max(lengths), TOKEN_DIMENSIONS), dtype=np.float16)
        for row, index in enumerate(positions):
            padded[row, :lengths[row]] = chunks[index]
        lengths_gpu = torch.tensor(lengths, device=device)
        mask = torch.arange(padded.shape[1], device=device)[None, :] < lengths_gpu[:, None]
        similarities = (torch.from_numpy(padded).to(device) @ query.T).masked_fill(~mask[:, :, None], -torch.inf)
        neighbors = similarities.topk(min(4, padded.shape[1]), dim=1).values
        available = lengths_gpu.clamp_max(neighbors.size(1))
        valid = torch.arange(neighbors.size(1), device=device)[None, :] < available[:, None]
        maximum = neighbors[:, 0].sum(dim=1, dtype=torch.float32)
        supported = neighbors.masked_fill(~valid[:, :, None], 0).sum(dim=(1, 2), dtype=torch.float32) / available
        combined = maximum[None, :] + coefficients * (supported - maximum)[None, :]
        scores.index_copy_(1, torch.tensor(positions, device=device), combined)
        offset = stop
    owner = torch.tensor(owners, device=device).expand(len(SUPPORT_WEIGHTS), -1)
    records = torch.full((len(SUPPORT_WEIGHTS), record_count), -torch.inf, device=device)
    records.scatter_reduce_(1, owner, scores, reduce="amax")
    ranking = torch.argsort(records, dim=1, descending=True, stable=True)
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    if elapsed <= 0 or not bool(torch.isfinite(records).all().item()):
        raise RuntimeError("token support produced nonfinite scores or no measured ROCm work")
    return dict(zip(SUPPORT_WEIGHTS, ranking.tolist(), strict=True)), elapsed
