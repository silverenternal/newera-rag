"""Penalize dispersed token matches while preserving the original evidence pool."""

from __future__ import annotations

from typing import Any

import numpy as np

from .......runtime.gpu import require_rocm_cuda0
from ..lateon import MAX_CONTEXT_TOKENS, MAX_PACKED_TOKENS, TOKEN_DIMENSIONS

LOCALITY_WEIGHTS = {"control": 0.0, "local15": 0.15, "local35": 0.35}
WINDOW_TOKENS = 48


def rank_local_evidence(query: Any, chunks: list[np.ndarray], owners: list[int],
                        record_count: int) -> tuple[dict[str, list[int]], float]:
    """Compare whole-chunk and best-window coverage using one token interaction."""
    import torch
    from torch.nn.functional import max_pool1d

    device = require_rocm_cuda0(torch, "cuda:0")
    if (query.device != device or query.dtype != torch.float16 or query.ndim != 2
            or query.size(1) != TOKEN_DIMENSIONS or not 1 <= query.size(0) <= MAX_CONTEXT_TOKENS
            or not chunks or len(chunks) != len(owners) or set(owners) != set(range(record_count))
            or any(chunk.ndim != 2 or chunk.shape[1] != TOKEN_DIMENSIONS or chunk.dtype != np.float16
                   or not 1 <= len(chunk) <= MAX_PACKED_TOKENS for chunk in chunks)):
        raise ValueError("local evidence scoring requires complete bounded ROCm inputs")
    scores = torch.empty((len(LOCALITY_WEIGHTS), len(chunks)), dtype=torch.float32, device=device)
    ordered = sorted(range(len(chunks)), key=lambda index: len(chunks[index]))
    weights = torch.tensor(list(LOCALITY_WEIGHTS.values()), device=device)[:, None]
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
        length = padded.shape[1]
        mask = torch.arange(length, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        similarity = (torch.from_numpy(padded).to(device) @ query.T).masked_fill(~mask[:, :, None], -torch.inf)
        maxima = similarity.amax(dim=1)
        original = maxima.sum(dim=1, dtype=torch.float32)
        if length > WINDOW_TOKENS and query.size(0) > 3:
            # Boundary/prefix states retain their original weight and do not count as evidence of proximity.
            content = similarity[:, :, 2:-1]
            local = max_pool1d(content.transpose(1, 2), WINDOW_TOKENS,
                               stride=WINDOW_TOKENS // 2, ceil_mode=True)
            best = local.sum(dim=1, dtype=torch.float32).amax(dim=1)
            deficit = (maxima[:, 2:-1].sum(dim=1, dtype=torch.float32) - best).clamp_min(0)
        else:
            deficit = torch.zeros_like(original)
        scores.index_copy_(1, torch.tensor(positions, device=device), original[None, :] - weights * deficit[None, :])
        offset = stop
    owner = torch.tensor(owners, device=device).expand(len(LOCALITY_WEIGHTS), -1)
    best = torch.full((len(LOCALITY_WEIGHTS), record_count), -torch.inf, device=device)
    best.scatter_reduce_(1, owner, scores, reduce="amax")
    ranking = torch.argsort(best, dim=1, descending=True, stable=True)
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    if elapsed <= 0 or not bool(torch.isfinite(best).all().item()):
        raise RuntimeError("localized MaxSim produced nonfinite scores or no measured ROCm work")
    return dict(zip(LOCALITY_WEIGHTS, ranking.tolist(), strict=True)), elapsed
