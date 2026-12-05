"""Select low-weight semantic feedback from independent admitted records."""

from __future__ import annotations

from typing import Any

import numpy as np

from .......runtime.gpu import require_rocm_cuda0


def consensus_expansions(query: Any, positive: list[np.ndarray], background: list[np.ndarray]) -> Any:
    """Find diverse token directions supported across seed records with low background similarity."""
    import torch
    import torch.nn.functional as F

    device = require_rocm_cuda0(torch, "cuda:0")
    if query.device != device or query.ndim != 2 or query.shape[1] != 128 or query.dtype != torch.float16:
        raise ValueError("feedback query must be a ROCm FP16 token matrix")
    empty = query[:0]
    if len(positive) != 3 or len(background) != 4:
        return empty
    if any(row.ndim != 2 or row.shape[1] != 128 or row.dtype != np.float16 or len(row) < 4
           for row in positive + background):
        return empty

    # The first two and last vectors are the chunk boundary markers. Keep
    # feedback bounded to a prefix of the remaining content in each seed.
    with torch.inference_mode():
        seeds = [F.normalize(torch.from_numpy(row[2:-1][:512].copy()).to(device, dtype=torch.float32), dim=-1)
                 for row in positive + background]
        anchor, supporters, distractors = seeds[0], seeds[1:3], seeds[3:]
        agreements = [(anchor @ vectors.T).max(dim=1) for vectors in supporters]
        support = torch.stack([result.values for result in agreements])
        prototypes = F.normalize(
            anchor + sum(vectors[result.indices] for vectors, result in zip(supporters, agreements, strict=True)),
            dim=-1,
        )
        relevance = (prototypes @ query.float().T).amax(dim=1)
        positive_match = torch.stack([(prototypes @ vectors.T).amax(dim=1)
                                      for vectors in supporters]).mean(dim=0)
        background_match = torch.stack([(prototypes @ vectors.T).amax(dim=1)
                                        for vectors in distractors]).mean(dim=0)
        distinctiveness = positive_match - background_match
        quality = 0.45 * positive_match + 0.35 * relevance + 0.20 * distinctiveness
        admitted = (support.amax(dim=0) >= 0.30) & (relevance >= 0.20) & (relevance <= 0.93)
        quality = quality.masked_fill(~admitted, -torch.inf)
        selected = []
        for _ in range(6):
            position = quality.argmax()
            if not bool(torch.isfinite(quality[position]).item()):
                break
            vector = prototypes[position]
            selected.append(vector)
            quality.masked_fill_((prototypes @ vector) >= 0.88, -torch.inf)
    return torch.stack(selected).half() if selected else empty
