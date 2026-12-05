"""Preserve the lead window in long E5 passage embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ....runtime.gpu import require_model_on_rocm_cuda0
from ....runtime.retrieval import LocalE5Embedder, _prepare_passage_windows

PREFIX_WEIGHT = 0.65
PREFIX_WEIGHTED_REVISION = "passage-prefix65-windowmean35-v1"


class PrefixWeightedE5Embedder(LocalE5Embedder):
    """Keep short passages and queries on the standard E5 representation.

    Long passages give the canonical leading window a larger contribution
    while retaining the embedding of every window through the full mean.
    """

    def __init__(
        self, model_path: Path, *, model_revision: str, device: str = "cuda:0", batch_size: int = 16,
    ) -> None:
        super().__init__(model_path, model_revision=model_revision, device=device, batch_size=batch_size)
        self.base_model_revision = self.model_revision
        self.model_revision += "+" + PREFIX_WEIGHTED_REVISION

    def encode_passages_device(self, texts: list[str]) -> Any:
        mean = super().encode_passages_device(texts)
        positions, prefixes = self.long_passage_prefixes_device(texts)
        return self.blend_long_passages_device(mean, positions, prefixes)

    def long_passage_prefixes_device(self, texts: list[str]) -> tuple[list[int], Any]:
        """Encode the canonical prefix only for passages needing multiple windows."""
        torch = self._torch
        device = require_model_on_rocm_cuda0(torch, self._model, name="E5 passage prefix encoder")
        positions: list[int] = []
        pending: list[dict[str, list[int]]] = []
        vectors = []

        def flush() -> None:
            inputs = self._tokenizer.pad(pending, padding=True, return_tensors="pt")
            token_count = int(inputs["attention_mask"].sum().item())
            inputs = inputs.to(device)
            if any(tensor.device != device for tensor in inputs.values()):
                raise RuntimeError("E5 passage prefix inputs did not reach mandatory ROCm cuda:0")
            mark = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ) if self._track_device_events else None
            if mark:
                mark[0].record()
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vector = torch.nn.functional.normalize(pooled, p=2, dim=1).float()
            if mark:
                mark[1].record()
                self._forward_events.append(mark)
            if vector.device != device or not bool(torch.isfinite(vector).all().item()):
                raise RuntimeError("E5 prefix encoder returned invalid ROCm vectors")
            vectors.append(vector)
            self._forward_batches += 1
            self._forward_tokens += token_count
            self._forward_windows += len(pending)
            pending.clear()

        for position, text in enumerate(texts):
            windows = _prepare_passage_windows(self._tokenizer, text)
            if len(windows) > 1:
                positions.append(position)
                pending.append(windows[0])
                if len(pending) == self.batch_size:
                    flush()
        if pending:
            flush()
        matrix = torch.cat(vectors) if vectors else torch.empty((0, 384), dtype=torch.float32, device=device)
        return positions, matrix

    def blend_long_passages_device(self, mean: Any, positions: list[int], prefixes: Any) -> Any:
        """Replace only long rows with a unit-vector blend on ROCm."""
        torch = self._torch
        if (mean.device != self.device or prefixes.device != self.device
                or mean.ndim != 2 or mean.shape[1] != 384 or prefixes.shape != (len(positions), 384)):
            raise ValueError("passage views must contain compatible vectors on ROCm cuda:0")
        if not positions:
            return mean
        indices = torch.as_tensor(positions, dtype=torch.long, device=self.device)
        weighted = torch.nn.functional.normalize(
            (1 - PREFIX_WEIGHT) * mean.index_select(0, indices) + PREFIX_WEIGHT * prefixes, p=2, dim=1,
        )
        return mean.index_copy(0, indices, weighted)
