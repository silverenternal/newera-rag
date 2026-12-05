"""Memory-bounded exact causal prefill for unpadded ROCm listwise inputs."""

from __future__ import annotations

from threading import RLock
from typing import Any

from ......runtime.gpu import require_rocm_cuda0

_IMPLEMENTATION = "newera_rocm_tiled_prefill"
_TILE = 256
_LOCK = RLock()


def _tiled_attention(module: Any, query: Any, key: Any, value: Any, attention_mask: Any,
                     *, scaling: float, dropout: float = 0.0, sliding_window: int | None = None,
                     **kwargs: Any) -> tuple[Any, None]:
    """Apply the checkpoint's causal mask in tiles without a full attention matrix."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    if (attention_mask is not None or dropout or query.shape[0] != 1
            or any(tensor.device != query.device for tensor in (key, value))
            or key.shape[-2] != query.shape[-2] or value.shape != key.shape):
        raise ValueError("tiled prefill requires an unpadded, uncached causal sequence")
    length = query.shape[-2]
    positions = torch.arange(length, device=query.device)
    keys = repeat_kv(key, module.num_key_value_groups)
    values = repeat_kv(value, module.num_key_value_groups)
    result = []
    for begin in range(0, length, _TILE):
        end = min(begin + _TILE, length)
        first_key = max(0, begin - sliding_window + 1) if sliding_window else 0
        delta = positions[begin:end, None] - positions[None, first_key:end]
        allowed = delta >= 0
        if sliding_window:
            allowed &= delta < sliding_window
        result.append(torch.nn.functional.scaled_dot_product_attention(
            query[:, :, begin:end], keys[:, :, first_key:end], values[:, :, first_key:end],
            attn_mask=allowed, scale=scaling,
        ))
    return torch.cat(result, dim=2).transpose(1, 2).contiguous(), None


def tiled_prefill(decoder: Any, input_ids: Any) -> Any:
    """Run exact full and sliding attention on bounded query tiles."""
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    device = require_rocm_cuda0(torch, "cuda:0")
    if (decoder.training or input_ids.device != device or input_ids.ndim != 2
            or input_ids.shape[0] != 1 or not 1 <= input_ids.shape[1] <= 8192):
        raise ValueError("tiled prefill requires an unpadded local ROCm sequence of at most 8192 tokens")
    with _LOCK, torch.inference_mode():
        ALL_ATTENTION_FUNCTIONS.register(_IMPLEMENTATION, _tiled_attention)
        previous = decoder.config._attn_implementation
        decoder.config._attn_implementation = _IMPLEMENTATION
        try:
            result = decoder(input_ids=input_ids, use_cache=False, attention_mask={
                "full_attention": None, "sliding_attention": None,
            }).last_hidden_state
        finally:
            decoder.config._attn_implementation = previous
    if result.device != device or result.shape[:2] != input_ids.shape:
        raise RuntimeError("tiled prefill did not preserve the complete ROCm input")
    return result
