"""Mandatory ROCm device gate for governance neural computation."""
from __future__ import annotations

from typing import Any


def require_rocm_cuda0(torch: Any, requested: str | Any) -> Any:
    """Select and return ROCm cuda:0, failing closed instead of using CPU or another device."""
    device = torch.device(requested)
    if str(device) != "cuda:0":
        raise RuntimeError(
            f"governance neural computation requires cuda:0; CPU and device fallback are disabled: {device}"
        )
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("governance neural computation requires an available ROCm cuda:0 device")
    torch.cuda.set_device(device)
    if torch.cuda.current_device() != 0:
        raise RuntimeError("ROCm did not bind governance computation to cuda:0")
    return device


def require_model_on_rocm_cuda0(torch: Any, model: Any, *, name: str = "model") -> Any:
    """Require every model parameter and buffer to be on the mandatory ROCm device."""
    device = require_rocm_cuda0(torch, "cuda:0")
    tensor_devices = {
        tensor.device
        for tensor in (*model.parameters(), *model.buffers())
    }
    if tensor_devices != {device}:
        raise RuntimeError(
            f"{name} parameters and buffers must reside only on mandatory ROCm {device}; "
            f"found {tensor_devices}"
        )
    return device
