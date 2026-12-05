"""Collate governed evidence windows into an attributed HF causal-LM training batch."""
from __future__ import annotations

from typing import Any, Sequence


def collate_governed_hf_batch(examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build a content-free, capability-attributed batch for HF training.

    The governed loader is responsible for live rights and source revalidation.
    This adapter preserves the exact window, record, source-family, split and
    capability attribution needed to keep state-conditioned training data traceable.
    These train-split labels are not development-evaluation labels.
    """
    import torch

    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes)) or not examples:
        raise ValueError("governed HF batch requires a nonempty sequence of windows")
    required = {
        "input_ids", "labels", "attention_mask", "governance_record_ids",
        "governance_source_family", "governance_capability_ids", "governance_window_id",
        "governance_demand_ids", "governance_split",
    }
    identities: set[str] = set()
    tensor_rows = {key: [] for key in ("input_ids", "labels", "attention_mask")}
    metadata_rows = {key: [] for key in required - set(tensor_rows)}
    shape: tuple[int, ...] | None = None
    for example in examples:
        if not isinstance(example, dict) or not required <= set(example):
            raise ValueError("governed HF window is missing tensors or training-lineage metadata")
        window_id = example["governance_window_id"]
        capability_ids = example["governance_capability_ids"]
        demand_ids = example["governance_demand_ids"]
        if (not isinstance(window_id, str) or not window_id or window_id in identities
                or not isinstance(example["governance_record_ids"], str)
                or not isinstance(example["governance_source_family"], str)
                or not example["governance_source_family"]
                or not isinstance(capability_ids, (list, tuple)) or not capability_ids
                or any(not isinstance(value, str) or not value for value in capability_ids)
                or len(set(capability_ids)) != len(capability_ids)
                or not isinstance(demand_ids, (list, tuple)) or not demand_ids
                or any(not isinstance(value, str) or not value for value in demand_ids)
                or len(set(demand_ids)) != len(demand_ids)
                or example["governance_split"] != "train"):
            raise PermissionError("governed HF window has invalid identity, attribution, or non-train split")
        identities.add(window_id)
        for key in tensor_rows:
            value = example[key]
            if not isinstance(value, torch.Tensor) or value.ndim != 1:
                raise TypeError("governed HF window tensors must be one-dimensional torch tensors")
            if shape is None:
                shape = tuple(value.shape)
            if tuple(value.shape) != shape:
                raise ValueError("governed HF windows in one batch must have equal sequence lengths")
            tensor_rows[key].append(value)
        for key in metadata_rows:
            value = example[key]
            metadata_rows[key].append(list(value) if key == "governance_capability_ids" else value)

    result: dict[str, Any] = {
        key: torch.stack(rows, dim=0) for key, rows in tensor_rows.items()
    }
    result.update(metadata_rows)
    if bool(torch.any((result["labels"] != -100) & ~result["attention_mask"].bool()).item()):
        raise PermissionError("governed batch supervises padding positions")
    return result
